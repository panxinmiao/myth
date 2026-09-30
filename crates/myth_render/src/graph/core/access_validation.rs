use std::cell::{Cell, RefCell};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::core::PreparedBindGroupId;

use super::node::PassRecord;
use super::types::{ErasedResourceNodeId, GraphAttemptId};

#[derive(Clone, Copy)]
struct PassAccessRange {
    start: usize,
    end: usize,
    name: &'static str,
}

#[derive(Clone, Copy)]
struct ActivePass {
    generation: u64,
    index: usize,
    name: &'static str,
}

type PreparedBindGroupDependencySet = SmallVec<[ErasedResourceNodeId; 8]>;

/// Debug-only exact logical-resource declaration verifier.
///
/// The declared-ID table is captured before topology folding mutates pass
/// metadata. Per-pass entry stamps that retained flat range into a dense table,
/// making every resolver check constant-time without allocating after warm-up.
/// Direct logical `TextureNodeId`/`BufferNodeId` resolution is checked against
/// the active pass's exact SSA declarations. Prepared bind groups extend that
/// chain across phases by retaining the exact logical dependency sets used to
/// construct each Copy ID. Execute accepts an ID when the active pass declares
/// every dependency in that exact construction. Debug-only construction tokens
/// keep logical proofs distinct even when physical cache-key deduplication
/// reuses one WGPU bind group. A construction containing raw/tracked resources
/// of unknown logical origin is deliberately owner-scoped instead.
pub(crate) struct LogicalResourceAccessValidator {
    attempt: Option<GraphAttemptId>,
    declared_ids: Vec<ErasedResourceNodeId>,
    pass_ranges: Vec<PassAccessRange>,
    stamps: Vec<Cell<u64>>,
    next_generation: Cell<u64>,
    active_pass: Cell<Option<ActivePass>>,
    prepared_bind_group_dependencies:
        RefCell<FxHashMap<PreparedBindGroupId, PreparedBindGroupDependencySet>>,
    prepared_bind_group_opaque_owners: RefCell<FxHashMap<PreparedBindGroupId, usize>>,
}

/// Clears the active declaration scope even when a pass callback unwinds.
#[must_use = "the access scope must remain alive for the complete pass callback"]
pub(crate) struct LogicalResourceAccessScope<'a> {
    active_pass: &'a Cell<Option<ActivePass>>,
}

impl Drop for LogicalResourceAccessScope<'_> {
    fn drop(&mut self) {
        self.active_pass.set(None);
    }
}

impl Default for LogicalResourceAccessValidator {
    fn default() -> Self {
        Self {
            attempt: None,
            declared_ids: Vec::with_capacity(256),
            pass_ranges: Vec::with_capacity(64),
            stamps: Vec::with_capacity(128),
            next_generation: Cell::new(0),
            active_pass: Cell::new(None),
            prepared_bind_group_dependencies: RefCell::new(FxHashMap::default()),
            prepared_bind_group_opaque_owners: RefCell::new(FxHashMap::default()),
        }
    }
}

impl LogicalResourceAccessValidator {
    pub(crate) fn clear_attempt(&mut self) {
        self.attempt = None;
        self.declared_ids.clear();
        self.pass_ranges.clear();
        self.active_pass.set(None);
        self.prepared_bind_group_dependencies.get_mut().clear();
        self.prepared_bind_group_opaque_owners.get_mut().clear();
    }

    pub(crate) fn capture_before_folding(
        &mut self,
        attempt: GraphAttemptId,
        passes: &[PassRecord],
        logical_reads: &[ErasedResourceNodeId],
        resource_count: usize,
    ) {
        assert!(
            self.active_pass.get().is_none(),
            "RDG logical-resource access capture started inside a pass callback"
        );
        self.attempt = Some(attempt);
        self.declared_ids.clear();
        self.pass_ranges.clear();
        self.prepared_bind_group_dependencies.get_mut().clear();
        self.prepared_bind_group_opaque_owners.get_mut().clear();
        self.stamps.truncate(resource_count);
        self.stamps.resize_with(resource_count, || Cell::new(0));

        for pass in passes {
            let generation = self.advance_generation();
            let start = self.declared_ids.len();
            let reads = &logical_reads[pass.logical_read_range.clone()];
            for &id in reads
                .iter()
                .chain(pass.writes.iter())
                .chain(pass.creates.iter())
            {
                let Some(stamp) = self.stamps.get(id.index() as usize) else {
                    // Do not move an existing topology-validation failure to
                    // this observational pre-fold snapshot. Invalid IDs can
                    // never reach a live callback, so retaining the raw value
                    // is sufficient for post-mortem fidelity.
                    self.declared_ids.push(id);
                    continue;
                };
                if id.attempt() != attempt || stamp.replace(generation) != generation {
                    self.declared_ids.push(id);
                }
            }
            self.pass_ranges.push(PassAccessRange {
                start,
                end: self.declared_ids.len(),
                name: pass.name,
            });
        }
    }

    #[inline]
    pub(crate) fn enter_pass(&self, pass_index: usize) -> LogicalResourceAccessScope<'_> {
        assert!(
            self.active_pass.get().is_none(),
            "RDG logical-resource access scopes may not be nested"
        );
        let range = self
            .pass_ranges
            .get(pass_index)
            .copied()
            .expect("RDG pass access scope refers to an unknown pass");
        let generation = self.advance_generation();
        for id in &self.declared_ids[range.start..range.end] {
            self.stamps[id.index() as usize].set(generation);
        }
        self.active_pass.set(Some(ActivePass {
            generation,
            index: pass_index,
            name: range.name,
        }));
        LogicalResourceAccessScope {
            active_pass: &self.active_pass,
        }
    }

    #[inline]
    pub(crate) fn assert_inactive(&self) {
        assert!(
            self.active_pass.get().is_none(),
            "RDG coordinator inherited a pass logical-resource access scope"
        );
    }

    #[track_caller]
    #[inline]
    pub(crate) fn validate(&self, id: ErasedResourceNodeId) {
        let Some(active) = self.active_pass.get() else {
            // Coordinators deliberately run without a pass scope. Their
            // graph-owned resolution is outside this pass-declaration check
            // and, crucially, must not inherit the preceding pass's stamps.
            return;
        };
        assert!(
            self.is_declared(active, id),
            "RDG pass '{}' resolved undeclared logical resource {id:?}; declare this exact SSA ID through PassBuilder",
            active.name
        );
    }

    /// Retain the exact logical resources used to build one frame-owned bind
    /// group.
    ///
    /// When called from a pass callback, each dependency is also checked
    /// against that pass's declarations. Coordinators intentionally run without
    /// a pass scope; they may register a dependency set here, but a later
    /// consumer must still declare the complete set before resolving the ID.
    #[inline]
    pub(crate) fn register_prepared_bind_group_dependencies(
        &self,
        id: PreparedBindGroupId,
        dependencies: impl IntoIterator<Item = ErasedResourceNodeId>,
    ) {
        let exact_dependencies = Self::deduplicate_dependencies(dependencies);
        self.validate_registered_dependencies(&exact_dependencies);

        let mut prepared_dependencies = self.prepared_bind_group_dependencies.borrow_mut();
        if let Some(existing) = prepared_dependencies.get(&id) {
            assert_eq!(
                existing, &exact_dependencies,
                "one prepared bind-group construction ID acquired conflicting logical dependencies"
            );
        } else {
            prepared_dependencies.insert(id, exact_dependencies);
        }
    }

    /// Retain an owner-scoped proof for a construction containing raw or
    /// tracked resources whose logical origin is no longer representable.
    ///
    /// Known graph-aware dependencies are still validated at construction.
    /// The result may be resolved by the same pass, but it never becomes a
    /// weaker cross-pass alternative for a physically deduplicated ID. An
    /// inactive coordinator gains no ambient authority from this path.
    #[inline]
    pub(crate) fn register_opaque_prepared_bind_group_dependencies(
        &self,
        id: PreparedBindGroupId,
        dependencies: impl IntoIterator<Item = ErasedResourceNodeId>,
    ) {
        let dependencies = Self::deduplicate_dependencies(dependencies);
        self.validate_registered_dependencies(&dependencies);
        let Some(active) = self.active_pass.get() else {
            return;
        };
        let mut opaque_owners = self.prepared_bind_group_opaque_owners.borrow_mut();
        if let Some(&existing) = opaque_owners.get(&id) {
            assert_eq!(
                existing, active.index,
                "one opaque prepared bind-group construction ID acquired multiple owners"
            );
        } else {
            opaque_owners.insert(id, active.index);
        }
    }

    /// Verify that the active execute callback declares every logical resource
    /// used by this exact prepared bind-group construction.
    #[track_caller]
    #[inline]
    pub(crate) fn validate_prepared_bind_group(&self, id: PreparedBindGroupId) {
        let active = self
            .active_pass
            .get()
            .expect("RDG prepared bind-group resolution requires an active pass callback");
        let prepared_dependencies = self.prepared_bind_group_dependencies.borrow();
        let exact_authorized = prepared_dependencies.get(&id).is_some_and(|dependencies| {
            dependencies
                .iter()
                .all(|&dependency| self.is_declared(active, dependency))
        });
        let opaque_authorized = self
            .prepared_bind_group_opaque_owners
            .borrow()
            .get(&id)
            .is_some_and(|&owner| owner == active.index);
        assert!(
            exact_authorized || opaque_authorized,
            "RDG pass '{}' resolved a prepared bind group without declaring one complete logical dependency set or owning its opaque construction",
            active.name,
        );
    }

    #[inline]
    fn deduplicate_dependencies(
        dependencies: impl IntoIterator<Item = ErasedResourceNodeId>,
    ) -> PreparedBindGroupDependencySet {
        let mut exact_dependencies = PreparedBindGroupDependencySet::new();
        for dependency in dependencies {
            if !exact_dependencies.contains(&dependency) {
                exact_dependencies.push(dependency);
            }
        }
        exact_dependencies
    }

    #[inline]
    fn validate_registered_dependencies(&self, dependencies: &[ErasedResourceNodeId]) {
        if self.active_pass.get().is_some() {
            for &dependency in dependencies {
                self.validate(dependency);
            }
        }
    }

    #[inline]
    fn is_declared(&self, active: ActivePass, id: ErasedResourceNodeId) -> bool {
        self.attempt == Some(id.attempt())
            && self
                .stamps
                .get(id.index() as usize)
                .is_some_and(|stamp| stamp.get() == active.generation)
    }

    #[inline]
    fn advance_generation(&self) -> u64 {
        let current = self.next_generation.get();
        let generation = current.checked_add(1).unwrap_or_else(|| {
            for stamp in &self.stamps {
                stamp.set(0);
            }
            1
        });
        self.next_generation.set(generation);
        generation
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    use super::LogicalResourceAccessValidator;
    use crate::core::PreparedBindGroupId;
    use crate::graph::core::node::PassRecord;
    use crate::graph::core::types::{ErasedResourceNodeId, GraphAttemptId, TextureNodeId};

    fn validator_with_declared(
        declared: TextureNodeId,
        resource_count: usize,
    ) -> LogicalResourceAccessValidator {
        let mut pass = PassRecord::new_empty("VerifierPass", 0);
        pass.writes.push(declared.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(declared.erase().attempt(), &[pass], &[], resource_count);
        validator
    }

    #[test]
    fn declared_exact_id_is_allowed() {
        let id = TextureNodeId::for_test(0, 10);
        let validator = validator_with_declared(id, 1);
        let _scope = validator.enter_pass(0);
        validator.validate(id.erase());
    }

    #[test]
    fn undeclared_exact_id_is_rejected() {
        let declared = TextureNodeId::for_test(0, 11);
        let undeclared = TextureNodeId::for_test(1, 11);
        let validator = validator_with_declared(declared, 2);
        let _scope = validator.enter_pass(0);
        let result = catch_unwind(AssertUnwindSafe(|| validator.validate(undeclared.erase())));
        assert!(result.is_err());
    }

    #[test]
    fn different_ssa_id_is_rejected_even_when_it_could_share_a_physical_root() {
        let old_version = TextureNodeId::for_test(0, 12);
        let alias_version = TextureNodeId::for_test(1, 12);
        let validator = validator_with_declared(old_version, 2);
        let _scope = validator.enter_pass(0);
        let result = catch_unwind(AssertUnwindSafe(|| {
            validator.validate(alias_version.erase());
        }));
        assert!(result.is_err());
    }

    #[test]
    fn coordinator_scope_does_not_inherit_the_previous_pass() {
        let id = TextureNodeId::for_test(0, 13);
        let coordinator_only = TextureNodeId::for_test(1, 13);
        let validator = validator_with_declared(id, 2);
        {
            let _scope = validator.enter_pass(0);
            validator.validate(id.erase());
        }
        validator.assert_inactive();
        validator.validate(coordinator_only.erase());
    }

    #[test]
    fn foreign_attempt_is_not_declared_even_at_the_same_dense_index() {
        let id = TextureNodeId::for_test(0, 14);
        let foreign = TextureNodeId::for_test(0, 15);
        let validator = validator_with_declared(id, 1);
        let _scope = validator.enter_pass(0);
        let result = catch_unwind(AssertUnwindSafe(|| validator.validate(foreign.erase())));
        assert!(result.is_err());
        assert_ne!(id.erase().attempt(), GraphAttemptId::new(16));
    }

    #[test]
    fn unwinding_callback_drops_scope_and_allows_a_later_entry() {
        let id = TextureNodeId::for_test(0, 16);
        let validator = validator_with_declared(id, 1);

        let result = catch_unwind(AssertUnwindSafe(|| {
            let _scope = validator.enter_pass(0);
            validator.validate(id.erase());
            panic!("injected pass callback failure");
        }));
        assert!(result.is_err());
        validator.assert_inactive();

        let _scope = validator.enter_pass(0);
        validator.validate(id.erase());
    }

    #[test]
    fn prepared_bind_group_requires_one_complete_dependency_set() {
        let first_dependency = TextureNodeId::for_test(0, 17);
        let second_dependency = TextureNodeId::for_test(1, 17);
        let mut producer = PassRecord::new_empty("Producer", 0);
        producer.writes.push(first_dependency.erase());
        producer.writes.push(second_dependency.erase());
        let mut complete_consumer = PassRecord::new_empty("CompleteConsumer", 0);
        complete_consumer.writes.push(first_dependency.erase());
        complete_consumer.writes.push(second_dependency.erase());
        let mut partial_consumer = PassRecord::new_empty("PartialConsumer", 0);
        partial_consumer.writes.push(first_dependency.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(
            first_dependency.erase().attempt(),
            &[producer, complete_consumer, partial_consumer],
            &[],
            2,
        );
        let bind_group = PreparedBindGroupId::for_test(31, 0, 0);

        {
            let _scope = validator.enter_pass(0);
            validator.register_prepared_bind_group_dependencies(
                bind_group,
                [first_dependency.erase(), second_dependency.erase()],
            );
        }
        {
            let _scope = validator.enter_pass(1);
            validator.validate_prepared_bind_group(bind_group);
        }
        {
            let _scope = validator.enter_pass(2);
            let result = catch_unwind(AssertUnwindSafe(|| {
                validator.validate_prepared_bind_group(bind_group);
            }));
            assert!(result.is_err());
        }
    }

    #[test]
    fn physical_dedup_keeps_each_logical_construction_exact() {
        let first_alias = TextureNodeId::for_test(0, 18);
        let second_alias = TextureNodeId::for_test(1, 18);
        let mut first_producer = PassRecord::new_empty("FirstProducer", 0);
        first_producer.writes.push(first_alias.erase());
        let mut second_producer = PassRecord::new_empty("SecondProducer", 0);
        second_producer.writes.push(second_alias.erase());
        let mut consumer = PassRecord::new_empty("SecondAliasConsumer", 0);
        consumer.writes.push(second_alias.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(
            first_alias.erase().attempt(),
            &[first_producer, second_producer, consumer],
            &[],
            2,
        );
        let first_bind_group = PreparedBindGroupId::for_test(32, 0, 0);
        let second_bind_group = PreparedBindGroupId::for_test(32, 0, 1);

        {
            let _scope = validator.enter_pass(0);
            validator
                .register_prepared_bind_group_dependencies(first_bind_group, [first_alias.erase()]);
        }
        {
            let _scope = validator.enter_pass(1);
            validator.register_prepared_bind_group_dependencies(
                second_bind_group,
                [second_alias.erase()],
            );
        }
        let _scope = validator.enter_pass(2);
        validator.validate_prepared_bind_group(second_bind_group);
        let result = catch_unwind(AssertUnwindSafe(|| {
            validator.validate_prepared_bind_group(first_bind_group);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn opaque_construction_is_exact_to_its_owner_pass() {
        let declared = TextureNodeId::for_test(0, 20);
        let mut owner = PassRecord::new_empty("OpaqueOwner", 0);
        owner.writes.push(declared.erase());
        let mut foreign = PassRecord::new_empty("ForeignConsumer", 0);
        foreign.writes.push(declared.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(declared.erase().attempt(), &[owner, foreign], &[], 1);
        let bind_group = PreparedBindGroupId::for_test(34, 0, 0);

        {
            let _scope = validator.enter_pass(0);
            validator.register_opaque_prepared_bind_group_dependencies(
                bind_group,
                std::iter::empty::<ErasedResourceNodeId>(),
            );
            validator.validate_prepared_bind_group(bind_group);
        }
        {
            let _scope = validator.enter_pass(1);
            let result = catch_unwind(AssertUnwindSafe(|| {
                validator.validate_prepared_bind_group(bind_group);
            }));
            assert!(result.is_err());
        }
    }

    #[test]
    fn opaque_partial_construction_cannot_weaken_a_complete_dependency_set() {
        let first_dependency = TextureNodeId::for_test(0, 22);
        let second_dependency = TextureNodeId::for_test(1, 22);
        let mut exact_producer = PassRecord::new_empty("ExactProducer", 0);
        exact_producer.writes.push(first_dependency.erase());
        exact_producer.writes.push(second_dependency.erase());
        let mut opaque_owner = PassRecord::new_empty("OpaqueOwner", 0);
        opaque_owner.writes.push(first_dependency.erase());
        let mut partial_consumer = PassRecord::new_empty("PartialConsumer", 0);
        partial_consumer.writes.push(first_dependency.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(
            first_dependency.erase().attempt(),
            &[exact_producer, opaque_owner, partial_consumer],
            &[],
            2,
        );
        let exact_bind_group = PreparedBindGroupId::for_test(36, 0, 0);
        let opaque_bind_group = PreparedBindGroupId::for_test(36, 0, 1);

        {
            let _scope = validator.enter_pass(0);
            validator.register_prepared_bind_group_dependencies(
                exact_bind_group,
                [first_dependency.erase(), second_dependency.erase()],
            );
        }
        {
            let _scope = validator.enter_pass(1);
            validator.register_opaque_prepared_bind_group_dependencies(
                opaque_bind_group,
                [first_dependency.erase()],
            );
            validator.validate_prepared_bind_group(opaque_bind_group);
        }
        {
            let _scope = validator.enter_pass(2);
            for bind_group in [exact_bind_group, opaque_bind_group] {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    validator.validate_prepared_bind_group(bind_group);
                }));
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn complete_subset_is_valid_only_for_its_own_physical_dedup_construction() {
        let first_dependency = TextureNodeId::for_test(0, 23);
        let second_dependency = TextureNodeId::for_test(1, 23);
        let mut consumer = PassRecord::new_empty("SubsetConsumer", 0);
        consumer.writes.push(first_dependency.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(first_dependency.erase().attempt(), &[consumer], &[], 2);
        let complete_bind_group = PreparedBindGroupId::for_test(37, 0, 0);
        let subset_bind_group = PreparedBindGroupId::for_test(37, 0, 1);
        validator.register_prepared_bind_group_dependencies(
            complete_bind_group,
            [first_dependency.erase(), second_dependency.erase()],
        );
        validator.register_prepared_bind_group_dependencies(
            subset_bind_group,
            [first_dependency.erase()],
        );

        let _scope = validator.enter_pass(0);
        validator.validate_prepared_bind_group(subset_bind_group);
        let result = catch_unwind(AssertUnwindSafe(|| {
            validator.validate_prepared_bind_group(complete_bind_group);
        }));
        assert!(result.is_err());
    }

    #[test]
    fn graph_independent_prepared_bind_group_has_no_logical_dependencies() {
        let declared = TextureNodeId::for_test(0, 21);
        let validator = validator_with_declared(declared, 1);
        let bind_group = PreparedBindGroupId::for_test(35, 0, 0);
        validator.register_prepared_bind_group_dependencies(
            bind_group,
            std::iter::empty::<ErasedResourceNodeId>(),
        );

        let _scope = validator.enter_pass(0);
        validator.validate_prepared_bind_group(bind_group);
    }

    #[test]
    fn coordinator_dependencies_are_checked_at_the_consumer_boundary() {
        let dependency = TextureNodeId::for_test(0, 19);
        let unrelated = TextureNodeId::for_test(1, 19);
        let mut declared_consumer = PassRecord::new_empty("DeclaredConsumer", 0);
        declared_consumer.writes.push(dependency.erase());
        let mut undeclared_consumer = PassRecord::new_empty("UndeclaredConsumer", 0);
        undeclared_consumer.writes.push(unrelated.erase());
        let mut validator = LogicalResourceAccessValidator::default();
        validator.capture_before_folding(
            dependency.erase().attempt(),
            &[declared_consumer, undeclared_consumer],
            &[],
            2,
        );
        let bind_group = PreparedBindGroupId::for_test(33, 0, 0);

        validator.register_prepared_bind_group_dependencies(bind_group, [dependency.erase()]);
        {
            let _scope = validator.enter_pass(0);
            validator.validate_prepared_bind_group(bind_group);
        }
        {
            let _scope = validator.enter_pass(1);
            let result = catch_unwind(AssertUnwindSafe(|| {
                validator.validate_prepared_bind_group(bind_group);
            }));
            assert!(result.is_err());
        }
    }
}
