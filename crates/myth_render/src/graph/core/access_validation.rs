use std::cell::Cell;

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
    name: &'static str,
}

/// Debug-only exact logical-resource declaration verifier.
///
/// The declared-ID table is captured before topology folding mutates pass
/// metadata. Per-pass entry stamps that retained flat range into a dense table,
/// making every resolver check constant-time without allocating after warm-up.
/// This covers direct logical `TextureNodeId`/`BufferNodeId` resolution;
/// indirect prepared-bind-group provenance remains a separate contract.
pub(crate) struct LogicalResourceAccessValidator {
    attempt: Option<GraphAttemptId>,
    declared_ids: Vec<ErasedResourceNodeId>,
    pass_ranges: Vec<PassAccessRange>,
    stamps: Vec<Cell<u64>>,
    next_generation: Cell<u64>,
    active_pass: Cell<Option<ActivePass>>,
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
        }
    }
}

impl LogicalResourceAccessValidator {
    pub(crate) fn clear_attempt(&mut self) {
        self.attempt = None;
        self.declared_ids.clear();
        self.pass_ranges.clear();
        self.active_pass.set(None);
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
        let declared = self.attempt == Some(id.attempt())
            && self
                .stamps
                .get(id.index() as usize)
                .is_some_and(|stamp| stamp.get() == active.generation);
        assert!(
            declared,
            "RDG pass '{}' resolved undeclared logical resource {id:?}; declare this exact SSA ID through PassBuilder",
            active.name
        );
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
    use crate::graph::core::node::PassRecord;
    use crate::graph::core::types::{GraphAttemptId, TextureNodeId};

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
            validator.validate(alias_version.erase())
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
}
