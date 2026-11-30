//! Native scene behavior instances and their simulation lifecycle.
//!
//! Runtime identities do not depend on an IO format. Structural requests made
//! by callbacks are committed in request order at the end of a simulation tick;
//! newly added instances first run on the next tick. Rendering never starts them.

use std::collections::VecDeque;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};

use glam::Affine3A;
use myth_core::{NodeHandle, Transform};
use myth_resources::Input;
use rustc_hash::{FxHashMap, FxHashSet};

use crate::{Scene, SceneLogic};

pub type BehaviorId = String;
pub type BehaviorResult<T = ()> = Result<T, BehaviorError>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BehaviorOwner {
    #[default]
    Scene,
    Node(NodeHandle),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BehaviorPhase {
    #[default]
    BeforeAnimation,
    AfterAnimation,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehaviorMetadata {
    pub id: BehaviorId,
    /// Stable application codec identity. Legacy callbacks may leave this unset.
    pub type_id: Option<String>,
    pub owner: BehaviorOwner,
    pub enabled: bool,
    pub phase: BehaviorPhase,
}

impl BehaviorMetadata {
    #[must_use]
    pub fn new(id: impl Into<BehaviorId>) -> Self {
        Self {
            id: id.into(),
            type_id: None,
            owner: BehaviorOwner::Scene,
            enabled: true,
            phase: BehaviorPhase::BeforeAnimation,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehaviorError(pub String);

impl fmt::Display for BehaviorError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(formatter)
    }
}
impl std::error::Error for BehaviorError {}
impl From<String> for BehaviorError {
    fn from(value: String) -> Self {
        Self(value)
    }
}
impl From<&str> for BehaviorError {
    fn from(value: &str) -> Self {
        Self(value.into())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BehaviorStage {
    Start,
    Update,
    Stop,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BehaviorDiagnostic {
    pub id: BehaviorId,
    pub type_id: Option<String>,
    pub stage: BehaviorStage,
    pub message: String,
}

/// One identity and activation lifecycle, independent of its concrete Rust type.
pub struct BehaviorInstance {
    metadata: BehaviorMetadata,
    logic: Box<dyn SceneLogic>,
    started: bool,
}

impl BehaviorInstance {
    #[must_use]
    pub fn metadata(&self) -> &BehaviorMetadata {
        &self.metadata
    }
    #[must_use]
    pub fn logic(&self) -> &dyn SceneLogic {
        self.logic.as_ref()
    }
    #[must_use]
    pub fn is_started(&self) -> bool {
        self.started
    }
}

/// Callback services. Prefer tracked transform edits and `world_transform` when
/// reading after an edit; the latter refreshes derived matrices before reading.
pub struct BehaviorContext<'a> {
    scene: &'a mut Scene,
    input: &'a Input,
    metadata: &'a BehaviorMetadata,
    dt: f32,
}

impl BehaviorContext<'_> {
    #[must_use]
    pub fn id(&self) -> &str {
        &self.metadata.id
    }
    #[must_use]
    pub fn owner(&self) -> BehaviorOwner {
        self.metadata.owner
    }
    #[must_use]
    pub fn metadata(&self) -> &BehaviorMetadata {
        self.metadata
    }
    #[must_use]
    pub fn input(&self) -> &Input {
        self.input
    }
    #[must_use]
    pub fn dt(&self) -> f32 {
        self.dt
    }
    #[must_use]
    pub fn scene(&self) -> &Scene {
        self.scene
    }
    pub fn scene_mut(&mut self) -> &mut Scene {
        self.scene
    }

    pub fn edit_transform<R>(
        &mut self,
        node: NodeHandle,
        edit: impl FnOnce(&mut Transform) -> R,
    ) -> Option<R> {
        self.scene.edit_node_transform(node, edit)
    }

    pub fn world_transform(&mut self, node: NodeHandle) -> Option<Affine3A> {
        self.scene.refresh_behavior_world_matrices();
        self.scene.world_transform(node)
    }

    /// Tracked exact-affine correction; source local TRS remains untouched.
    pub fn set_local_affine_override(
        &mut self,
        node: NodeHandle,
        matrix: Option<Affine3A>,
    ) -> bool {
        self.scene.set_node_local_affine_override(node, matrix)
    }

    pub(crate) fn update_legacy(&mut self, logic: &mut (impl SceneLogic + ?Sized)) {
        logic.update(self.scene, self.input, self.dt);
    }
}

enum BehaviorCommand {
    Add(BehaviorInstance),
    Remove(BehaviorId),
    RemoveBatch(FxHashSet<BehaviorId>),
    Enable(BehaviorId, bool),
    Shutdown,
}

#[derive(Default)]
pub(crate) struct BehaviorStorage {
    instances: Vec<BehaviorInstance>,
    active: bool,
    registered: FxHashMap<BehaviorId, RegisteredBehavior>,
    owned: FxHashMap<NodeHandle, FxHashSet<BehaviorId>>,
    phase_indices: [Vec<usize>; 2],
    schedule_dirty: bool,
    suppressed: FxHashSet<BehaviorId>,
    shutdown_pending: bool,
    observed_nodes: crate::mutation::SceneStorageStamp,
    structure_revision: u64,
    access_revision: u64,
    pending: VecDeque<BehaviorCommand>,
    diagnostics: Vec<BehaviorDiagnostic>,
}

struct RegisteredBehavior {
    owner: BehaviorOwner,
    enabled: bool,
}

/// The scheduler lends out the original instance vector and its cached phase
/// indices together. Scene callbacks cannot borrow either through the registry.
pub(crate) struct BehaviorTick {
    instances: Vec<BehaviorInstance>,
    phase_indices: [Vec<usize>; 2],
}

impl BehaviorTick {
    #[cfg(feature = "scene_bench_support")]
    pub(crate) fn len(&self) -> usize {
        self.instances.len()
    }
}

fn phase_index(phase: BehaviorPhase) -> usize {
    match phase {
        BehaviorPhase::BeforeAnimation => 0,
        BehaviorPhase::AfterAnimation => 1,
    }
}

impl BehaviorStorage {
    fn register(&mut self, metadata: &BehaviorMetadata) {
        self.registered.insert(
            metadata.id.clone(),
            RegisteredBehavior {
                owner: metadata.owner,
                enabled: metadata.enabled,
            },
        );
        if let BehaviorOwner::Node(node) = metadata.owner {
            self.owned
                .entry(node)
                .or_default()
                .insert(metadata.id.clone());
        }
        self.membership_changed();
    }

    fn unregister(&mut self, id: &str) {
        let Some(registered) = self.registered.remove(id) else {
            return;
        };
        if let BehaviorOwner::Node(node) = registered.owner {
            if let Some(ids) = self.owned.get_mut(&node) {
                ids.remove(id);
                if ids.is_empty() {
                    self.owned.remove(&node);
                }
            }
        }
        self.membership_changed();
    }

    fn membership_changed(&mut self) {
        self.structure_revision = self
            .structure_revision
            .checked_add(1)
            .expect("behavior structure revision exhausted");
        self.schedule_dirty = true;
    }

    fn accessed(&mut self) {
        self.access_revision = self
            .access_revision
            .checked_add(1)
            .expect("behavior access revision exhausted");
    }

    fn rebuild_schedule(&mut self) {
        for indices in &mut self.phase_indices {
            indices.clear();
        }
        for (index, instance) in self.instances.iter().enumerate() {
            if instance.metadata.enabled {
                self.phase_indices[phase_index(instance.metadata.phase)].push(index);
            }
        }
        self.schedule_dirty = false;
    }

    fn enqueue(&mut self, command: BehaviorCommand) {
        match &command {
            BehaviorCommand::Remove(id) | BehaviorCommand::Enable(id, false) => {
                self.suppressed.insert(id.clone());
            }
            BehaviorCommand::RemoveBatch(ids) => self.suppressed.extend(ids.iter().cloned()),
            BehaviorCommand::Shutdown => self.shutdown_pending = true,
            _ => {}
        }
        self.pending.push_back(command);
    }

    fn contains(&self, id: &str) -> bool {
        self.registered.contains_key(id)
            || self.pending.iter().any(|command| matches!(command, BehaviorCommand::Add(instance) if instance.metadata.id == id))
    }
    fn suppresses(&self, id: &str) -> bool {
        self.shutdown_pending || self.suppressed.contains(id)
    }
}

impl Scene {
    pub(crate) fn has_origin_sensitive_behaviors(&self) -> bool {
        !self.behaviors.instances.is_empty()
            || self.behaviors.active
            || !self.behaviors.pending.is_empty()
    }
    /// Register an already constructed native instance. Construction and adding
    /// it do not execute lifecycle callbacks. Duplicate identities are rejected.
    pub fn add_behavior<L: SceneLogic>(
        &mut self,
        metadata: BehaviorMetadata,
        logic: L,
    ) -> BehaviorResult<BehaviorId> {
        self.add_boxed_behavior(metadata, Box::new(logic))
    }

    pub fn add_boxed_behavior(
        &mut self,
        metadata: BehaviorMetadata,
        logic: Box<dyn SceneLogic>,
    ) -> BehaviorResult<BehaviorId> {
        validate_identity(&metadata.id)?;
        if let Some(type_id) = &metadata.type_id {
            validate_identity(type_id)?;
        }
        if self.behaviors.contains(&metadata.id) {
            return Err(BehaviorError(format!(
                "duplicate behavior identity '{}'",
                metadata.id
            )));
        }
        if !self.behavior_owner_exists(metadata.owner) {
            return Err(BehaviorError(
                "behavior owner is not a live scene node".into(),
            ));
        }
        let id = metadata.id.clone();
        let instance = BehaviorInstance {
            metadata,
            logic,
            started: false,
        };
        if self.behaviors.active {
            self.behaviors.enqueue(BehaviorCommand::Add(instance));
        } else {
            self.behaviors.register(&instance.metadata);
            self.behaviors.instances.push(instance);
        }
        Ok(id)
    }

    pub(crate) fn add_legacy_behavior(&mut self, logic: Box<dyn SceneLogic>) {
        let mut id = uuid::Uuid::new_v4().to_string();
        while self.behaviors.contains(&id) {
            id = uuid::Uuid::new_v4().to_string();
        }
        self.add_boxed_behavior(BehaviorMetadata::new(id), logic)
            .expect("fresh legacy behavior identity and scene owner");
    }

    /// Idle-time inspection for typed persistence codecs and editor diagnostics.
    /// The active callback batch is temporarily borrowed by the scheduler.
    pub fn behavior_instances(
        &self,
    ) -> impl ExactSizeIterator<Item = &BehaviorInstance> + DoubleEndedIterator {
        self.behaviors.instances.iter()
    }

    /// Changes only when a behavior is actually installed or removed. Pair with
    /// `Scene::id` and `behavior_access_revision` for cached typed inspection.
    #[must_use]
    pub fn behavior_structure_revision(&self) -> u64 {
        self.behaviors.structure_revision
    }

    /// Conservative invalidation for successful mutable logic access and actual
    /// inspection-order edits. Callbacks' own state edits do not increment it;
    /// behavior-specific mutable payloads retain their own change authority.
    #[must_use]
    pub fn behavior_access_revision(&self) -> u64 {
        self.behaviors.access_revision
    }

    /// Move an installed behavior behind the others without restarting it.
    /// Phase membership is unchanged. Only idle-time edits are accepted; a
    /// running callback batch keeps its original order until it completes.
    #[must_use]
    pub fn move_behavior_to_end(&mut self, id: &str) -> bool {
        if self.behaviors.active {
            return false;
        }
        let Some(index) = self
            .behaviors
            .instances
            .iter()
            .position(|b| b.metadata.id == id)
        else {
            return false;
        };
        if index + 1 != self.behaviors.instances.len() {
            let instance = self.behaviors.instances.remove(index);
            self.behaviors.instances.push(instance);
            self.behaviors.schedule_dirty = true;
            self.behaviors.accessed();
        }
        true
    }

    /// Mutates a typed installed behavior between simulation callbacks, preserving
    /// its identity and started state. The running callback batch is unavailable;
    /// callbacks should use their own state or queue a later edit instead.
    #[must_use]
    pub fn behavior_mut<L: SceneLogic>(&mut self, id: &str) -> Option<&mut L> {
        let instance = self
            .behaviors
            .instances
            .iter_mut()
            .find(|b| b.metadata.id == id)?;
        let logic = (instance.logic.as_mut() as &mut dyn std::any::Any).downcast_mut()?;
        self.behaviors.access_revision = self
            .behaviors
            .access_revision
            .checked_add(1)
            .expect("behavior access revision exhausted");
        Some(logic)
    }

    pub fn remove_behavior(&mut self, id: &str) -> bool {
        if !self.behaviors.contains(id) {
            return false;
        }
        self.behaviors.enqueue(BehaviorCommand::Remove(id.into()));
        self.flush_behavior_commands();
        true
    }

    /// Disabling stops an active instance. Enabling starts it on its next
    /// simulation update, never during an Inspector or rendering operation.
    pub fn set_behavior_enabled(&mut self, id: &str, enabled: bool) -> bool {
        if !self.behaviors.contains(id) {
            return false;
        }
        // Repeated idle publication of an unchanged flag needs no command or
        // lifecycle walk. During callbacks even disable/enable pairs retain FIFO.
        if !self.behaviors.active
            && self.behaviors.pending.is_empty()
            && self.behaviors.observed_nodes == self.nodes.external_mutation_generation()
            && self
                .behaviors
                .registered
                .get(id)
                .is_some_and(|r| r.enabled == enabled)
        {
            return true;
        }
        self.behaviors
            .enqueue(BehaviorCommand::Enable(id.into(), enabled));
        self.flush_behavior_commands();
        true
    }

    /// Explicitly end the current activation of all instances. Authored enabled
    /// flags remain intact, so another simulation update begins a fresh session.
    /// Drop itself never executes arbitrary application code.
    pub fn shutdown_behaviors(&mut self, input: &Input) {
        self.behaviors.enqueue(BehaviorCommand::Shutdown);
        if !self.behaviors.active {
            let instances = self.begin_behavior_batch();
            self.finish_behavior_tick(instances, input);
        }
    }

    #[must_use]
    pub fn behavior_diagnostics(&self) -> &[BehaviorDiagnostic] {
        &self.behaviors.diagnostics
    }

    pub fn drain_behavior_diagnostics(&mut self) -> Vec<BehaviorDiagnostic> {
        std::mem::take(&mut self.behaviors.diagnostics)
    }

    fn flush_behavior_commands(&mut self) {
        if !self.behaviors.active {
            let instances = self.begin_behavior_batch();
            self.finish_behavior_tick(instances, &Input::default());
        }
    }

    pub(crate) fn behavior_tick_active(&self) -> bool {
        self.behaviors.active
    }

    pub(crate) fn begin_behavior_tick(&mut self) -> BehaviorTick {
        if self.behaviors.schedule_dirty {
            self.behaviors.rebuild_schedule();
        }
        self.begin_behavior_batch()
    }

    fn begin_behavior_batch(&mut self) -> BehaviorTick {
        self.behaviors.active = true;
        BehaviorTick {
            instances: std::mem::take(&mut self.behaviors.instances),
            phase_indices: std::mem::take(&mut self.behaviors.phase_indices),
        }
    }

    pub(crate) fn run_behavior_phase(
        &mut self,
        tick: &mut BehaviorTick,
        phase: BehaviorPhase,
        input: &Input,
        dt: f32,
    ) {
        for &index in &tick.phase_indices[phase_index(phase)] {
            let instance = &mut tick.instances[index];
            if !instance.metadata.enabled
                || self.behaviors.suppresses(&instance.metadata.id)
                || !self.behavior_owner_exists(instance.metadata.owner)
            {
                continue;
            }
            if !instance.started {
                // A preceding behavior may have changed a parent transform.
                self.refresh_behavior_world_matrices();
                instance.started = true;
                if !self.invoke_behavior(instance, BehaviorStage::Start, input, dt) {
                    self.stop_behavior(instance, input);
                    continue;
                }
                if self.behaviors.suppresses(&instance.metadata.id)
                    || !self.behavior_owner_exists(instance.metadata.owner)
                {
                    continue;
                }
            }
            // Refresh once before Update; Start may itself have edited transforms.
            self.refresh_behavior_world_matrices();
            if !self.invoke_behavior(instance, BehaviorStage::Update, input, dt) {
                self.stop_behavior(instance, input);
            }
        }
    }

    pub(crate) fn finish_behavior_tick(&mut self, tick: BehaviorTick, input: &Input) {
        let BehaviorTick {
            mut instances,
            phase_indices,
        } = tick;
        let mut cleanup_retired: Vec<BehaviorId> = Vec::new();
        loop {
            while let Some(command) = self.behaviors.pending.pop_front() {
                match command {
                    BehaviorCommand::Add(instance) => {
                        if self.behavior_owner_exists(instance.metadata.owner) {
                            self.behaviors.register(&instance.metadata);
                            instances.push(instance);
                        }
                    }
                    BehaviorCommand::Remove(id) => {
                        if let Some(index) = instances
                            .iter()
                            .position(|instance| instance.metadata.id == id)
                        {
                            let mut removed = instances.remove(index);
                            self.stop_behavior(&mut removed, input);
                            self.behaviors.unregister(&removed.metadata.id);
                        }
                    }
                    BehaviorCommand::RemoveBatch(ids) => {
                        let removed: Vec<_> = instances
                            .extract_if(.., |instance| ids.contains(&instance.metadata.id))
                            .collect();
                        for mut removed in removed {
                            self.stop_behavior(&mut removed, input);
                            // During Stop, this identity is still occupied. Later
                            // Stops may reuse earlier removed identities, as with
                            // individual FIFO removals, without cloning metadata.
                            self.behaviors.unregister(&removed.metadata.id);
                        }
                    }
                    BehaviorCommand::Enable(id, enabled) => {
                        if let Some(instance) = instances
                            .iter_mut()
                            .find(|instance| instance.metadata.id == id)
                        {
                            if instance.metadata.enabled != enabled {
                                self.behaviors.schedule_dirty = true;
                            }
                            instance.metadata.enabled = enabled;
                            if let Some(registered) = self.behaviors.registered.get_mut(&id) {
                                registered.enabled = enabled;
                            }
                            if !enabled {
                                self.stop_behavior(instance, input);
                            }
                        }
                    }
                    BehaviorCommand::Shutdown => {
                        for phase in [
                            BehaviorPhase::AfterAnimation,
                            BehaviorPhase::BeforeAnimation,
                        ] {
                            for instance in instances
                                .iter_mut()
                                .rev()
                                .filter(|instance| instance.metadata.phase == phase)
                            {
                                self.stop_behavior(instance, input);
                            }
                        }
                    }
                }
                // The old active snapshot retained identities removed by a raw
                // owner sweep until the next command completed. Keep that Stop
                // reentrancy boundary without snapshotting all other metadata.
                for id in cleanup_retired.drain(..) {
                    self.behaviors.unregister(&id);
                }
            }
            // Tracked removals already enqueue exact owner identities. Only the
            // public raw-storage escape hatch needs a conservative full sweep.
            // Keep this stamp across ticks so a raw deletion before begin is seen.
            let nodes = self.nodes.external_mutation_generation();
            if self.behaviors.observed_nodes != nodes {
                let mut index = 0;
                while index < instances.len() {
                    if self.behavior_owner_exists(instances[index].metadata.owner) {
                        index += 1;
                    } else {
                        let mut removed = instances.remove(index);
                        self.stop_behavior(&mut removed, input);
                        cleanup_retired.push(removed.metadata.id);
                    }
                }
                // Stop can itself mutate raw storage; such edits must still be
                // visible at the next cleanup boundary, not acknowledged unseen.
                self.behaviors.observed_nodes = nodes;
            }
            if self.behaviors.pending.is_empty() {
                for id in cleanup_retired.drain(..) {
                    self.behaviors.unregister(&id);
                }
                break;
            }
        }
        self.behaviors.instances = instances;
        self.behaviors.phase_indices = phase_indices;
        self.behaviors.active = false;
        self.behaviors.suppressed.clear();
        self.behaviors.shutdown_pending = false;
    }

    pub(crate) fn remove_owned_behaviors(&mut self, nodes: &FxHashSet<NodeHandle>) {
        let owns = |metadata: &BehaviorMetadata| matches!(metadata.owner, BehaviorOwner::Node(node) if nodes.contains(&node));
        let mut ids: FxHashSet<_> = nodes
            .iter()
            .filter_map(|node| self.behaviors.owned.get(node))
            .flatten()
            .cloned()
            .collect();
        ids.extend(
            self.behaviors
                .pending
                .iter()
                .filter_map(|command| match command {
                    BehaviorCommand::Add(instance) if owns(&instance.metadata) => {
                        Some(instance.metadata.id.clone())
                    }
                    _ => None,
                }),
        );
        if ids.is_empty() {
            return;
        }
        self.behaviors.enqueue(BehaviorCommand::RemoveBatch(ids));
        self.flush_behavior_commands();
    }

    fn behavior_owner_exists(&self, owner: BehaviorOwner) -> bool {
        match owner {
            BehaviorOwner::Scene => true,
            BehaviorOwner::Node(node) => self.node(node).is_some(),
        }
    }

    fn stop_behavior(&mut self, instance: &mut BehaviorInstance, input: &Input) {
        if instance.started {
            // Stop is attempted once even when application teardown fails.
            instance.started = false;
            self.refresh_behavior_world_matrices();
            self.invoke_behavior(instance, BehaviorStage::Stop, input, 0.0);
        }
    }

    fn invoke_behavior(
        &mut self,
        instance: &mut BehaviorInstance,
        stage: BehaviorStage,
        input: &Input,
        dt: f32,
    ) -> bool {
        #[cfg(feature = "scene_bench_support")]
        let bench = if stage == BehaviorStage::Update && self.behavior_bench_sampling_active() {
            let name = instance.logic.bench_type_name();
            Some((name, web_time::Instant::now()))
        } else {
            None
        };
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            let mut context = BehaviorContext {
                scene: self,
                input,
                metadata: &instance.metadata,
                dt,
            };
            match stage {
                BehaviorStage::Start => instance.logic.on_start(&mut context),
                BehaviorStage::Update => instance.logic.update_context(&mut context),
                BehaviorStage::Stop => instance.logic.on_stop(&mut context),
            }
        }));
        #[cfg(feature = "scene_bench_support")]
        if let Some((name, started)) = bench {
            let elapsed_ns = started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64;
            self.record_behavior_bench(name, elapsed_ns);
        }
        let error = match outcome {
            Ok(Ok(())) => return true,
            Ok(Err(error)) => error.0,
            Err(payload) => payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|message| (*message).into())
                })
                .map_or_else(
                    || "native behavior panicked".into(),
                    |message| format!("native behavior panicked: {message}"),
                ),
        };
        // Native callbacks may already have changed scene/application state.
        // Containment disables this instance; it is not a transaction rollback.
        instance.metadata.enabled = false;
        self.behaviors.schedule_dirty = true;
        self.behaviors
            .enqueue(BehaviorCommand::Enable(instance.metadata.id.clone(), false));
        log::error!("Behavior '{}' {stage:?}: {error}", instance.metadata.id);
        self.behaviors.diagnostics.push(BehaviorDiagnostic {
            id: instance.metadata.id.clone(),
            type_id: instance.metadata.type_id.clone(),
            stage,
            message: error,
        });
        false
    }
}

fn validate_identity(id: &str) -> BehaviorResult {
    if id.trim().is_empty() || id.len() > 1024 || id.chars().any(char::is_control) {
        Err(BehaviorError(
            "behavior identity must contain 1..=1024 bytes without control characters".into(),
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Node;
    use glam::Vec3;
    use parking_lot::Mutex;
    use std::sync::Arc;

    type Events = Arc<Mutex<Vec<String>>>;

    struct Probe(Events);
    impl SceneLogic for Probe {
        fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.lock().push(format!("start:{}", context.id()));
            Ok(())
        }
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.lock().push(format!("update:{}", context.id()));
            Ok(())
        }
        fn on_stop(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.0.lock().push(format!("stop:{}", context.id()));
            Ok(())
        }
    }

    fn events() -> Events {
        Arc::new(Mutex::new(Vec::new()))
    }

    #[test]
    fn idle_typed_rebind_preserves_the_running_lifecycle() {
        let mut scene = Scene::new();
        let first = events();
        scene
            .add_behavior(BehaviorMetadata::new("rebind"), Probe(first.clone()))
            .unwrap();
        scene.update(&Input::default(), 0.1);
        let rebound = events();
        scene.behavior_mut::<Probe>("rebind").unwrap().0 = rebound.clone();
        assert!(scene.behavior_mut::<Probe>("missing").is_none());
        scene.update(&Input::default(), 0.1);
        assert_eq!(*first.lock(), ["start:rebind", "update:rebind"]);
        assert_eq!(*rebound.lock(), ["update:rebind"]);
        scene.remove_behavior("rebind");
        assert_eq!(*rebound.lock(), ["update:rebind", "stop:rebind"]);
    }

    #[test]
    fn idle_reordering_preserves_live_callback_state_and_exact_teardown() {
        let mut scene = Scene::new();
        let log = events();
        for id in ["effect", "pose"] {
            scene
                .add_behavior(BehaviorMetadata::new(id), Probe(log.clone()))
                .unwrap();
        }
        scene.update(&Input::default(), 0.1);
        log.lock().clear();
        assert!(scene.move_behavior_to_end("effect"));
        assert!(!scene.move_behavior_to_end("missing"));
        assert!(scene.move_behavior_to_end("effect"));
        assert!(
            log.lock().is_empty(),
            "reordering invokes no lifecycle callbacks"
        );
        scene.update(&Input::default(), 0.1);
        assert_eq!(*log.lock(), ["update:pose", "update:effect"]);
        scene.shutdown_behaviors(&Input::default());
        assert_eq!(
            *log.lock(),
            ["update:pose", "update:effect", "stop:effect", "stop:pose"]
        );

        struct Running;
        impl SceneLogic for Running {
            fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                assert!(!context.scene_mut().move_behavior_to_end("running"));
                Ok(())
            }
        }
        let mut active = Scene::new();
        active
            .add_behavior(BehaviorMetadata::new("running"), Running)
            .unwrap();
        active.update(&Input::default(), 0.1);
        assert!(active.move_behavior_to_end("running"));
    }

    #[test]
    fn construction_and_rendering_do_not_start_behaviors_and_activation_has_exact_teardown() {
        let mut scene = Scene::new();
        let log = events();
        let mut metadata = BehaviorMetadata::new("probe");
        metadata.type_id = Some("tests.probe".into());
        scene
            .add_behavior(metadata.clone(), Probe(Arc::clone(&log)))
            .unwrap();
        assert!(
            scene
                .add_behavior(metadata, Probe(Arc::clone(&log)))
                .is_err()
        );
        scene.prepare_render();
        scene.prepare_render();
        assert!(log.lock().is_empty());
        scene.update(&Input::default(), 0.1);
        scene.update(&Input::default(), 0.1);
        assert_eq!(*log.lock(), ["start:probe", "update:probe", "update:probe"]);
        assert!(scene.set_behavior_enabled("probe", false));
        scene.update(&Input::default(), 0.1);
        assert_eq!(log.lock().last().unwrap(), "stop:probe");
        assert_eq!(log.lock().len(), 4);
        assert!(scene.set_behavior_enabled("probe", true));
        scene.prepare_render();
        assert_eq!(log.lock().len(), 4);
        scene.update(&Input::default(), 0.1);
        assert_eq!(log.lock().len(), 6);
        scene.shutdown_behaviors(&Input::default());
        scene.shutdown_behaviors(&Input::default());
        assert_eq!(log.lock().len(), 7);
        assert!(
            scene
                .behavior_instances()
                .next()
                .unwrap()
                .metadata()
                .enabled
        );
        assert!(!scene.behavior_instances().next().unwrap().is_started());
        assert!(scene.remove_behavior("probe"));
        assert!(!scene.remove_behavior("probe"));
        assert_eq!(log.lock().len(), 7);
    }

    #[test]
    fn legacy_callbacks_have_stable_independent_identities_and_keep_working() {
        let mut scene = Scene::new();
        let log = events();
        for label in ["first", "second"] {
            let log = Arc::clone(&log);
            scene.on_update(move |_, _, _| log.lock().push(label.into()));
        }
        let ids: Vec<_> = scene
            .behavior_instances()
            .map(|instance| instance.metadata().id.clone())
            .collect();
        assert_ne!(ids[0], ids[1]);
        scene.update(&Input::default(), 0.0);
        assert_eq!(*log.lock(), ["first", "second"]);
        assert_eq!(
            ids,
            scene
                .behavior_instances()
                .map(|instance| instance.metadata().id.clone())
                .collect::<Vec<_>>()
        );
        assert_eq!(scene.logic_instances().len(), 2);
        assert!(
            scene
                .behavior_instances()
                .all(|instance| instance.metadata().type_id.is_none())
        );
    }

    struct PoseWriter {
        parent: NodeHandle,
        child: NodeHandle,
        observed: Arc<Mutex<Vec<Vec3>>>,
    }
    impl SceneLogic for PoseWriter {
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            assert_eq!(context.owner(), BehaviorOwner::Node(self.child));
            if context.id() == "before" {
                context.edit_transform(self.parent, |transform| transform.position.x = 2.0);
            } else {
                self.observed.lock().push(Vec3::from(
                    context.world_transform(self.child).unwrap().translation,
                ));
                context.edit_transform(self.child, |transform| transform.position.z = 3.0);
            }
            self.observed.lock().push(Vec3::from(
                context.world_transform(self.child).unwrap().translation,
            ));
            Ok(())
        }
    }

    #[test]
    fn phases_surround_real_animation_and_context_reads_fresh_tracked_world_transforms() {
        use myth_animation::{
            AnimationAction, AnimationClip, AnimationMixer, ClipBinding, InterpolationMode,
            KeyframeTrack, Rig, TargetPath, Track, TrackBinding, TrackData, TrackMeta,
        };
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        let clip = Arc::new(AnimationClip::new(
            "move".into(),
            vec![Track {
                meta: TrackMeta {
                    path: vec!["child".into()],
                    target: TargetPath::Translation,
                },
                data: TrackData::Vector3(KeyframeTrack::new(
                    vec![0.0, 1.0],
                    vec![Vec3::ZERO, Vec3::Y * 10.0],
                    InterpolationMode::Linear,
                )),
            }],
        ));
        let mut action = AnimationAction::new(clip);
        action.clip_binding = ClipBinding {
            bindings: vec![TrackBinding {
                track_index: 0,
                bone_index: 0,
                target: TargetPath::Translation,
            }],
        };
        let mut mixer = AnimationMixer::new();
        mixer.set_rig(Rig {
            bones: vec![child],
            bone_paths: vec![vec!["child".into()]],
        });
        mixer.add_action(action);
        mixer.play("move");
        scene.animation_mixers.insert(child, mixer);
        scene.prepare_render();
        let cursor = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(cursor));
        let observed = Arc::new(Mutex::new(Vec::new()));
        // Register late behavior first: phase order still puts it after animation.
        for (id, phase) in [
            ("after", BehaviorPhase::AfterAnimation),
            ("before", BehaviorPhase::BeforeAnimation),
        ] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.owner = BehaviorOwner::Node(child);
            metadata.phase = phase;
            scene
                .add_behavior(
                    metadata,
                    PoseWriter {
                        parent,
                        child,
                        observed: Arc::clone(&observed),
                    },
                )
                .unwrap();
        }
        scene.update(&Input::default(), 0.5);
        let observed = observed.lock();
        assert_eq!(observed.len(), 3);
        assert!(observed[0].abs_diff_eq(Vec3::new(2.0, 0.0, 0.0), f32::EPSILON));
        assert!(observed[1].abs_diff_eq(Vec3::new(2.0, 5.0, 0.0), f32::EPSILON));
        assert!(observed[2].abs_diff_eq(Vec3::new(2.0, 5.0, 3.0), f32::EPSILON));
        assert!(
            Vec3::from(scene.world_transform(child).unwrap().translation)
                .abs_diff_eq(observed[2], f32::EPSILON)
        );
        assert!(scene.render_mutations().entries.iter().any(|mutation| {
            mutation
                .flags
                .contains(crate::SceneMutationFlags::TRANSFORM)
        }));
    }

    struct QueueChanges(Events);
    impl SceneLogic for QueueChanges {
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            for id in ["new-first", "new-second"] {
                context
                    .scene_mut()
                    .add_behavior(BehaviorMetadata::new(id), Probe(Arc::clone(&self.0)))?;
            }
            assert!(context.scene_mut().remove_behavior("victim"));
            assert!(context.scene_mut().remove_behavior("controller"));
            Ok(())
        }
    }

    #[test]
    fn queued_additions_start_next_tick_after_survivors_and_removals_suppress_later_callbacks() {
        let mut scene = Scene::new();
        let log = events();
        scene
            .add_behavior(
                BehaviorMetadata::new("controller"),
                QueueChanges(Arc::clone(&log)),
            )
            .unwrap();
        for id in ["victim", "keeper"] {
            scene
                .add_behavior(BehaviorMetadata::new(id), Probe(Arc::clone(&log)))
                .unwrap();
        }
        scene.update(&Input::default(), 0.0);
        assert_eq!(*log.lock(), ["start:keeper", "update:keeper"]);
        assert_eq!(
            scene
                .behavior_instances()
                .map(|instance| instance.metadata().id.as_str())
                .collect::<Vec<_>>(),
            ["keeper", "new-first", "new-second"]
        );
        log.lock().clear();
        scene.update(&Input::default(), 0.0);
        assert_eq!(
            *log.lock(),
            [
                "update:keeper",
                "start:new-first",
                "update:new-first",
                "start:new-second",
                "update:new-second"
            ]
        );
    }

    #[test]
    fn deleting_owner_subtree_cleans_all_owned_instances_and_rejects_dangling_owners() {
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        let log = events();
        for (id, owner) in [
            ("scene", BehaviorOwner::Scene),
            ("parent", BehaviorOwner::Node(parent)),
            ("child", BehaviorOwner::Node(child)),
        ] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.owner = owner;
            scene
                .add_behavior(metadata, Probe(Arc::clone(&log)))
                .unwrap();
        }
        scene.update(&Input::default(), 0.0);
        log.lock().clear();
        scene.remove_node(parent);
        assert_eq!(scene.behavior_instances().len(), 1);
        assert_eq!(*log.lock(), ["stop:parent", "stop:child"]);
        let mut invalid = BehaviorMetadata::new("invalid");
        invalid.owner = BehaviorOwner::Node(child);
        assert!(
            scene
                .add_behavior(invalid, Probe(Arc::clone(&log)))
                .is_err()
        );
        scene.update(&Input::default(), 0.0);
        assert_eq!(log.lock().last().unwrap(), "update:scene");
    }

    #[test]
    fn raw_owner_deletions_are_cleaned_at_idle_commands_and_tick_end() {
        struct RawDelete {
            nodes: [NodeHandle; 2],
            primed: bool,
        }
        impl SceneLogic for RawDelete {
            fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                if std::mem::replace(&mut self.primed, true) {
                    for node in self.nodes {
                        context.scene_mut().nodes.remove(node);
                    }
                }
                Ok(())
            }
        }
        struct RawReuseProbe(Probe);
        impl SceneLogic for RawReuseProbe {
            fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                self.0.on_start(context)
            }
            fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                self.0.update_context(context)
            }
            fn on_stop(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                self.0.on_stop(context)?;
                assert!(
                    context
                        .scene_mut()
                        .add_behavior(BehaviorMetadata::new("raw-first"), Probe(self.0.0.clone()))
                        .is_err(),
                    "earlier raw-cleanup identities remain occupied throughout this Stop sweep"
                );
                Ok(())
            }
        }
        let mut scene = Scene::new();
        let before = scene.add_node(Node::new());
        let first = scene.add_node(Node::new());
        let during = scene.add_node(Node::new());
        let log = events();
        scene
            .add_behavior(
                BehaviorMetadata::new("raw-delete"),
                RawDelete {
                    nodes: [first, during],
                    primed: false,
                },
            )
            .unwrap();
        for (id, node, phase) in [
            ("before", before, BehaviorPhase::BeforeAnimation),
            ("raw-first", first, BehaviorPhase::BeforeAnimation),
            ("during", during, BehaviorPhase::AfterAnimation),
        ] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.owner = BehaviorOwner::Node(node);
            metadata.phase = phase;
            let logic: Box<dyn SceneLogic> = if id == "during" {
                Box::new(RawReuseProbe(Probe(log.clone())))
            } else {
                Box::new(Probe(log.clone()))
            };
            scene.add_boxed_behavior(metadata, logic).unwrap();
        }
        scene
            .add_behavior(BehaviorMetadata::new("survivor"), Probe(log.clone()))
            .unwrap();
        scene.update(&Input::default(), 0.);
        log.lock().clear();
        scene.nodes.remove(before);
        assert!(scene.set_behavior_enabled("before", true));
        assert_eq!(*log.lock(), ["stop:before"]);
        assert!(
            scene
                .behavior_instances()
                .all(|b| b.metadata().id != "before")
        );
        scene.update(&Input::default(), 0.);
        assert_eq!(
            *log.lock(),
            [
                "stop:before",
                "update:survivor",
                "stop:raw-first",
                "stop:during"
            ]
        );
        log.lock().clear();
        scene.update(&Input::default(), 0.);
        assert_eq!(*log.lock(), ["update:survivor"]);
    }

    #[test]
    fn queued_phase_enables_start_next_tick_and_disable_enable_stops_before_restart() {
        struct Toggle {
            ticks: u8,
        }
        impl SceneLogic for Toggle {
            fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
                self.ticks += 1;
                if self.ticks == 2 {
                    assert!(context.scene_mut().set_behavior_enabled("late", false));
                    assert!(context.scene_mut().set_behavior_enabled("late", true));
                    assert!(context.scene_mut().set_behavior_enabled("sleeping", true));
                }
                Ok(())
            }
        }
        let mut scene = Scene::new();
        let log = events();
        scene
            .add_behavior(BehaviorMetadata::new("toggle"), Toggle { ticks: 0 })
            .unwrap();
        for (id, enabled) in [("late", true), ("sleeping", false)] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.phase = BehaviorPhase::AfterAnimation;
            metadata.enabled = enabled;
            scene.add_behavior(metadata, Probe(log.clone())).unwrap();
        }
        scene.update(&Input::default(), 0.);
        assert_eq!(*log.lock(), ["start:late", "update:late"]);
        log.lock().clear();
        scene.update(&Input::default(), 0.);
        assert_eq!(*log.lock(), ["stop:late"]);
        log.lock().clear();
        scene.update(&Input::default(), 0.);
        assert_eq!(
            *log.lock(),
            [
                "start:late",
                "update:late",
                "start:sleeping",
                "update:sleeping"
            ]
        );
    }

    struct DeleteOwner {
        node: NodeHandle,
        log: Events,
    }
    impl SceneLogic for DeleteOwner {
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            let mut metadata = BehaviorMetadata::new("new-owned");
            metadata.owner = BehaviorOwner::Node(self.node);
            context
                .scene_mut()
                .add_behavior(metadata, Probe(Arc::clone(&self.log)))?;
            context.scene_mut().remove_node(self.node);
            context.scene_mut().remove_behavior("delete-owner");
            Ok(())
        }
    }

    #[test]
    fn deleting_owner_during_tick_also_removes_pending_owned_additions() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        let log = events();
        scene
            .add_behavior(
                BehaviorMetadata::new("delete-owner"),
                DeleteOwner {
                    node,
                    log: Arc::clone(&log),
                },
            )
            .unwrap();
        let mut metadata = BehaviorMetadata::new("old-owned");
        metadata.owner = BehaviorOwner::Node(node);
        scene
            .add_behavior(metadata, Probe(Arc::clone(&log)))
            .unwrap();
        scene.update(&Input::default(), 0.0);
        assert!(log.lock().is_empty());
        assert_eq!(scene.behavior_instances().len(), 0);
    }

    struct ForestController {
        roots: [NodeHandle; 3],
        survivor: NodeHandle,
        primed: bool,
        log: Events,
    }
    impl SceneLogic for ForestController {
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            if !std::mem::replace(&mut self.primed, true) {
                return Ok(());
            }
            for (id, owner) in [
                ("doomed-add", self.roots[1]),
                ("surviving-add", self.survivor),
            ] {
                let mut metadata = BehaviorMetadata::new(id);
                metadata.owner = BehaviorOwner::Node(owner);
                context
                    .scene_mut()
                    .add_behavior(metadata, Probe(self.log.clone()))?;
            }
            context.scene_mut().remove_nodes(&[
                self.roots[1],
                self.roots[0],
                self.roots[0],
                self.roots[2],
            ]);
            assert!(
                self.roots
                    .iter()
                    .all(|node| context.scene().node(*node).is_none())
            );
            assert!(context.scene_mut().remove_behavior("child"));
            assert!(context.scene_mut().remove_behavior("forest-controller"));
            Ok(())
        }
    }
    struct ForestProbe {
        roots: [NodeHandle; 3],
        reuse_earlier_id: bool,
        log: Events,
    }
    impl SceneLogic for ForestProbe {
        fn on_start(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.log.lock().push(format!("start:{}", context.id()));
            Ok(())
        }
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.log.lock().push(format!("update:{}", context.id()));
            Ok(())
        }
        fn on_stop(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            assert!(
                self.roots
                    .iter()
                    .all(|node| context.scene().node(*node).is_none())
            );
            self.log.lock().push(format!("stop:{}", context.id()));
            if self.reuse_earlier_id {
                context
                    .scene_mut()
                    .add_behavior(BehaviorMetadata::new("parent"), Probe(self.log.clone()))?;
            }
            Ok(())
        }
    }

    #[test]
    fn forest_removal_is_atomic_and_keeps_owned_stop_order_and_queued_identity_reuse() {
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        let other = scene.add_node(Node::new());
        let survivor = scene.add_node(Node::new());
        let roots = [parent, child, other];
        let log = events();
        scene
            .add_behavior(
                BehaviorMetadata::new("forest-controller"),
                ForestController {
                    roots,
                    survivor,
                    primed: false,
                    log: log.clone(),
                },
            )
            .unwrap();
        for (id, node) in [("parent", parent), ("child", child), ("other", other)] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.owner = BehaviorOwner::Node(node);
            scene
                .add_behavior(
                    metadata,
                    ForestProbe {
                        roots,
                        reuse_earlier_id: id == "other",
                        log: log.clone(),
                    },
                )
                .unwrap();
        }
        for (id, owner) in [
            ("survivor", BehaviorOwner::Node(survivor)),
            ("scene", BehaviorOwner::Scene),
        ] {
            let mut metadata = BehaviorMetadata::new(id);
            metadata.owner = owner;
            scene.add_behavior(metadata, Probe(log.clone())).unwrap();
        }
        scene.update(&Input::default(), 0.);
        log.lock().clear();
        scene.update(&Input::default(), 0.);
        assert!(scene.behavior_diagnostics().is_empty());
        assert!(roots.iter().all(|node| scene.node(*node).is_none()));
        assert!(scene.node(survivor).is_some());
        assert_eq!(
            *log.lock(),
            [
                "update:survivor",
                "update:scene",
                "stop:parent",
                "stop:child",
                "stop:other"
            ]
        );
        assert_eq!(
            scene
                .behavior_instances()
                .map(|instance| (instance.metadata().id.as_str(), instance.is_started()))
                .collect::<Vec<_>>(),
            [
                ("survivor", true),
                ("scene", true),
                ("surviving-add", false),
                ("parent", false)
            ]
        );
        log.lock().clear();
        scene.update(&Input::default(), 0.);
        assert_eq!(
            *log.lock(),
            [
                "update:survivor",
                "update:scene",
                "start:surviving-add",
                "update:surviving-add",
                "start:parent",
                "update:parent"
            ]
        );
    }

    struct Fails {
        stage: BehaviorStage,
        log: Events,
    }
    impl SceneLogic for Fails {
        fn on_start(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            if self.stage == BehaviorStage::Start {
                return Err("start failed".into());
            }
            Ok(())
        }
        fn update_context(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            if self.stage == BehaviorStage::Update {
                return Err("update failed".into());
            }
            Ok(())
        }
        fn on_stop(&mut self, _: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.log.lock().push("stop".into());
            if self.stage == BehaviorStage::Stop {
                return Err("stop failed".into());
            }
            Ok(())
        }
    }

    #[test]
    fn lifecycle_errors_disable_only_the_failed_instance_and_teardown_runs_once() {
        for stage in [
            BehaviorStage::Start,
            BehaviorStage::Update,
            BehaviorStage::Stop,
        ] {
            let mut scene = Scene::new();
            let log = events();
            scene
                .add_behavior(
                    BehaviorMetadata::new("fails"),
                    Fails {
                        stage,
                        log: Arc::clone(&log),
                    },
                )
                .unwrap();
            let survivors = events();
            scene
                .add_behavior(
                    BehaviorMetadata::new("survivor"),
                    Probe(Arc::clone(&survivors)),
                )
                .unwrap();
            scene.update(&Input::default(), 0.0);
            scene.update(&Input::default(), 0.0);
            scene.shutdown_behaviors(&Input::default());
            scene.shutdown_behaviors(&Input::default());
            assert_eq!(*log.lock(), ["stop"]);
            assert!(
                !scene
                    .behavior_instances()
                    .next()
                    .unwrap()
                    .metadata()
                    .enabled
            );
            let diagnostics = scene.drain_behavior_diagnostics();
            assert_eq!(diagnostics.len(), 1);
            assert_eq!(diagnostics[0].id, "fails");
            assert_eq!(diagnostics[0].stage, stage);
            assert!(!diagnostics[0].message.is_empty());
            assert!(scene.behavior_diagnostics().is_empty());
            assert_eq!(
                *survivors.lock(),
                [
                    "start:survivor",
                    "update:survivor",
                    "update:survivor",
                    "stop:survivor"
                ]
            );
        }
    }

    #[test]
    fn native_unwind_is_diagnosed_without_claiming_to_undo_prior_mutations() {
        let mut scene = Scene::new();
        let target = scene.add_node(Node::new());
        scene.on_update(move |scene, _, _| {
            scene.edit_node_transform(target, |transform| transform.position.x = 7.0);
            panic!("test native failure");
        });
        let log = events();
        scene
            .add_behavior(BehaviorMetadata::new("survivor"), Probe(Arc::clone(&log)))
            .unwrap();
        scene.update(&Input::default(), 0.0);
        scene.update(&Input::default(), 0.0);
        assert_eq!(scene.behavior_diagnostics().len(), 1);
        assert!(
            scene.behavior_diagnostics()[0]
                .message
                .contains("test native failure")
        );
        assert!(
            Vec3::from(scene.world_transform(target).unwrap().translation)
                .abs_diff_eq(Vec3::X * 7.0, f32::EPSILON)
        );
        assert_eq!(
            *log.lock(),
            ["start:survivor", "update:survivor", "update:survivor"]
        );
    }
}
