//! Last-submitted deformation poses, owned by one render view.
//!
//! Current poses are borrowed from the scene or its extracted publication. Preparation only
//! packs the attempted frame; successful submission commits exactly the sources
//! that emitted live commands. An abandoned frame cannot advance previous data.
//! Rigid views allocate no pose entries. Vectors and buffers are retained, so
//! a warm animated view neither clones skeleton allocations nor duplicates the
//! legacy Mesh temporal buffers.

use glam::Mat4;
use myth_resources::buffer::{CpuBuffer, CpuBufferStamp};
use myth_resources::uniforms::MorphUniforms;
use myth_resources::{GeometryHandle, Mesh};
use myth_scene::skeleton::Skeleton;
use myth_scene::{NodeHandle, Scene, SceneFrame, SceneFrameId, SkeletonKey};
use rustc_hash::FxHashMap;

#[cfg(not(target_arch = "wasm32"))]
use myth_scene::SceneMutationCursor;
#[cfg(not(target_arch = "wasm32"))]
use rustc_hash::FxHashSet;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq)]
struct MorphIdentity {
    mesh: u128,
    geometry: GeometryHandle,
    targets: u64,
}

impl MorphIdentity {
    fn of(mesh: &Mesh) -> Self {
        Self {
            mesh: mesh.uuid().as_u128(),
            geometry: mesh.geometry,
            targets: mesh.morph_generation(),
        }
    }
}

struct MorphPose {
    identity: MorphIdentity,
    previous: Vec<f32>,
    previous_revision: Option<u64>,
    prepared_revision: Option<u64>,
    packed_revision: Option<(u64, Option<u64>, bool)>,
    // Keep the 2 KiB payload out of vacant hash-table buckets. This replaces
    // Mesh's former lazy uniform allocation rather than multiplying it by the
    // table's load-factor slack.
    uniforms: Box<CpuBuffer<MorphUniforms>>,
}

impl MorphPose {
    fn new(mesh: &Mesh) -> Self {
        Self {
            identity: MorphIdentity::of(mesh),
            previous: Vec::new(),
            previous_revision: None,
            prepared_revision: None,
            packed_revision: None,
            uniforms: Box::new(CpuBuffer::new_uniform(Some("ViewMorphPose"))),
        }
    }

    fn prepare(&mut self, mesh: &Mesh, reset: bool) {
        let identity = MorphIdentity::of(mesh);
        if self.identity != identity {
            self.identity = identity;
            self.previous.clear();
            self.previous_revision = None;
            self.packed_revision = None;
        }
        let revision = mesh.morph_revision();
        let reset = reset || self.previous_revision.is_none();
        let signature = (revision, self.previous_revision, reset);
        if self.packed_revision != Some(signature) {
            let previous = if reset {
                mesh.morph_target_influences()
            } else {
                self.previous.as_slice()
            };
            mesh.pack_morph_uniforms(previous, &mut self.uniforms.write());
            self.packed_revision = Some(signature);
        }
        self.prepared_revision = Some(revision);
    }

    fn commit(&mut self, mesh: &Mesh) {
        let revision = mesh.morph_revision();
        if self.identity != MorphIdentity::of(mesh) || self.prepared_revision != Some(revision) {
            return;
        }
        if self.previous_revision != Some(revision) {
            self.previous.clear();
            self.previous
                .extend_from_slice(mesh.morph_target_influences());
            self.previous_revision = Some(revision);
        }
    }
}

/// A renderer-owned palette keeps a stable upload buffer between publications.
/// History always compares the identity and revision of the author's pose.
#[derive(Clone, Copy)]
pub(crate) struct CurrentSkin<'a> {
    pub(crate) buffer: &'a CpuBuffer<Vec<Mat4>>,
    source_stamp: Option<CpuBufferStamp>,
}

impl<'a> From<&'a Skeleton> for CurrentSkin<'a> {
    fn from(skeleton: &'a Skeleton) -> Self {
        Self {
            buffer: &skeleton.joint_matrices,
            source_stamp: None,
        }
    }
}

struct ExtractedSkin {
    buffer: CpuBuffer<Vec<Mat4>>,
    source_stamp: CpuBufferStamp,
    last_seen: SceneFrameId,
}

#[cfg(not(target_arch = "wasm32"))]
struct FrozenSkinPose {
    stamp: CpuBufferStamp,
    matrices: Arc<[Mat4]>,
}

/// Immutable current palettes retained by a producer and its owned snapshots.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Default)]
pub(crate) struct FrozenSkinPoses {
    poses: Option<Arc<FxHashMap<SkeletonKey, FrozenSkinPose>>>,
    membership: Option<(SceneMutationCursor, Arc<FxHashSet<SkeletonKey>>)>,
}

#[cfg(not(target_arch = "wasm32"))]
impl FrozenSkinPoses {
    pub(crate) fn capture(
        &mut self,
        frame: &SceneFrame<'_>,
        keys: impl Iterator<Item = SkeletonKey>,
    ) -> Self {
        let pool = &frame.scene().skeleton_pool;
        let cursor = frame.mutation_cursor();
        if self.membership.as_ref().is_none_or(|(previous, live)| {
            !cursor.same_skeleton_storage_generation(*previous) || live.len() != pool.len()
        }) {
            self.membership = Some((cursor, Arc::new(pool.keys().collect())));
        }

        let mut poses = FxHashMap::default();
        for key in keys {
            let std::collections::hash_map::Entry::Vacant(entry) = poses.entry(key) else {
                continue;
            };
            let skeleton = &pool[key];
            let (stamp, matrices) = skeleton.joint_matrices.read_stamped();
            let retained = self.poses.as_ref().and_then(|poses| poses.get(&key));
            let matrices = retained.filter(|pose| pose.stamp == stamp).map_or_else(
                || Arc::from(matrices.as_slice()),
                |pose| Arc::clone(&pose.matrices),
            );
            entry.insert(FrozenSkinPose { stamp, matrices });
        }
        self.poses = (!poses.is_empty()).then(|| Arc::new(poses));
        self.clone()
    }
}

/// Current joint palettes shared by views of one renderer. A view borrowing
/// these values prevents their replacement until its render attempt finishes.
#[derive(Default)]
pub(crate) struct ExtractedSkinPoses {
    publication: Option<SceneFrameId>,
    skins: FxHashMap<SkeletonKey, ExtractedSkin>,
}

impl ExtractedSkinPoses {
    pub(crate) fn capture(&mut self, frame: &SceneFrame<'_>) {
        let id = frame.id();
        if self.publication == Some(id) {
            return;
        }
        let scene = frame.scene();
        for (_, binding) in &scene.skins {
            let key = binding.skeleton;
            if self
                .skins
                .get(&key)
                .is_some_and(|skin| skin.last_seen == id)
            {
                continue;
            }
            // Extract selects a rigid draw when the bound skeleton disappeared.
            let Some(skeleton) = scene.skeleton_pool.get(key) else {
                continue;
            };
            let (stamp, matrices) = skeleton.joint_matrices.read_stamped();
            self.install_palette(id, key, stamp, matrices.as_slice());
        }
        self.skins.retain(|_, skin| skin.last_seen == id);
        self.publication = Some(id);
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn install_frozen(
        &mut self,
        id: SceneFrameId,
        frozen: FrozenSkinPoses,
    ) -> Arc<FxHashSet<SkeletonKey>> {
        if let Some(poses) = frozen.poses {
            for (&key, pose) in poses.iter() {
                self.install_palette(id, key, pose.stamp, &pose.matrices);
            }
            self.skins.retain(|key, _| poses.contains_key(key));
        } else {
            self.skins.clear();
        }
        // Owned snapshots may select a subset of the bindings in this scene.
        // A subsequent borrowed capture still needs to visit the full set.
        self.publication = None;
        frozen.membership.expect("captured skeleton membership").1
    }

    fn install_palette(
        &mut self,
        id: SceneFrameId,
        key: SkeletonKey,
        stamp: CpuBufferStamp,
        matrices: &[Mat4],
    ) {
        self.skins
            .entry(key)
            .and_modify(|skin| {
                if skin.source_stamp != stamp {
                    let mut buffer = skin.buffer.write();
                    buffer.clear();
                    buffer.extend_from_slice(matrices);
                    skin.source_stamp = stamp;
                }
                skin.last_seen = id;
            })
            .or_insert_with(|| ExtractedSkin {
                buffer: CpuBuffer::new(matrices.to_vec(), stamp.usage, Some("ExtractedJoints")),
                source_stamp: stamp,
                last_seen: id,
            });
    }

    pub(crate) fn get(&self, key: SkeletonKey) -> Option<CurrentSkin<'_>> {
        let skin = self.skins.get(&key)?;
        Some(CurrentSkin {
            buffer: &skin.buffer,
            source_stamp: Some(skin.source_stamp),
        })
    }
}

struct SkinPose {
    previous: CpuBuffer<Vec<Mat4>>,
    previous_stamp: Option<CpuBufferStamp>,
    prepared_stamp: Option<CpuBufferStamp>,
    reset: bool,
}

impl SkinPose {
    fn new() -> Self {
        Self {
            previous: CpuBuffer::new_storage(Some("ViewPreviousJoints")),
            previous_stamp: None,
            prepared_stamp: None,
            reset: true,
        }
    }

    fn prepare(&mut self, current: CurrentSkin<'_>, reset: bool) {
        let stamp = current
            .source_stamp
            .unwrap_or_else(|| current.buffer.stamp());
        self.reset = reset
            || self
                .previous_stamp
                .is_none_or(|previous| previous.id != stamp.id || previous.size != stamp.size);
        self.prepared_stamp = Some(stamp);
    }

    fn commit(&mut self, current: CurrentSkin<'_>) {
        // Many draws can share these joints. Once this attempted pose has
        // been committed, successive draws do not need to lock its buffer.
        if self.prepared_stamp == self.previous_stamp {
            return;
        }
        let (buffer_stamp, matrices) = current.buffer.read_stamped();
        let stamp = current.source_stamp.unwrap_or(buffer_stamp);
        if self.prepared_stamp == Some(stamp) {
            self.previous.write().clone_from(&matrices);
            self.previous_stamp = Some(stamp);
        }
    }
}

/// Borrowed GPU-facing current and previous joint buffers for one view.
#[derive(Clone, Copy)]
pub(crate) struct SkinBuffers<'a> {
    pub(crate) current: &'a CpuBuffer<Vec<Mat4>>,
    pub(crate) previous: &'a CpuBuffer<Vec<Mat4>>,
}

/// Persistent deformation history for a single independently submitted view.
#[derive(Default)]
pub(crate) struct ViewPoseHistory {
    scene_id: Option<u32>,
    reset: bool,
    morphs: FxHashMap<NodeHandle, MorphPose>,
    skins: FxHashMap<SkeletonKey, SkinPose>,
    #[cfg(not(target_arch = "wasm32"))]
    submitted_owned_membership: Option<Arc<FxHashSet<SkeletonKey>>>,
}

impl ViewPoseHistory {
    /// Opens an attempt without changing any committed pose. `reset` is the
    /// view's effective temporal discontinuity, not a consumed Scene flag.
    pub(crate) fn begin_attempt(&mut self, scene_id: u32, reset: bool) {
        if self.scene_id != Some(scene_id) {
            self.morphs.clear();
            self.skins.clear();
            self.scene_id = Some(scene_id);
        }
        self.reset = reset;
    }

    pub(crate) fn prepare_morph(&mut self, node: NodeHandle, mesh: &Mesh) {
        self.morphs
            .entry(node)
            .or_insert_with(|| MorphPose::new(mesh))
            .prepare(mesh, self.reset);
    }

    pub(crate) fn morph_buffer(&self, node: NodeHandle) -> Option<&CpuBuffer<MorphUniforms>> {
        self.morphs.get(&node).map(|pose| pose.uniforms.as_ref())
    }

    pub(crate) fn prepare_skin<'a>(
        &mut self,
        key: SkeletonKey,
        current: impl Into<CurrentSkin<'a>>,
    ) {
        self.skins
            .entry(key)
            .or_insert_with(SkinPose::new)
            .prepare(current.into(), self.reset);
    }

    pub(crate) fn skin_buffers<'a>(
        &'a self,
        key: SkeletonKey,
        current: impl Into<CurrentSkin<'a>>,
    ) -> Option<SkinBuffers<'a>> {
        let pose = self.skins.get(&key)?;
        let current = current.into().buffer;
        Some(SkinBuffers {
            current,
            previous: if pose.reset { current } else { &pose.previous },
        })
    }

    /// Call only for a source represented in successfully submitted commands.
    /// Repeated references to one skeleton are version-deduplicated here.
    pub(crate) fn commit_source(
        &mut self,
        node: NodeHandle,
        mesh: Option<&Mesh>,
        skeleton: Option<(SkeletonKey, CurrentSkin<'_>)>,
    ) {
        if let Some(mesh) = mesh
            && let Some(pose) = self.morphs.get_mut(&node)
        {
            pose.commit(mesh);
        }
        if let Some((key, skeleton)) = skeleton
            && let Some(pose) = self.skins.get_mut(&key)
        {
            pose.commit(skeleton);
        }
    }

    /// Release retired palettes only on a successful owned submission.
    /// A packet abandoned during preparation leaves the submitted history intact.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn commit_owned_skeleton_membership(
        &mut self,
        membership: Option<&Arc<FxHashSet<SkeletonKey>>>,
    ) {
        let Some(live) = membership else {
            self.submitted_owned_membership = None;
            return;
        };
        if self
            .submitted_owned_membership
            .as_ref()
            .is_none_or(|previous| !Arc::ptr_eq(previous, live))
        {
            self.skins.retain(|key, _| live.contains(key));
            self.submitted_owned_membership = Some(Arc::clone(live));
        }
    }

    /// Remove deleted author objects after topology changes, without adding a
    /// whole-scene walk to each render attempt.
    pub(crate) fn retain_scene(&mut self, scene: &Scene) {
        self.morphs
            .retain(|node, _| scene.meshes.contains_key(*node));
        self.skins
            .retain(|key, _| scene.skeleton_pool.contains_key(*key));
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use super::*;
    use glam::{Affine3A, Vec3};
    use myth_resources::MaterialHandle;
    use slotmap::KeyData;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn owned_skin_membership_tracks_raw_same_size_changes_without_visible_draws() {
        let mut scene = Scene::new();
        let bone = scene.create_node();
        let old = scene.add_skeleton(Skeleton::new(
            "membership",
            vec![bone],
            vec![Affine3A::IDENTITY],
            0,
        ));
        let mut extractor = FrozenSkinPoses::default();
        let initial = extractor.capture(&scene.publish_frame(), std::iter::empty());
        let initial = initial.membership.unwrap().1;
        let unchanged = extractor.capture(&scene.publish_frame(), std::iter::empty());
        assert!(Arc::ptr_eq(&initial, &unchanged.membership.unwrap().1));

        let mut history = ViewPoseHistory::default();
        history.skins.insert(old, SkinPose::new());
        history.commit_owned_skeleton_membership(Some(&initial));
        assert!(history.skins.contains_key(&old));

        let skeleton = scene.skeleton_pool.remove(old).unwrap();
        let replacement = scene.skeleton_pool.insert(skeleton);
        let changed = extractor.capture(&scene.publish_frame(), std::iter::empty());
        let changed = changed.membership.unwrap().1;
        assert!(initial.contains(&old));
        assert!(!changed.contains(&old));
        assert!(changed.contains(&replacement));

        history.commit_owned_skeleton_membership(Some(&changed));
        assert!(!history.skins.contains_key(&old));
    }

    fn node() -> NodeHandle {
        NodeHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001))
    }
    fn key() -> SkeletonKey {
        SkeletonKey::from(KeyData::from_ffi(0x0000_0001_0000_0001))
    }
    fn mesh() -> Mesh {
        let mut mesh = Mesh::new(
            GeometryHandle::from(KeyData::from_ffi(1)),
            MaterialHandle::from(KeyData::from_ffi(2)),
        );
        mesh.init_morph_targets(2, 17);
        mesh.set_morph_target_influences(&[1.0, 0.0]);
        mesh
    }
    fn skeleton() -> Skeleton {
        Skeleton::new("Test", vec![node()], vec![Affine3A::IDENTITY], 0)
    }
    fn morph_previous(view: &ViewPoseHistory) -> f32 {
        view.morph_buffer(node()).unwrap().read().prev_weights[0].x
    }

    #[test]
    fn extracted_skin_replacement_resets_history_and_releases_missing_bindings() {
        fn attach(scene: &mut Scene, offset: Vec3) -> (NodeHandle, SkeletonKey) {
            let bone = scene.add_node(myth_scene::Node::new());
            scene
                .edit_node(bone)
                .set_position(offset.x, offset.y, offset.z);
            let model = scene.add_node(myth_scene::Node::new());
            let skin = scene.add_skeleton(Skeleton::new(
                "character",
                vec![bone],
                vec![Affine3A::IDENTITY],
                0,
            ));
            scene.bind_skeleton(model, skin, myth_scene::BindMode::Attached);
            (bone, skin)
        }

        let mut cache = ExtractedSkinPoses::default();
        let mut scene = Scene::new();
        let (bone, key) = attach(&mut scene, Vec3::X);
        cache.capture(&scene.publish_frame());
        let mut history = SkinPose::new();
        let initial = cache.get(key).unwrap();
        assert_eq!(initial.buffer.read()[0], Mat4::from_translation(Vec3::X));
        history.prepare(initial, false);
        history.commit(initial);

        // A prefab reload may replace the palette while preserving the component key.
        scene.skeleton_pool[key] = Skeleton::new(
            "reloaded",
            vec![bone],
            vec![Affine3A::from_translation(Vec3::Y)],
            0,
        );
        cache.capture(&scene.publish_frame());
        let replaced = cache.get(key).unwrap();
        assert_eq!(
            replaced.buffer.read()[0],
            Mat4::from_translation(Vec3::X + Vec3::Y)
        );
        history.prepare(replaced, false);
        assert!(
            history.reset,
            "a replacement skeleton must start at its own pose"
        );
        scene.skeleton_pool.remove(key);
        cache.capture(&scene.publish_frame());
        assert!(cache.get(key).is_none());

        let mut other = Scene::new();
        let (_, other_key) = attach(&mut other, Vec3::Z);
        assert_eq!(key, other_key, "the two scene-local slots must collide");
        cache.capture(&other.publish_frame());
        assert_eq!(
            cache.get(other_key).unwrap().buffer.read()[0],
            Mat4::from_translation(Vec3::Z)
        );
    }

    #[test]
    fn slow_morph_view_keeps_its_own_last_submitted_pose() {
        let mut mesh = mesh();
        let mut fast = ViewPoseHistory::default();
        let mut slow = ViewPoseHistory::default();
        for view in [&mut fast, &mut slow] {
            view.begin_attempt(1, false);
            view.prepare_morph(node(), &mesh);
            view.commit_source(node(), Some(&mesh), None);
        }
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        fast.prepare_morph(node(), &mesh);
        fast.commit_source(node(), Some(&mesh), None);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        fast.prepare_morph(node(), &mesh);
        slow.prepare_morph(node(), &mesh);
        assert_eq!(morph_previous(&fast), 0.5);
        assert_eq!(morph_previous(&slow), 1.0);
        assert!(
            !mesh.morph_uniforms.is_initialized(),
            "normal views must not allocate legacy history"
        );
    }

    #[test]
    fn abandoned_morph_attempt_and_reset_do_not_commit() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        view.commit_source(node(), Some(&mesh), None);
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        view.prepare_morph(node(), &mesh);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.prepare_morph(node(), &mesh);
        assert_eq!(morph_previous(&view), 1.0);
        view.begin_attempt(1, true);
        view.prepare_morph(node(), &mesh);
        assert_eq!(morph_previous(&view), 0.25);
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        assert_eq!(morph_previous(&view), 1.0);
    }

    #[test]
    fn target_replacement_and_active_set_transitions_use_exact_view_history() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        view.commit_source(node(), Some(&mesh), None);
        mesh.set_morph_target_influences(&[0.0, 0.5]);
        view.prepare_morph(node(), &mesh);
        {
            let packed = view.morph_buffer(node()).unwrap().read();
            assert_eq!(packed.count, 1);
            assert_eq!(packed.indices[0].x, 1);
            assert_eq!(packed.prev_count, 1);
            assert_eq!(packed.prev_indices[0].x, 0);
        }
        view.commit_source(node(), Some(&mesh), None);
        mesh.set_morph_target_influences(&[0.0, 0.0]);
        view.prepare_morph(node(), &mesh);
        {
            let packed = view.morph_buffer(node()).unwrap().read();
            assert_eq!(packed.count, 0);
            assert_eq!(packed.prev_count, 1);
            assert_eq!(packed.prev_indices[0].x, 1);
        }
        mesh.init_morph_targets(2, 23);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.prepare_morph(node(), &mesh);
        let packed = view.morph_buffer(node()).unwrap().read();
        assert_eq!(packed.vertex_count, 23);
        assert_eq!(packed.prev_count, 1);
        assert_eq!(packed.prev_weights[0].x, 0.25);
    }

    #[test]
    fn drifted_morph_source_cannot_commit_unsubmitted_weights() {
        let mut mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        view.commit_source(node(), Some(&mesh), None);
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        view.prepare_morph(node(), &mesh);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.commit_source(node(), Some(&mesh), None);
        view.prepare_morph(node(), &mesh);
        assert_eq!(morph_previous(&view), 1.0);
    }

    #[test]
    fn skeleton_history_ignores_simulation_ticks_and_other_views() {
        let skeleton = skeleton();
        let mesh = mesh();
        let mut fast = ViewPoseHistory::default();
        let mut slow = ViewPoseHistory::default();
        for view in [&mut fast, &mut slow] {
            view.begin_attempt(1, false);
            view.prepare_skin(key(), &skeleton);
            assert_eq!(
                view.skin_buffers(key(), &skeleton).unwrap().previous.id(),
                skeleton.joint_matrices.id()
            );
            view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        }
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        fast.prepare_skin(key(), &skeleton);
        fast.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::Y);
        fast.prepare_skin(key(), &skeleton);
        slow.prepare_skin(key(), &skeleton);
        assert_eq!(
            fast.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::from_translation(Vec3::X)
        );
        assert_eq!(
            slow.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn failed_or_drifted_skeleton_attempt_preserves_previous() {
        let skeleton = skeleton();
        let mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.prepare_skin(key(), &skeleton);
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::Y);
        view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn skeleton_reset_is_view_local_and_abandonable() {
        let replacement = skeleton();
        let skeleton = skeleton();
        let mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.begin_attempt(1, true);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.id(),
            skeleton.joint_matrices.id()
        );
        // Abandon a different source buffer in the same slot, then resume the
        // original character. Only a submission can replace its history.
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &replacement);
        assert_eq!(
            view.skin_buffers(key(), &replacement)
                .unwrap()
                .previous
                .id(),
            replacement.joint_matrices.id()
        );
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn warm_commits_reuse_storage_and_static_pose_does_not_repack() {
        let mut mesh = mesh();
        let skeleton = skeleton();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        let morph_ptr = view.morphs[&node()].previous.as_ptr();
        let skin_ptr = view.skins[&key()].previous.read().as_ptr();
        for index in 1..100 {
            mesh.set_morph_target_influences(&[1.0 / index as f32, 0.0]);
            skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::splat(index as f32));
            view.prepare_morph(node(), &mesh);
            view.prepare_skin(key(), &skeleton);
            view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));
        }
        assert_eq!(view.morphs[&node()].previous.as_ptr(), morph_ptr);
        assert_eq!(view.skins[&key()].previous.read().as_ptr(), skin_ptr);
        view.prepare_morph(node(), &mesh);
        let stamp = view.morph_buffer(node()).unwrap().stamp();
        view.prepare_morph(node(), &mesh);
        assert_eq!(view.morph_buffer(node()).unwrap().stamp(), stamp);
    }

    #[test]
    fn rigid_view_and_scene_switch_do_not_retain_foreign_pose_data() {
        let mut view = ViewPoseHistory::default();
        let mut mesh = mesh();
        let skeleton = skeleton();
        view.begin_attempt(1, false);
        view.prepare_morph(node(), &mesh);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), Some(&mesh), Some((key(), (&skeleton).into())));

        // Keep the same handles and source identities so only the scene switch
        // can discard the previous scene's submitted deformation history.
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.prepare_morph(node(), &mesh);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(morph_previous(&view).to_bits(), 1.0_f32.to_bits());
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );

        view.begin_attempt(2, false);
        view.prepare_morph(node(), &mesh);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(morph_previous(&view).to_bits(), 0.25_f32.to_bits());
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::from_translation(Vec3::X)
        );
    }
}
