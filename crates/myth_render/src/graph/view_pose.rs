//! Last-submitted deformation poses, owned by one render view.
//!
//! Current poses remain borrowed from the published Scene. Preparation only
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
use myth_scene::{NodeHandle, Scene, SkeletonKey};
use rustc_hash::FxHashMap;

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

struct SkinPose {
    current_buffer_id: u64,
    previous: CpuBuffer<Vec<Mat4>>,
    previous_stamp: Option<CpuBufferStamp>,
    prepared_stamp: Option<CpuBufferStamp>,
    reset: bool,
}

impl SkinPose {
    fn new(skeleton: &Skeleton) -> Self {
        Self {
            current_buffer_id: skeleton.joint_matrices.id(),
            previous: CpuBuffer::new_storage(Some("ViewPreviousJoints")),
            previous_stamp: None,
            prepared_stamp: None,
            reset: true,
        }
    }

    fn prepare(&mut self, skeleton: &Skeleton, reset: bool) {
        let stamp = skeleton.joint_matrices.stamp();
        if self.current_buffer_id != stamp.id
            || self
                .previous_stamp
                .is_some_and(|previous| previous.size != stamp.size)
        {
            self.current_buffer_id = stamp.id;
            self.previous_stamp = None;
        }
        self.reset = reset || self.previous_stamp.is_none();
        self.prepared_stamp = Some(stamp);
    }

    fn commit(&mut self, skeleton: &Skeleton) {
        let stamp = skeleton.joint_matrices.stamp();
        if self.prepared_stamp != Some(stamp) {
            return;
        }
        if self.previous_stamp != Some(stamp) {
            self.previous
                .write()
                .clone_from(&skeleton.joint_matrices.read());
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

    pub(crate) fn prepare_skin(&mut self, key: SkeletonKey, skeleton: &Skeleton) {
        self.skins
            .entry(key)
            .or_insert_with(|| SkinPose::new(skeleton))
            .prepare(skeleton, self.reset);
    }

    pub(crate) fn skin_buffers<'a>(
        &'a self,
        key: SkeletonKey,
        skeleton: &'a Skeleton,
    ) -> Option<SkinBuffers<'a>> {
        let pose = self.skins.get(&key)?;
        Some(SkinBuffers {
            current: &skeleton.joint_matrices,
            previous: if pose.reset {
                &skeleton.joint_matrices
            } else {
                &pose.previous
            },
        })
    }

    /// Call only for a source represented in successfully submitted commands.
    /// Repeated references to one skeleton are version-deduplicated here.
    pub(crate) fn commit_source(
        &mut self,
        node: NodeHandle,
        mesh: &Mesh,
        skeleton: Option<(SkeletonKey, &Skeleton)>,
    ) {
        if let Some(pose) = self.morphs.get_mut(&node) {
            pose.commit(mesh);
        }
        if let Some((key, skeleton)) = skeleton
            && let Some(pose) = self.skins.get_mut(&key)
        {
            pose.commit(skeleton);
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
    fn slow_morph_view_keeps_its_own_last_submitted_pose() {
        let mut mesh = mesh();
        let mut fast = ViewPoseHistory::default();
        let mut slow = ViewPoseHistory::default();
        for view in [&mut fast, &mut slow] {
            view.begin_attempt(1, false);
            view.prepare_morph(node(), &mesh);
            view.commit_source(node(), &mesh, None);
        }
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        fast.prepare_morph(node(), &mesh);
        fast.commit_source(node(), &mesh, None);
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
        view.commit_source(node(), &mesh, None);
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
        view.commit_source(node(), &mesh, None);
        mesh.set_morph_target_influences(&[0.0, 0.5]);
        view.prepare_morph(node(), &mesh);
        {
            let packed = view.morph_buffer(node()).unwrap().read();
            assert_eq!(packed.count, 1);
            assert_eq!(packed.indices[0].x, 1);
            assert_eq!(packed.prev_count, 1);
            assert_eq!(packed.prev_indices[0].x, 0);
        }
        view.commit_source(node(), &mesh, None);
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
        view.commit_source(node(), &mesh, None);
        mesh.set_morph_target_influences(&[0.5, 0.0]);
        view.prepare_morph(node(), &mesh);
        mesh.set_morph_target_influences(&[0.25, 0.0]);
        view.commit_source(node(), &mesh, None);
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
            view.commit_source(node(), &mesh, Some((key(), &skeleton)));
        }
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        fast.prepare_skin(key(), &skeleton);
        fast.commit_source(node(), &mesh, Some((key(), &skeleton)));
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
        view.commit_source(node(), &mesh, Some((key(), &skeleton)));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.prepare_skin(key(), &skeleton);
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::Y);
        view.commit_source(node(), &mesh, Some((key(), &skeleton)));
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.read()[0],
            Mat4::IDENTITY
        );
    }

    #[test]
    fn skeleton_reset_is_view_local_and_abandonable() {
        let skeleton = skeleton();
        let mesh = mesh();
        let mut view = ViewPoseHistory::default();
        view.begin_attempt(1, false);
        view.prepare_skin(key(), &skeleton);
        view.commit_source(node(), &mesh, Some((key(), &skeleton)));
        skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::X);
        view.begin_attempt(1, true);
        view.prepare_skin(key(), &skeleton);
        assert_eq!(
            view.skin_buffers(key(), &skeleton).unwrap().previous.id(),
            skeleton.joint_matrices.id()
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
        view.commit_source(node(), &mesh, Some((key(), &skeleton)));
        let morph_ptr = view.morphs[&node()].previous.as_ptr();
        let skin_ptr = view.skins[&key()].previous.read().as_ptr();
        for index in 1..100 {
            mesh.set_morph_target_influences(&[1.0 / index as f32, 0.0]);
            skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::splat(index as f32));
            view.prepare_morph(node(), &mesh);
            view.prepare_skin(key(), &skeleton);
            view.commit_source(node(), &mesh, Some((key(), &skeleton)));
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
        view.commit_source(node(), &mesh, Some((key(), &skeleton)));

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
