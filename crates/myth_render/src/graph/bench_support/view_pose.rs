//! Direct allocation coverage for the production per-view deformation path.

use glam::{Affine3A, Mat4, Vec3};
use myth_resources::{GeometryHandle, MaterialHandle, Mesh};
use myth_scene::{NodeHandle, SkeletonKey, skeleton::Skeleton};
use slotmap::KeyData;

use crate::graph::view_pose::{ExtractedMorph, ViewPoseHistory};

/// One animated mesh and skeleton, with reusable last-submitted view storage.
pub struct ViewPoseBenchHarness {
    mesh: Mesh,
    skeleton: Skeleton,
    view: ViewPoseHistory,
    node: NodeHandle,
    skin: SkeletonKey,
    iteration: u32,
}

impl ViewPoseBenchHarness {
    #[must_use]
    pub fn new(joints: usize, targets: usize) -> Self {
        let node = NodeHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let skin = SkeletonKey::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let mut mesh = Mesh::new(
            GeometryHandle::from(KeyData::from_ffi(1)),
            MaterialHandle::from(KeyData::from_ffi(2)),
        );
        mesh.init_morph_targets(
            u32::try_from(targets).expect("probe target count fits u32"),
            17,
        );
        let skeleton = Skeleton::new(
            "View pose probe",
            vec![node; joints],
            vec![Affine3A::IDENTITY; joints],
            0,
        );
        skeleton
            .joint_matrices
            .write()
            .resize(joints, Mat4::IDENTITY);
        Self {
            mesh,
            skeleton,
            view: ViewPoseHistory::default(),
            node,
            skin,
            iteration: 0,
        }
    }

    /// Includes current-pose edits, packing, and the successful history commit.
    /// All source data and view buffers are retained between calls.
    pub fn run(&mut self) -> (u32, usize) {
        self.iteration = self.iteration.wrapping_add(1);
        let position = (self.iteration % 256) as f32 / 256.0;
        self.mesh.set_morph_target_influence(0, position);
        self.skeleton.joint_matrices.write()[0] = Mat4::from_translation(Vec3::splat(position));
        self.view.begin_attempt(1, false);
        let morph = ExtractedMorph::capture(&self.mesh, 1, 1);
        self.view.prepare_morph(self.node, &morph);
        self.view.prepare_skin(self.skin, &self.skeleton);
        let count = self.view.morph_buffer(self.node).unwrap().read().count;
        let joints = self
            .view
            .skin_buffers(self.skin, &self.skeleton)
            .unwrap()
            .previous
            .read()
            .len();
        self.view.commit_source(
            self.node,
            Some(&morph),
            Some((self.skin, (&self.skeleton).into())),
        );
        self.view.finish_morph_submission();
        assert!(!self.mesh.morph_uniforms.is_initialized());
        (count, joints)
    }
}
