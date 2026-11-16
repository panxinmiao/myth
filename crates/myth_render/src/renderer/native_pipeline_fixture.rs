use glam::{Affine3A, Vec3, Vec4};
use myth_assets::AssetServer;
use myth_resources::{
    AntiAliasingMode, Geometry, Input, Mesh, PhysicalMaterial, geometry::Attribute,
};
use myth_scene::{BindMode, Camera, CameraSample, Node, NodeHandle, Scene, Skeleton, SkeletonKey};

pub(super) const SIZE: u32 = 96;

pub(super) struct PipelineScene {
    pub scene: Scene,
    pub assets: AssetServer,
    pub skeleton: SkeletonKey,
    pub meshes: Vec<NodeHandle>,
    moving_joint: NodeHandle,
    input: Input,
}

fn position(index: usize, tick: u64) -> Vec3 {
    let cell = Vec3::new(
        ((index % 32) as f32 - 15.5) * 0.14,
        ((index / 32) as f32 - 15.5) * 0.14,
        0.0,
    );
    if index % 2 == 0 {
        return cell;
    }
    let phase = tick as f32 * 0.14 + (index % 29) as f32 * 0.22;
    cell + Vec3::new(0.025 * phase.sin(), 0.035 * phase.cos(), 0.18 * phase.sin())
}

pub(super) fn joint_translation(tick: u64) -> Vec3 {
    let phase = tick as f32 * 0.22;
    Vec3::new(0.14 * phase.sin(), 0.20 * phase.cos(), 0.24 * phase.sin())
}

impl PipelineScene {
    pub(super) fn new() -> Self {
        let mut scene = Scene::new();
        scene.bloom.set_enabled(false);
        scene.ssao.set_enabled(false);
        scene.environment.set_ambient_light(Vec3::splat(0.8));
        let assets = AssetServer::new();
        let materials = [0.2, 0.4, 0.6, 0.8].map(|color| {
            assets
                .materials
                .add(PhysicalMaterial::new(Vec4::new(color, 0.8, 0.2, 1.0)))
        });
        let rigid = assets.geometries.add(Geometry::new_box(0.10, 0.10, 0.10));
        let mut geometry = Geometry::new_box(0.10, 0.10, 0.10);
        let vertices = geometry.attributes()["position"].count as usize;
        geometry.set_attribute(
            "joints",
            Attribute::new_planar(
                &vec![[0_u16, 1, 2, 3]; vertices],
                wgpu::VertexFormat::Uint16x4,
            ),
        );
        geometry.set_attribute(
            "weights",
            Attribute::new_planar(
                &vec![[0.25_f32; 4]; vertices],
                wgpu::VertexFormat::Float32x4,
            ),
        );
        let skinned = assets.geometries.add(geometry);
        let joints: Vec<_> = (0..32).map(|_| scene.add_node(Node::new())).collect();
        let moving_joint = joints[0];
        let skeleton = scene.add_skeleton(Skeleton::new(
            "Shared palette",
            joints,
            vec![Affine3A::IDENTITY; 32],
            0,
        ));
        let mut meshes = Vec::with_capacity(1024);
        for index in 0..1024 {
            let geometry = if index % 2 == 0 { skinned } else { rigid };
            let node = scene.add_mesh(Mesh::new(geometry, materials[index % 4]));
            if index % 2 == 0 {
                scene.bind_skeleton(node, skeleton, BindMode::Detached);
            }
            let p = position(index, 0);
            scene.edit_node(node).set_position(p.x, p.y, p.z);
            meshes.push(node);
        }
        Self {
            scene,
            assets,
            skeleton,
            meshes,
            moving_joint,
            input: Input::new(),
        }
    }

    pub(super) fn update(&mut self, tick: u64) {
        let joint = joint_translation(tick);
        self.scene
            .edit_node(self.moving_joint)
            .set_position(joint.x, joint.y, joint.z);
        for index in (1..self.meshes.len()).step_by(2) {
            let p = position(index, tick);
            self.scene
                .edit_node(self.meshes[index])
                .set_position(p.x, p.y, p.z);
        }
        self.scene.update(&self.input, 1.0 / 60.0);
    }
}

pub(super) fn cameras() -> [CameraSample; 2] {
    [0.0, 0.12].map(|x| {
        let mut camera = Camera::new_perspective(50.0, 1.0, 0.1);
        camera.set_viewport_size(SIZE as f32, SIZE as f32);
        camera.set_aa_mode(AntiAliasingMode::None);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(x, 0.0, 6.0)));
        camera.sample()
    })
}

pub(super) fn views_for_tick(tick: u64) -> &'static [usize] {
    match tick % 4 {
        0 => &[0, 1],
        2 => &[0],
        _ => &[1, 0],
    }
}
