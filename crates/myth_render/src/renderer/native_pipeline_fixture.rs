use std::sync::Arc;

use glam::{Affine3A, Quat, Vec3, Vec4};
use myth_animation::{
    AnimationAction, AnimationClip, AnimationMixer, ClipBinding, InterpolationMode, KeyframeTrack,
    Rig, TargetPath, Track, TrackBinding, TrackData, TrackMeta,
};
use myth_assets::AssetServer;
use myth_resources::{
    AntiAliasingMode, Geometry, Input, Mesh, PhysicalMaterial, geometry::Attribute,
};
use myth_scene::{
    BindMode, Camera, CameraSample, Node, NodeHandle, Scene, SceneLogic, Skeleton, SkeletonKey,
};

pub(super) const SIZE: u32 = 96;
const JOINTS: usize = 32;
const DT: f32 = 1.0 / 60.0;

pub(super) struct PipelineScene {
    pub scene: Scene,
    pub assets: AssetServer,
    pub skeletons: Vec<SkeletonKey>,
    pub meshes: Vec<NodeHandle>,
    shared_moving_joint: Option<NodeHandle>,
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

fn locomotion_offset(rig: usize, seconds: f32) -> Vec3 {
    let phase = seconds * (5.0 + (rig % 13) as f32 * 0.16) + rig as f32 * 0.41;
    Vec3::new(
        0.07 * phase.cos(),
        0.035 * (2.0 * phase).sin(),
        0.13 * phase.sin(),
    )
}

pub(super) fn rig_root_translation(rig: usize, tick: u64) -> Vec3 {
    locomotion_offset(rig, (tick as f64 * f64::from(DT)) as f32)
}

struct Locomotion {
    root: NodeHandle,
    rig: usize,
    elapsed: f64,
}

impl SceneLogic for Locomotion {
    fn update(&mut self, scene: &mut Scene, _: &Input, dt: f32) {
        let offset = locomotion_offset(self.rig, self.elapsed as f32);
        scene
            .edit_node(self.root)
            .set_position(offset.x, offset.y, offset.z);
        self.elapsed += f64::from(dt);
    }
}

// The immutable clip is common to all actors. Each mixer owns its playback clock,
// cursors and concrete bone bindings. Each mesh uses all 32 joints across its vertices.
fn gait_clip() -> Arc<AnimationClip> {
    let tracks = (1..JOINTS)
        .map(|joint| {
            let axis = Vec3::new(0.5, (joint as f32).sin(), 1.0).normalize();
            let rotations = (0..=4)
                .map(|sample| {
                    let phase =
                        (sample % 4) as f32 * std::f32::consts::FRAC_PI_2 + joint as f32 * 0.43;
                    Quat::from_axis_angle(axis, 0.24 * phase.sin())
                })
                .collect();
            Track {
                meta: TrackMeta {
                    path: vec![],
                    target: TargetPath::Rotation,
                },
                data: TrackData::Quaternion(KeyframeTrack::new(
                    vec![0.0, 0.25, 0.5, 0.75, 1.0],
                    rotations,
                    InterpolationMode::Linear,
                )),
            }
        })
        .collect();
    Arc::new(AnimationClip::new("Gait".into(), tracks))
}

fn add_animated_rig(scene: &mut Scene, rig: usize, clip: &Arc<AnimationClip>) -> SkeletonKey {
    let root = scene.add_node(Node::new());
    let mut bones = vec![root];
    let mut rest_positions = vec![Vec3::ZERO];
    for joint in 1..JOINTS {
        let parent = (joint - 1) / 2;
        let side = if joint % 2 == 0 { 1.0 } else { -1.0 };
        let offset = Vec3::new(0.006 * side, 0.010, 0.002);
        let bone = scene.add_to_parent(Node::new(), bones[parent]);
        scene
            .edit_node(bone)
            .set_position(offset.x, offset.y, offset.z);
        bones.push(bone);
        rest_positions.push(rest_positions[parent] + offset);
    }
    let inverse_bind = rest_positions
        .into_iter()
        .map(|p| Affine3A::from_translation(-p))
        .collect();
    let key = scene.add_skeleton(Skeleton::new("Crowd rig", bones.clone(), inverse_bind, 0));
    let mut action = AnimationAction::new(Arc::clone(clip));
    action.clip_binding = ClipBinding {
        bindings: (1..JOINTS)
            .map(|joint| TrackBinding {
                track_index: joint - 1,
                bone_index: joint,
                target: TargetPath::Rotation,
            })
            .collect(),
    };
    action.time = (rig as f32 * 0.381966).fract();
    action.time_scale = 0.8 + (rig % 17) as f32 * 0.025;
    let mut mixer = AnimationMixer::new();
    mixer.set_rig(Rig {
        bones,
        bone_paths: vec![],
    });
    mixer.add_action(action);
    mixer.play(&clip.name);
    scene.animation_mixers.insert(root, mixer);
    scene.add_logic(Locomotion {
        root,
        rig,
        elapsed: 0.0,
    });
    key
}

impl PipelineScene {
    pub(super) fn new() -> Self {
        Self::with_rigs(1)
    }

    pub(super) fn with_rigs(rigs: usize) -> Self {
        assert!((1..=512).contains(&rigs));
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
        let influences: Vec<_> = (0..vertices)
            .map(|v| {
                let first = if rigs == 1 {
                    0
                } else {
                    ((v * 4) % JOINTS) as u16
                };
                [first, first + 1, first + 2, first + 3]
            })
            .collect();
        geometry.set_attribute(
            "joints",
            Attribute::new_planar(&influences, wgpu::VertexFormat::Uint16x4),
        );
        geometry.set_attribute(
            "weights",
            Attribute::new_planar(
                &vec![[0.25_f32; 4]; vertices],
                wgpu::VertexFormat::Float32x4,
            ),
        );
        let skinned = assets.geometries.add(geometry);
        let (skeletons, shared_moving_joint) = if rigs == 1 {
            let joints: Vec<_> = (0..JOINTS).map(|_| scene.add_node(Node::new())).collect();
            let moving_joint = joints[0];
            let key = scene.add_skeleton(Skeleton::new(
                "Shared palette",
                joints,
                vec![Affine3A::IDENTITY; JOINTS],
                0,
            ));
            (vec![key], Some(moving_joint))
        } else {
            let clip = gait_clip();
            (
                (0..rigs)
                    .map(|rig| add_animated_rig(&mut scene, rig, &clip))
                    .collect(),
                None,
            )
        };
        let mut meshes = Vec::with_capacity(1024);
        for index in 0..1024 {
            let geometry = if index % 2 == 0 { skinned } else { rigid };
            let node = scene.add_mesh(Mesh::new(geometry, materials[index % 4]));
            if index % 2 == 0 {
                scene.bind_skeleton(node, skeletons[(index / 2) % rigs], BindMode::Detached);
            }
            let p = position(index, 0);
            scene.edit_node(node).set_position(p.x, p.y, p.z);
            meshes.push(node);
        }
        Self {
            scene,
            assets,
            skeletons,
            meshes,
            shared_moving_joint,
            input: Input::new(),
        }
    }

    pub(super) fn update(&mut self, tick: u64) {
        if let Some(root) = self.shared_moving_joint {
            let joint = joint_translation(tick);
            self.scene
                .edit_node(root)
                .set_position(joint.x, joint.y, joint.z);
        }
        for index in (1..self.meshes.len()).step_by(2) {
            let p = position(index, tick);
            self.scene
                .edit_node(self.meshes[index])
                .set_position(p.x, p.y, p.z);
        }
        self.scene.update(&self.input, DT);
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
