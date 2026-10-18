//! Bounded visual sole contact after the one ordinary animation update.
//!
//! The controller, placement, camera and bones stay untouched. Sample actual
//! skinned boot vertices, then lift only the imported model wrapper enough to
//! clear the controller's local support plane. This is not per-foot IK.
use std::path::{Path, PathBuf};

use myth::app::WalkMode;
use myth::prelude::*;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

const MAX_POINTS: usize = 8192;
const MAX_LIFT: f32 = 0.18;
const CLEARANCE: f32 = 0.001;

#[derive(Deserialize)]
struct Point {
    position: [f32; 3],
    joints: [usize; 4],
    weights: [f32; 4],
}

#[derive(Deserialize)]
struct Contract {
    schema: u32,
    model_sha256: String,
    joint_names: Vec<String>,
    skin_index: usize,
    mesh_index: usize,
    source_point_count: usize,
    max_support_error_mm: f32,
    points: Vec<Point>,
}

pub struct Grounding {
    path: PathBuf,
    contract: Contract,
    bones: Vec<NodeHandle>,
    inverse_bind: Vec<Mat4>,
    baseline_y: Option<f32>,
    offset: f32,
    applied_frames: u64,
    state: Value,
}

struct Sample {
    min_y: f32,
    min_plane_distance: f32,
}

fn error(message: impl std::fmt::Display) -> myth::Error {
    myth::Error::General(format!("showcase boot contact: {message}"))
}

impl Grounding {
    pub fn load(model: &Path) -> myth::Result<Option<Self>> {
        let path = model
            .parent()
            .unwrap_or(Path::new("."))
            .join("foot-contact.json");
        if !path.is_file() {
            return Ok(None);
        }
        let contract: Contract = serde_json::from_slice(&std::fs::read(&path)?).map_err(error)?;
        let digest = format!("{:x}", Sha256::digest(std::fs::read(model)?));
        if contract.schema != 1
            || contract.model_sha256 != digest
            || contract.skin_index != 0
            || contract.mesh_index != 0
        {
            return Err(error("unsupported contract or model digest mismatch"));
        }
        if contract.joint_names.is_empty()
            || contract.joint_names.len() > 512
            || contract.points.len() < 8
            || contract.points.len() > MAX_POINTS
            || contract.source_point_count < contract.points.len()
            || !contract.max_support_error_mm.is_finite()
            || !(0. ..=5.).contains(&contract.max_support_error_mm)
        {
            return Err(error("invalid contact sample dimensions or audit error"));
        }
        for (index, name) in contract.joint_names.iter().enumerate() {
            if name.is_empty() || contract.joint_names[..index].contains(name) {
                return Err(error("contact joint names are empty or duplicated"));
            }
        }
        for point in &contract.points {
            let weight_sum: f32 = point.weights.iter().sum();
            if point
                .position
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 10.)
                || point
                    .joints
                    .iter()
                    .any(|joint| *joint >= contract.joint_names.len())
                || point
                    .weights
                    .iter()
                    .any(|weight| !weight.is_finite() || !(0. ..=1.).contains(weight))
                || (weight_sum - 1.).abs() > 0.000_01
            {
                return Err(error("invalid skinned contact vertex"));
            }
        }
        Ok(Some(Self {
            path,
            contract,
            bones: Vec::new(),
            inverse_bind: Vec::new(),
            baseline_y: None,
            offset: 0.,
            applied_frames: 0,
            state: json!({"enabled": true, "bound": false}),
        }))
    }

    pub fn bind(
        &mut self,
        scene: &Scene,
        root: NodeHandle,
        mesh_nodes: &[NodeHandle],
    ) -> myth::Result<()> {
        let mut bindings = 0;
        for &mesh in mesh_nodes {
            let Some(skin) = scene.skins.get(mesh) else {
                continue;
            };
            if skin.bind_mode != myth::scene::BindMode::Attached {
                return Err(error("contact requires attached skinning"));
            }
            let skeleton = scene
                .skeleton_pool
                .get(skin.skeleton)
                .ok_or_else(|| error("contact skeleton missing"))?;
            if skeleton.bones.len() != self.contract.joint_names.len()
                || skeleton.inverse_bind_matrices().len() != skeleton.bones.len()
            {
                return Err(error("contact skeleton dimensions differ from the model"));
            }
            for (&bone, name) in skeleton.bones.iter().zip(&self.contract.joint_names) {
                if scene.name(bone) != Some(name.as_str()) {
                    return Err(error(format!("contact joint ordering differs at {name}")));
                }
            }
            let matrices: Vec<_> = skeleton
                .inverse_bind_matrices()
                .iter()
                .copied()
                .map(Mat4::from)
                .collect();
            if matrices.iter().any(|matrix| !matrix.is_finite()) {
                return Err(error("non-finite inverse bind matrix"));
            }
            if bindings == 0 {
                self.bones.clone_from(&skeleton.bones);
                self.inverse_bind = matrices;
            } else if self.bones != skeleton.bones || self.inverse_bind != matrices {
                return Err(error("split primitives have incompatible skin bindings"));
            }
            bindings += 1;
        }
        if bindings == 0 {
            return Err(error("contact model has no skinned meshes"));
        }
        self.baseline_y = Some(
            scene
                .node(root)
                .ok_or_else(|| error("contact model wrapper missing"))?
                .transform
                .position
                .y,
        );
        Ok(())
    }

    fn sample(&self, scene: &Scene, support: Vec3, normal: Vec3) -> myth::Result<Sample> {
        let palette: Vec<_> = self
            .bones
            .iter()
            .zip(&self.inverse_bind)
            .map(|(&bone, inverse_bind)| {
                let world = scene
                    .world_transform(bone)
                    .ok_or_else(|| error("contact bone disappeared"))?;
                // Skeleton stores mesh_world^-1 * bone_world * inverse_bind.
                // The vertex shader then applies mesh_world. Those two mesh
                // transforms cancel, including glTF split primitive clones.
                let matrix = Mat4::from(world) * *inverse_bind;
                if !matrix.is_finite() {
                    return Err(error("non-finite evaluated contact matrix"));
                }
                Ok(matrix)
            })
            .collect::<myth::Result<_>>()?;
        let mut min_y = f32::INFINITY;
        let mut min_plane_distance = f32::INFINITY;
        for point in &self.contract.points {
            let bind = Vec3::from_array(point.position);
            let mut world = Vec3::ZERO;
            for (&joint, &weight) in point.joints.iter().zip(&point.weights) {
                world += palette[joint].transform_point3(bind) * weight;
            }
            if !world.is_finite() {
                return Err(error("non-finite evaluated contact point"));
            }
            let plane_distance = (world - support).dot(normal);
            if !plane_distance.is_finite() {
                return Err(error("non-finite evaluated support-plane distance"));
            }
            min_y = min_y.min(world.y);
            min_plane_distance = min_plane_distance.min(plane_distance);
        }
        Ok(Sample {
            min_y,
            min_plane_distance,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &mut self,
        scene: &mut Scene,
        root: NodeHandle,
        placement: NodeHandle,
        mode: WalkMode,
        ground_normal: Vec3,
        pending: bool,
        dt: f32,
    ) -> myth::Result<()> {
        let Some(baseline_y) = self.baseline_y else {
            return Ok(());
        };
        if pending {
            self.state["held"] = json!(true);
            return Ok(());
        }
        let parent_world = Mat4::from(
            scene
                .world_transform(placement)
                .ok_or_else(|| error("contact placement missing"))?,
        );
        let parent_up = parent_world.transform_vector3(Vec3::Y);
        if !parent_world.is_finite()
            || !parent_up.is_finite()
            || parent_up.x.abs() > 0.000_1
            || parent_up.z.abs() > 0.000_1
            || !(0.1..=10.).contains(&parent_up.y)
        {
            return Err(error("contact placement must preserve world up"));
        }
        let support = parent_world.transform_point3(Vec3::ZERO);
        let normal = if mode == WalkMode::Grounded {
            if !ground_normal.is_finite() || ground_normal.length_squared() < 0.9 {
                return Err(error("invalid physical support normal"));
            }
            ground_normal.normalize()
        } else {
            Vec3::Y
        };
        if normal.y < 0.5 {
            return Err(error("contact support is not walkable"));
        }
        let before = self.sample(scene, support, normal)?;
        let uncorrected = before.min_plane_distance - self.offset * normal.y;
        let clearance = CLEARANCE + self.contract.max_support_error_mm / 1000.;
        let required = if mode == WalkMode::Grounded {
            ((clearance - uncorrected) / normal.y).max(0.)
        } else {
            0.
        };
        if !required.is_finite() {
            return Err(error("non-finite support-plane correction"));
        }
        // This infinite plane is an approximation at the interpolated model
        // placement, using the current physical support normal. A valid stride
        // can extend beyond that local surface, especially across slope seams.
        // Exceeding the visual budget is therefore a limited fit, not evidence
        // of invalid skinning or a collision failure. Keep the wrapper bounded
        // and report the remaining plane error; never manufacture physical
        // support or claim per-foot terrain contact from this approximation.
        let limited = required > MAX_LIFT;
        let desired = required.min(MAX_LIFT);
        let dt = dt.clamp(0., 0.1);
        let next = if desired >= self.offset {
            desired
        } else {
            let rate = if mode == WalkMode::Airborne { 8. } else { 16. };
            desired + (self.offset - desired) * (-rate * dt).exp()
        };
        let changed = (next - self.offset).abs() > 0.000_001;
        if changed {
            scene
                .edit_node_transform(root, |transform| {
                    transform.position.y = baseline_y + next / parent_up.y;
                })
                .ok_or_else(|| error("contact model wrapper disappeared"))?;
            self.offset = next;
            self.applied_frames += 1;
            // A render-side flush preserves the compatibility previous-world
            // settlement from this simulation tick. Refresh only transforms
            // and skinning, without behaviors, mixers, morphs or shader setup.
            scene.flush_dirty_world_matrices();
            scene.update_skeletons();
        }
        let after = if changed {
            self.sample(scene, support, normal)?
        } else {
            before
        };
        self.state = json!({
            "enabled": true, "bound": true, "held": false,
            "contract": self.path, "sample_count": self.contract.points.len(),
            "source_point_count": self.contract.source_point_count,
            "sample_audit_max_error_mm": self.contract.max_support_error_mm,
            "offset": self.offset, "required_offset": required,
            "desired_offset": desired, "max_offset": MAX_LIFT, "limited": limited,
            "fit": if limited { "limited-support-plane" } else { "within-visual-budget" },
            "unresolved_plane_clearance_m": (clearance - after.min_plane_distance).max(0.),
            "clearance": clearance,
            "sample_min_world_y": after.min_y,
            "uncorrected_min_plane_distance": uncorrected,
            "sample_min_plane_distance": after.min_plane_distance,
            "support_point": support.to_array(), "support_normal": normal.to_array(),
            "mode": format!("{mode:?}"), "applied_frames": self.applied_frames,
            "method": "evaluated skinned sole samples; model wrapper Y only; local support plane; no foot IK",
        });
        Ok(())
    }

    pub fn state(&self) -> Value {
        self.state.clone()
    }
}
