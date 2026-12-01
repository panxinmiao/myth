//! Integer-addressed world frame and atomic scene rebasing.

use crate::Scene;
use glam::Vec3;

/// The common terrain grid for a scene. Horizontal addresses are never first
/// converted to a large float when computing a local displacement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldOrigin {
    pub base_cells: [i64; 2],
    pub cell_size_m: [f64; 2],
    pub height_m: f64,
    pub epoch: u64,
}
impl Default for WorldOrigin {
    fn default() -> Self {
        Self {
            base_cells: [0; 2],
            cell_size_m: [1.0; 2],
            height_m: 0.0,
            epoch: 0,
        }
    }
}
impl WorldOrigin {
    pub fn validate(self) -> Result<(), WorldOriginError> {
        if self.base_cells.iter().any(|v| v.unsigned_abs() > 1 << 50)
            || self.cell_size_m.iter().any(|v| !v.is_finite() || *v <= 0.0)
            || !self.height_m.is_finite()
        {
            return Err(WorldOriginError::InvalidFrame);
        }
        Ok(())
    }

    /// Convert a point between two frames without losing the integer origin.
    pub fn convert_local(
        self,
        target: Self,
        point: [f64; 3],
    ) -> Result<[f64; 3], WorldOriginError> {
        self.validate()?;
        target.validate()?;
        // Validation guarantees positive finite cell sizes, so bit equality is exact.
        if self.cell_size_m.map(f64::to_bits) != target.cell_size_m.map(f64::to_bits)
            || !point.iter().all(|v| v.is_finite())
        {
            return Err(WorldOriginError::InvalidFrame);
        }
        let result = [
            point[0]
                + (i128::from(self.base_cells[0]) - i128::from(target.base_cells[0])) as f64
                    * self.cell_size_m[0],
            point[1] + self.height_m - target.height_m,
            point[2]
                + (i128::from(self.base_cells[1]) - i128::from(target.base_cells[1])) as f64
                    * self.cell_size_m[1],
        ];
        if !result.iter().all(|v| v.is_finite()) {
            return Err(WorldOriginError::InvalidFrame);
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OriginToken {
    pub scene_id: u32,
    pub epoch: u64,
}
impl OriginToken {
    #[must_use]
    pub fn is_current(self, scene: &Scene) -> bool {
        self == scene.origin_token()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WorldOriginShift {
    pub previous: WorldOrigin,
    pub current: WorldOrigin,
    /// Subtract from every local position; directions and velocities do not move.
    pub delta_m: Vec3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorldOriginError {
    InvalidFrame,
    AlreadyInitialized,
    Unsupported(&'static str),
}
impl std::fmt::Display for WorldOriginError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "world origin: {self:?}")
    }
}
impl std::error::Error for WorldOriginError {}

impl Scene {
    #[must_use]
    pub fn world_origin(&self) -> WorldOrigin {
        self.world_origin
    }

    #[must_use]
    pub fn origin_token(&self) -> OriginToken {
        OriginToken {
            scene_id: self.id(),
            epoch: self.world_origin.epoch,
        }
    }

    /// Establish the frame of already-local initial/loaded scene coordinates.
    /// This is not a migration and is allowed once, before runtime rebasing.
    pub fn set_initial_world_origin(
        &mut self,
        mut origin: WorldOrigin,
    ) -> Result<(), WorldOriginError> {
        if self.world_origin_initialized {
            return Err(WorldOriginError::AlreadyInitialized);
        }
        origin.validate()?;
        origin.epoch = origin
            .epoch
            .checked_add(1)
            .ok_or(WorldOriginError::InvalidFrame)?;
        self.world_origin = origin;
        self.world_origin_initialized = true;
        Ok(())
    }

    /// Validate every supported scene participant before changing any position.
    /// Native callbacks, animation tracks and helper geometry can retain their
    /// own absolute positions and currently have no rebasing protocol.
    pub fn plan_world_rebase(
        &self,
        base_cells: [i64; 2],
        height_m: f64,
    ) -> Result<WorldOriginShift, WorldOriginError> {
        let current = WorldOrigin {
            base_cells,
            height_m,
            epoch: self
                .world_origin
                .epoch
                .checked_add(1)
                .ok_or(WorldOriginError::InvalidFrame)?,
            ..self.world_origin
        };
        current.validate()?;
        let displacement = current.convert_local(self.world_origin, [0.0; 3])?;
        let delta_m = Vec3::from_array(displacement.map(|v| v as f32));
        // Local shifts must themselves be exactly representable. Long-distance
        // teleports install a new local scene; they are not huge f32 translations.
        if !delta_m.is_finite()
            || delta_m.abs().max_element() > 1_048_576.0
            || delta_m
                .to_array()
                .iter()
                .zip(displacement)
                .any(|(a, b)| (f64::from(*a) - b).abs() > 0.0001)
        {
            return Err(WorldOriginError::InvalidFrame);
        }
        if self.has_origin_sensitive_behaviors() {
            return Err(WorldOriginError::Unsupported(
                "native behaviors must supply an origin protocol",
            ));
        }
        if !self.animation_mixers.is_empty() || !self.animation_sequences.is_empty() {
            return Err(WorldOriginError::Unsupported(
                "animated roots are not registered for rebasing",
            ));
        }
        if !self.helper_batches().is_empty() {
            return Err(WorldOriginError::Unsupported(
                "helper batches must be rebuilt in the new frame",
            ));
        }
        #[cfg(feature = "terrain")]
        for (owner, _) in self.terrain_instances.iter() {
            let node = self.node(owner).ok_or(WorldOriginError::InvalidFrame)?;
            let transform = &node.transform;
            if !transform.position.is_finite()
                || transform.scale != Vec3::ONE
                || transform.rotation.x != 0.0
                || transform.rotation.y != 0.0
                || transform.rotation.z != 0.0
                || transform.rotation.w.abs() != 1.0
            {
                return Err(WorldOriginError::Unsupported(
                    "terrain owners require finite translation-only transforms",
                ));
            }
            if node.parent().is_some()
                || !node.children().is_empty()
                || self.mesh(owner).is_some()
                || self.camera(owner).is_some()
                || self.lights.contains_key(owner)
            {
                return Err(WorldOriginError::Unsupported(
                    "terrain owners must be standalone root nodes for rebasing",
                ));
            }
            #[cfg(feature = "3dgs")]
            if self.gaussian_instance(owner).is_some() {
                return Err(WorldOriginError::Unsupported(
                    "terrain owners cannot also own Gaussian instances during rebasing",
                ));
            }
        }
        for &handle in self.root_nodes() {
            let node = self.node(handle).ok_or(WorldOriginError::InvalidFrame)?;
            if !(node.transform.position - delta_m).is_finite() {
                return Err(WorldOriginError::InvalidFrame);
            }
        }
        for marker in self
            .world_marker_batches()
            .iter()
            .flat_map(|batch| &batch.markers)
        {
            if !(marker.anchor - delta_m).is_finite() {
                return Err(WorldOriginError::InvalidFrame);
            }
        }
        Ok(WorldOriginShift {
            previous: self.world_origin,
            current,
            delta_m,
        })
    }

    /// Atomically shifts scene-owned positions. Application-owned controllers
    /// and collider placements must be included by the app transaction wrapper.
    pub fn rebase_world(
        &mut self,
        base_cells: [i64; 2],
        height_m: f64,
    ) -> Result<WorldOriginShift, WorldOriginError> {
        let shift = self.plan_world_rebase(base_cells, height_m)?;
        let roots = self.root_nodes().to_vec();
        for handle in roots {
            #[cfg(feature = "terrain")]
            if self.terrain_instance(handle).is_some() {
                continue;
            }
            let position = self.node(handle).unwrap().transform.position - shift.delta_m;
            self.edit_node(handle).set_position_vec(position);
            if let Some(rest) = self.rest_transforms.get_mut(handle) {
                rest.position -= shift.delta_m;
            }
        }
        self.edit_world_marker_batches(|batches| {
            for marker in batches.iter_mut().flat_map(|batch| &mut batch.markers) {
                marker.anchor -= shift.delta_m;
            }
        });
        for (_, camera) in &mut self.cameras {
            camera.mark_camera_cut();
        }
        self.world_origin = shift.current;
        self.world_origin_initialized = true;
        self.update_matrix_world();
        // A coordinate-frame change is not object motion. Reset every node's
        // history, including descendants and Gaussian owners, at this boundary.
        for (_, node) in &mut self.nodes {
            node.transform.previous_world_matrix = node.transform.world_matrix;
        }
        Ok(shift)
    }
}
