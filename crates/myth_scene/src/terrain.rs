//! Authored terrain instances, independent of decoded and generated pages.

use std::collections::BTreeMap;

use myth_resources::{GeometryHandle, MaterialHandle, TerrainHandle};
use uuid::Uuid;

/// Author-owned resources for a surface-content prototype slot. Generated
/// placements reference these handles but never become persisted scene nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TerrainContentPrototypeBinding {
    pub geometry: GeometryHandle,
    pub material: MaterialHandle,
}

/// Scene-owned instance of a shared terrain dataset.
///
/// `anchor_tile` is an integer world offset in this dataset's base-tile metric;
/// `anchor_offset_m` adds a metre offset without first converting the integer
/// address to f32. Neither field is the current render origin. The P2 adapter
/// supports only translation in the owning node's ancestor chain.
#[derive(Debug, Clone, PartialEq)]
pub struct TerrainInstance {
    pub asset: TerrainHandle,
    pub instance_id: Uuid,
    pub anchor_tile: [i64; 2],
    pub anchor_offset_m: [f64; 3],
    pub material_bindings: BTreeMap<String, MaterialHandle>,
    pub content_bindings: BTreeMap<String, TerrainContentPrototypeBinding>,
    pub cast_shadows: bool,
    pub receive_shadows: bool,
}

impl TerrainInstance {
    #[must_use]
    pub fn new(asset: TerrainHandle) -> Self {
        Self {
            asset,
            instance_id: Uuid::new_v4(),
            anchor_tile: [0; 2],
            anchor_offset_m: [0.0; 3],
            material_bindings: BTreeMap::new(),
            content_bindings: BTreeMap::new(),
            cast_shadows: true,
            receive_shadows: true,
        }
    }
}
