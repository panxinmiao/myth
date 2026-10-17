use crate::{Result, SceneIoError};
use myth_scene::WorldOrigin;
use serde::{Deserialize, Deserializer, Serialize};

/// Persistent integer frame. Epochs are runtime tokens, not authored identity.
#[derive(Clone, Debug, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WorldOriginDocument {
    pub base_cells: [i64; 2],
    pub cell_size_m: [f64; 2],
    pub height_m: f64,
    // Missing world_origin means a zero frame whose grid may be inferred from
    // referenced terrain roots. An explicit object, even [1,1] at zero, is a
    // strict authored metric. This provenance never adds a wire-format field.
    #[serde(skip)]
    explicit: bool,
}
impl Default for WorldOriginDocument {
    fn default() -> Self {
        Self {
            base_cells: [0; 2],
            cell_size_m: [1.0; 2],
            height_m: 0.0,
            explicit: false,
        }
    }
}
// Provenance controls migration/serialization, not equality of spatial frames.
impl PartialEq for WorldOriginDocument {
    fn eq(&self, other: &Self) -> bool {
        self.base_cells == other.base_cells
            && self.cell_size_m == other.cell_size_m
            && self.height_m == other.height_m
    }
}
impl<'de> Deserialize<'de> for WorldOriginDocument {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            base_cells: [i64; 2],
            cell_size_m: [f64; 2],
            height_m: f64,
        }
        let fields = Fields::deserialize(deserializer)?;
        Ok(Self::new(
            fields.base_cells,
            fields.cell_size_m,
            fields.height_m,
        ))
    }
}
impl From<WorldOrigin> for WorldOriginDocument {
    fn from(value: WorldOrigin) -> Self {
        Self::new(value.base_cells, value.cell_size_m, value.height_m)
    }
}
impl WorldOriginDocument {
    /// Construct an explicit frame; loading must respect its authored metric.
    #[must_use]
    pub fn new(base_cells: [i64; 2], cell_size_m: [f64; 2], height_m: f64) -> Self {
        Self {
            base_cells,
            cell_size_m,
            height_m,
            explicit: true,
        }
    }
    #[must_use]
    pub fn is_default(&self) -> bool {
        !self.explicit && self == &Self::default()
    }
    pub fn to_runtime(&self) -> Result<WorldOrigin> {
        let origin = WorldOrigin {
            base_cells: self.base_cells,
            cell_size_m: self.cell_size_m,
            height_m: self.height_m,
            epoch: 0,
        };
        origin
            .validate()
            .map_err(|e| SceneIoError::Invalid(e.to_string()))?;
        Ok(origin)
    }
}
