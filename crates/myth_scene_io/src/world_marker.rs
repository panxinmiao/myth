//! Authored world markers. Projection, culling and hit-test results are rebuilt.

use glam::{Vec2, Vec3, Vec4};
use myth_resources::TextureHandle;
use myth_scene::world_marker::{WorldMarker, WorldMarkerBatch, WorldMarkerOcclusion};
use serde::{Deserialize, Serialize};

use crate::{AssetId, Result, SceneIoError};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldMarkerDocument {
    pub id: u32,
    pub anchor: [f32; 3],
    pub size_px: [f32; 2],
    pub pivot: [f32; 2],
    pub uv_rect: [f32; 4],
    pub color: [f32; 4],
    pub priority: i32,
}

impl From<&WorldMarker> for WorldMarkerDocument {
    fn from(value: &WorldMarker) -> Self {
        Self {
            id: value.id,
            anchor: value.anchor.to_array(),
            size_px: value.size_px.to_array(),
            pivot: value.pivot.to_array(),
            uv_rect: value.uv_rect.to_array(),
            color: value.color.to_array(),
            priority: value.priority,
        }
    }
}

impl WorldMarkerDocument {
    pub fn validate(&self) -> Result<()> {
        if !self
            .anchor
            .iter()
            .chain(&self.size_px)
            .chain(&self.pivot)
            .chain(&self.uv_rect)
            .chain(&self.color)
            .all(|v| v.is_finite())
        {
            return Err(SceneIoError::Invalid(format!(
                "world marker {} contains non-finite values",
                self.id
            )));
        }
        Ok(())
    }

    pub fn to_runtime(&self) -> Result<WorldMarker> {
        self.validate()?;
        Ok(WorldMarker {
            id: self.id,
            anchor: Vec3::from_array(self.anchor),
            size_px: Vec2::from_array(self.size_px),
            pivot: Vec2::from_array(self.pivot),
            uv_rect: Vec4::from_array(self.uv_rect),
            color: Vec4::from_array(self.color),
            priority: self.priority,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorldMarkerOcclusionDocument {
    pub depth_test_base: bool,
    pub overlay_alpha: f32,
    pub depth_bias_ndc: f32,
}

impl Default for WorldMarkerOcclusionDocument {
    fn default() -> Self {
        let value = WorldMarkerOcclusion::default();
        Self {
            depth_test_base: value.depth_test_base,
            overlay_alpha: value.overlay_alpha,
            depth_bias_ndc: value.depth_bias_ndc,
        }
    }
}

/// Batch and marker ordering are retained, including disabled batches.
/// Marker IDs are application identifiers; they are not runtime node handles.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorldMarkerBatchDocument {
    pub enabled: bool,
    pub atlas: Option<AssetId>,
    pub markers: Vec<WorldMarkerDocument>,
    pub occlusion: WorldMarkerOcclusionDocument,
    pub declutter: bool,
    pub viewport_margin_px: f32,
}

impl Default for WorldMarkerBatchDocument {
    fn default() -> Self {
        Self {
            enabled: true,
            atlas: None,
            markers: Vec::new(),
            occlusion: WorldMarkerOcclusionDocument::default(),
            declutter: true,
            viewport_margin_px: 0.0,
        }
    }
}

impl WorldMarkerBatchDocument {
    pub fn validate(&self) -> Result<()> {
        if let Some(id) = &self.atlas {
            crate::document::validate_id(id)?;
        }
        if !self.viewport_margin_px.is_finite()
            || !self.occlusion.overlay_alpha.is_finite()
            || !self.occlusion.depth_bias_ndc.is_finite()
        {
            return Err(SceneIoError::Invalid(
                "world marker batch contains non-finite values".into(),
            ));
        }
        for marker in &self.markers {
            marker.validate()?;
        }
        Ok(())
    }

    pub fn capture(
        batch: &WorldMarkerBatch,
        mut texture_id: impl FnMut(TextureHandle) -> Result<AssetId>,
    ) -> Result<Self> {
        let result = Self {
            enabled: batch.enabled,
            atlas: batch.atlas.map(&mut texture_id).transpose()?,
            markers: batch
                .markers
                .iter()
                .map(WorldMarkerDocument::from)
                .collect(),
            occlusion: WorldMarkerOcclusionDocument {
                depth_test_base: batch.occlusion.depth_test_base,
                overlay_alpha: batch.occlusion.overlay_alpha,
                depth_bias_ndc: batch.occlusion.depth_bias_ndc,
            },
            declutter: batch.declutter,
            viewport_margin_px: batch.viewport_margin_px,
        };
        result.validate()?;
        Ok(result)
    }

    pub fn to_runtime(
        &self,
        mut texture: impl FnMut(&str) -> Result<TextureHandle>,
    ) -> Result<WorldMarkerBatch> {
        self.validate()?;
        Ok(WorldMarkerBatch {
            enabled: self.enabled,
            atlas: self.atlas.as_deref().map(&mut texture).transpose()?,
            markers: self
                .markers
                .iter()
                .map(WorldMarkerDocument::to_runtime)
                .collect::<Result<_>>()?,
            occlusion: WorldMarkerOcclusion {
                depth_test_base: self.occlusion.depth_test_base,
                overlay_alpha: self.occlusion.overlay_alpha,
                depth_bias_ndc: self.occlusion.depth_bias_ndc,
            },
            declutter: self.declutter,
            viewport_margin_px: self.viewport_margin_px,
        })
    }
}
