//! Per-view ordering of an application-owned transparent draw cohort.
//! Entries identify mesh leaves, not shared material assets. The list is consumed
//! only after physical source acceptance; it cannot make a hidden/dead draw live.
use crate::graph::{extracted::ExtractedScene, frame::ExtractedSourceId};
use glam::Affine3A;
use myth_resources::{AlphaMode, GeometryHandle, MaterialHandle};
use myth_scene::{NodeHandle, Scene, SceneFrameId, camera::RenderCamera};
use rustc_hash::FxHashSet;

/// An additional transparent draw of a published scene mesh using a distinct material.
/// The draw shares the original mesh's geometry and pose and has no Scene node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransparentCompanion {
    pub source: NodeHandle,
    pub material: MaterialHandle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TransparentDrawIdentity {
    pub node: NodeHandle,
    pub geometry: GeometryHandle,
    pub material: MaterialHandle,
}

#[derive(Clone, Copy, Debug)]
pub struct TransparentOrderEntry {
    pub draw: TransparentDrawIdentity,
    /// Actual signed view depth used only when merging with non-cohort draws
    /// and selecting explicit graph depth segments. It is not a sorting rank.
    pub merge_depth: f32,
}

/// One logical identity in the current view's physically accepted transparent
/// commands. Material ordering facts come from the same sealed recipe.
#[derive(Clone, Copy, Debug)]
pub struct TransparentOrderDraw {
    pub draw: TransparentDrawIdentity,
    pub alpha_mode: AlphaMode,
    pub transparent_sort_bias: Option<f32>,
}

/// Read-only input for a view-local transparent ordering provider. The scene
/// remains published; the provider can reorder accepted draws but cannot
/// create draws or change scene, material or view eligibility.
pub struct TransparentOrderView<'a> {
    pub scene: &'a Scene,
    pub camera: &'a RenderCamera,
    /// Unique logical identities, in first accepted-command order. This is a
    /// membership/fact view, not the application's requested sorting order.
    pub draws: &'a [TransparentOrderDraw],
}

/// Sealed transparent ordering inputs for a view detached from its scene.
pub struct ExtractedTransparentOrderView<'a> {
    pub frame: SceneFrameId,
    pub camera: &'a RenderCamera,
    /// Unique logical identities in first accepted-command order.
    pub draws: &'a [TransparentOrderDraw],
    pub(crate) sources: &'a [ExtractedSourceId],
    pub(crate) extracted: &'a ExtractedScene,
}

impl ExtractedTransparentOrderView<'_> {
    /// The current world transform of the accepted draw at this ordinal in
    /// `draws`, from the same publication as the final material recipe.
    #[must_use]
    pub fn world_transform(&self, index: usize) -> Option<Affine3A> {
        let source = self.sources.get(index)?;
        let item = self.extracted.render_item(source.index())?;
        Some(Affine3A::from_mat4(item.world_matrix))
    }

    /// Whether the accepted draw at this ordinal came from a companion
    /// request. Multiple accepted identities may refer to the same leaf.
    #[must_use]
    pub fn is_companion(&self, index: usize) -> Option<bool> {
        let source = self.sources.get(index)?;
        Some(source.index() >= self.extracted.render_item_count())
    }
}

/// A caller-sorted subsequence for one scene and one rendering view.
/// Ordinary transparent draws keep their own order; the two sequences are
/// head-merged by depth, the ordinary draw winning a depth tie.
#[derive(Clone, Debug)]
pub struct TransparentOrderCohort {
    pub(crate) scene_id: u32,
    pub(crate) entries: Vec<TransparentOrderEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransparentOrderError {
    DuplicateDraw,
    NonFiniteDepth,
}
impl std::fmt::Display for TransparentOrderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid transparent cohort: {self:?}")
    }
}
impl std::error::Error for TransparentOrderError {}

impl TransparentOrderCohort {
    pub fn new(
        scene_id: u32,
        entries: Vec<TransparentOrderEntry>,
    ) -> Result<Self, TransparentOrderError> {
        let mut seen = FxHashSet::default();
        for entry in &entries {
            if !entry.merge_depth.is_finite() {
                return Err(TransparentOrderError::NonFiniteDepth);
            }
            if !seen.insert(entry.draw) {
                return Err(TransparentOrderError::DuplicateDraw);
            }
        }
        Ok(Self { scene_id, entries })
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
