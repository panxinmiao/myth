//! Per-view ordering of an application-owned transparent draw cohort.
//! Entries identify mesh leaves, not shared material assets. The list is consumed
//! only after physical source acceptance; it cannot make a hidden/dead draw live.
use myth_resources::{GeometryHandle, MaterialHandle};
use myth_scene::NodeHandle;
use rustc_hash::FxHashSet;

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
