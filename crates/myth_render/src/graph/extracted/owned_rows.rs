//! Immutable mesh pages shared by all views of a published world.

use super::{
    ExtractedRenderItem, RenderWorldChangeFlags, RenderWorldChangedSource, RenderWorldMembership,
};
use std::sync::Arc;

// Fixed-size pages keep dense RenderWorld indices and bound the cost of
// publishing a sparse edit while an earlier packet is still in flight.
const PAGE_ROWS: usize = 64;
type Page = Arc<[ExtractedRenderItem]>;

#[derive(Clone, Default)]
pub(super) struct PublishedRows(Arc<[Page]>);

impl PublishedRows {
    pub(super) fn capture(rows: &[ExtractedRenderItem]) -> Self {
        Self(rows.chunks(PAGE_ROWS).map(freeze_page).collect())
    }

    pub(super) fn update(
        &self,
        rows: &[ExtractedRenderItem],
        changes: &[RenderWorldChangedSource],
        membership: Option<&RenderWorldMembership>,
    ) -> Option<(Self, bool)> {
        if let Some(layout) = membership {
            return self
                .reconcile_layout(rows, changes, layout)
                .map(|next| (next, false));
        }
        if self.len() != rows.len() {
            return None;
        }
        if changes.is_empty() {
            return Some((self.clone(), true));
        }
        // Validate the complete delta before copying any rows. A layout mismatch
        // takes the full capture path and should only copy each row once.
        let mut same_assets = true;
        for change in changes {
            let index = change.source.index();
            let old = self.get(index)?;
            let new = &rows[index];
            if old.node_handle != change.node || new.node_handle != change.node {
                return None;
            }
            if change.flags.contains(RenderWorldChangeFlags::FIXED_STATE) {
                same_assets &= old.geometry == new.geometry
                    && old.geometry_asset_version == new.geometry_asset_version
                    && old.geometry_asset_identity == new.geometry_asset_identity
                    && old.geometry_has_morph_targets == new.geometry_has_morph_targets
                    && old.material == new.material
                    && old.material_asset_version == new.material_asset_version
                    && old.material_asset_identity == new.material_asset_identity
                    && old.material_version == new.material_version
                    && old.skeleton == new.skeleton;
            }
        }
        let mut next = self.clone();
        let pages = Arc::make_mut(&mut next.0);
        for change in changes {
            let page = change.source.index() / PAGE_ROWS;
            if Arc::ptr_eq(&pages[page], &self.0[page]) {
                let start = page * PAGE_ROWS;
                let length = self.0[page].len();
                pages[page] = freeze_page(&rows[start..start + length]);
            }
        }
        Some((next, same_assets))
    }

    /// Surviving nodes retain their relative order. An untouched page with
    /// the same endpoints and length cannot have lost a member unless it
    /// also gained one. Insertions and row edits therefore identify all
    /// pages needing a copy, including replacements which preserve length.
    fn reconcile_layout(
        &self,
        rows: &[ExtractedRenderItem],
        changes: &[RenderWorldChangedSource],
        layout: &RenderWorldMembership,
    ) -> Option<Self> {
        if !layout.matches_lengths(self.len(), rows.len())
            || !layout
                .removed
                .iter()
                .all(|&(index, node)| self.get(index).is_some_and(|r| r.node_handle == node))
        {
            return None;
        }
        let mut dirty = vec![false; rows.len().div_ceil(PAGE_ROWS)];
        for source in &layout.added {
            rows.get(source.index())?;
            dirty[source.index() / PAGE_ROWS] = true;
        }
        for change in changes {
            let index = change.source.index();
            if rows.get(index)?.node_handle != change.node {
                return None;
            }
            dirty[index / PAGE_ROWS] = true;
        }
        let pages = rows
            .chunks(PAGE_ROWS)
            .enumerate()
            .map(|(index, chunk)| {
                if !dirty[index]
                    && let Some(old) = self.0.get(index)
                    && old.len() == chunk.len()
                    && old[0].node_handle == chunk[0].node_handle
                    && old[old.len() - 1].node_handle == chunk[chunk.len() - 1].node_handle
                {
                    Arc::clone(old)
                } else {
                    freeze_page(chunk)
                }
            })
            .collect();
        Some(Self(pages))
    }

    /// A skipped view only needs to reconcile history on pages changed since it submitted.
    pub(super) fn different_rows<'a>(
        &'a self,
        previous: &'a Self,
    ) -> impl Iterator<Item = usize> + 'a {
        self.0
            .iter()
            .enumerate()
            .filter(|(i, page)| previous.0.get(*i).is_none_or(|old| !Arc::ptr_eq(page, old)))
            .flat_map(|(i, page)| i * PAGE_ROWS..i * PAGE_ROWS + page.len())
    }

    pub(super) fn len(&self) -> usize {
        self.0
            .last()
            .map_or(0, |last| (self.0.len() - 1) * PAGE_ROWS + last.len())
    }

    pub(super) fn get(&self, index: usize) -> Option<&ExtractedRenderItem> {
        self.0.get(index / PAGE_ROWS)?.get(index % PAGE_ROWS)
    }

    #[cfg(test)]
    pub(super) fn shared_row_count(&self, other: &Self) -> usize {
        self.0
            .iter()
            .zip(other.0.iter())
            .filter(|(a, b)| Arc::ptr_eq(a, b))
            .map(|(page, _)| page.len())
            .sum()
    }
}

fn freeze_page(rows: &[ExtractedRenderItem]) -> Page {
    rows.iter()
        .cloned()
        .map(|mut item| {
            // Submission history belongs to the renderer that consumes this row.
            item.prev_world_matrix = item.world_matrix;
            item
        })
        .collect()
}

/// Author extraction writes the dense suffix. A view installs the published pages
/// by reference and appends its procedural terrain to the same index space.
#[derive(Default)]
pub struct RenderRows {
    base: PublishedRows,
    local: Vec<ExtractedRenderItem>,
}

impl From<Vec<ExtractedRenderItem>> for RenderRows {
    fn from(local: Vec<ExtractedRenderItem>) -> Self {
        Self {
            base: Default::default(),
            local,
        }
    }
}

impl RenderRows {
    pub(super) fn published(base: &PublishedRows) -> Self {
        Self {
            base: base.clone(),
            local: Vec::new(),
        }
    }

    pub(crate) fn authored(&self) -> &[ExtractedRenderItem] {
        debug_assert!(self.base.0.is_empty());
        &self.local
    }

    pub(crate) fn authored_mut(&mut self) -> &mut Vec<ExtractedRenderItem> {
        debug_assert!(self.base.0.is_empty());
        &mut self.local
    }

    pub(crate) fn has_published_base(&self) -> bool {
        !self.base.0.is_empty()
    }
    pub fn len(&self) -> usize {
        self.base.len() + self.local.len()
    }
    pub fn is_empty(&self) -> bool {
        self.base.0.is_empty() && self.local.is_empty()
    }
    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &ExtractedRenderItem> + Clone {
        self.base
            .0
            .iter()
            .flat_map(|page| page.iter())
            .chain(self.local.iter())
    }
    pub fn last(&self) -> Option<&ExtractedRenderItem> {
        self.iter().next_back()
    }
    pub fn get(&self, index: usize) -> Option<&ExtractedRenderItem> {
        if index < self.base.len() {
            self.base.get(index)
        } else {
            self.local.get(index - self.base.len())
        }
    }
    pub fn get_mut(&mut self, index: usize) -> Option<&mut ExtractedRenderItem> {
        if index < self.base.len() {
            let page = &mut Arc::make_mut(&mut self.base.0)[index / PAGE_ROWS];
            Arc::make_mut(page).get_mut(index % PAGE_ROWS)
        } else {
            self.local.get_mut(index - self.base.len())
        }
    }
    pub fn push(&mut self, item: ExtractedRenderItem) {
        self.local.push(item);
    }
    pub(crate) fn tail(&mut self) -> &mut Vec<ExtractedRenderItem> {
        &mut self.local
    }
    pub(crate) fn retained_row_capacity(&self) -> usize {
        // Include referenced pages in the dormant-domain budget even when another view shares them.
        self.base.len() + self.local.capacity()
    }
    pub(crate) fn local_capacity(&self) -> usize {
        self.local.capacity()
    }
    #[cfg(feature = "terrain")]
    pub(super) fn suffix(&self, start: usize) -> &[ExtractedRenderItem] {
        &self.local[start - self.base.len()..]
    }
    #[cfg(feature = "terrain")]
    pub(super) fn truncate_suffix(&mut self, len: usize) {
        self.local.truncate(len - self.base.len());
    }
}

impl Extend<ExtractedRenderItem> for RenderRows {
    fn extend<T: IntoIterator<Item = ExtractedRenderItem>>(&mut self, rows: T) {
        self.local.extend(rows);
    }
}
impl std::ops::Index<usize> for RenderRows {
    type Output = ExtractedRenderItem;
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).expect("render row index")
    }
}
impl std::ops::IndexMut<usize> for RenderRows {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        self.get_mut(index).expect("render row index")
    }
}
