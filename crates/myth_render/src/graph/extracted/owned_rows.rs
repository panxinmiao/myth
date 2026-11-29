//! Immutable recovery rows for the native render worker. A publication can be
//! installed without intermediate packets or a particular consumer.

use super::{ExtractedRenderItem, RenderWorldChangeFlags, RenderWorldChangedSource};
use std::sync::Arc;

// Fixed-size pages keep dense RenderWorld indices and bound the cost of
// publishing a sparse edit while an earlier packet is still in flight.
const PAGE_ROWS: usize = 64;
type Page = Arc<[ExtractedRenderItem]>;

#[derive(Clone)]
pub(super) struct RecoveryRows(Arc<[Page]>);

impl RecoveryRows {
    pub(super) fn capture(rows: &[ExtractedRenderItem]) -> Self {
        Self(rows.chunks(PAGE_ROWS).map(freeze_page).collect())
    }

    pub(super) fn update(
        &self,
        rows: &[ExtractedRenderItem],
        changes: &[RenderWorldChangedSource],
    ) -> Option<(Self, bool)> {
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

    pub(super) fn len(&self) -> usize {
        self.0
            .last()
            .map_or(0, |last| (self.0.len() - 1) * PAGE_ROWS + last.len())
    }

    pub(super) fn get(&self, index: usize) -> Option<&ExtractedRenderItem> {
        self.0.get(index / PAGE_ROWS)?.get(index % PAGE_ROWS)
    }

    pub(super) fn install_into(&self, destination: &mut Vec<ExtractedRenderItem>) {
        destination.clear();
        destination.reserve(self.len());
        for page in self.0.iter() {
            destination.extend_from_slice(page);
        }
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
