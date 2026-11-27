//! Immutable recovery rows for the native render worker. A publication can be
//! installed without intermediate packets or a particular consumer.

use super::{ExtractedRenderItem, OwnedRenderScenePublication, RenderWorldChangedSource};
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
    ) -> Option<Self> {
        if self.len() != rows.len() {
            return None;
        }
        if changes.is_empty() {
            return Some(self.clone());
        }
        // Validate the complete delta before copying any rows. A layout mismatch
        // takes the full capture path and should only copy each row once.
        for change in changes {
            let index = change.source.index();
            if self.get(index)?.node_handle != change.node || rows[index].node_handle != change.node
            {
                return None;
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
        Some(next)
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

pub(super) enum OwnedRows {
    Direct(Vec<ExtractedRenderItem>),
    Retained(OwnedRenderScenePublication),
}

impl OwnedRows {
    pub(super) fn publication(&self) -> Option<&OwnedRenderScenePublication> {
        match self {
            Self::Direct(_) => None,
            Self::Retained(publication) => Some(publication),
        }
    }

    pub(super) fn install_into(self, destination: &mut Vec<ExtractedRenderItem>) {
        match self {
            Self::Direct(rows) => *destination = rows,
            Self::Retained(publication) => {
                let rows = publication.rows;
                destination.clear();
                destination.reserve(rows.len());
                for page in rows.0.iter() {
                    destination.extend_from_slice(page);
                }
            }
        }
    }
}
