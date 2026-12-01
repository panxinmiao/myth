//! Bounded node-visibility changes, independent of render acknowledgements.
use std::collections::{VecDeque, vec_deque};

use myth_core::NodeHandle;

use crate::mutation::SceneStorageStamp;

const RETAINED_EVENTS: usize = 8192;

/// Opaque scene and raw-node-storage frontier. Capturing one does not validate
/// a consumer's derived state; retain it only after that state was checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeVisibilityCursor {
    scene_id: u32,
    sequence: u64,
    nodes: SceneStorageStamp,
}

/// Read-only changes through `cursor`. Consumers have independent cursors;
/// querying never acknowledges or drains events for another consumer.
#[derive(Clone, Debug)]
pub struct NodeVisibilityChanges<'a> {
    pub cursor: NodeVisibilityCursor,
    /// History expired, the cursor is foreign/future, or raw node storage
    /// changed. The consumer must validate all of its dependent live nodes.
    pub full_scan_needed: bool,
    events: vec_deque::Iter<'a, NodeHandle>,
}

impl NodeVisibilityChanges<'_> {
    /// Potentially changed nodes in event order, including repeated handles.
    /// Empty on a required full scan. Later scene writes require another query.
    #[inline]
    #[must_use = "iterating is required to read the changed node handles"]
    pub fn changed_nodes(&self) -> impl ExactSizeIterator<Item = NodeHandle> + '_ {
        self.events.clone().copied()
    }
}

#[derive(Debug, Default)]
pub(crate) struct NodeVisibilityJournal {
    sequence: u64,
    events: VecDeque<NodeHandle>,
}

impl NodeVisibilityJournal {
    #[inline]
    pub(crate) fn record(&mut self, node: NodeHandle) {
        self.sequence = self
            .sequence
            .checked_add(1)
            .expect("Node visibility sequence exhausted");
        if self.events.len() == RETAINED_EVENTS {
            self.events.pop_front();
        }
        self.events.push_back(node);
    }

    #[inline]
    pub(crate) fn cursor(&self, scene_id: u32, nodes: SceneStorageStamp) -> NodeVisibilityCursor {
        NodeVisibilityCursor {
            scene_id,
            sequence: self.sequence,
            nodes,
        }
    }

    pub(crate) fn changes_since(
        &self,
        scene_id: u32,
        nodes: SceneStorageStamp,
        previous: NodeVisibilityCursor,
    ) -> NodeVisibilityChanges<'_> {
        let cursor = self.cursor(scene_id, nodes);
        // Events are gap-free: retained positions represent
        // (sequence - len, sequence], even when the deque wraps.
        let covered_after = self.sequence - self.events.len() as u64;
        let full_scan_needed = previous.scene_id != scene_id
            || previous.nodes != nodes
            || previous.sequence < covered_after
            || previous.sequence > self.sequence;
        let start = if full_scan_needed {
            self.events.len()
        } else {
            (previous.sequence - covered_after) as usize
        };
        NodeVisibilityChanges {
            cursor,
            full_scan_needed,
            // VecDeque::range starts at this logical position without
            // traversing old events, so consumption costs only new events.
            events: self.events.range(start..),
        }
    }
}
