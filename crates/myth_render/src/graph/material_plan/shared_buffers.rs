//! Attempt-local conflict detection; no GPU operation or payload copy.

use myth_resources::SharedBufferSnapshot;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Default)]
pub(super) struct SharedBufferBatch {
    entries: FxHashMap<u64, Entry>,
    rejected: FxHashSet<usize>,
}

struct Entry {
    snapshot: SharedBufferSnapshot,
    users: Vec<usize>,
    conflicted: bool,
}

impl SharedBufferBatch {
    pub(super) fn observe(&mut self, snapshot: &SharedBufferSnapshot, material: usize) {
        let entry = self
            .entries
            .entry(snapshot.buffer().id)
            .or_insert_with(|| Entry {
                snapshot: snapshot.clone(),
                users: Vec::new(),
                conflicted: false,
            });
        if !entry.snapshot.same_snapshot(snapshot) {
            entry.conflicted = true;
            self.rejected.extend(entry.users.iter().copied());
        }
        if entry.conflicted {
            self.rejected.insert(material);
        }
        if entry.users.last().copied() != Some(material) {
            entry.users.push(material);
        }
    }

    pub(super) fn rejects(&self, material: usize) -> bool {
        self.rejected.contains(&material)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_resources::SharedBuffer;
    use std::sync::Arc;

    #[test]
    fn same_generation_deduplicates_without_copy_and_conflict_rejects_all_users() {
        let owner = SharedBuffer::new(Arc::new(vec![1u32; 4]), None);
        let a = owner.snapshot();
        let mut batch = SharedBufferBatch::default();
        batch.observe(&a, 0);
        batch.observe(&a.clone(), 1);
        assert_eq!(batch.entries.len(), 1);
        assert_eq!(
            batch.entries[&a.buffer().id].snapshot.bytes().as_ptr(),
            a.bytes().as_ptr()
        );
        assert!(!batch.rejects(0));
        owner.publish(Arc::new(vec![2u32; 8]));
        batch.observe(&owner.snapshot(), 2);
        for user in 0..3 {
            assert!(batch.rejects(user));
        }
        // Even an old snapshot encountered after the conflict stays rejected.
        batch.observe(&a, 3);
        assert!(batch.rejects(3));
        let other = SharedBuffer::new(Arc::new(vec![3u32; 4]), None);
        batch.observe(&other.snapshot(), 4);
        assert!(!batch.rejects(4));
    }
}
