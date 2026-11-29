//! Changes to registered asset contents. Each reader has its own cursor.
//! Registrations are weak on the writer so removing a handle ends its notices.

use parking_lot::Mutex;
use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_SOURCE: AtomicU64 = AtomicU64::new(1);
pub const ASSET_CHANGE_HISTORY_LIMIT: usize = 4096;

#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct AssetChangeCursor {
    source: u64,
    revision: u64,
}

/// The storage lock or publication lock serializes changes before they enter this history.
pub struct AssetChangeHistory<K> {
    through: u64,
    keys: VecDeque<K>,
}

impl<K> Default for AssetChangeHistory<K> {
    fn default() -> Self {
        Self {
            through: 0,
            keys: VecDeque::new(),
        }
    }
}

impl<K: Copy> AssetChangeHistory<K> {
    pub fn record(&mut self, revision: u64, key: K) {
        if self.through.checked_add(1) != Some(revision) {
            self.keys.clear();
        }
        if self.keys.len() == ASSET_CHANGE_HISTORY_LIMIT {
            self.keys.pop_front();
        }
        self.keys.push_back(key);
        self.through = revision;
    }

    pub fn changes_since(&self, previous: u64, now: u64, out: &mut Vec<K>) -> Option<u64> {
        out.clear();
        let count = usize::try_from(now.checked_sub(previous)?).ok()?;
        let start = self.keys.len().checked_sub(count)?;
        if self.through != now {
            return None;
        }
        out.extend(self.keys.range(start..).copied());
        Some(now)
    }
}

/// A per-storage, bounded history. Lagging readers can rebuild from current assets.
pub struct AssetPublications<K> {
    source: u64,
    revision: AtomicU64,
    history: Mutex<AssetChangeHistory<K>>,
}

impl<K> Default for AssetPublications<K> {
    fn default() -> Self {
        Self {
            source: NEXT_SOURCE.fetch_add(1, Ordering::Relaxed),
            revision: AtomicU64::new(0),
            history: Mutex::default(),
        }
    }
}

impl<K: Copy> AssetPublications<K> {
    pub fn cursor(&self) -> AssetChangeCursor {
        AssetChangeCursor {
            source: self.source,
            revision: self.revision.load(Ordering::Acquire),
        }
    }

    pub fn record(&self, key: K) {
        let mut history = self.history.lock();
        let revision = history
            .through
            .checked_add(1)
            .expect("asset publication revision exhausted");
        history.record(revision, key);
        self.revision.store(revision, Ordering::Release);
    }

    /// Returns the exact new frontier, or None when a baseline is required.
    pub fn changes_since(
        &self,
        previous: AssetChangeCursor,
        out: &mut Vec<K>,
    ) -> Option<AssetChangeCursor> {
        out.clear();
        let now = self.cursor();
        if previous.source != self.source {
            return None;
        }
        if previous == now {
            return Some(now);
        }
        let history = self.history.lock();
        let revision = history.changes_since(previous.revision, history.through, out)?;
        Some(AssetChangeCursor {
            source: self.source,
            revision,
        })
    }
}

/// Owned by a single live slot, including when one allocation has several handles.
pub struct AssetRegistration<K> {
    changes: Arc<AssetPublications<K>>,
    key: K,
}

impl<K: Copy> AssetRegistration<K> {
    pub fn new(changes: Arc<AssetPublications<K>>, key: K) -> Self {
        Self { changes, key }
    }
    pub fn changed(&self) {
        self.changes.record(self.key);
    }
}
