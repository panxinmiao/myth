use std::sync::Arc;

use myth_assets::storage::AssetStorage;
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;

use super::{Selection, stamp};

/// A view owns its selected registrations. Source-row requirements and storage
/// edits determine when a registration needs reading or certifying again.
pub(super) struct Registrations<H: Key, T> {
    pub(super) entries: Arc<Selection<H, T>>,
    extra: FxHashMap<H, (u32, u64)>,
    epoch: Option<u64>,
    shape: Option<u64>,
}

impl<H: Key, T> Default for Registrations<H, T> {
    fn default() -> Self {
        Self {
            entries: Arc::default(),
            extra: FxHashMap::default(),
            epoch: None,
            shape: None,
        }
    }
}

impl<H: Key, T> Registrations<H, T> {
    /// Extras can change independently of the ordinary row table. Only
    /// handles entering or leaving their union affect the frozen selection.
    pub(super) fn select<V>(
        &mut self,
        storage: &AssetStorage<H, T>,
        shape: Option<u64>,
        base: &FxHashMap<H, V>,
        extras: impl Iterator<Item = (H, (u32, u64))>,
        expected_stamp: impl Fn(&V) -> (u32, u64),
        certify: impl Fn(&T) -> Result<(), String>,
        changed_error: &'static str,
    ) -> Result<(Vec<H>, Vec<H>), String> {
        let mut extra = FxHashMap::default();
        for (handle, expected) in extras {
            let previous = base
                .get(&handle)
                .map(&expected_stamp)
                .or_else(|| extra.insert(handle, expected));
            if previous.is_some_and(|previous| previous != expected) {
                return Err(changed_error.into());
            }
        }
        let expected = |h: &H| {
            base.get(h)
                .map(&expected_stamp)
                .or_else(|| extra.get(h).copied())
        };
        let mut changed = Vec::new();
        let through = self
            .epoch
            .and_then(|previous| storage.changes_since(previous, &mut changed));
        let epoch = through.unwrap_or_else(|| storage.global_version());
        let rescan = through.is_none();
        let new_shape = shape.is_none() || self.shape != shape;
        let mut read = FxHashSet::default();
        read.extend(changed.into_iter().filter(|h| expected(h).is_some()));
        let needs_read =
            |handle: &H, wanted| rescan || self.entries.get(handle).and_then(stamp) != Some(wanted);
        if new_shape || rescan {
            read.extend(
                base.iter()
                    .filter_map(|(h, v)| needs_read(h, expected_stamp(v)).then_some(*h)),
            );
        }
        read.extend(
            extra
                .iter()
                .filter_map(|(h, &v)| needs_read(h, v).then_some(*h)),
        );

        let removed: Vec<_> = if new_shape {
            self.entries
                .keys()
                .filter(|h| expected(h).is_none())
                .copied()
                .collect()
        } else {
            self.extra
                .keys()
                .filter(|h| !extra.contains_key(h))
                .copied()
                .collect()
        };
        let handles: Vec<_> = read.into_iter().collect();
        let mut snapshots = Vec::new();
        storage.snapshot_batched(&handles, &mut snapshots);
        // Validate the complete edit before advancing the cursor. Failed
        // captures can retry and older packets keep their original Arcs.
        for snapshot in &snapshots {
            let handle = snapshot.handle();
            let loaded = snapshot.loaded().ok_or(changed_error)?;
            if Some((loaded.version(), loaded.identity())) != expected(&handle) {
                return Err(changed_error.into());
            }
            if self.entries.get(&handle).and_then(stamp) != stamp(snapshot) {
                certify(loaded.asset())?;
            }
        }
        for handle in &removed {
            Arc::make_mut(&mut self.entries).remove(handle);
        }
        for snapshot in snapshots {
            let handle = snapshot.handle();
            if self.entries.get(&handle).and_then(stamp) != stamp(&snapshot) {
                Arc::make_mut(&mut self.entries).insert(handle, snapshot);
            }
        }
        self.extra = extra;
        self.epoch = Some(epoch);
        self.shape = shape;
        Ok((handles, removed))
    }

    pub(super) fn extra_handles(&self) -> impl Iterator<Item = H> + '_ {
        self.extra.keys().copied()
    }
}
