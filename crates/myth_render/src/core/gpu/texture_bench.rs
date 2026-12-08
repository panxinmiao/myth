//! Scoped fixed-width observations; absent from production builds.
use crate::graph::core::RdgAssetTextureSnapshot;
use std::cell::Cell;
use web_time::Instant;

thread_local! {
    static ACTIVE: Cell<Option<RdgAssetTextureSnapshot>> = const { Cell::new(None) };
}

pub(crate) struct AssetTextureBenchScope {
    previous: Option<RdgAssetTextureSnapshot>,
    finished: bool,
}
impl AssetTextureBenchScope {
    pub(crate) fn begin() -> Self {
        Self {
            previous: ACTIVE.with(|slot| slot.replace(Some(RdgAssetTextureSnapshot::default()))),
            finished: false,
        }
    }
    pub(crate) fn finish(mut self) -> RdgAssetTextureSnapshot {
        let observed = ACTIVE
            .with(|slot| slot.replace(self.previous.take()))
            .unwrap_or_default();
        self.finished = true;
        observed
    }
}
impl Drop for AssetTextureBenchScope {
    fn drop(&mut self) {
        if !self.finished {
            ACTIVE.with(|slot| slot.set(self.previous.take()));
        }
    }
}
pub(crate) fn asset_texture_bench_start() -> Option<Instant> {
    ACTIVE.with(|slot| slot.get().is_some().then(Instant::now))
}
pub(crate) fn asset_texture_bench_elapsed(started: Option<Instant>) -> u64 {
    started.map_or(0, |start| {
        start.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
    })
}
pub(crate) fn asset_texture_bench_record(update: impl FnOnce(&mut RdgAssetTextureSnapshot)) {
    ACTIVE.with(|slot| {
        if let Some(mut snapshot) = slot.get() {
            update(&mut snapshot);
            slot.set(Some(snapshot));
        }
    });
}
pub(crate) fn asset_texture_bench_merge(value: RdgAssetTextureSnapshot) {
    asset_texture_bench_record(|total| {
        macro_rules! add { ($($name:ident),* $(,)?) => { $(total.$name = total.$name.saturating_add(value.$name);)* }; }
        add!(
            resident_logical_imports,
            candidate_logical_imports,
            generic_logical_imports,
            unavailable_logical_imports,
            physical_new_allocations,
            physical_refreshes,
            create_texture_calls,
            create_view_calls,
            write_texture_calls,
            upload_bytes,
            selection_ns,
            postflight_ns,
            materialize_ns,
            publish_ns,
            layout_ns,
            data_access_wait_ns,
            create_texture_ns,
            create_view_ns,
            write_texture_ns
        );
    });
}
