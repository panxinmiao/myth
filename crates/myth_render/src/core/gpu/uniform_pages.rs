//! Stable material-uniform regions sharing physical buffer pages.
//!
//! A live logical uniform keeps its aligned region while content versions
//! advance, preserving the existing queue-ordered uniform-update semantics.
//! Resized/replaced owners append new regions; written ranges are never reused.

use std::sync::{Arc, Weak};

use myth_resources::buffer::{BufferRef, CpuBufferStamp};
use rustc_hash::FxHashMap;

use super::GpuBuffer;

const UNIFORM_PAGE_BYTES: u64 = 1024 * 1024;
const MAX_LIVE_UNIFORM_PAGE_BYTES: u64 = 64 * UNIFORM_PAGE_BYTES;
// Debounce edits before recapturing an eligible private uniform for sharing.
// This bounds repeated full-byte captures during animation while allowing a
// settled owner to rejoin the immutable pool. It does not affect correctness.
const SNAPSHOT_SETTLE_FRAMES: u64 = 8;

struct UniformPage {
    buffer: GpuBuffer,
}

struct SharedUniformRange {
    page: Arc<UniformPage>,
    offset: u64,
}

pub(super) struct MaterialUniformRegion {
    page: Arc<UniformPage>,
    // Immutable ranges are never written again, including after a single
    // remaining logical owner outlives all the others.
    snapshot: Option<Arc<SharedUniformRange>>,
    pub(super) offset: u64,
    pub(super) size: u64,
}

impl MaterialUniformRegion {
    pub(super) fn immutable(&self) -> bool {
        self.snapshot.is_some()
    }

    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.page.buffer.buffer
    }

    pub(super) fn physical_id(&self) -> u64 {
        self.page.buffer.id
    }

    #[cfg(test)]
    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        self.physical_id() == other.physical_id()
            && self.offset == other.offset
            && self.size == other.size
    }
}

struct UniformPageCursor {
    page: Weak<UniformPage>,
    used_bytes: u64,
}

struct UniformEntry {
    region: Weak<MaterialUniformRegion>,
    stamp: CpuBufferStamp,
    // Scheduling belongs to the current logical owner, not its shared GPU lease.
    // u64::MAX leaves immutable and ineligible owners unscheduled.
    promote_after: u64,
}

impl UniformEntry {
    fn promotion_due(&self, frame: u64) -> bool {
        frame >= self.promote_after
    }
}

#[derive(Debug)]
pub(super) struct StaleMaterialUniform;

#[derive(Clone, Copy)]
pub(super) enum UniformUpload<'a> {
    ForwardOnly(&'a [u8]),
    /// A published world owns these primary uniform bytes and can be replayed.
    Replayable(&'a [u8]),
}

#[derive(Default)]
pub(super) struct MaterialUniformPagePool {
    #[cfg(feature = "rdg_bench_support")]
    upload_calls: u64,
    #[cfg(feature = "rdg_bench_support")]
    upload_bytes: u64,
    pages: Vec<UniformPageCursor>,
    entries: FxHashMap<(u64, u64), UniformEntry>,
    snapshots: FxHashMap<Box<[u8]>, Weak<SharedUniformRange>>,
    cold_misses: u32,
    frame: u64,
}

impl MaterialUniformPagePool {
    #[cfg(feature = "rdg_bench_support")]
    pub(super) const fn benchmark_upload_totals(&self) -> (u64, u64) {
        (self.upload_calls, self.upload_bytes)
    }
    #[cfg(feature = "rdg_bench_support")]
    pub(super) fn stats(&self) -> (usize, usize, u64) {
        let regions = self
            .entries
            .values()
            .filter(|entry| entry.region.strong_count() > 0)
            .count();
        let mut pages = 0;
        let mut bytes = 0;
        for page in self.pages.iter().filter_map(|cursor| cursor.page.upgrade()) {
            pages += 1;
            bytes += page.buffer.size;
        }
        (regions, pages, bytes)
    }

    pub(super) fn begin_frame(&mut self, frame: u64) {
        self.frame = frame;
        self.prune_empty();
    }

    fn prune_empty(&mut self) {
        self.pages.retain(|cursor| cursor.page.strong_count() > 0);
        if self.pages.is_empty() {
            self.entries.clear();
            self.snapshots.clear();
            self.cold_misses = 0;
        }
    }

    /// Exact version and allocation validation without cloning WGPU owners.
    pub(super) fn is_exact(
        &self,
        owner: u64,
        stamp: CpuBufferStamp,
        region: &Arc<MaterialUniformRegion>,
        physical_id: u64,
    ) -> bool {
        self.exact_entry(owner, stamp, region, physical_id)
            .is_some()
    }

    /// A capture hint: due private owners must visit their bytes once under the
    /// material publication gate before re-entering the shared binding path.
    pub(super) fn is_settled_exact(
        &self,
        owner: u64,
        stamp: CpuBufferStamp,
        region: &Arc<MaterialUniformRegion>,
        physical_id: u64,
    ) -> bool {
        self.exact_entry(owner, stamp, region, physical_id)
            .is_some_and(|entry| !entry.promotion_due(self.frame))
    }

    fn exact_entry(
        &self,
        owner: u64,
        stamp: CpuBufferStamp,
        region: &Arc<MaterialUniformRegion>,
        physical_id: u64,
    ) -> Option<&UniformEntry> {
        if region.physical_id() != physical_id {
            return None;
        }
        self.entries
            .get(&(owner, stamp.id))
            .filter(|entry| entry.stamp == stamp && entry.region.as_ptr() == Arc::as_ptr(region))
    }

    /// `Ok(None)` retains private-buffer fallback. Published worlds may submit
    /// in either order, so the entry tracks the bytes installed for this draw.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        owner: u64,
        stamp: CpuBufferStamp,
        upload: UniformUpload<'_>,
        share_snapshot: bool,
    ) -> Result<Option<Arc<MaterialUniformRegion>>, StaleMaterialUniform> {
        let bytes = match upload {
            UniformUpload::ForwardOnly(bytes) | UniformUpload::Replayable(bytes) => bytes,
        };
        let allowed = wgpu::BufferUsages::UNIFORM
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let size = stamp.size as u64;
        let alignment = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(4);
        let page_bytes =
            UNIFORM_PAGE_BYTES.min(device.limits().max_buffer_size) / alignment * alignment;
        if size == 0
            || size % 4 != 0
            || size > u64::from(device.limits().max_uniform_buffer_binding_size)
            || bytes.len() != stamp.size
            || !stamp.usage.contains(wgpu::BufferUsages::UNIFORM)
            || !(stamp.usage - allowed).is_empty()
        {
            return Ok(None);
        }
        let Some(allocation_bytes) = size
            .checked_add(alignment - 1)
            .map(|padded| padded / alignment * alignment)
        else {
            return Ok(None);
        };
        if allocation_bytes > page_bytes {
            return Ok(None);
        }
        let key = (owner, stamp.id);
        let promotion_deadline = if share_snapshot {
            self.frame.saturating_add(SNAPSHOT_SETTLE_FRAMES)
        } else {
            u64::MAX
        };
        let mut first_snapshot = share_snapshot;
        if let Some(entry) = self.entries.get_mut(&key)
            && let Some(region) = entry.region.upgrade()
        {
            if entry.stamp.version > stamp.version
                && matches!(upload, UniformUpload::ForwardOnly(_))
            {
                return Err(StaleMaterialUniform);
            }
            let promote = share_snapshot && entry.stamp == stamp && entry.promotion_due(self.frame);
            if entry.stamp == stamp && (!region.immutable() || share_snapshot) && !promote {
                return Ok(Some(region));
            }
            // A logical buffer can change and return to the same bytes between
            // captures. Its resident material still holds this exact lease.
            if share_snapshot
                && region.size == size
                && entry.stamp.usage == stamp.usage
                && let Some(current) = &region.snapshot
                && self
                    .snapshots
                    .get(bytes)
                    .is_some_and(|known| known.as_ptr() == Arc::as_ptr(current))
            {
                entry.stamp = stamp;
                return Ok(Some(region));
            }
            first_snapshot = false;
            // Every actual change can rejoin an immutable value; animation
            // misses update the private slot and postpone its one-time promotion.
            if !region.immutable() && region.size == size && entry.stamp.usage == stamp.usage {
                let existing = share_snapshot
                    .then(|| self.snapshots.get(bytes).and_then(Weak::upgrade))
                    .flatten();
                let snapshot = existing.or_else(|| {
                    if !promote {
                        return None;
                    }
                    // The old lease is no longer current once the new lease is
                    // installed. No future writer can mutate this frozen range.
                    let range = Arc::new(SharedUniformRange {
                        page: region.page.clone(),
                        offset: region.offset,
                    });
                    self.snapshots.insert(bytes.into(), Arc::downgrade(&range));
                    Some(range)
                });
                if let Some(snapshot) = snapshot {
                    let next = Arc::new(MaterialUniformRegion {
                        page: snapshot.page.clone(),
                        offset: snapshot.offset,
                        size,
                        snapshot: Some(snapshot),
                    });
                    entry.stamp = stamp;
                    entry.region = Arc::downgrade(&next);
                    entry.promote_after = u64::MAX;
                    return Ok(Some(next));
                }
                queue.write_buffer(region.buffer(), region.offset, bytes);
                entry.promote_after = promotion_deadline;
                #[cfg(feature = "rdg_bench_support")]
                {
                    self.upload_calls = self.upload_calls.saturating_add(1);
                    self.upload_bytes = self.upload_bytes.saturating_add(bytes.len() as u64);
                }
                entry.stamp = stamp;
                return Ok(Some(region));
            }
        }

        self.prune_empty();
        self.cold_misses += 1;
        if self.cold_misses >= 64 {
            self.entries
                .retain(|_, entry| entry.region.strong_count() > 0);
            self.snapshots
                .retain(|_, snapshot| snapshot.strong_count() > 0);
            self.cold_misses = 0;
        }
        if share_snapshot && let Some(snapshot) = self.snapshots.get(bytes).and_then(Weak::upgrade)
        {
            // Each logical owner gets a distinct lease, so its weak stamp
            // expires even when other owners keep this common allocation alive.
            let region = Arc::new(MaterialUniformRegion {
                page: snapshot.page.clone(),
                offset: snapshot.offset,
                size,
                snapshot: Some(snapshot),
            });
            self.entries.insert(
                key,
                UniformEntry {
                    region: Arc::downgrade(&region),
                    stamp,
                    promote_after: u64::MAX,
                },
            );
            return Ok(Some(region));
        }
        let mut allocation = None;
        for cursor in &mut self.pages {
            let Some(page) = cursor.page.upgrade() else {
                continue;
            };
            if cursor.used_bytes + allocation_bytes <= page.buffer.size {
                let offset = cursor.used_bytes;
                cursor.used_bytes += allocation_bytes;
                allocation = Some((page, offset));
                break;
            }
        }
        let (page, offset) = if let Some(allocation) = allocation {
            allocation
        } else {
            let live_bytes: u64 = self
                .pages
                .iter()
                .filter_map(|cursor| cursor.page.upgrade())
                .map(|page| page.buffer.size)
                .sum();
            if live_bytes.saturating_add(page_bytes) > MAX_LIVE_UNIFORM_PAGE_BYTES {
                return Ok(None);
            }
            let logical =
                BufferRef::new(page_bytes as usize, allowed, Some("Material uniform page"));
            let page = Arc::new(UniformPage {
                buffer: GpuBuffer::with_capacity(
                    device,
                    logical.id(),
                    page_bytes,
                    allowed,
                    Some("Material uniform page"),
                ),
            });
            self.pages.push(UniformPageCursor {
                page: Arc::downgrade(&page),
                used_bytes: allocation_bytes,
            });
            (page, 0)
        };
        queue.write_buffer(&page.buffer.buffer, offset, bytes);
        #[cfg(feature = "rdg_bench_support")]
        {
            self.upload_calls = self.upload_calls.saturating_add(1);
            self.upload_bytes = self.upload_bytes.saturating_add(bytes.len() as u64);
        }
        let snapshot = first_snapshot.then(|| {
            let range = Arc::new(SharedUniformRange {
                page: page.clone(),
                offset,
            });
            self.snapshots.insert(bytes.into(), Arc::downgrade(&range));
            range
        });
        let promote_after = if snapshot.is_some() {
            u64::MAX
        } else {
            promotion_deadline
        };
        let region = Arc::new(MaterialUniformRegion {
            page,
            snapshot,
            offset,
            size,
        });
        self.entries.insert(
            key,
            UniformEntry {
                region: Arc::downgrade(&region),
                stamp,
                promote_after,
            },
        );
        Ok(Some(region))
    }
}
