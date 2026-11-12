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

struct UniformPage {
    buffer: GpuBuffer,
}

pub(super) struct MaterialUniformRegion {
    page: Arc<UniformPage>,
    owner: u64,
    logical_id: u64,
    usage: wgpu::BufferUsages,
    pub(super) offset: u64,
    pub(super) size: u64,
}

impl MaterialUniformRegion {
    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.page.buffer.buffer
    }

    pub(super) fn physical_id(&self) -> u64 {
        self.page.buffer.id
    }

    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        self.physical_id() == other.physical_id()
            && self.offset == other.offset
            && self.size == other.size
    }

    fn matches_shape(&self, owner: u64, stamp: CpuBufferStamp) -> bool {
        self.owner == owner
            && self.logical_id == stamp.id
            && self.usage == stamp.usage
            && self.size == stamp.size as u64
    }
}

struct UniformPageCursor {
    page: Weak<UniformPage>,
    used_bytes: u64,
}

struct UniformEntry {
    region: Weak<MaterialUniformRegion>,
    stamp: CpuBufferStamp,
}

#[derive(Debug)]
pub(super) struct StaleMaterialUniform;

#[derive(Default)]
pub(super) struct MaterialUniformPagePool {
    #[cfg(feature = "rdg_bench_support")]
    upload_calls: u64,
    #[cfg(feature = "rdg_bench_support")]
    upload_bytes: u64,
    pages: Vec<UniformPageCursor>,
    entries: FxHashMap<(u64, u64), UniformEntry>,
    cold_misses: u32,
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

    pub(super) fn prune_empty(&mut self) {
        self.pages.retain(|cursor| cursor.page.strong_count() > 0);
        if self.pages.is_empty() {
            self.entries.clear();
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
        region.matches_shape(owner, stamp)
            && region.physical_id() == physical_id
            && self.entries.get(&(owner, stamp.id)).is_some_and(|entry| {
                entry.stamp == stamp && entry.region.as_ptr() == Arc::as_ptr(region)
            })
    }

    /// `Ok(None)` retains private-buffer fallback. A stale frozen version must
    /// fail closed instead of overwriting a newer resident uniform generation.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        owner: u64,
        stamp: CpuBufferStamp,
        bytes: &[u8],
    ) -> Result<Option<Arc<MaterialUniformRegion>>, StaleMaterialUniform> {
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
        if let Some(entry) = self.entries.get_mut(&key)
            && let Some(region) = entry.region.upgrade()
        {
            if entry.stamp.version > stamp.version {
                return Err(StaleMaterialUniform);
            }
            if region.matches_shape(owner, stamp) {
                if entry.stamp != stamp {
                    queue.write_buffer(region.buffer(), region.offset, bytes);
                    #[cfg(feature = "rdg_bench_support")]
                    {
                        self.upload_calls = self.upload_calls.saturating_add(1);
                        self.upload_bytes = self.upload_bytes.saturating_add(bytes.len() as u64);
                    }
                    entry.stamp = stamp;
                }
                return Ok(Some(region));
            }
        }

        self.prune_empty();
        self.cold_misses += 1;
        if self.cold_misses >= 64 {
            self.entries
                .retain(|_, entry| entry.region.strong_count() > 0);
            self.cold_misses = 0;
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
        let region = Arc::new(MaterialUniformRegion {
            page,
            owner,
            logical_id: stamp.id,
            usage: stamp.usage,
            offset,
            size,
        });
        self.entries.insert(
            key,
            UniformEntry {
                region: Arc::downgrade(&region),
                stamp,
            },
        );
        Ok(Some(region))
    }
}
