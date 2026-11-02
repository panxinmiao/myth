//! Immutable, explicitly static vertex uploads sharing physical GPU pages.
//!
//! Draws bind the original stream's exact slice, so every vertex and morph ID
//! remains geometry-local. Pages only append and never resize/recycle regions.

use std::sync::{Arc, Weak};

use myth_resources::buffer::{BufferRef, CpuBufferStamp};
use myth_resources::geometry::Attribute;
use rustc_hash::FxHashMap;

use super::GpuBuffer;

const PAGE_BYTES: u64 = 1024 * 1024;
const MAX_PAGE_BYTES: u64 = 64 * PAGE_BYTES;

struct VertexPage {
    buffer: GpuBuffer,
}

pub(super) struct VertexPageRegion {
    page: Arc<VertexPage>,
    pub(super) offset: u64,
    pub(super) size: u64,
    stamp: CpuBufferStamp,
    source: Weak<Vec<u8>>,
}

impl VertexPageRegion {
    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.page.buffer.buffer
    }

    pub(super) fn physical_id(&self) -> u64 {
        self.page.buffer.id
    }

    pub(super) fn cpu_id(&self) -> u64 {
        self.stamp.id
    }

    pub(super) fn matches(&self, attribute: &Attribute) -> bool {
        self.stamp == stamp(&attribute.buffer)
            && self.source.upgrade().is_some_and(|old| {
                attribute
                    .data
                    .as_ref()
                    .is_some_and(|data| Arc::ptr_eq(&old, data))
            })
    }

    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        self.physical_id() == other.physical_id()
            && self.offset == other.offset
            && self.size == other.size
    }
}

struct Cursor {
    page: Weak<VertexPage>,
    used: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PayloadKey {
    stamp: CpuBufferStamp,
    source: usize,
}

#[derive(Default)]
pub(super) struct VertexPagePool {
    pages: Vec<Cursor>,
    payloads: FxHashMap<PayloadKey, Weak<VertexPageRegion>>,
    misses: u32,
}

impl VertexPagePool {
    pub(super) fn prune_empty(&mut self) {
        self.pages.retain(|p| p.page.strong_count() > 0);
        if self.pages.is_empty() {
            self.payloads.clear();
            self.misses = 0;
        }
    }

    pub(super) fn allocate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        attribute: &Attribute,
    ) -> Option<Arc<VertexPageRegion>> {
        let allowed = wgpu::BufferUsages::VERTEX
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let source = attribute.data.as_ref()?;
        let size = u64::try_from(attribute.buffer.size).ok()?;
        let page_size = PAGE_BYTES.min(device.limits().max_buffer_size) & !3;
        // Other usages may have independent GPU writers/readers. Incomplete,
        // oversized or unaligned payloads retain the original upload path.
        if size == 0
            || size > page_size
            || size % 4 != 0
            || source.len() != attribute.buffer.size
            || !attribute.buffer.usage.contains(wgpu::BufferUsages::VERTEX)
            || !(attribute.buffer.usage - allowed).is_empty()
        {
            return None;
        }
        let key = PayloadKey {
            stamp: stamp(&attribute.buffer),
            source: Arc::as_ptr(source) as usize,
        };
        if let Some(region) = self.payloads.get(&key).and_then(Weak::upgrade)
            && region.matches(attribute)
        {
            return Some(region);
        }
        self.misses += 1;
        if self.misses >= 64 {
            self.payloads.retain(|_, r| r.strong_count() > 0);
            self.misses = 0;
        }
        self.prune_empty();
        let mut selected = None;
        for cursor in &mut self.pages {
            let Some(page) = cursor.page.upgrade() else {
                continue;
            };
            if cursor.used.checked_add(size)? <= page.buffer.size {
                let offset = cursor.used;
                cursor.used += size;
                selected = Some((page, offset));
                break;
            }
        }
        let (page, offset) = if let Some(selected) = selected {
            selected
        } else {
            let live: u64 = self
                .pages
                .iter()
                .filter_map(|p| p.page.upgrade())
                .map(|p| p.buffer.size)
                .sum();
            if live.checked_add(page_size)? > MAX_PAGE_BYTES {
                return None;
            }
            let logical = BufferRef::new(page_size as usize, allowed, Some("Static vertex page"));
            let page = Arc::new(VertexPage {
                buffer: GpuBuffer::with_capacity(
                    device,
                    logical.id(),
                    page_size,
                    allowed,
                    Some("Static vertex page"),
                ),
            });
            self.pages.push(Cursor {
                page: Arc::downgrade(&page),
                used: size,
            });
            (page, 0)
        };
        queue.write_buffer(&page.buffer.buffer, offset, source);
        let region = Arc::new(VertexPageRegion {
            page,
            offset,
            size,
            stamp: key.stamp,
            source: Arc::downgrade(source),
        });
        self.payloads.insert(key, Arc::downgrade(&region));
        Some(region)
    }

    #[cfg(feature = "rdg_bench_support")]
    pub(super) fn stats(&self) -> (usize, usize, u64) {
        let regions = self
            .payloads
            .values()
            .filter(|r| r.strong_count() > 0)
            .count();
        let pages: Vec<_> = self.pages.iter().filter_map(|p| p.page.upgrade()).collect();
        (
            regions,
            pages.len(),
            pages.iter().map(|p| p.buffer.size).sum(),
        )
    }
}

fn stamp(buffer: &BufferRef) -> CpuBufferStamp {
    CpuBufferStamp {
        id: buffer.id(),
        usage: buffer.usage,
        size: buffer.size,
        version: buffer.version,
    }
}
