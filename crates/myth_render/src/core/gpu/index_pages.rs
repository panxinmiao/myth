//! Immutable index regions sharing a bounded set of physical buffers.
//!
//! Pages never resize or recycle a written region. Geometry cache entries own
//! the page leases; cursors are weak so retiring the final geometry releases
//! a page without destroying buffers retained by an in-flight graph attempt.

use std::borrow::Cow;
use std::sync::{Arc, Weak};

use myth_resources::buffer::{BufferRef, CpuBufferStamp};
use myth_resources::geometry::IndexAttribute;
use rustc_hash::FxHashMap;

use super::GpuBuffer;

const INDEX_PAGE_BYTES: u64 = 1024 * 1024;
const MAX_LIVE_INDEX_PAGE_BYTES: u64 = 64 * INDEX_PAGE_BYTES;

struct IndexPage {
    buffer: GpuBuffer,
    format: wgpu::IndexFormat,
}

#[derive(Clone)]
pub(super) struct IndexPageRegion {
    page: Arc<IndexPage>,
    pub(super) first_index: u32,
    #[cfg(feature = "terrain")]
    pub(super) allocation_bytes: u64,
    stamp: CpuBufferStamp,
    count: u32,
    source: Weak<Vec<u8>>,
}

impl IndexPageRegion {
    /// The standalone fallback for an immutable index payload outside the
    /// page pool's supported sizes, usages or budget.
    fn dedicated(device: &wgpu::Device, indices: &IndexAttribute) -> Option<Arc<Self>> {
        let source = indices.data.as_ref()?;
        let len = (indices.count as usize).checked_mul(indices.format.byte_size())?;
        let data = source.get(..len)?;
        if data.is_empty() || data.len() as u64 > device.limits().max_buffer_size {
            return None;
        }
        let buffer = GpuBuffer::new(
            device,
            indices.buffer.id(),
            data,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_SRC,
            Some("Extracted index stream"),
        );
        Some(Arc::new(Self {
            #[cfg(feature = "terrain")]
            allocation_bytes: buffer.buffer.size(),
            page: Arc::new(IndexPage {
                buffer,
                format: indices.format,
            }),
            first_index: 0,
            stamp: index_stamp(indices),
            count: indices.count,
            source: Arc::downgrade(source),
        }))
    }

    pub(super) fn buffer(&self) -> &wgpu::Buffer {
        &self.page.buffer.buffer
    }

    pub(super) fn physical_id(&self) -> u64 {
        self.page.buffer.id
    }

    pub(super) fn matches(&self, indices: &IndexAttribute) -> bool {
        self.stamp == index_stamp(indices)
            && self.count == indices.count
            && self.page.format == indices.format
            && self.source.upgrade().is_some_and(|old| {
                indices
                    .data
                    .as_ref()
                    .is_some_and(|data| Arc::ptr_eq(&old, data))
            })
    }

    pub(super) fn same_allocation(&self, other: &Self) -> bool {
        self.physical_id() == other.physical_id() && self.first_index == other.first_index
    }
}

struct IndexPageCursor {
    page: Weak<IndexPage>,
    used_bytes: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct IndexPayloadKey {
    stamp: CpuBufferStamp,
    format: wgpu::IndexFormat,
    count: u32,
    source_identity: usize,
}

#[derive(Default)]
pub(super) struct IndexPagePool {
    pages: Vec<IndexPageCursor>,
    payloads: FxHashMap<IndexPayloadKey, Weak<IndexPageRegion>>,
    cold_misses: u32,
}

impl IndexPagePool {
    pub(super) fn prune_empty(&mut self) {
        self.pages.retain(|cursor| cursor.page.strong_count() > 0);
        if self.pages.is_empty() {
            self.payloads.clear();
            self.cold_misses = 0;
        }
    }

    /// Upload one exact CPU payload without changing its index values.
    /// Live inputs outside the page budget use their author-addressed buffer.
    /// Extracted inputs get immutable standalone storage in that case.
    pub(super) fn allocate(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        indices: &IndexAttribute,
        extracted: bool,
    ) -> Option<Arc<IndexPageRegion>> {
        let region = self.share(device, queue, indices);
        if extracted && region.is_none() {
            IndexPageRegion::dedicated(device, indices)
        } else {
            region
        }
    }

    fn share(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        indices: &IndexAttribute,
    ) -> Option<Arc<IndexPageRegion>> {
        let allowed =
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        if indices.count == 0
            || !indices.buffer.usage.contains(wgpu::BufferUsages::INDEX)
            || !(indices.buffer.usage - allowed).is_empty()
        {
            return None;
        }
        let source = indices.data.as_ref()?;
        let index_bytes = match indices.format {
            wgpu::IndexFormat::Uint16 => 2u64,
            wgpu::IndexFormat::Uint32 => 4u64,
        };
        let source_bytes = u64::from(indices.count).checked_mul(index_bytes)?;
        let allocation_bytes = source_bytes.checked_add(3)? & !3;
        let page_bytes = INDEX_PAGE_BYTES.min(device.limits().max_buffer_size) & !3;
        if allocation_bytes > page_bytes
            || usize::try_from(source_bytes).ok()? > source.len()
            || source_bytes > indices.buffer.size as u64
        {
            return None;
        }
        let key = IndexPayloadKey {
            stamp: index_stamp(indices),
            format: indices.format,
            count: indices.count,
            source_identity: Arc::as_ptr(source) as usize,
        };
        if let Some(region) = self.payloads.get(&key).and_then(Weak::upgrade)
            && region.matches(indices)
        {
            return Some(region);
        }
        // Weak payload entries cannot extend geometry/CPU-data lifetimes.
        // Reclaim their metadata on bounded cold misses, never by scanning the
        // geometry domain every rendered frame. A live region retains the
        // source Weak control block, preventing Arc-address reuse/ABA.
        self.cold_misses += 1;
        if self.cold_misses >= 64 {
            self.payloads.retain(|_, region| region.strong_count() > 0);
            self.cold_misses = 0;
        }
        let bytes = &source[..source_bytes as usize];
        let upload: Cow<'_, [u8]> = if source_bytes == allocation_bytes {
            Cow::Borrowed(bytes)
        } else {
            let mut padded = Vec::with_capacity(allocation_bytes as usize);
            padded.extend_from_slice(bytes);
            padded.resize(allocation_bytes as usize, 0);
            Cow::Owned(padded)
        };

        self.prune_empty();
        for cursor in &mut self.pages {
            let Some(page) = cursor.page.upgrade() else {
                continue;
            };
            if page.format != indices.format
                || cursor.used_bytes.checked_add(allocation_bytes)? > page.buffer.size
            {
                continue;
            }
            let first_index = u32::try_from(cursor.used_bytes / index_bytes).ok()?;
            queue.write_buffer(&page.buffer.buffer, cursor.used_bytes, &upload);
            cursor.used_bytes += allocation_bytes;
            let region = Arc::new(IndexPageRegion {
                page,
                first_index,
                #[cfg(feature = "terrain")]
                allocation_bytes,
                stamp: index_stamp(indices),
                count: indices.count,
                source: Arc::downgrade(source),
            });
            self.payloads.insert(key, Arc::downgrade(&region));
            return Some(region);
        }

        let live_bytes: u64 = self
            .pages
            .iter()
            .filter_map(|cursor| cursor.page.upgrade())
            .map(|page| page.buffer.size)
            .sum();
        if live_bytes.checked_add(page_bytes)? > MAX_LIVE_INDEX_PAGE_BYTES {
            return None;
        }
        let usage =
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let logical = BufferRef::new(
            page_bytes as usize,
            usage,
            Some("Shared geometry index page"),
        );
        let page = Arc::new(IndexPage {
            buffer: GpuBuffer::with_capacity(
                device,
                logical.id(),
                page_bytes,
                usage,
                Some("Shared geometry index page"),
            ),
            format: indices.format,
        });
        queue.write_buffer(&page.buffer.buffer, 0, &upload);
        self.pages.push(IndexPageCursor {
            page: Arc::downgrade(&page),
            used_bytes: allocation_bytes,
        });
        let region = Arc::new(IndexPageRegion {
            page,
            first_index: 0,
            #[cfg(feature = "terrain")]
            allocation_bytes,
            stamp: index_stamp(indices),
            count: indices.count,
            source: Arc::downgrade(source),
        });
        self.payloads.insert(key, Arc::downgrade(&region));
        Some(region)
    }
}

fn index_stamp(indices: &IndexAttribute) -> CpuBufferStamp {
    CpuBufferStamp {
        id: indices.buffer.id(),
        usage: indices.buffer.usage,
        size: indices.buffer.size,
        version: indices.buffer.version,
    }
}
