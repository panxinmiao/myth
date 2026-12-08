//! Immutable, owned payload snapshots for storage buffers shared by materials.
//!
//! Publish once before drawing a frame, then give every material the same
//! snapshot (or the same owner's current snapshot). Payloads are `Arc<Vec<Pod>>`:
//! capture borrows their bytes and clones only the Arc, never the payload.

use std::{fmt, sync::Arc};

use bytemuck::Pod;
use parking_lot::RwLock;

use crate::buffer::{BufferRef, GpuData};

/// One immutable resource generation. Clones retain the exact payload and id.
#[derive(Clone)]
pub struct SharedBufferSnapshot {
    buffer: BufferRef,
    payload: Arc<dyn GpuData + Send + Sync>,
}

impl fmt::Debug for SharedBufferSnapshot {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SharedBufferSnapshot")
            .field("buffer", &self.buffer)
            .finish_non_exhaustive()
    }
}

impl SharedBufferSnapshot {
    /// Stable logical id plus the frozen generation's usage, version and size.
    #[must_use]
    pub const fn buffer(&self) -> &BufferRef {
        &self.buffer
    }

    /// Borrows immutable owned bytes. No lock or payload copy is required.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        self.payload.as_bytes()
    }

    /// Exact snapshot identity, including the immutable payload owner.
    #[must_use]
    pub fn same_snapshot(&self, other: &Self) -> bool {
        self.buffer.id == other.buffer.id
            && self.buffer.version == other.buffer.version
            && self.buffer.size == other.buffer.size
            && self.buffer.usage == other.buffer.usage
            && Arc::ptr_eq(&self.payload, &other.payload)
    }
}

/// A stable storage-buffer identity with explicit immutable publication.
///
/// Clones share one owner. Publishing swaps an owned
/// POD vector and advances its generation, leaving older snapshots untouched.
/// A live material plan rejects conflicting snapshots of one id and stale GPU
/// generations. Publish before preparing materials; do not mix old/new snapshots
/// of this owner within one frame. Every material using this resource must use
/// `ResourceBuilder::add_shared_storage_buffer`, not a raw `BufferRef` alias.
#[derive(Clone, Debug)]
pub struct SharedBuffer {
    current: Arc<RwLock<SharedBufferSnapshot>>,
}

impl SharedBuffer {
    /// Creates a unique identity. Storage uploads require nonempty, four-byte
    /// aligned payloads; shader-specific element layout is the caller's contract.
    #[must_use]
    pub fn new<T: Pod + Send + Sync + 'static>(payload: Arc<Vec<T>>, label: Option<&str>) -> Self {
        let size = payload.byte_size();
        validate_size(size);
        Self {
            current: Arc::new(RwLock::new(SharedBufferSnapshot {
                buffer: BufferRef::new(
                    size,
                    wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    label,
                ),
                payload,
            })),
        }
    }

    /// Captures a coherent immutable generation; this clones only an Arc and
    /// small metadata, not the vector or its bytes.
    #[must_use]
    pub fn snapshot(&self) -> SharedBufferSnapshot {
        self.current.read().clone()
    }

    /// Publishes a new immutable payload, including capacity/length changes.
    /// GPU materialization and bind-group invalidation remain renderer-owned.
    pub fn publish<T: Pod + Send + Sync + 'static>(&self, payload: Arc<Vec<T>>) {
        let size = payload.byte_size();
        validate_size(size);
        let mut current = self.current.write();
        let mut buffer = current.buffer.clone();
        buffer.version = buffer
            .version
            .checked_add(1)
            .expect("shared buffer version exhausted");
        buffer.size = size;
        *current = SharedBufferSnapshot { buffer, payload };
    }
}

fn validate_size(size: usize) {
    assert!(
        size != 0 && size.is_multiple_of(4),
        "shared storage payload must be nonempty and four-byte aligned"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshots_share_payload_and_preserve_old_generation_across_resize() {
        let red = Arc::new(vec![[1.0f32, 0.0, 0.0, 1.0]]);
        let source = SharedBuffer::new(red.clone(), Some("shared test"));
        let a = source.snapshot();
        let b = source.snapshot();
        assert!(a.same_snapshot(&b));
        assert_eq!(a.bytes().as_ptr(), red.as_ptr().cast::<u8>());
        let green = Arc::new(vec![[0.0f32, 1.0, 0.0, 1.0]; 2048]);
        source.publish(green.clone());
        let c = source.snapshot();
        assert_eq!(a.buffer().id, c.buffer().id);
        assert_eq!(c.buffer().version, a.buffer().version + 1);
        assert_eq!(c.bytes().as_ptr(), green.as_ptr().cast::<u8>());
        assert_eq!(a.bytes().len(), 16);
        assert_eq!(c.buffer().size, 32768);
        assert!(!a.same_snapshot(&c));
        assert_eq!(
            a.bytes(),
            bytemuck::cast_slice::<[f32; 4], u8>(red.as_slice())
        );
    }

    #[test]
    fn distinct_owners_never_alias_even_when_payload_is_shared() {
        let data = Arc::new(vec![0u32; 4]);
        let a = SharedBuffer::new(data.clone(), None).snapshot();
        let b = SharedBuffer::new(data, None).snapshot();
        assert_ne!(a.buffer().id, b.buffer().id);
        assert!(!a.same_snapshot(&b));
    }
}
