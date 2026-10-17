//! Terrain v0.1 range loading and the P2 Mesh adapter.
//!
//! The adapter commits a complete replacement cut, then releases the previous
//! CPU pages/geometry assets. The renderer retires deleted geometry caches at
//! the next frame boundary. This is not the P4 streaming budget scheduler.
mod source;
mod stream;

pub use source::*;
pub use stream::*;
