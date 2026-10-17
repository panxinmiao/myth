//! Terrain v0.1 range loading, immutable collision pins, and budgeted CPU cuts.
//!
//! `TerrainRuntime` prepares complete immutable cuts for renderer-owned
//! residency. `TerrainCollisionManager` independently pins authoritative LOD0
//! surface pages. The legacy P2 Mesh adapter remains available for compatibility.
mod collision;
mod material;
pub mod runtime;
mod source;
mod stream;
mod tessellation;

pub use collision::*;
pub use material::*;
pub use runtime::*;
pub use source::*;
pub use stream::*;
