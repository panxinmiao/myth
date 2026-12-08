//! Terrain v0.1 range loading, immutable collision pins, and budgeted CPU cuts.
//!
//! `TerrainRuntime` prepares complete immutable cuts for renderer-owned
//! residency. `TerrainCollisionManager` independently pins authoritative LOD0
//! surface pages. The legacy P2 Mesh adapter remains available for compatibility.
mod collision;
mod content;
mod content_source;
mod linear_collision;
mod linear_content;
mod linear_content_source;
mod material;
pub mod runtime;
mod source;
mod stream;
mod tessellation;

pub use collision::*;
pub use content::*;
pub use content_source::*;
pub use linear_collision::*;
pub use linear_content::*;
pub use linear_content_source::*;
pub use material::*;
pub use runtime::*;
pub use source::*;
pub use stream::*;

fn same_cell_size(left: [f64; 2], right: [f64; 2]) -> bool {
    // Validated grid cell sizes are positive and finite, so bit equality is exact.
    left.map(f64::to_bits) == right.map(f64::to_bits)
}
