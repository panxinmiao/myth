//! CPU-only implementation of the draft v0.1 Myth terrain format.
//! Reading one index/page proves its local invariants, not global geometric correctness.
pub mod content;
pub mod cook;
pub mod edit;
mod error;
mod format;
pub mod linear_content;
mod material;
mod mesh;
mod payload;
mod query;
mod schema;
mod weight_atlas;

pub use error::*;
pub use format::*;
pub use material::*;
pub use mesh::*;
pub use payload::*;
pub use query::*;
pub use schema::*;
pub use weight_atlas::*;
