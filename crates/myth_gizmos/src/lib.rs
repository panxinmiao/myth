//! Generic native helper geometry and editor interaction.
//!
//! Drawing and hit testing share the same unjittered view and physical-pixel
//! viewport. Applications own selection, input routing, undo and persistence;
//! these tools return absolute deltas relative to a frozen drag start. No scene
//! nodes, file formats, browser messages or IDs enter this crate.
//!
//! Submit [`HelperBatch`] through `Scene::replace_helper_batches` to render in
//! Myth's terminal editing overlay. Helpers are not scene assets and must not
//! be included in export/capture. Overlay is always visible; Surface uses
//! private nearest-helper depth. Scene primitives use opaque scene depth;
//! helpers do not infer Gaussian occlusion or write into scene depth/history.

mod draw;
mod manipulate;
mod retained;
mod surface;
mod view;

pub use draw::*;
pub use manipulate::*;
pub use retained::*;
pub use surface::*;
pub use view::*;
