//! wgpu Core Context and Resource Management
//!
//! This module provides low-level GPU abstractions:
//!
//! - [`WgpuContext`]: Core GPU context (device, queue, surface, config)
//! - [`ResourceManager`]: GPU resource lifecycle management
//! - [`Bindings`]: Shader resource binding trait
//! - [`ReadbackStream`]: High-throughput async readback pipeline
//!
//! [`ResourceBuilder`](myth_resources::ResourceBuilder) and
//! [`BindingResource`](myth_resources::BindingResource) are defined in
//! `myth_resources` and re-exported here for convenience.

pub mod binding;
pub mod context;
pub mod frame_readback;
pub mod gpu;
pub mod readback;
pub mod view;

pub use binding::{Bindings, GlobalBindGroupCache, PreparedBindGroupId};
pub use context::{GpuDrivenCapabilities, GpuDrivenTier, WgpuContext};
pub use frame_readback::{
    FrameReadback, FrameReadbackColorSpace, FrameReadbackError, FrameReadbackPixelFormat,
    FrameReadbackRequestId,
};
pub use gpu::{BindGroupContext, BindingInterfaceId, ResourceManager};
pub use readback::{ReadbackError, ReadbackFrame, ReadbackStream};
pub use view::{RasterProjectionView, RenderView, ViewTarget};

// Re-export core resource types from myth_resources.
pub use myth_resources::{BindingResource, ResourceBuilder};
