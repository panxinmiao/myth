//! A project links its Rust behaviors into this host. The editor exchanges data
//! with the executable; it never loads project Rust types into its own process.

mod camera;
mod host;
mod protocol;
mod render_extension;

pub use host::{run, run_with_args, run_with_args_and_extension, run_with_extension};
pub use myth;
pub use myth::scene_io;
pub use protocol::{HostCommand, HostEvent, PROTOCOL_VERSION, PreviewRequest};
pub use render_extension::PreviewRenderExtension;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
