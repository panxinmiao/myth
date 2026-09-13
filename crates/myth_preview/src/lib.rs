//! A project links its Rust behaviors into this host. The editor exchanges data
//! with the executable; it never loads project Rust types into its own process.

mod camera;
mod host;
mod protocol;

pub use host::{run, run_with_args};
pub use protocol::{HostCommand, HostEvent, PreviewRequest, PROTOCOL_VERSION};
pub use myth;
pub use myth::scene_io;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
