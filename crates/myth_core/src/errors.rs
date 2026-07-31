//! Error types for the Myth engine.
//!
//! # Hierarchy
//!
//! - [`enum@Error`] — top-level enum delegating to sub-categories
//!   - [`PlatformError`] — window system and adapter errors
//!   - [`AssetError`] — I/O, network, parsing errors
//!   - [`RenderError`] — GPU device and shader errors

use thiserror::Error;

// ============================================================================
// Top-Level Error
// ============================================================================

/// Top-level error type for the Myth engine.
#[derive(Error, Debug)]
pub enum Error {
    /// Platform and window system errors.
    #[error("Platform error: {0}")]
    Platform(#[from] PlatformError),

    /// Asset loading and processing errors.
    #[error("Asset error: {0}")]
    Asset(#[from] AssetError),

    /// Rendering and GPU errors.
    #[error("Render error: {0}")]
    Render(#[from] RenderError),

    /// General engine error.
    #[error("Engine error: {0}")]
    General(String),
}

// ============================================================================
// Asset Errors
// ============================================================================

/// Errors related to asset loading and processing.
#[derive(Error, Debug)]
pub enum AssetError {
    /// Asset not found.
    #[error("Asset not found: {0}")]
    NotFound(String),

    /// File I/O error.
    #[error("Failed to load file: {0}")]
    Io(#[from] std::io::Error),

    /// HTTP request failed.
    #[error("Network request failed: {0}")]
    Network(String),

    /// HTTP response with non-success status.
    #[error("HTTP response error: status {status}")]
    HttpResponse {
        /// HTTP status code.
        status: u16,
    },

    /// A byte-range request was empty or overflowed the 64-bit address space.
    #[error("Invalid asset byte range: offset {offset}, length {length}")]
    InvalidByteRange {
        /// Zero-based byte offset.
        offset: u64,
        /// Requested byte length.
        length: u64,
    },

    /// A byte range extends beyond the complete resource.
    #[error(
        "Asset byte range is out of bounds: offset {offset}, length {length}, resource length {resource_length}"
    )]
    ByteRangeOutOfBounds {
        /// Zero-based byte offset.
        offset: u64,
        /// Requested byte length.
        length: u64,
        /// Authoritative complete resource length.
        resource_length: u64,
    },

    /// The selected asset reader cannot address byte ranges directly.
    #[error("Asset reader does not support byte-range reads")]
    ByteRangeUnsupported,

    /// An HTTP server did not honor the byte-range response contract.
    #[error("Invalid HTTP byte-range response (status {status}): {reason}")]
    HttpRangeResponse {
        /// HTTP response status code.
        status: u16,
        /// Protocol validation failure without a source URL.
        reason: String,
    },

    /// Asset reading was explicitly cancelled by the caller.
    #[error("Asset read was cancelled")]
    Cancelled,

    /// Data format parsing failure.
    #[error("Failed to parse data format: {0}")]
    Format(String),

    /// Invalid asset data.
    #[error("Invalid asset data: {0}")]
    InvalidData(String),

    /// Base64 decoding error.
    #[error("Base64 decode error: {0}")]
    Base64Decode(String),

    /// Async task join error.
    #[error("Task join error: {0}")]
    TaskJoin(String),
}

// ============================================================================
// Platform Errors
// ============================================================================

/// Errors related to platform and window system.
#[derive(Error, Debug)]
pub enum PlatformError {
    /// Window handle error.
    #[error("Window handle error: {0}")]
    WindowHandle(String),

    /// Event loop error.
    #[error("Event loop error: {0}")]
    EventLoop(String),

    /// No compatible GPU adapter found.
    #[error("No compatible GPU adapter found: {0}")]
    AdapterNotFound(String),

    /// Surface configuration failed.
    #[error("Failed to create surface: {0}")]
    SurfaceConfigFailed(String),

    /// WASM-specific error.
    #[error("WASM error: {0}")]
    Wasm(String),

    /// Feature not enabled.
    #[error("Feature not enabled: {0}")]
    FeatureNotEnabled(String),
}

// ============================================================================
// Render Errors
// ============================================================================

/// Errors related to rendering and GPU operations.
#[derive(Error, Debug)]
pub enum RenderError {
    /// GPU device creation error.
    #[error("WGPU device error: {0}")]
    RequestDeviceFailed(String),

    /// Shader compilation failed.
    #[error("Shader compilation failed: {0}")]
    ShaderCompile(String),

    /// Render graph error.
    #[error("Render graph error: {0}")]
    Graph(String),

    /// GPU-to-CPU readback failed.
    #[error("GPU readback failed: {0}")]
    ReadbackFailed(String),

    /// Renderer not initialized.
    #[error("Renderer not initialized")]
    NotInitialized,

    /// No headless render target available.
    #[error("No headless render target available")]
    NoHeadlessTarget,
}

// ============================================================================
// Convenient conversion: std::io::Error → Error (via AssetError)
// ============================================================================

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Self {
        Error::Asset(AssetError::from(err))
    }
}

/// Alias for `Result<T, Error>`.
pub type Result<T> = std::result::Result<T, Error>;
