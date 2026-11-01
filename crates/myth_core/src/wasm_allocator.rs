//! Opt-in allocation policy for single-threaded WebAssembly.
//!
//! Applications register the returned allocator themselves. Backing blocks are
//! acquired on demand and returned to `System` when freed; no fixed arena is reserved.

use std::alloc::System;
use talc::{cell::TalcSyncCell, source::GlobalAllocSource, wasm::WasmBinning};

/// A single-threaded Web allocator using reusable blocks from the system allocator.
pub type WebAllocator = TalcSyncCell<GlobalAllocSource<System>, WasmBinning>;

const DEFAULT_BLOCK_SIZE: usize = 16 * 1024 * 1024;

/// Create an allocator with a 16 MiB minimum backing-block size.
pub const fn allocator() -> WebAllocator {
    allocator_with_block_size(DEFAULT_BLOCK_SIZE)
}

/// Create an allocator with a custom minimum backing-block size in bytes.
///
/// # Panics
///
/// Panics if `bytes` is not a power of two.
pub const fn allocator_with_block_size(bytes: usize) -> WebAllocator {
    TalcSyncCell::new_wasm(GlobalAllocSource::with_block_size(System, bytes))
}
