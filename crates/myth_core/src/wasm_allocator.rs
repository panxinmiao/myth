//! Opt-in system-allocation growth policy for single-threaded WebAssembly.
//!
//! Applications register this allocator themselves. Ordinary requests retain
//! `System` allocation behavior. After a successful request grows linear memory,
//! a temporary reserve is returned to `System` for reuse by later allocations.

use core::arch::wasm32::memory_size;
use std::alloc::{GlobalAlloc, Layout, System};

/// A system allocator with an on-demand growth reserve and no private heap.
#[derive(Clone, Copy, Debug)]
pub struct WebAllocator {
    reserve_layout: Layout,
}

const DEFAULT_RESERVE_BYTES: usize = 16 * 1024 * 1024;

/// Create an allocator with a 16 MiB reserve after observed memory growth.
#[must_use]
pub const fn allocator() -> WebAllocator {
    allocator_with_block_size(DEFAULT_RESERVE_BYTES)
}

/// Create an allocator with a custom growth reserve in bytes.
///
/// # Panics
///
/// Panics if `bytes` is not a power of two or exceeds a valid allocation layout.
#[must_use]
pub const fn allocator_with_block_size(bytes: usize) -> WebAllocator {
    assert!(
        bytes.is_power_of_two(),
        "reserve size must be a power of two"
    );
    let reserve_layout = match Layout::from_size_align(bytes, 1) {
        Ok(layout) => layout,
        Err(_) => panic!("reserve size exceeds a valid allocation layout"),
    };
    WebAllocator { reserve_layout }
}

impl WebAllocator {
    #[inline]
    fn after_allocation(&self, before_pages: usize, allocation: *mut u8) -> *mut u8 {
        if allocation.is_null() || memory_size::<0>() <= before_pages {
            return allocation;
        }
        // SAFETY: The factory validates reserve_layout. Calling System directly
        // avoids reentering the application's selected global allocator.
        let reserve = unsafe { System.alloc(self.reserve_layout) };
        if !reserve.is_null() {
            // SAFETY: reserve is the live pointer just returned by System for
            // this exact layout; it is not exposed or used after this deallocation.
            unsafe { System.dealloc(reserve, self.reserve_layout) };
        }
        // A reserve failure does not change the successful original request.
        allocation
    }
}

// SAFETY: All requested allocations and deallocations delegate to System with
// unchanged arguments. The independent reserve uses its own validated layout.
unsafe impl GlobalAlloc for WebAllocator {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let before_pages = memory_size::<0>();
        // SAFETY: The caller upholds GlobalAlloc's layout contract; System
        // receives the same layout and its returned pointer is passed through.
        let allocation = unsafe { System.alloc(layout) };
        self.after_allocation(before_pages, allocation)
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let before_pages = memory_size::<0>();
        // SAFETY: The caller supplies a valid allocation layout. System owns
        // zero initialization; the reserve never accesses the returned block.
        let allocation = unsafe { System.alloc_zeroed(layout) };
        self.after_allocation(before_pages, allocation)
    }

    #[inline]
    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let before_pages = memory_size::<0>();
        // SAFETY: The caller upholds GlobalAlloc's pointer, original layout and
        // new-size requirements. Delegation preserves System's failure behavior.
        let allocation = unsafe { System.realloc(pointer, layout, new_size) };
        self.after_allocation(before_pages, allocation)
    }

    #[inline]
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: The caller supplies a live allocation from this System-backed
        // allocator with the same layout used for that allocation.
        unsafe { System.dealloc(pointer, layout) };
    }
}
