//! Utility modules shared across the engine.

pub mod interner;
// pub mod time;

pub use interner::Symbol;

// Keep atomic updates on the standard library implementation on both sides
// of its Rust 1.95 rename. Remove the shim when the workspace MSRV reaches 1.95.
#[rustversion::before(1.95)]
#[doc(hidden)]
#[macro_export]
macro_rules! atomic_try_update {
    ($atomic:expr, $success:expr, $failure:expr, $update:expr $(,)?) => {
        ($atomic).fetch_update($success, $failure, $update)
    };
}

#[rustversion::since(1.95)]
#[doc(hidden)]
#[macro_export]
macro_rules! atomic_try_update {
    ($atomic:expr, $success:expr, $failure:expr, $update:expr $(,)?) => {
        ($atomic).try_update($success, $failure, $update)
    };
}
