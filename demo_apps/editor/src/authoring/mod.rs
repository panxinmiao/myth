//! Typed, CPU-only scene authoring for tools and editor integrations.
//!
//! Preparing an edit never changes the active session, writes files or executes
//! behavior code. The application owns project identity, draft/gesture guards,
//! asynchronous loading, the final revision check and installation as one Undo.

mod operations;
mod query;
mod schema;
mod types;

pub use operations::{prepare, prepare_builtin};
pub use query::query;
pub use schema::{capabilities, edit_request_schema, query_request_schema};
pub use types::*;

#[cfg(test)]
mod tests;
