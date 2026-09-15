//! Optional model assistance. Tools propose authoring changes; only the editor
//! main thread may inspect or apply them after the user's review.

mod client;
pub(crate) mod connections;
pub(crate) mod credential_store;
mod credentials;
mod discovery;
pub mod observation;
pub mod panel;
pub mod protocol;
mod runner;

pub use credentials::SessionApiKey;
pub use discovery::{AvailableModel, ModelDiscovery};
pub use protocol::{
    AgentConfig, AgentEvent, AgentRunBudget, AgentRunInput, ConversationMessage, ConversationRole,
    ServicePreset, ToolReply, ToolRequest,
};
pub use runner::AgentRunner;

#[cfg(test)]
mod tests;
