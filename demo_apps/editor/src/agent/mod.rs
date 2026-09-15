//! Optional model assistance. Tools propose authoring changes; only the editor
//! main thread may inspect or apply them after the user's review.

mod client;
pub mod observation;
pub mod panel;
pub mod protocol;
mod runner;

pub use protocol::{
    AgentConfig, AgentEvent, AgentRunInput, ConversationMessage, ConversationRole, ToolReply,
    ToolRequest,
};
pub use runner::AgentRunner;

#[cfg(test)]
mod tests;
