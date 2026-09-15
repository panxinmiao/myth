//! Provider-independent inputs and the bounded main-thread tool bridge.

use std::collections::BTreeSet;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::oneshot;

pub(crate) const MAX_CONTEXT_BYTES: usize = 128 * 1024;
pub(crate) const MAX_TEXT_BYTES: usize = 64 * 1024;
pub(crate) const MAX_TOOL_BYTES: usize = 256 * 1024;
pub(crate) const MAX_IMAGE_BYTES: usize = 4 * 1024 * 1024;
pub(crate) const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;
pub(crate) const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const MAX_TOOLS: usize = 32;

/// Local editor preferences only. The environment variable name is persisted;
/// its value is resolved when the user explicitly starts a run.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct AgentConfig {
    /// API root, normally ending in `/v1`; a complete chat endpoint also works.
    pub base_url: String,
    pub model: String,
    /// Empty for a local service that does not require authentication.
    pub api_key_env: String,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            model: String::new(),
            api_key_env: "OPENAI_API_KEY".into(),
        }
    }
}

impl AgentConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.endpoint()?;
        if self.model.len() > 128 || self.model.chars().any(char::is_control) {
            return Err("Enter a model name of at most 128 bytes.".into());
        }
        if !self.api_key_env.is_empty()
            && (self.api_key_env.len() > 128 || !identifier(&self.api_key_env))
        {
            return Err(
                "API key environment variable must be an identifier, or empty for no key.".into(),
            );
        }
        Ok(())
    }

    pub fn validate_for_run(&self) -> Result<(), String> {
        self.validate()?;
        if self.model.trim().is_empty() {
            return Err("Enter the model name supplied by your model service.".into());
        }
        Ok(())
    }

    pub(crate) fn endpoint(&self) -> Result<reqwest::Url, String> {
        if self.base_url.len() > 2048 || self.base_url.chars().any(char::is_control) {
            return Err("Invalid model service address.".into());
        }
        let mut url = reqwest::Url::parse(self.base_url.trim())
            .map_err(|_| "Use an absolute HTTP or HTTPS model service address.")?;
        if !matches!(url.scheme(), "http" | "https")
            || url.host_str().is_none()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Err(
                "Model service address must use HTTP(S), without credentials, query or fragment."
                    .into(),
            );
        }
        let path = url.path().trim_end_matches('/');
        if !path.ends_with("/chat/completions") {
            url.set_path(&format!("{path}/chat/completions"));
        }
        Ok(url)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ConversationRole {
    User,
    Assistant,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ConversationMessage {
    pub role: ConversationRole,
    pub text: String,
}

/// The caller supplies a compact, current authoring context, never a complete
/// scene document with binary animation or mesh payloads.
#[derive(Clone, Debug)]
pub struct AgentRunInput {
    pub system_prompt: String,
    pub context: Value,
    pub conversation: Vec<ConversationMessage>,
    /// Chat Completions function definitions: {type:"function",function:{...}}.
    pub tools: Vec<Value>,
}

impl AgentRunInput {
    pub(crate) fn validate(&self) -> Result<BTreeSet<String>, String> {
        if self.system_prompt.len() > MAX_TEXT_BYTES
            || encoded_len(&self.context)? > MAX_CONTEXT_BYTES
            || self.conversation.is_empty()
            || self.conversation.len() > 32
            || self
                .conversation
                .iter()
                .any(|message| message.text.len() > MAX_TEXT_BYTES)
            || self
                .conversation
                .iter()
                .map(|message| message.text.len())
                .sum::<usize>()
                > 256 * 1024
            || self
                .conversation
                .last()
                .is_none_or(|message| message.role != ConversationRole::User)
        {
            return Err(
                "Agent context or conversation exceeds its limit, or has no final user message."
                    .into(),
            );
        }
        if self.tools.len() > MAX_TOOLS || encoded_len(&self.tools)? > MAX_TOOL_BYTES {
            return Err("Agent tool definitions exceed their limit.".into());
        }
        let mut names = BTreeSet::new();
        for tool in &self.tools {
            let function = &tool["function"];
            let Some(name) = function["name"].as_str() else {
                return Err("Invalid Agent tool definition.".into());
            };
            if tool["type"] != "function"
                || !tool_name(name)
                || !function["parameters"].is_object()
                || !names.insert(name.to_owned())
            {
                return Err(
                    "Agent tools must have unique function names and object schemas.".into(),
                );
            }
        }
        Ok(names)
    }
}

/// Exactly one main-thread reply for an advertised, parsed tool call. Dropping
/// this request fails the run instead of leaving its worker waiting forever.
pub struct ToolRequest {
    pub id: String,
    pub name: String,
    pub args: Value,
    pub reply: oneshot::Sender<ToolReply>,
    pub(crate) cancelled: Arc<AtomicBool>,
}

impl ToolRequest {
    /// Check immediately before starting a main-thread action. A queued tool
    /// from a cancelled run must not create a proposal or capture a frame.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

#[derive(Clone, Debug)]
pub struct ToolReply {
    pub value: Value,
    /// Optional PNG/JPEG data URL from the editor's capture pipeline. Remote
    /// URLs and file paths are deliberately not accepted here.
    pub image: Option<String>,
}

impl ToolReply {
    #[must_use]
    pub fn json(value: Value) -> Self {
        Self { value, image: None }
    }

    #[must_use]
    pub fn error(code: &str, message: &str) -> Self {
        Self::json(serde_json::json!({"ok":false,"error":{"code":code,"message":message}}))
    }
}

pub enum AgentEvent {
    Status(String),
    Assistant(String),
    Tool(ToolRequest),
    Finished(Result<(), String>),
}

pub(crate) fn encoded_len(value: &impl Serialize) -> Result<usize, String> {
    serde_json::to_vec(value)
        .map(|bytes| bytes.len())
        .map_err(|_| "Cannot encode Agent data.".into())
}

pub(crate) fn identifier(value: &str) -> bool {
    let mut chars = value.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub(crate) fn tool_name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 64
        && value
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
}
