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

/// Connection presets only; model IDs always come from the service or the user.
/// Infer these from existing URLs so older project preferences remain valid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServicePreset {
    OpenRouter,
    OpenAi,
    DeepSeek,
    Custom,
}

impl ServicePreset {
    pub const ALL: [Self; 4] = [Self::OpenRouter, Self::OpenAi, Self::DeepSeek, Self::Custom];

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::OpenRouter => "OpenRouter",
            Self::OpenAi => "OpenAI",
            Self::DeepSeek => "DeepSeek",
            Self::Custom => "Custom / local",
        }
    }

    fn connection(self) -> (&'static str, &'static str) {
        match self {
            Self::OpenRouter => ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
            Self::OpenAi => ("https://api.openai.com/v1", "OPENAI_API_KEY"),
            Self::DeepSeek => ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
            Self::Custom => ("", ""),
        }
    }

    #[must_use]
    pub fn detect(base_url: &str) -> Self {
        let Ok(url) = reqwest::Url::parse(base_url.trim()) else {
            return Self::Custom;
        };
        if url.scheme() != "https"
            || url.port().is_some()
            || !url.username().is_empty()
            || url.password().is_some()
            || url.query().is_some()
            || url.fragment().is_some()
        {
            return Self::Custom;
        }
        let path = url.path().trim_end_matches('/');
        let root = path.strip_suffix("/chat/completions").unwrap_or(path);
        match (url.host_str(), root) {
            (Some("openrouter.ai"), "/api/v1") => Self::OpenRouter,
            (Some("api.openai.com"), "/v1") => Self::OpenAi,
            (Some("api.deepseek.com"), "" | "/v1") => Self::DeepSeek,
            _ => Self::Custom,
        }
    }

    pub fn apply(self, config: &mut AgentConfig) {
        let (url, variable) = self.connection();
        config.base_url = url.into();
        config.api_key_env = variable.into();
        config.model.clear();
        config.allow_images = false;
    }
}

/// Per-run limits, persisted with a model connection and captured when it starts.
/// A round is one model response, which may contain multiple tool calls.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct AgentRunBudget {
    pub max_rounds: usize,
    pub max_tool_calls: usize,
    pub max_minutes: u64,
}

impl Default for AgentRunBudget {
    fn default() -> Self {
        Self {
            max_rounds: 40,
            max_tool_calls: 256,
            max_minutes: 30,
        }
    }
}

impl AgentRunBudget {
    pub const MAX_ROUNDS: usize = 256;
    pub const MAX_TOOL_CALLS: usize = 4096;
    pub const MAX_MINUTES: u64 = 240;

    pub fn validate(&self) -> Result<(), String> {
        if !(1..=Self::MAX_ROUNDS).contains(&self.max_rounds) {
            return Err(format!(
                "Agent round limit must be between 1 and {}.",
                Self::MAX_ROUNDS
            ));
        }
        if !(1..=Self::MAX_TOOL_CALLS).contains(&self.max_tool_calls) {
            return Err(format!(
                "Agent tool call limit must be between 1 and {}.",
                Self::MAX_TOOL_CALLS
            ));
        }
        if !(1..=Self::MAX_MINUTES).contains(&self.max_minutes) {
            return Err(format!(
                "Agent time limit must be between 1 and {} minutes.",
                Self::MAX_MINUTES
            ));
        }
        Ok(())
    }
}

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
    pub run_budget: AgentRunBudget,
    /// Permit viewport images for this saved connection. Older settings default to false.
    pub allow_images: bool,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            model: String::new(),
            api_key_env: "OPENAI_API_KEY".into(),
            run_budget: AgentRunBudget::default(),
            allow_images: false,
        }
    }
}

impl AgentConfig {
    pub fn validate(&self) -> Result<(), String> {
        self.validate_connection()?;
        self.run_budget.validate()?;
        if self.model.len() > 256 || self.model.chars().any(char::is_control) {
            return Err("Enter a model name of at most 256 bytes.".into());
        }
        Ok(())
    }

    pub fn validate_connection(&self) -> Result<(), String> {
        self.endpoint()?;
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

    pub(crate) fn models_endpoint(&self) -> Result<reqwest::Url, String> {
        let mut url = self.endpoint()?;
        let root = url
            .path()
            .trim_end_matches('/')
            .strip_suffix("/chat/completions")
            .expect("validated chat endpoint");
        url.set_path(&format!("{root}/models"));
        Ok(url)
    }
}

#[cfg(test)]
mod connection_tests {
    use super::{AgentConfig, AgentRunBudget, ServicePreset};

    #[test]
    fn switching_to_an_unsaved_service_does_not_carry_image_permission() {
        for preset in ServicePreset::ALL {
            let mut config = AgentConfig {
                allow_images: true,
                ..AgentConfig::default()
            };
            preset.apply(&mut config);
            assert!(!config.allow_images);
        }
    }

    #[test]
    fn run_budget_defaults_preserve_legacy_and_partial_preferences() {
        let config: AgentConfig = serde_json::from_value(serde_json::json!({
            "base_url": "https://example.com/v1",
            "model": "test",
            "api_key_env": "MODEL_KEY"
        }))
        .unwrap();
        assert_eq!(config.run_budget, AgentRunBudget::default());
        config.validate_for_run().unwrap();
        let partial: AgentRunBudget =
            serde_json::from_value(serde_json::json!({"max_rounds": 80})).unwrap();
        assert_eq!(
            partial,
            AgentRunBudget {
                max_rounds: 80,
                ..AgentRunBudget::default()
            }
        );
        assert!(
            serde_json::from_value::<AgentRunBudget>(
                serde_json::json!({"max_rounds": 80, "rounds": 80})
            )
            .is_err()
        );
    }

    #[test]
    fn run_budget_bounds_are_validated_before_starting_or_persisting() {
        for budget in [
            AgentRunBudget {
                max_rounds: 1,
                max_tool_calls: 1,
                max_minutes: 1,
            },
            AgentRunBudget {
                max_rounds: AgentRunBudget::MAX_ROUNDS,
                max_tool_calls: AgentRunBudget::MAX_TOOL_CALLS,
                max_minutes: AgentRunBudget::MAX_MINUTES,
            },
        ] {
            AgentConfig {
                model: "test".into(),
                run_budget: budget,
                ..AgentConfig::default()
            }
            .validate_for_run()
            .unwrap();
        }
        for (field, values) in [
            ("max_rounds", [0, AgentRunBudget::MAX_ROUNDS as u64 + 1]),
            (
                "max_tool_calls",
                [0, AgentRunBudget::MAX_TOOL_CALLS as u64 + 1],
            ),
            ("max_minutes", [0, AgentRunBudget::MAX_MINUTES + 1]),
        ] {
            for value in values {
                let mut budget = serde_json::to_value(AgentRunBudget::default()).unwrap();
                budget[field] = value.into();
                let config = AgentConfig {
                    model: "test".into(),
                    run_budget: serde_json::from_value(budget).unwrap(),
                    ..AgentConfig::default()
                };
                assert!(config.validate().is_err(), "{field}={value}");
                assert!(config.validate_for_run().is_err(), "{field}={value}");
            }
        }
    }

    #[test]
    fn presets_and_legacy_chat_urls_share_the_same_models_endpoint() {
        for preset in ServicePreset::ALL
            .into_iter()
            .filter(|p| *p != ServicePreset::Custom)
        {
            let mut config = AgentConfig::default();
            preset.apply(&mut config);
            assert!(config.model.is_empty());
            config.validate_connection().unwrap();
            assert_eq!(ServicePreset::detect(&config.base_url), preset);
            let models = config.models_endpoint().unwrap();
            config.base_url = format!("{}/chat/completions/", config.base_url);
            assert_eq!(ServicePreset::detect(&config.base_url), preset);
            assert_eq!(config.models_endpoint().unwrap(), models);
        }
        for url in [
            "https://openrouter.ai.evil.test/api/v1",
            "https://openrouter.ai/api/v2",
            "https://openrouter.ai:8443/api/v1",
            "http://openrouter.ai/api/v1",
        ] {
            assert_eq!(ServicePreset::detect(url), ServicePreset::Custom);
        }
        let mut config = AgentConfig::default();
        ServicePreset::Custom.apply(&mut config);
        assert!(config.base_url.is_empty() && config.api_key_env.is_empty());
        config.base_url = "http://localhost:1234/proxy/v1/chat/completions/".into();
        assert_eq!(
            config.models_endpoint().unwrap().as_str(),
            "http://localhost:1234/proxy/v1/models"
        );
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
    BudgetReached(String),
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
