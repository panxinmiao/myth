//! Explicit, bounded model discovery. Provider metadata is untrusted UI data.
//!
//! OpenRouter schema: https://openrouter.ai/docs/api/api-reference/models/get-models

use std::collections::BTreeSet;
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc::{Receiver, channel},
};
use std::time::Duration;

use serde_json::Value;

use super::client::{ModelClient, known_credential_prefix, safe_display};
use super::credentials::resolve_api_key;
use super::protocol::AgentConfig;

pub(crate) const MAX_MODELS_BYTES: usize = 8 * 1024 * 1024;
const MAX_MODELS: usize = 10_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvailableModel {
    pub id: String,
    pub name: String,
    /// None means the provider did not advertise this capability.
    pub tools: Option<bool>,
    pub vision: Option<bool>,
    pub context_length: Option<u64>,
}

/// A single discovery request started by an explicit UI command. Polling and
/// cancellation never block the caller, and no credentials are retained here.
pub struct ModelDiscovery {
    receiver: Receiver<Result<Vec<AvailableModel>, String>>,
    cancelled: Arc<AtomicBool>,
}

impl ModelDiscovery {
    pub fn start(config: AgentConfig, api_key: Option<String>) -> Result<Self, String> {
        config.validate_connection()?;
        let secret = resolve_api_key(&config, api_key)?;
        let (sender, receiver) = channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancellation = cancelled.clone();
        std::thread::Builder::new().name("myth-editor-models".into()).spawn(move || {
            let result = (|| {
                let runtime = tokio::runtime::Builder::new_current_thread().enable_all().build().map_err(|_| "Could not initialize model discovery.")?;
                let result = runtime.block_on(async {
                    let client = ModelClient::new(&config, secret)?;
                    tokio::select! {
                        biased;
                        () = wait_cancelled(&cancellation) => Err("Model discovery cancelled.".into()),
                        result = tokio::time::timeout(Duration::from_secs(45), client.models()) => {
                            result.unwrap_or_else(|_| Err("Model discovery timed out.".into()))
                        }
                    }
                });
                runtime.shutdown_timeout(Duration::from_millis(100));
                result
            })();
            let result = if cancellation.load(Ordering::Acquire) { Err("Model discovery cancelled.".into()) } else { result };
            let _ = sender.send(result);
        }).map_err(|_| "Could not start model discovery worker.")?;
        Ok(Self {
            receiver,
            cancelled,
        })
    }

    #[must_use]
    pub fn try_recv(&self) -> Option<Result<Vec<AvailableModel>, String>> {
        if self.cancelled.load(Ordering::Acquire) {
            return Some(Err("Model discovery cancelled.".into()));
        }
        match self.receiver.try_recv() {
            Ok(result) => Some(result),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                Some(Err("Model discovery worker stopped.".into()))
            }
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

impl Drop for ModelDiscovery {
    fn drop(&mut self) {
        self.cancel();
    }
}

async fn wait_cancelled(cancelled: &AtomicBool) {
    while !cancelled.load(Ordering::Acquire) {
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub(crate) fn parse_models(
    value: &Value,
    secret: Option<&str>,
) -> Result<Vec<AvailableModel>, String> {
    let entries = value
        .get("data")
        .and_then(Value::as_array)
        .ok_or("Model list must contain a data array.")?;
    if entries.len() > MAX_MODELS {
        return Err("Model list exceeds 10,000 records.".into());
    }
    let mut models = Vec::new();
    let mut ids = BTreeSet::new();
    for entry in entries {
        let Some(id) = entry.get("id").and_then(Value::as_str) else {
            continue;
        };
        // A selected ID is sent back verbatim, so reject credential-like IDs
        // rather than silently changing their meaning while sanitizing labels.
        if id.is_empty()
            || id != id.trim()
            || id.len() > 256
            || id.chars().any(char::is_control)
            || known_credential_prefix(id)
            || id.contains("://")
            || secret.is_some_and(|secret| !secret.is_empty() && id.contains(secret))
        {
            continue;
        }
        let architecture = entry.get("architecture");
        if architecture
            .and_then(|a| a.get("output_modalities"))
            .and_then(Value::as_array)
            .is_some_and(|values| !values.iter().any(|v| v.as_str() == Some("text")))
        {
            continue;
        }
        if !ids.insert(id.to_owned()) {
            continue;
        }
        let name = match entry.get("name").and_then(Value::as_str) {
            Some(name) if name != id => safe_display(name, secret, 256),
            _ => id.to_owned(),
        };
        let tools = entry
            .get("supported_parameters")
            .and_then(Value::as_array)
            .map(|values| values.iter().any(|v| v.as_str() == Some("tools")));
        let vision = architecture
            .and_then(|a| a.get("input_modalities"))
            .and_then(Value::as_array)
            .map(|values| values.iter().any(|v| v.as_str() == Some("image")));
        models.push(AvailableModel {
            id: id.into(),
            name: if name.is_empty() { id.into() } else { name },
            tools,
            vision,
            context_length: entry
                .get("context_length")
                .and_then(Value::as_u64)
                .filter(|&length| length > 0),
        });
    }
    if !entries.is_empty()
        && entries
            .iter()
            .all(|entry| !entry.is_object() || !entry.get("id").is_some_and(Value::is_string))
    {
        return Err("Model list contains no valid model records.".into());
    }
    Ok(models)
}
