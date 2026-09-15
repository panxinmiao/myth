//! Non-streaming Chat Completions transport. Futures are cancelled by dropping
//! them; no blocking HTTP worker or detached network request is created.
//!
//! Protocol checked against the official reference:
//! https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create

use std::borrow::Cow;
use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::Value;

use super::discovery::{AvailableModel, MAX_MODELS_BYTES, parse_models};
use super::protocol::{AgentConfig, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES};

const MAX_ERROR_FIELD_BYTES: usize = 8 * 1024;
const MAX_ERROR_DISPLAY_BYTES: usize = 4 * 1024;

pub(crate) struct ModelClient {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    models_endpoint: reqwest::Url,
    // Never derive Debug/Serialize for the resolved client or credentials.
    secret: Option<String>,
}

impl ModelClient {
    pub(crate) fn new(config: &AgentConfig, secret: Option<String>) -> Result<Self, String> {
        let endpoint = config.endpoint()?;
        let models_endpoint = config.models_endpoint()?;
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(secret) = &secret {
            if secret.is_empty()
                || secret.len() > 4096
                || !secret.bytes().all(|byte| byte.is_ascii_graphic())
            {
                return Err("The configured API key is empty or invalid.".into());
            }
            if endpoint.scheme() != "https" && !is_loopback(&endpoint) {
                return Err(
                    "An API key requires HTTPS, except for a loopback model service.".into(),
                );
            }
            let mut authorization = HeaderValue::from_str(&format!("Bearer {secret}"))
                .map_err(|_| "The configured API key is not a valid HTTP credential.")?;
            authorization.set_sensitive(true);
            headers.insert(AUTHORIZATION, authorization);
        }
        let client = reqwest::Client::builder()
            .default_headers(headers)
            // A provider redirect must never carry credentials to another host.
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(15))
            .timeout(Duration::from_secs(90))
            .pool_max_idle_per_host(1)
            .build()
            .map_err(|_| "Could not initialize the model HTTP client.")?;
        Ok(Self {
            client,
            endpoint,
            models_endpoint,
            secret,
        })
    }

    pub(crate) async fn complete(&self, request: &Value) -> Result<Value, String> {
        let body = serde_json::to_vec(request).map_err(|_| "Cannot encode the model request.")?;
        if body.len() > MAX_REQUEST_BYTES {
            return Err(
                "Model request exceeds 8 MiB. Narrow the context or start a new conversation."
                    .into(),
            );
        }
        let response = self
            .client
            .post(self.endpoint.clone())
            .body(body)
            .send()
            .await
            .map_err(|error| connection_error(&error))?;
        let status = response.status();
        if !status.is_success() {
            return Err(self.response_error(response, Some(request)).await);
        }
        let bytes = read_bounded(
            response,
            MAX_RESPONSE_BYTES,
            "Model response exceeds 2 MiB.",
        )
        .await?;
        let mut value: Value =
            serde_json::from_slice(&bytes).map_err(|_| "Model service returned invalid JSON.")?;
        if value.get("error").is_some_and(|error| !error.is_null()) {
            return Err(self.structured_error(status.as_u16(), Some(&value), Some(request)));
        }
        if let Some(secret) = &self.secret {
            redact_value(&mut value, secret);
        }
        Ok(value)
    }

    pub(crate) async fn models(&self) -> Result<Vec<AvailableModel>, String> {
        let response = self
            .client
            .get(self.models_endpoint.clone())
            .send()
            .await
            .map_err(|error| connection_error(&error))?;
        let status = response.status();
        if !status.is_success() {
            return Err(self.response_error(response, None).await);
        }
        let bytes = read_bounded(response, MAX_MODELS_BYTES, "Model list exceeds 8 MiB.").await?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|_| "Model service returned an invalid model list JSON.")?;
        if value.get("error").is_some_and(|error| !error.is_null()) {
            return Err(self.structured_error(status.as_u16(), Some(&value), None));
        }
        parse_models(&value, self.secret.as_deref())
    }

    async fn response_error(&self, response: reqwest::Response, request: Option<&Value>) -> String {
        let status = response.status().as_u16();
        // Read only a small structured envelope. The display path extracts
        // allowlisted fields, never raw bodies or headers. Bound read latency.
        let body = tokio::time::timeout(
            Duration::from_secs(5),
            read_bounded(response, 16 * 1024, "Error response too large."),
        )
        .await;
        let value = body
            .ok()
            .and_then(Result::ok)
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok());
        self.structured_error(status, value.as_ref(), request)
    }

    fn structured_error(
        &self,
        status: u16,
        value: Option<&Value>,
        request: Option<&Value>,
    ) -> String {
        let error = value
            .and_then(|value| value.get("error"))
            .and_then(Value::as_object);
        let hint_status = if status < 400 {
            error
                .and_then(|error| error.get("code"))
                .and_then(Value::as_u64)
                .and_then(|code| u16::try_from(code).ok())
                .unwrap_or(status)
        } else {
            status
        };
        let mut message = format!(
            "Model service reported an error (HTTP {status}). {}",
            status_hint(hint_status)
        );
        if let Some(error) = error {
            let mut details = Vec::new();
            add_error_fields(
                &mut details,
                error,
                "",
                &["message", "type", "code", "param"],
                self.secret.as_deref(),
                request,
            );
            if let Some(metadata) = error.get("metadata").and_then(Value::as_object) {
                // OpenRouter documents these diagnostic fields separately from
                // request/routing metadata; do not traverse arbitrary metadata.
                add_error_fields(
                    &mut details,
                    metadata,
                    "",
                    &["provider_name", "error_type", "provider_code"],
                    self.secret.as_deref(),
                    request,
                );
                if let Some(raw) = metadata.get("raw").and_then(upstream_error_json)
                    && let Some(upstream) = raw.get("error").and_then(Value::as_object)
                {
                    add_error_fields(
                        &mut details,
                        upstream,
                        "upstream.",
                        &["message", "type", "code", "param"],
                        self.secret.as_deref(),
                        request,
                    );
                }
            }
            if !details.is_empty() {
                message.push_str(" Provider: ");
                message.push_str(&details.join("; "));
            }
        }
        if message.len() > MAX_ERROR_DISPLAY_BYTES {
            let mut boundary = MAX_ERROR_DISPLAY_BYTES - '…'.len_utf8();
            while !message.is_char_boundary(boundary) {
                boundary -= 1;
            }
            message.truncate(boundary);
            message.push('…');
        }
        message
    }
}

fn add_error_fields(
    details: &mut Vec<String>,
    object: &serde_json::Map<String, Value>,
    prefix: &str,
    fields: &[&str],
    secret: Option<&str>,
    request: Option<&Value>,
) {
    for &field in fields {
        let mut raw = match object.get(field) {
            Some(Value::String(text)) if text.len() <= MAX_ERROR_FIELD_BYTES => text.clone(),
            Some(Value::Number(number)) if matches!(field, "code" | "provider_code") => {
                number.to_string()
            }
            _ => continue,
        };
        if let Some(messages) = request
            .and_then(|request| request.get("messages"))
            .and_then(Value::as_array)
        {
            // Preserve parameter/schema names while suppressing conversation
            // text or tool payloads echoed in any allowlisted diagnostic field.
            for message in messages {
                if let Some(content) = message.get("content") {
                    redact_request_text(&mut raw, content);
                }
                if let Some(calls) = message.get("tool_calls") {
                    redact_request_text(&mut raw, calls);
                }
            }
        }
        let safe = safe_display(&raw, secret, if field == "message" { 700 } else { 128 });
        if !safe.is_empty() {
            details.push(format!("{prefix}{field}: {safe}"));
        }
    }
}

fn upstream_error_json(raw: &Value) -> Option<Cow<'_, Value>> {
    match raw {
        Value::Object(_) => Some(Cow::Borrowed(raw)),
        Value::String(text) if text.len() <= MAX_ERROR_FIELD_BYTES => {
            serde_json::from_str::<Value>(text)
                .ok()
                .filter(Value::is_object)
                .map(Cow::Owned)
        }
        _ => None,
    }
}

fn connection_error(error: &reqwest::Error) -> String {
    if error.is_timeout() {
        "Model request timed out.".into()
    } else {
        "Could not contact the model service. Check its address and connection.".into()
    }
}

async fn read_bounded(
    mut response: reqwest::Response,
    maximum: usize,
    limit_error: &str,
) -> Result<Vec<u8>, String> {
    if response
        .content_length()
        .is_some_and(|length| length > maximum as u64)
    {
        return Err(limit_error.into());
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|_| "Could not read the model response.")?
    {
        if bytes.len().saturating_add(chunk.len()) > maximum {
            return Err(limit_error.into());
        }
        bytes.extend_from_slice(&chunk);
    }
    Ok(bytes)
}

fn status_hint(status: u16) -> &'static str {
    match status {
        400 | 422 => {
            "Check the model ID, tool support and request parameters; refresh the model list or try another model."
        }
        401 => {
            "The API key is missing, invalid or expired. Check the session key or environment variable."
        }
        402 => {
            "The provider account has insufficient credits or a billing limit. Check its billing settings."
        }
        403 => {
            "The key or account lacks access, or the provider blocked the request. Check model access and provider policies."
        }
        404 => {
            "Check the service base URL and model ID. This service may not support this endpoint."
        }
        408 | 504 => "The provider timed out. Try again later or use another model.",
        413 => {
            "The provider rejected the request size. Start a new conversation or disable viewport images."
        }
        429 => {
            "The provider rate limit or quota was reached. Wait before retrying or check account limits."
        }
        500..=599 => {
            "The provider is unavailable or failed upstream. Try again later or use another model."
        }
        300..=399 => {
            "The service redirected this request. Update the base URL; redirects are disabled to protect credentials."
        }
        _ => "Check model, authentication and service configuration.",
    }
}

/// Sanitize provider-owned UI strings; do not use this to rewrite model IDs.
pub(crate) fn safe_display(text: &str, secret: Option<&str>, limit: usize) -> String {
    let text = if let Some(secret) = secret.filter(|secret| !secret.is_empty()) {
        text.replace(secret, "[redacted]")
    } else {
        text.to_owned()
    };
    let mut safe = String::new();
    let mut token = String::new();
    let mut credential_next = false;
    for character in text.chars().chain(std::iter::once(' ')) {
        if character.is_alphanumeric() || "-_./+=:@%?&".contains(character) {
            token.push(character);
        } else {
            if !token.is_empty() {
                let lower = token.trim_matches([':', '=']).to_ascii_lowercase();
                let label = credential_label(&lower);
                let separator_only = !token.chars().any(char::is_alphanumeric);
                let assignment = token.split_once([':', '=']).filter(|(name, rest)| {
                    credential_label(&name.to_ascii_lowercase()) && !rest.is_empty()
                });
                if (credential_next && !label && !separator_only)
                    || credential_shaped(&token)
                    || token.contains("://")
                    || assignment.is_some()
                {
                    safe.push_str("[redacted]");
                } else {
                    safe.push_str(&token);
                }
                if !separator_only {
                    credential_next = label
                        || assignment
                            .is_some_and(|(_, rest)| credential_label(&rest.to_ascii_lowercase()));
                }
                token.clear();
            }
            safe.push(
                if character.is_control()
                    || matches!(character, '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
                {
                    ' '
                } else {
                    character
                },
            );
        }
    }
    safe.trim().chars().take(limit).collect()
}

fn credential_label(text: &str) -> bool {
    matches!(
        text,
        "bearer"
            | "basic"
            | "authorization"
            | "api_key"
            | "apikey"
            | "access_token"
            | "secret"
            | "token"
    )
}

pub(crate) fn known_credential_prefix(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "sk-",
        "sess-",
        "ghp_",
        "gho_",
        "github_pat_",
        "xoxb-",
        "xoxp-",
        "hf_",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
        || (text.starts_with("AIza") && text.len() > 20)
        || (text.starts_with("eyJ") && text.len() > 20)
}

fn credential_shaped(text: &str) -> bool {
    known_credential_prefix(text)
        || (text.len() >= 40
            && text
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_-=+".contains(&b))
            && text.bytes().any(|b| b.is_ascii_digit())
            && text.bytes().any(|b| b.is_ascii_alphabetic()))
}

fn redact_request_text(text: &mut String, value: &Value) {
    match value {
        Value::String(source) if source.len() >= 8 && source.len() <= text.len() => {
            *text = text.replace(source, "[request text]");
        }
        Value::Array(values) => {
            for value in values {
                redact_request_text(text, value);
            }
        }
        Value::Object(values) => {
            for value in values.values() {
                redact_request_text(text, value);
            }
        }
        _ => {}
    }
}

fn is_loopback(url: &reqwest::Url) -> bool {
    url.host_str().is_some_and(|host| {
        host.eq_ignore_ascii_case("localhost")
            || host
                .trim_matches(['[', ']'])
                .parse::<std::net::IpAddr>()
                .is_ok_and(|ip| ip.is_loopback())
    })
}

fn redact_value(value: &mut Value, secret: &str) {
    match value {
        Value::String(text) => *text = text.replace(secret, "[redacted]"),
        Value::Array(values) => values
            .iter_mut()
            .for_each(|value| redact_value(value, secret)),
        Value::Object(values) => {
            // Tool arguments are JSON strings, so string replacement above also
            // prevents an endpoint from reflecting a credential into a proposal.
            for value in values.values_mut() {
                redact_value(value, secret);
            }
        }
        _ => (),
    }
}
