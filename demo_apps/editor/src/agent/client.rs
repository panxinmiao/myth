//! Non-streaming Chat Completions transport. Futures are cancelled by dropping
//! them; no blocking HTTP worker or detached network request is created.
//!
//! Protocol checked against the official reference:
//! https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create

use std::time::Duration;

use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde_json::Value;

use super::protocol::{AgentConfig, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES};

pub(crate) struct ModelClient {
    client: reqwest::Client,
    endpoint: reqwest::Url,
    // Never derive Debug/Serialize for the resolved client or credentials.
    secret: Option<String>,
}

impl ModelClient {
    pub(crate) fn new(config: &AgentConfig, secret: Option<String>) -> Result<Self, String> {
        let endpoint = config.endpoint()?;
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
        let mut response = self
            .client
            .post(self.endpoint.clone())
            .body(body)
            .send()
            .await
            .map_err(|error| {
                if error.is_timeout() {
                    "Model request timed out."
                } else {
                    "Could not contact the model service. Check its address and connection."
                }
            })?;
        let status = response.status();
        if !status.is_success() {
            // Provider error bodies, headers and reqwest errors can echo keys,
            // request text or credential-bearing URLs. Never surface them.
            return Err(format!(
                "Model service returned HTTP {}. Check model, authentication and service configuration.",
                status.as_u16()
            ));
        }
        if response
            .content_length()
            .is_some_and(|length| length > MAX_RESPONSE_BYTES as u64)
        {
            return Err("Model response exceeds 2 MiB.".into());
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| "Could not read the model response.")?
        {
            if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
                return Err("Model response exceeds 2 MiB.".into());
            }
            bytes.extend_from_slice(&chunk);
        }
        let mut value: Value =
            serde_json::from_slice(&bytes).map_err(|_| "Model service returned invalid JSON.")?;
        if let Some(secret) = &self.secret {
            redact_value(&mut value, secret);
        }
        Ok(value)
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
