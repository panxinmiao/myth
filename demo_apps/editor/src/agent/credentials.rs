//! A password entered for this editor session, separate from saved preferences.

use super::AgentConfig;

pub(crate) fn resolve_api_key(
    config: &AgentConfig,
    api_key: Option<String>,
) -> Result<Option<String>, String> {
    if api_key.is_some() || config.api_key_env.is_empty() {
        Ok(api_key)
    } else {
        std::env::var(&config.api_key_env).map(Some)
            .map_err(|_| "Paste an API key for this editor session, or configure the named environment variable. Clear the variable name for a service without authentication.".into())
    }
}

#[derive(Clone, Default)]
pub struct SessionApiKey {
    value: String,
    service: String,
}

impl std::fmt::Debug for SessionApiKey {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("SessionApiKey([redacted])")
    }
}

impl SessionApiKey {
    /// Changing the destination must never reuse a pasted credential.
    pub(crate) fn edit_for(&mut self, base_url: &str) -> &mut String {
        if self.service != base_url.trim() {
            self.value.clear();
            self.service = base_url.trim().into();
        }
        &mut self.value
    }

    pub(crate) fn resolve_for(&self, base_url: &str) -> Option<String> {
        (self.service == base_url.trim() && !self.value.trim().is_empty())
            .then(|| self.value.trim().to_owned())
    }

    pub fn clear(&mut self) {
        self.value.clear();
        self.service.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::SessionApiKey;

    #[test]
    fn pasted_key_is_redacted_bound_to_its_service_and_clearable() {
        let mut key = SessionApiKey::default();
        let service = "https://example.test/v1";
        *key.edit_for(service) = "  test-only-credential  ".into();
        assert_eq!(
            key.resolve_for(service).as_deref(),
            Some("test-only-credential")
        );
        assert!(!format!("{key:?}").contains("test-only-credential"));
        assert!(key.resolve_for("https://other.test/v1").is_none());
        assert!(key.edit_for("https://other.test/v1").is_empty());
        assert!(key.resolve_for(service).is_none());
        *key.edit_for(service) = "test-only-credential".into();
        key.clear();
        assert!(key.resolve_for(service).is_none());
    }
}
