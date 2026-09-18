//! User-level connection preferences and OS credentials, loaded off the UI thread.

use super::EditorApp;
use crate::agent::{AgentConfig, SessionApiKey, connections, credential_store};
use tokio::task::JoinHandle;

#[derive(Default)]
pub(super) struct ConnectionWorkspace {
    pending: Option<PendingConnection>,
    pub(super) refresh_models: bool,
}

struct PendingConnection {
    scope: AgentConfig,
    task: JoinHandle<Result<ConnectionResult, String>>,
}

// Never derive Debug here: a completed OS load may contain a credential.
struct ConnectionResult {
    config: Option<AgentConfig>,
    preferences: Option<connections::ConnectionPreferences>,
    key: KeyUpdate,
    notice: String,
    refresh_models: bool,
}

enum KeyUpdate {
    Keep,
    Replace(Option<SessionApiKey>),
}

fn load_key(config: &AgentConfig) -> Result<Option<SessionApiKey>, String> {
    if !credential_store::is_supported() {
        return Ok(None);
    }
    credential_store::load(&config.base_url).map(|value| {
        value.map(|value| {
            let mut key = SessionApiKey::default();
            *key.edit_for(&config.base_url) = value;
            key
        })
    })
}

fn key_result(config: &AgentConfig, refresh_models: bool) -> ConnectionResult {
    let (key, notice) = match load_key(config) {
        Ok(Some(key)) => (Some(key), "Saved key restored from this computer.".into()),
        Ok(None) => (
            None,
            "No saved key for this service. Paste a key or use its environment variable.".into(),
        ),
        Err(error) => (None, error),
    };
    ConnectionResult {
        config: None,
        preferences: None,
        key: KeyUpdate::Replace(key),
        notice,
        refresh_models,
    }
}

fn install_result(
    ui: &mut crate::agent::panel::AgentUiState,
    scope: &AgentConfig,
    result: ConnectionResult,
) -> Result<bool, String> {
    if scope != &ui.config {
        return Err("Connection changed; its pending key was not installed. Restore or save the current connection again.".into());
    }
    if let Some(config) = result.config {
        ui.config = config;
    }
    if let Some(preferences) = result.preferences {
        ui.saved_connections = preferences.connections.into_values().collect();
    }
    if let KeyUpdate::Replace(key) = result.key {
        ui.session_key = key.unwrap_or_default();
        ui.reset_models();
    }
    ui.connection_status = result.notice;
    Ok(result.refresh_models)
}

impl EditorApp {
    fn start_connection_task(
        &mut self,
        work: impl FnOnce() -> Result<ConnectionResult, String> + Send + 'static,
    ) {
        self.ui_state.agent.connection_busy = true;
        self.ui_state.agent.connection_status = "Updating local connection…".into();
        self.agent.connections.pending = Some(PendingConnection {
            scope: self.ui_state.agent.config.clone(),
            task: tokio::task::spawn_blocking(work),
        });
    }

    pub(super) fn initialize_agent_connections(&mut self) {
        let fallback = self.ui_state.agent.config.clone();
        self.start_connection_task(move || {
            let preferences = connections::load(&connections::default_path()?)?;
            let config = preferences.selected().cloned().unwrap_or(fallback);
            let mut result = key_result(&config, false);
            result.config = Some(config);
            result.preferences = Some(preferences);
            Ok(result)
        });
    }

    pub(super) fn select_agent_connection(&mut self, config: AgentConfig) {
        if self.ui_state.agent.connection_busy || self.ui_state.agent.running {
            return;
        }
        self.ui_state.agent.config = config.clone();
        self.ui_state.agent.session_key.clear();
        self.reset_agent_models();
        self.ui_state.agent.connection_status.clear();
        // Custom is initially empty. Let the user finish the address before
        // loading a key; never query credentials for each typed character.
        if config.validate_connection().is_err() {
            return;
        }
        self.start_connection_task(move || Ok(key_result(&config, true)));
    }

    pub(super) fn restore_agent_key(&mut self) {
        if self.ui_state.agent.connection_busy || self.ui_state.agent.running {
            return;
        }
        let config = self.ui_state.agent.config.clone();
        self.ui_state.agent.session_key.clear();
        self.reset_agent_models();
        self.start_connection_task(move || Ok(key_result(&config, false)));
    }

    pub(super) fn save_agent_connection(&mut self) {
        if self.ui_state.agent.connection_busy || self.ui_state.agent.running {
            return;
        }
        let config = self.ui_state.agent.config.clone();
        let key = self.ui_state.agent.session_key.clone();
        // Saving immediately after a paste must not swallow the pending
        // model-directory lookup while local storage owns the controls.
        if self.ui_state.agent.models_auto_refresh_at.take().is_some() {
            self.agent.connections.refresh_models = true;
        }
        self.start_connection_task(move || {
            config.validate()?;
            let path = connections::default_path()?;
            let preferences = connections::save_connection(&path, &config)?;
            let notice = match key.resolve_for(&config.base_url) {
                Some(key) if credential_store::is_supported() => {
                    match credential_store::save(&config.base_url, &key) {
                        Ok(()) => "Connection saved. API key stored in Windows Credential Manager.".into(),
                        Err(error) => format!("Connection settings saved, but the API key was not saved: {error}"),
                    }
                }
                Some(_) => "Connection settings saved. This platform does not support persistent keys yet; the key remains available for this session.".into(),
                None => "Connection settings saved. Any previously saved key was kept; use Forget saved key to remove it.".into(),
            };
            Ok(ConnectionResult {
                config: None,
                preferences: Some(preferences),
                key: KeyUpdate::Keep,
                notice,
                refresh_models: false,
            })
        });
    }

    pub(super) fn forget_agent_key(&mut self) {
        if self.ui_state.agent.connection_busy || self.ui_state.agent.running {
            return;
        }
        let config = self.ui_state.agent.config.clone();
        self.ui_state.agent.session_key.clear();
        self.reset_agent_models();
        self.start_connection_task(move || {
            credential_store::delete(&config.base_url)?;
            Ok(ConnectionResult {
                config: None,
                preferences: None,
                key: KeyUpdate::Replace(None),
                notice: "Saved key removed; the input was cleared. Connection settings and environment variables were kept.".into(),
                refresh_models: false,
            })
        });
    }

    pub(super) fn poll_agent_connection(&mut self) {
        if !self
            .agent
            .connections
            .pending
            .as_ref()
            .is_some_and(|pending| pending.task.is_finished())
        {
            return;
        }
        let pending = self
            .agent
            .connections
            .pending
            .take()
            .expect("finished connection task");
        self.ui_state.agent.connection_busy = false;
        let deferred_refresh = std::mem::take(&mut self.agent.connections.refresh_models);
        let result = pollster::block_on(pending.task)
            .map_err(|_| "Local connection operation could not finish.".to_owned())
            .and_then(std::convert::identity);
        if pending.scope != self.ui_state.agent.config {
            self.ui_state.agent.connection_status = "Connection changed; its pending key was not installed. Restore or save the current connection again.".into();
            return;
        }
        match result {
            Ok(result) => match install_result(&mut self.ui_state.agent, &pending.scope, result) {
                Ok(refresh) if refresh || deferred_refresh => {
                    self.agent_action(crate::agent::panel::AgentCommand::RefreshModels);
                }
                Ok(_) => {}
                Err(error) => self.ui_state.agent.connection_status = error,
            },
            Err(error) => {
                self.ui_state.agent.connection_status = error;
                if deferred_refresh {
                    self.agent_action(crate::agent::panel::AgentCommand::RefreshModels);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::panel::AgentUiState;

    fn restored(config: &AgentConfig) -> ConnectionResult {
        let mut key = SessionApiKey::default();
        *key.edit_for(&config.base_url) = "fake-restored-key".into();
        ConnectionResult {
            config: Some(config.clone()),
            preferences: None,
            key: KeyUpdate::Replace(Some(key)),
            notice: "Restored".into(),
            refresh_models: false,
        }
    }

    #[test]
    fn late_credential_result_cannot_replace_another_connection_or_its_key() {
        let old = AgentConfig::default();
        let mut ui = AgentUiState::default();
        ui.config.base_url = "https://another.example/v1".into();
        *ui.session_key.edit_for(&ui.config.base_url) = "current-session-key".into();
        let before = ui.config.clone();
        assert!(install_result(&mut ui, &old, restored(&old)).is_err());
        assert_eq!(ui.config, before);
        assert_eq!(
            ui.session_key.resolve_for(&before.base_url).as_deref(),
            Some("current-session-key")
        );
        assert!(ui.session_key.resolve_for(&old.base_url).is_none());
    }

    #[test]
    fn startup_restore_installs_scoped_key_without_scheduling_network() {
        let mut ui = AgentUiState::default();
        let scope = ui.config.clone();
        let mut saved = scope.clone();
        saved.base_url = "https://saved.example/v1".into();
        saved.model = "saved-model".into();
        saved.allow_images = true;
        assert!(!install_result(&mut ui, &scope, restored(&saved)).unwrap());
        assert_eq!(ui.config, saved);
        assert_eq!(
            ui.session_key.resolve_for(&saved.base_url).as_deref(),
            Some("fake-restored-key")
        );
        assert!(ui.session_key.resolve_for(&scope.base_url).is_none());
        assert!(ui.models_auto_refresh_at.is_none());
        assert!(!format!("{ui:?}").contains("fake-restored-key"));
    }

    #[test]
    fn restoring_another_connection_replaces_its_image_permission() {
        for allowed in [true, false] {
            let mut ui = AgentUiState::default();
            ui.config.allow_images = !allowed;
            let scope = ui.config.clone();
            let mut saved = scope.clone();
            saved.base_url = "https://saved.example/v1".into();
            saved.allow_images = allowed;
            assert!(!install_result(&mut ui, &scope, restored(&saved)).unwrap());
            assert_eq!(ui.config.allow_images, allowed);
            assert!(ui.models_auto_refresh_at.is_none());
        }
    }
}
