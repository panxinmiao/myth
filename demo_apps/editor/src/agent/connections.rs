//! User-local model connection preferences. This file contains addresses, model
//! names, run budgets, preview image permissions and environment variable names;
//! credentials belong to the OS store.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::AgentConfig;
use super::credential_store::normalize_endpoint;

pub const CONNECTION_SCHEMA_VERSION: u32 = 1;
pub const MAX_CONNECTIONS: usize = 32;
const MAX_CONNECTION_BYTES: usize = 64 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConnectionPreferences {
    pub schema_version: u32,
    pub active_endpoint: Option<String>,
    pub connections: BTreeMap<String, AgentConfig>,
}

impl Default for ConnectionPreferences {
    fn default() -> Self {
        Self {
            schema_version: CONNECTION_SCHEMA_VERSION,
            active_endpoint: None,
            connections: BTreeMap::new(),
        }
    }
}

impl ConnectionPreferences {
    /// Remember this endpoint's configuration and make it the selected service.
    /// Invalid or oversized updates leave the previous preferences intact.
    pub fn upsert(&mut self, config: AgentConfig) -> Result<(), String> {
        self.validate()?;
        config.validate()?;
        let endpoint = normalize_endpoint(&config.base_url)?;
        let mut candidate = self.clone();
        candidate.connections.insert(endpoint.clone(), config);
        candidate.active_endpoint = Some(endpoint);
        candidate.validate()?;
        *self = candidate;
        Ok(())
    }

    #[must_use]
    pub fn selected(&self) -> Option<&AgentConfig> {
        self.active_endpoint
            .as_ref()
            .and_then(|endpoint| self.connections.get(endpoint))
    }

    #[cfg(test)]
    #[must_use]
    pub fn find(&self, base_url: &str) -> Option<&AgentConfig> {
        normalize_endpoint(base_url)
            .ok()
            .and_then(|endpoint| self.connections.get(&endpoint))
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != CONNECTION_SCHEMA_VERSION {
            return Err("Unsupported model connection settings version. Update the editor or restore a compatible settings file; the existing file was not changed.".into());
        }
        if self.connections.len() > MAX_CONNECTIONS {
            return Err("Model connection settings support at most 32 endpoints.".into());
        }
        for (endpoint, config) in &self.connections {
            config.validate()?;
            if normalize_endpoint(&config.base_url)? != *endpoint {
                return Err("A model connection entry does not match its normalized endpoint. Correct the settings file before saving.".into());
            }
        }
        if self
            .active_endpoint
            .as_ref()
            .is_some_and(|endpoint| !self.connections.contains_key(endpoint))
        {
            return Err("The selected model endpoint is missing from the saved connections. Correct the settings file before saving.".into());
        }
        self.encode().map(|_| ())
    }

    fn encode(&self) -> Result<Vec<u8>, String> {
        let bytes = serde_json::to_vec_pretty(self)
            .map_err(|_| "Could not encode model connection settings.".to_owned())?;
        if bytes.len() > MAX_CONNECTION_BYTES {
            return Err("Model connection settings exceed the 64 KiB limit.".into());
        }
        Ok(bytes)
    }
}

/// Resolve the current user's preference location without creating it.
pub fn default_path() -> Result<PathBuf, String> {
    let platform = if cfg!(windows) {
        "windows"
    } else if cfg!(target_os = "macos") {
        "macos"
    } else {
        "linux"
    };
    preference_path(platform, |name| std::env::var_os(name))
}

fn preference_path(
    platform: &str,
    environment: impl Fn(&str) -> Option<OsString>,
) -> Result<PathBuf, String> {
    let directory = |name| {
        environment(name)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    let root = match platform {
        "windows" => directory("LOCALAPPDATA"),
        "macos" => directory("HOME").map(|home| home.join("Library/Application Support")),
        _ => directory("XDG_CONFIG_HOME")
            .or_else(|| directory("HOME").map(|home| home.join(".config"))),
    }
    .filter(|root| root.is_absolute())
    .ok_or_else(|| {
        "The user configuration directory is unavailable. Model connections were not saved."
            .to_owned()
    })?;
    Ok(root.join("MythEditor/agent-connections.json"))
}

/// Missing preferences return an empty collection and never create a file.
/// Malformed, oversized and unsupported files return a diagnostic, not defaults.
pub fn load(path: &Path) -> Result<ConnectionPreferences, String> {
    read_optional(path)?.map_or_else(
        || Ok(ConnectionPreferences::default()),
        |bytes| decode(&bytes),
    )
}

fn decode(bytes: &[u8]) -> Result<ConnectionPreferences, String> {
    // Inspect the version first so a newer schema with additional fields is
    // reported as unsupported. Never include source JSON in a diagnostic.
    let value: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|_| "Model connection settings contain invalid JSON. Repair or move the file before saving; it was not changed.".to_owned())?;
    if value
        .get("schema_version")
        .and_then(serde_json::Value::as_u64)
        != Some(u64::from(CONNECTION_SCHEMA_VERSION))
    {
        return Err("Unsupported or missing model connection settings version. Repair or move the file before saving; it was not changed.".into());
    }
    let preferences: ConnectionPreferences = serde_json::from_value(value)
        .map_err(|_| "Model connection settings do not match the supported format. Only endpoint, model, run budget, preview image permission and API key environment variable names may be stored; repair or move the file before saving.".to_owned())?;
    preferences.validate()?;
    Ok(preferences)
}

fn read_optional(path: &Path) -> Result<Option<Vec<u8>>, String> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "Could not inspect model connection settings: {error}"
            ));
        }
    };
    if !metadata.is_file() || metadata.file_type().is_symlink() {
        return Err(
            "Model connection settings must be a regular file, not a directory or link.".into(),
        );
    }
    if metadata.len() > MAX_CONNECTION_BYTES as u64 {
        return Err("Model connection settings exceed the 64 KiB limit.".into());
    }
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| {
            file.take(MAX_CONNECTION_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|error| format!("Could not read model connection settings: {error}"))?;
    if bytes.len() > MAX_CONNECTION_BYTES {
        return Err("Model connection settings exceed the 64 KiB limit.".into());
    }
    Ok(Some(bytes))
}

/// Merge one connection into the current file and select it. The original disk
/// snapshot is retained across decoding, updating and publication, so a second
/// instance's intervening changes cannot become an accidental new baseline.
pub fn save_connection(path: &Path, config: &AgentConfig) -> Result<ConnectionPreferences, String> {
    let expected = read_optional(path)?;
    let mut preferences = expected
        .as_deref()
        .map_or_else(|| Ok(ConnectionPreferences::default()), decode)?;
    preferences.upsert(config.clone())?;
    publish(path, &preferences, expected.as_deref())?;
    Ok(preferences)
}

/// Publish a complete JSON file only if it still matches the snapshot used to
/// prepare these preferences. Existing broken or newer files are not replaced.
fn publish(
    path: &Path,
    preferences: &ConnectionPreferences,
    expected: Option<&[u8]>,
) -> Result<(), String> {
    preferences.validate()?;
    let bytes = preferences.encode()?;
    if path.file_name().is_none() {
        return Err("Model connection settings need a file destination.".into());
    }
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)
        .map_err(|error| format!("Could not create the model settings directory: {error}"))?;
    let temporary = parent.join(format!(".agent-connections-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("Could not prepare model connection settings: {error}"))?;
    let result = (|| -> Result<(), String> {
        file.write_all(&bytes)
            .and_then(|()| file.sync_all())
            .map_err(|error| format!("Could not write model connection settings: {error}"))?;
        drop(file);
        if read_optional(path)?.as_deref() != expected {
            return Err("Model connection settings changed on disk during saving. Reload them before trying again; the existing file was not changed.".into());
        }
        fs::rename(&temporary, path)
            .map_err(|error| format!("Could not publish model connection settings: {error}"))
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn save(path: &Path, preferences: &ConnectionPreferences) -> Result<(), String> {
        let expected = read_optional(path)?;
        if let Some(expected) = &expected {
            decode(expected)?;
        }
        publish(path, preferences, expected.as_deref())
    }

    struct Directory(PathBuf);

    impl Directory {
        fn new() -> Self {
            Self(
                std::env::temp_dir()
                    .join(format!("myth-model-connections-{}", uuid::Uuid::new_v4())),
            )
        }

        fn path(&self) -> PathBuf {
            self.0.join("MythEditor/agent-connections.json")
        }

        fn write(&self, bytes: &[u8]) {
            fs::create_dir_all(self.path().parent().unwrap()).unwrap();
            fs::write(self.path(), bytes).unwrap();
        }
    }

    impl Drop for Directory {
        fn drop(&mut self) {
            assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
            assert!(
                self.0
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("myth-model-connections-")
            );
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn config(url: &str, model: &str) -> AgentConfig {
        AgentConfig {
            base_url: url.into(),
            model: model.into(),
            api_key_env: "MODEL_SERVICE_KEY".into(),
            ..AgentConfig::default()
        }
    }

    #[test]
    fn absent_preferences_are_read_without_creating_the_directory() {
        let directory = Directory::new();
        assert_eq!(
            load(&directory.path()).unwrap(),
            ConnectionPreferences::default()
        );
        assert!(!directory.0.exists());
    }

    #[test]
    fn preview_image_permission_survives_reopening_when_enabled_or_disabled() {
        for allow_images in [false, true] {
            let directory = Directory::new();
            let mut original = config("https://example.com/v1", "model");
            original.allow_images = allow_images;

            save_connection(&directory.path(), &original).unwrap();
            let reopened = load(&directory.path()).unwrap();
            assert_eq!(reopened.selected(), Some(&original));
            assert_eq!(reopened.selected().unwrap().allow_images, allow_images);
        }
    }

    #[test]
    fn preview_image_permissions_are_saved_independently_for_each_endpoint() {
        let directory = Directory::new();
        let remote = config("https://example.com/v1", "remote-model");
        let mut local = config("http://127.0.0.1:11434/v1", "local-model");
        local.allow_images = true;

        save_connection(&directory.path(), &remote).unwrap();
        save_connection(&directory.path(), &local).unwrap();
        let reopened = load(&directory.path()).unwrap();
        assert_eq!(reopened.selected(), Some(&local));
        assert!(!reopened.find(&remote.base_url).unwrap().allow_images);
        assert!(reopened.find(&local.base_url).unwrap().allow_images);

        save_connection(&directory.path(), reopened.find(&remote.base_url).unwrap()).unwrap();
        let reopened = load(&directory.path()).unwrap();
        assert_eq!(reopened.selected(), Some(&remote));
        assert!(reopened.find(&local.base_url).unwrap().allow_images);
    }

    #[test]
    fn disabling_saved_preview_image_permission_survives_reopening() {
        let directory = Directory::new();
        let mut original = config("https://example.com/v1", "model");
        original.allow_images = true;
        save_connection(&directory.path(), &original).unwrap();

        let mut disabled = load(&directory.path()).unwrap().selected().unwrap().clone();
        disabled.allow_images = false;
        save_connection(&directory.path(), &disabled).unwrap();
        let reopened = load(&directory.path()).unwrap();
        assert_eq!(reopened.connections.len(), 1);
        assert!(!reopened.selected().unwrap().allow_images);
    }

    #[test]
    fn legacy_connections_default_preview_image_permission_to_disabled_without_rewriting() {
        let directory = Directory::new();
        let original = config("https://example.com/v1", "legacy-model");
        let endpoint = normalize_endpoint(&original.base_url).unwrap();
        let mut legacy_config = serde_json::to_value(&original).unwrap();
        legacy_config.as_object_mut().unwrap().remove("allow_images");
        let legacy = serde_json::json!({
            "schema_version": CONNECTION_SCHEMA_VERSION,
            "active_endpoint": &endpoint,
            "connections": {endpoint: legacy_config}
        });
        let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
        directory.write(&legacy_bytes);

        let reopened = load(&directory.path()).unwrap();
        assert!(!reopened.selected().unwrap().allow_images);
        assert_eq!(reopened.selected(), Some(&original));
        assert_eq!(fs::read(directory.path()).unwrap(), legacy_bytes);
    }

    #[test]
    fn legacy_connections_load_default_budgets_then_persist_per_service_limits() {
        let directory = Directory::new();
        let original = config("https://example.com/v1", "legacy-model");
        let endpoint = normalize_endpoint(&original.base_url).unwrap();
        let mut legacy_config = serde_json::to_value(&original).unwrap();
        legacy_config.as_object_mut().unwrap().remove("run_budget");
        let legacy = serde_json::json!({
            "schema_version": CONNECTION_SCHEMA_VERSION,
            "active_endpoint": &endpoint,
            "connections": {endpoint: legacy_config}
        });
        let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
        directory.write(&legacy_bytes);

        let reopened = load(&directory.path()).unwrap();
        assert_eq!(reopened.selected(), Some(&original));
        assert_eq!(fs::read(directory.path()).unwrap(), legacy_bytes);

        let mut customized = original.clone();
        customized.run_budget = super::super::AgentRunBudget {
            max_rounds: 96,
            max_tool_calls: 768,
            max_minutes: 90,
        };
        save_connection(&directory.path(), &customized).unwrap();
        let local = config("http://127.0.0.1:11434/v1", "local-model");
        save_connection(&directory.path(), &local).unwrap();
        let reopened = load(&directory.path()).unwrap();
        assert_eq!(reopened.selected(), Some(&local));
        assert_eq!(reopened.find(&customized.base_url), Some(&customized));
        assert_eq!(reopened.find(&local.base_url), Some(&local));
        let stored: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.path()).unwrap()).unwrap();
        assert_eq!(
            stored["connections"][normalize_endpoint(&customized.base_url).unwrap()]["run_budget"],
            serde_json::json!({"max_rounds":96,"max_tool_calls":768,"max_minutes":90})
        );
    }

    #[test]
    fn invalid_run_budgets_do_not_replace_saved_connections() {
        let directory = Directory::new();
        let original = config("https://example.com/v1", "valid-model");
        let mut preferences = save_connection(&directory.path(), &original).unwrap();
        let previous = preferences.clone();
        let previous_bytes = fs::read(directory.path()).unwrap();
        let mut invalid = original.clone();
        invalid.run_budget.max_rounds = 0;
        assert!(preferences.upsert(invalid.clone()).is_err());
        assert_eq!(preferences, previous);
        assert!(save_connection(&directory.path(), &invalid).is_err());
        assert_eq!(fs::read(directory.path()).unwrap(), previous_bytes);

        let mut corrupted: serde_json::Value = serde_json::from_slice(&previous_bytes).unwrap();
        let endpoint = normalize_endpoint(&original.base_url).unwrap();
        corrupted["connections"][&endpoint]["run_budget"]["max_tool_calls"] = 4097.into();
        let corrupted_bytes = serde_json::to_vec(&corrupted).unwrap();
        directory.write(&corrupted_bytes);
        assert!(load(&directory.path()).is_err());
        assert!(save_connection(&directory.path(), &original).is_err());
        assert_eq!(fs::read(directory.path()).unwrap(), corrupted_bytes);
    }

    #[test]
    fn stale_snapshot_cannot_overwrite_another_instances_new_connection() {
        for file_existed in [false, true] {
            let directory = Directory::new();
            if file_existed {
                save_connection(
                    &directory.path(),
                    &config("https://original.example/v1", "original"),
                )
                .unwrap();
            }
            let expected = read_optional(&directory.path()).unwrap();
            let mut stale = load(&directory.path()).unwrap();
            stale
                .upsert(config("https://first.example/v1", "first"))
                .unwrap();

            let second = config("https://second.example/v1", "second");
            let updated = save_connection(&directory.path(), &second).unwrap();
            let updated_bytes = fs::read(directory.path()).unwrap();
            let error = publish(&directory.path(), &stale, expected.as_deref()).unwrap_err();
            assert!(error.contains("changed on disk"));
            assert_eq!(fs::read(directory.path()).unwrap(), updated_bytes);
            assert_eq!(load(&directory.path()).unwrap(), updated);
            assert_eq!(updated.selected(), Some(&second));
            assert!(updated.find("https://first.example/v1").is_none());

            // Retrying performs a fresh read/merge and keeps the other service.
            let retried = save_connection(
                &directory.path(),
                &config("https://first.example/v1", "first"),
            )
            .unwrap();
            assert_eq!(retried.find("https://second.example/v1"), Some(&second));
            assert!(retried.find("https://first.example/v1").is_some());
            assert_eq!(
                fs::read_dir(directory.path().parent().unwrap())
                    .unwrap()
                    .count(),
                1
            );
        }
    }

    #[test]
    fn endpoint_aliases_update_one_profile_and_last_selection_survives_reopening() {
        let directory = Directory::new();
        let mut preferences = ConnectionPreferences::default();
        preferences
            .upsert(config("https://example.com/v1", "first"))
            .unwrap();
        preferences
            .upsert(config("http://localhost:11434/v1", "local"))
            .unwrap();
        preferences
            .upsert(config("https://EXAMPLE.com:443/v1/", "updated"))
            .unwrap();
        assert_eq!(preferences.connections.len(), 2);
        assert_eq!(
            preferences.find("https://example.com/v1").unwrap().model,
            "updated"
        );
        assert_eq!(preferences.selected().unwrap().model, "updated");
        save(&directory.path(), &preferences).unwrap();
        assert_eq!(load(&directory.path()).unwrap(), preferences);
        let value: serde_json::Value =
            serde_json::from_slice(&fs::read(directory.path()).unwrap()).unwrap();
        for connection in value["connections"].as_object().unwrap().values() {
            let fields = connection.as_object().unwrap();
            assert_eq!(fields.len(), 5);
            assert!(
                fields.contains_key("base_url")
                    && fields.contains_key("model")
                    && fields.contains_key("api_key_env")
                    && fields.contains_key("run_budget")
                    && fields.contains_key("allow_images")
            );
        }
        preferences
            .upsert(config("http://localhost:11434/v1", "local-again"))
            .unwrap();
        save(&directory.path(), &preferences).unwrap();
        assert_eq!(
            load(&directory.path()).unwrap().selected().unwrap().model,
            "local-again"
        );
        assert_eq!(
            fs::read_dir(directory.path().parent().unwrap())
                .unwrap()
                .count(),
            1
        );
    }

    #[test]
    fn invalid_or_newer_files_are_reported_without_echoing_or_replacing_their_contents() {
        let directory = Directory::new();
        for source in [
            "{not-json SECRET_MARKER",
            r#"{"schema_version":2,"active_endpoint":null,"connections":{},"secret":"SECRET_MARKER"}"#,
            r#"{"schema_version":1,"active_endpoint":null,"connections":{},"api_key":"SECRET_MARKER"}"#,
            r#"{"schema_version":1,"active_endpoint":"https://example.com/v1","connections":{"https://example.com/v1":{"base_url":"https://example.com/v1","model":"m","api_key_env":"","api_key":"SECRET_MARKER"}}}"#,
        ] {
            directory.write(source.as_bytes());
            let read_error = load(&directory.path()).unwrap_err();
            let write_error =
                save(&directory.path(), &ConnectionPreferences::default()).unwrap_err();
            assert!(!read_error.contains("SECRET_MARKER"));
            assert!(!write_error.contains("SECRET_MARKER"));
            assert_eq!(fs::read(directory.path()).unwrap(), source.as_bytes());
            assert_eq!(
                fs::read_dir(directory.path().parent().unwrap())
                    .unwrap()
                    .count(),
                1
            );
        }
    }

    #[test]
    fn invalid_profile_and_selection_fail_without_changing_existing_preferences() {
        let directory = Directory::new();
        let mut preferences = ConnectionPreferences::default();
        preferences
            .upsert(config("https://example.com/v1", "valid"))
            .unwrap();
        save(&directory.path(), &preferences).unwrap();
        let previous = preferences.clone();
        assert!(
            preferences
                .upsert(config(
                    "https://secret:SECRET_MARKER@example.com/v1",
                    "invalid"
                ))
                .is_err()
        );
        assert_eq!(preferences, previous);
        let bytes = fs::read(directory.path()).unwrap();
        preferences.active_endpoint = Some("missing".into());
        assert!(save(&directory.path(), &preferences).is_err());
        assert_eq!(fs::read(directory.path()).unwrap(), bytes);
        let mut mismatched = previous;
        let value = mismatched.connections.values().next().unwrap().clone();
        mismatched.connections.clear();
        mismatched
            .connections
            .insert("wrong-identity".into(), value);
        assert!(mismatched.validate().is_err());
    }

    #[test]
    fn profile_count_and_encoded_size_are_bounded_transactionally() {
        let mut preferences = ConnectionPreferences::default();
        for index in 0..MAX_CONNECTIONS {
            preferences
                .upsert(config(&format!("https://service-{index}.example/v1"), "m"))
                .unwrap();
        }
        let previous = preferences.clone();
        assert!(
            preferences
                .upsert(config("https://extra.example/v1", "m"))
                .is_err()
        );
        assert_eq!(preferences, previous);
        let mut large = ConnectionPreferences::default();
        let mut hit_byte_limit = false;
        for index in 0..MAX_CONNECTIONS {
            let previous = large.clone();
            let url = format!("https://service-{index}.example/{}", "x".repeat(1900));
            if large.upsert(config(&url, "m")).is_err() {
                assert_eq!(large, previous);
                hit_byte_limit = true;
                break;
            }
        }
        assert!(hit_byte_limit);
        let directory = Directory::new();
        let oversized = vec![b' '; MAX_CONNECTION_BYTES + 1];
        directory.write(&oversized);
        assert!(load(&directory.path()).is_err());
        assert!(save(&directory.path(), &ConnectionPreferences::default()).is_err());
        assert_eq!(fs::read(directory.path()).unwrap(), oversized);
    }

    #[test]
    fn user_configuration_locations_are_resolved_without_mutating_process_environment() {
        let root = std::env::temp_dir().join("myth-user-location-test");
        let environment = |name: &str| match name {
            "LOCALAPPDATA" => Some(root.join("local").into_os_string()),
            "HOME" => Some(root.join("home").into_os_string()),
            "XDG_CONFIG_HOME" => Some(root.join("xdg").into_os_string()),
            _ => None,
        };
        for (platform, suffix) in [
            ("windows", "local/MythEditor/agent-connections.json"),
            (
                "macos",
                "home/Library/Application Support/MythEditor/agent-connections.json",
            ),
            ("linux", "xdg/MythEditor/agent-connections.json"),
        ] {
            assert_eq!(
                preference_path(platform, environment).unwrap(),
                root.join(suffix)
            );
        }
        assert_eq!(
            preference_path("linux", |name| (name == "HOME")
                .then(|| root.join("home").into_os_string()))
            .unwrap(),
            root.join("home/.config/MythEditor/agent-connections.json")
        );
        assert!(preference_path("windows", |_| None).is_err());
        assert_eq!(
            preference_path("linux", |name| match name {
                "HOME" => Some(root.join("home").into_os_string()),
                "XDG_CONFIG_HOME" => Some("relative-configuration".into()),
                _ => None,
            })
            .unwrap(),
            root.join("home/.config/MythEditor/agent-connections.json"),
        );
        assert!(preference_path("linux", |_| Some("relative-path".into())).is_err());
    }
}
