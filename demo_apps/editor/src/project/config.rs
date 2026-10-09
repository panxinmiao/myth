//! Versioned editor preferences stored only beneath a selected project or the
//! startup working directory. Missing/broken preferences never block scene IO.

use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use myth_scene_io::{Result, SceneIoError};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub const CONFIG_SCHEMA_VERSION: u32 = 1;
pub const MIN_RECOVERY_KEEP: usize = 1;
pub const MAX_RECOVERY_KEEP: usize = 1000;
const MAX_CONFIG_BYTES: u64 = 64 * 1024;
const PROJECT_FILE: &str = "project.json";
const WORKSPACE_FILE: &str = "workspace.json";
pub const MAX_RECENT_PROJECTS: usize = 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecentProject {
    pub name: String,
    /// Standard projects use their directory; legacy projects keep their manifest.
    pub path: PathBuf,
    pub last_opened: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectConfig {
    #[serde(default)]
    pub agent: crate::agent::AgentConfig,
    pub schema_version: u32,
    pub auto_recovery: bool,
    pub recovery_keep: usize,
    #[serde(default)]
    pub editor_camera: crate::viewport::settings::EditorCameraSettings,
    #[serde(default)]
    pub renderer: crate::project::renderer_preferences::RendererPreferences,
    #[serde(default)]
    pub viewport: crate::viewport::controls::ViewportPreferences,
    #[serde(default)]
    pub recent_scenes: std::collections::BTreeMap<myth_project::ProjectId, myth_project::SceneId>,
    #[serde(default)]
    pub asset_favorites: std::collections::BTreeSet<String>,
}

impl Default for ProjectConfig {
    fn default() -> Self {
        Self {
            agent: crate::agent::AgentConfig::default(),
            schema_version: CONFIG_SCHEMA_VERSION,
            auto_recovery: true,
            recovery_keep: 20,
            editor_camera: crate::viewport::settings::EditorCameraSettings::default(),
            renderer: crate::project::renderer_preferences::RendererPreferences::default(),
            viewport: crate::viewport::controls::ViewportPreferences::default(),
            recent_scenes: std::collections::BTreeMap::new(),
            asset_favorites: std::collections::BTreeSet::new(),
        }
    }
}

impl ProjectConfig {
    pub fn validate(&self) -> Result<()> {
        check_version(self.schema_version)?;
        self.agent.validate().map_err(invalid)?;
        self.editor_camera.validate()?;
        self.renderer.validate()?;
        if !(MIN_RECOVERY_KEEP..=MAX_RECOVERY_KEEP).contains(&self.recovery_keep) {
            return Err(invalid(format!(
                "snapshot retention must be within {MIN_RECOVERY_KEEP}..={MAX_RECOVERY_KEEP}"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceConfig {
    pub schema_version: u32,
    /// Asset-browser root, also used while working with standalone scenes.
    pub last_project: Option<PathBuf>,
    /// Formal project directory to reopen; separate from the asset-browser root.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_open_project: Option<PathBuf>,
    /// Compatibility hint for explicitly selected, nonstandard manifest names.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_manifest: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub recent_projects: Vec<RecentProject>,
}

impl Default for WorkspaceConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            last_project: None,
            last_open_project: None,
            last_manifest: None,
            recent_projects: Vec::new(),
        }
    }
}

impl WorkspaceConfig {
    /// Legacy manifest selections retain their identity even when multiple
    /// projects shared a folder. New standard projects are opened by directory.
    #[must_use]
    pub fn project_to_reopen(&self) -> Option<&Path> {
        self.last_manifest
            .as_deref()
            .or(self.last_open_project.as_deref())
    }

    pub fn validate(&self) -> Result<()> {
        check_version(self.schema_version)?;
        for path in self
            .last_project
            .iter()
            .chain(self.last_open_project.iter())
            .chain(self.last_manifest.iter())
            .chain(self.recent_projects.iter().map(|recent| &recent.path))
        {
            let text = path
                .to_str()
                .ok_or_else(|| invalid("remembered project path must be valid Unicode"))?;
            if text.trim().is_empty() || text.contains('\0') {
                return Err(invalid(
                    "remembered project path must be nonempty and contain no NUL",
                ));
            }
        }
        if self.recent_projects.len() > MAX_RECENT_PROJECTS {
            return Err(invalid("too many recent projects"));
        }
        for recent in &self.recent_projects {
            if recent.name.trim().is_empty() || recent.name.contains('\0') {
                return Err(invalid(
                    "recent project names must be nonempty and contain no NUL",
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct ConfigLoad<T> {
    pub config: T,
    /// Missing configuration has no warning. Malformed or inaccessible data is
    /// reported here while the application continues with default preferences.
    pub warning: Option<String>,
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    let message = message.into();
    SceneIoError::Invalid(format!("Editor configuration: {message}"))
}

fn check_version(version: u32) -> Result<()> {
    if version != CONFIG_SCHEMA_VERSION {
        return Err(SceneIoError::Unsupported(format!(
            "editor configuration schema {version} is unsupported; expected {CONFIG_SCHEMA_VERSION}"
        )));
    }
    Ok(())
}

fn is_link(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        false
    }
}

fn ordinary_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    if let Some(text) = path.to_str() {
        if let Some(rest) = text.strip_prefix("\\\\?\\UNC\\") {
            return PathBuf::from(format!("\\\\{rest}"));
        }
        if let Some(rest) = text.strip_prefix("\\\\?\\") {
            return PathBuf::from(rest);
        }
    }
    path
}

fn canonical_directory(path: &Path) -> Result<PathBuf> {
    let metadata = fs::symlink_metadata(path)?;
    if is_link(&metadata) || !metadata.is_dir() {
        return Err(invalid(
            "configuration root must be a real directory, not a link or file",
        ));
    }
    Ok(ordinary_path(fs::canonicalize(path)?))
}

fn config_path(root: &Path, name: &str, create: bool) -> Result<Option<PathBuf>> {
    let root = canonical_directory(root)?;
    let store = root.join(".myth-editor");
    if create {
        match fs::create_dir(&store) {
            Ok(()) => (),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => (),
            Err(error) => return Err(error.into()),
        }
    }
    let metadata = match fs::symlink_metadata(&store) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound && !create => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    if is_link(&metadata) || !metadata.is_dir() {
        return Err(invalid(
            ".myth-editor must be a real directory, not a link or file",
        ));
    }
    let actual = ordinary_path(fs::canonicalize(&store)?);
    if !actual.starts_with(&root) || actual == root {
        return Err(invalid("configuration directory resolves outside its root"));
    }
    let path = actual.join(name);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if is_link(&metadata) || !metadata.is_file() => {
            return Err(invalid(
                "configuration destination must be a regular file, not a link or directory",
            ));
        }
        Ok(_) => (),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => return Err(error.into()),
    }
    Ok(Some(path))
}

fn read_config<T: DeserializeOwned>(root: &Path, name: &str) -> Result<Option<T>> {
    let Some(path) = config_path(root, name, false)? else {
        return Ok(None);
    };
    let file = match fs::File::open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let mut bytes = Vec::new();
    file.take(MAX_CONFIG_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(invalid("configuration exceeds the 64 KiB size limit"));
    }
    Ok(Some(serde_json::from_slice(&bytes)?))
}

fn load<T: DeserializeOwned + Default>(
    root: &Path,
    name: &str,
    validate: impl FnOnce(&mut T) -> Result<()>,
) -> ConfigLoad<T> {
    match read_config::<T>(root, name).and_then(|value| {
        let mut value = value.unwrap_or_default();
        validate(&mut value)?;
        Ok(value)
    }) {
        Ok(config) => ConfigLoad {
            config,
            warning: None,
        },
        Err(error) => ConfigLoad {
            config: T::default(),
            warning: Some(format!(
                "{}: {error}; using default editor preferences",
                root.join(".myth-editor").join(name).display()
            )),
        },
    }
}

/// Missing files return defaults without creating directories. Invalid files
/// remain untouched so loading preferences cannot destroy recoverable settings.
#[must_use]
pub fn load_project(project_root: &Path) -> ConfigLoad<ProjectConfig> {
    load(project_root, PROJECT_FILE, |config: &mut ProjectConfig| {
        config.validate()
    })
}

fn normalize_workspace(config: &mut WorkspaceConfig, startup_dir: &Path) -> Result<()> {
    config.validate()?;
    normalize_recent_projects(config, startup_dir)?;
    for selected in [&mut config.last_project, &mut config.last_open_project] {
        if let Some(project) = selected {
            let path = if project.is_absolute() {
                project.clone()
            } else {
                startup_dir.join(project)
            };
            *selected = Some(canonical_directory(&path)?);
        }
    }
    if let Some(path) = &config.last_manifest {
        config.last_manifest = Some(std::path::absolute(if path.is_absolute() {
            path.clone()
        } else {
            startup_dir.join(path)
        })?);
    }
    Ok(())
}

fn normalize_recent_projects(config: &mut WorkspaceConfig, startup_dir: &Path) -> Result<()> {
    for recent in &mut config.recent_projects {
        // Missing entries stay visible. Reading history never drops unrelated entries
        // merely because a removable disk or an old project is unavailable.
        let path = if recent.path.is_absolute() {
            recent.path.clone()
        } else {
            startup_dir.join(&recent.path)
        };
        recent.path =
            ordinary_path(std::fs::canonicalize(&path).unwrap_or(std::path::absolute(path)?));
    }
    let mut unique = Vec::<RecentProject>::new();
    for recent in std::mem::take(&mut config.recent_projects) {
        if !unique
            .iter()
            .any(|existing| same_project_path(&existing.path, &recent.path))
        {
            unique.push(recent);
        }
    }
    config.recent_projects = unique;
    Ok(())
}

fn same_project_path(left: &Path, right: &Path) -> bool {
    if cfg!(windows) {
        left.to_string_lossy()
            .eq_ignore_ascii_case(&right.to_string_lossy())
    } else {
        left == right
    }
}

/// A deleted or inaccessible remembered project produces a warning and None,
/// allowing the caller to keep its startup scene and choose another project.
#[must_use]
pub fn load_workspace(startup_dir: &Path) -> ConfigLoad<WorkspaceConfig> {
    let mut loaded = load(
        startup_dir,
        WORKSPACE_FILE,
        |config: &mut WorkspaceConfig| {
            config.validate()?;
            normalize_recent_projects(config, startup_dir)
        },
    );
    if loaded.warning.is_none()
        && let Err(error) = normalize_workspace(&mut loaded.config, startup_dir)
    {
        let recent_projects = std::mem::take(&mut loaded.config.recent_projects);
        loaded.config = WorkspaceConfig {
            recent_projects,
            ..WorkspaceConfig::default()
        };
        loaded.warning = Some(format!(
            "The last project is unavailable: {error}. Choose another project from the project manager."
        ));
    }
    loaded
}

fn write_config(root: &Path, name: &str, config: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(config)?;
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err(invalid("configuration exceeds the 64 KiB size limit"));
    }
    let path = config_path(root, name, true)?.expect("write requested a configuration directory");
    let store = path
        .parent()
        .expect("configuration is inside its storage directory");
    let temporary = store.join(format!(".{name}-{}.tmp", uuid::Uuid::new_v4()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let outcome = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        // Recheck destination policy immediately before same-directory publish.
        if config_path(root, name, false)?.as_ref() != Some(&path) {
            return Err(invalid("configuration directory changed while saving"));
        }
        fs::rename(&temporary, &path)?;
        Ok(())
    })();
    if outcome.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    outcome
}

pub fn save_project(project_root: &Path, config: &ProjectConfig) -> Result<()> {
    config.validate()?;
    write_config(project_root, PROJECT_FILE, config)
}

pub fn save_workspace(startup_dir: &Path, config: &WorkspaceConfig) -> Result<()> {
    let mut config = config.clone();
    normalize_workspace(&mut config, startup_dir)?;
    write_config(startup_dir, WORKSPACE_FILE, &config)
}

/// Remember an explicit project selection beneath the startup working directory.
/// This API never writes platform-global user preferences or project resources.
pub fn remember_project(startup_dir: &Path, project_root: Option<&Path>) -> Result<()> {
    let mut config = load_workspace(startup_dir).config;
    config.last_project = project_root.map(Path::to_owned);
    config.last_open_project = None;
    config.last_manifest = None;
    save_workspace(startup_dir, &config)
}

/// Remember a formal project directory separately from the asset-browser root.
/// Nonstandard manifest names are retained only as a legacy selection hint.
pub fn remember_project_selection(
    startup_dir: &Path,
    manifest: Option<&Path>,
    root: &Path,
) -> Result<()> {
    let mut config = load_workspace(startup_dir).config;
    config.last_project = Some(root.to_path_buf());
    config.last_open_project = manifest.map(|_| root.to_path_buf());
    config.last_manifest = manifest
        .filter(|path| {
            path.file_name()
                .is_none_or(|name| name != myth_project::PROJECT_MANIFEST_FILE)
        })
        .map(Path::to_path_buf);
    if let Some(manifest) = manifest {
        let path = if manifest.is_absolute() {
            manifest.to_path_buf()
        } else {
            startup_dir.join(manifest)
        };
        if let Ok(project) = myth_project::ProjectSession::open(path) {
            record_recent_project(&mut config, &project);
        }
    }
    save_workspace(startup_dir, &config)
}

/// Add or refresh one successfully opened project, most recent first.
pub fn record_recent_project(config: &mut WorkspaceConfig, project: &myth_project::ProjectSession) {
    let path = if project
        .path()
        .file_name()
        .is_some_and(|name| name == myth_project::PROJECT_MANIFEST_FILE)
    {
        project.root()
    } else {
        project.path()
    }
    .to_path_buf();
    config
        .recent_projects
        .retain(|recent| !same_project_path(&recent.path, &path));
    let last_opened = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    config.recent_projects.insert(
        0,
        RecentProject {
            name: project.document().name.clone(),
            path,
            last_opened,
        },
    );
    config.recent_projects.truncate(MAX_RECENT_PROJECTS);
}

/// Forget only a history record. No project directory or resource is modified.
pub fn forget_recent_project(startup_dir: &Path, path: &Path) -> Result<Vec<RecentProject>> {
    let mut config = load_workspace(startup_dir).config;
    let path = ordinary_path(std::fs::canonicalize(path).unwrap_or(std::path::absolute(path)?));
    config
        .recent_projects
        .retain(|recent| !same_project_path(&recent.path, &path));
    save_workspace(startup_dir, &config)?;
    Ok(config.recent_projects)
}

/// Compatibility entry point for callers that still identify projects by manifest.
pub fn remember_manifest(startup_dir: &Path, manifest: Option<&Path>, root: &Path) -> Result<()> {
    remember_project_selection(startup_dir, manifest, root)
}
