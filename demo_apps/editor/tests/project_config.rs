//! Editor preferences survive restarts without touching scenes or source assets.
#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::{Path, PathBuf};

use myth_editor::project::config::CONFIG_SCHEMA_VERSION;
use myth_editor::project::config::MAX_RECOVERY_KEEP;
use myth_editor::project::config::ProjectConfig;
use myth_editor::project::config::WorkspaceConfig;
use myth_editor::project::config::load_project;
use myth_editor::project::config::load_workspace;
use myth_editor::project::config::remember_manifest;
use myth_editor::project::config::remember_project;
use myth_editor::project::config::remember_project_selection;
use myth_editor::project::config::save_project;
use myth_editor::project::config::save_workspace;

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-project-config-{}",
            uuid::Uuid::new_v4()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn folder(&self, relative: &str) -> PathBuf {
        let path = self.0.join(relative);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn file(&self, relative: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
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
                .starts_with("myth-editor-project-config-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn assert_no_temporary_files(root: &Path) {
    for entry in fs::read_dir(root.join(".myth-editor")).unwrap() {
        let path = entry.unwrap().path();
        assert!(
            !path
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("tmp")),
            "abandoned temporary configuration: {}",
            path.display()
        );
    }
}

#[test]
fn missing_preferences_use_defaults_without_creating_storage() {
    let directory = Directory::new();
    let project = load_project(&directory.0);
    assert_eq!(project.config, ProjectConfig::default());
    assert!(project.warning.is_none());
    let workspace = load_workspace(&directory.0);
    assert_eq!(workspace.config, WorkspaceConfig::default());
    assert!(workspace.warning.is_none());
    assert!(fs::read_dir(&directory.0).unwrap().next().is_none());
}

#[test]
fn legacy_preferences_default_manifest_and_recent_scene_fields_without_rewriting() {
    let directory = Directory::new();
    let selected = directory.folder("selected");
    let workspace_bytes = serde_json::to_vec(&serde_json::json!({
        "schema_version": 1,
        "last_project": selected,
    }))
    .unwrap();
    let workspace_path = directory.file(".myth-editor/workspace.json", &workspace_bytes);
    let project_bytes = br#"{"schema_version":1,"auto_recovery":false,"recovery_keep":7}"#;
    let project_path = directory.file("selected/.myth-editor/project.json", project_bytes);
    let workspace = load_workspace(&directory.0);
    assert!(workspace.warning.is_none());
    assert!(workspace.config.last_manifest.is_none());
    assert!(workspace.config.last_open_project.is_none());
    assert!(workspace.config.project_to_reopen().is_none());
    assert_eq!(
        fs::canonicalize(workspace.config.last_project.unwrap()).unwrap(),
        fs::canonicalize(&selected).unwrap()
    );
    let project = load_project(&selected);
    assert!(project.warning.is_none());
    assert_eq!(
        project.config,
        ProjectConfig {
            auto_recovery: false,
            recovery_keep: 7,
            ..ProjectConfig::default()
        }
    );
    assert!(project.config.recent_scenes.is_empty());
    assert_eq!(fs::read(workspace_path).unwrap(), workspace_bytes);
    assert_eq!(fs::read(project_path).unwrap(), project_bytes);
}

#[test]
fn agent_preferences_load_legacy_defaults_and_roundtrip_without_touching_scene_files() {
    let directory = Directory::new();
    let legacy_bytes = br#"{"schema_version":1,"auto_recovery":false,"recovery_keep":7}"#;
    let preferences_path = directory.file(".myth-editor/project.json", legacy_bytes);
    let scene_path = directory.0.join("main.mythscene");
    myth_scene_io::SceneDocument::new()
        .save_to_file(&scene_path)
        .unwrap();
    let scene_bytes = fs::read(&scene_path).unwrap();
    let manifest_bytes = b"project manifest remains separate from editor preferences";
    let manifest_path = directory.file(myth_project::PROJECT_MANIFEST_FILE, manifest_bytes);

    let legacy = load_project(&directory.0);
    assert!(legacy.warning.is_none());
    assert_eq!(
        legacy.config.agent,
        myth_editor::agent::AgentConfig::default()
    );
    assert_eq!(fs::read(&preferences_path).unwrap(), legacy_bytes);

    let expected_agent = myth_editor::agent::AgentConfig {
        base_url: "http://127.0.0.1:43123/custom/v1".into(),
        model: "local-scene-authoring-model".into(),
        api_key_env: "MYTH_TEST_AGENT_TOKEN".into(),
        ..myth_editor::agent::AgentConfig::default()
    };
    let expected = ProjectConfig {
        agent: expected_agent.clone(),
        ..legacy.config
    };
    save_project(&directory.0, &expected).unwrap();
    let reopened = load_project(&directory.0);
    assert!(reopened.warning.is_none());
    assert_eq!(reopened.config, expected);

    let stored: serde_json::Value =
        serde_json::from_slice(&fs::read(&preferences_path).unwrap()).unwrap();
    assert_eq!(
        stored["agent"],
        serde_json::json!({
            "base_url": expected_agent.base_url,
            "model": expected_agent.model,
            "api_key_env": expected_agent.api_key_env,
            "run_budget": expected_agent.run_budget,
            "allow_images": expected_agent.allow_images,
        }),
        "agent preferences store connection settings, run budgets, image permission and the environment variable name only"
    );
    assert!(stored.get("api_key").is_none());
    assert!(stored.get("secret").is_none());
    assert_eq!(fs::read(&scene_path).unwrap(), scene_bytes);
    assert_eq!(fs::read(manifest_path).unwrap(), manifest_bytes);
    assert_no_temporary_files(&directory.0);
}

#[test]
fn remembering_a_manifest_keeps_its_legacy_root_and_can_return_to_folder_mode() {
    let directory = Directory::new();
    let startup = directory.folder("workspace");
    let project_root = directory.folder("workspace/项目 A");
    let manifest = directory.file(
        "workspace/项目 A/portrait.myth-project.json",
        b"original project manifest",
    );
    remember_manifest(
        &startup,
        Some(Path::new("项目 A/portrait.myth-project.json")),
        Path::new("项目 A"),
    )
    .unwrap();
    let loaded = load_workspace(&startup);
    assert!(loaded.warning.is_none());
    assert_eq!(
        fs::canonicalize(loaded.config.last_open_project.as_ref().unwrap()).unwrap(),
        fs::canonicalize(&project_root).unwrap()
    );
    assert_eq!(
        loaded.config.project_to_reopen(),
        loaded.config.last_manifest.as_deref()
    );
    assert_eq!(
        fs::canonicalize(loaded.config.last_project.unwrap()).unwrap(),
        fs::canonicalize(&project_root).unwrap()
    );
    let remembered = loaded.config.last_manifest.unwrap();
    assert!(remembered.is_absolute());
    assert_eq!(
        fs::canonicalize(remembered).unwrap(),
        fs::canonicalize(&manifest).unwrap()
    );
    assert_eq!(fs::read(&manifest).unwrap(), b"original project manifest");
    assert!(!project_root.join(".myth-editor").exists());
    remember_manifest(&startup, None, &project_root).unwrap();
    let folder_mode = load_workspace(&startup);
    assert!(folder_mode.warning.is_none());
    assert!(folder_mode.config.last_manifest.is_none());
    assert!(folder_mode.config.project_to_reopen().is_none());
    assert_eq!(
        fs::canonicalize(folder_mode.config.last_project.unwrap()).unwrap(),
        fs::canonicalize(&project_root).unwrap()
    );
    assert_no_temporary_files(&startup);
}

#[test]
fn standard_projects_remember_directories_and_old_manifest_preferences_still_reopen() {
    let directory = Directory::new();
    let startup = directory.folder("workspace");
    let project_root = directory.folder("workspace/standard project");
    let manifest = project_root.join(myth_project::PROJECT_MANIFEST_FILE);
    let project_bytes = b"project data must not be rewritten by preferences";
    fs::write(&manifest, project_bytes).unwrap();
    let config_path = directory.file(
        "workspace/.myth-editor/workspace.json",
        &serde_json::to_vec(&serde_json::json!({
            "schema_version": 1,
            "last_project": "standard project",
            "last_manifest": format!("standard project/{}", myth_project::PROJECT_MANIFEST_FILE),
        }))
        .unwrap(),
    );
    let legacy_bytes = fs::read(&config_path).unwrap();
    let legacy = load_workspace(&startup);
    assert!(legacy.warning.is_none());
    assert_eq!(
        fs::canonicalize(legacy.config.project_to_reopen().unwrap()).unwrap(),
        fs::canonicalize(&manifest).unwrap()
    );
    assert_eq!(
        fs::read(&config_path).unwrap(),
        legacy_bytes,
        "loading old preferences must not rewrite them"
    );

    remember_project_selection(&startup, Some(&manifest), &project_root).unwrap();
    let saved = load_workspace(&startup);
    assert!(saved.warning.is_none());
    assert_eq!(
        fs::canonicalize(saved.config.project_to_reopen().unwrap()).unwrap(),
        fs::canonicalize(&project_root).unwrap()
    );
    assert!(saved.config.last_manifest.is_none());
    let json: serde_json::Value = serde_json::from_slice(&fs::read(&config_path).unwrap()).unwrap();
    assert!(json.get("last_open_project").is_some());
    assert!(json.get("last_manifest").is_none());
    assert_eq!(fs::read(&manifest).unwrap(), project_bytes);

    remember_project_selection(&startup, None, &project_root).unwrap();
    let closed = load_workspace(&startup);
    assert!(closed.config.project_to_reopen().is_none());
    assert!(
        closed.config.last_project.is_some(),
        "closing a project keeps the asset-browser folder"
    );
}

#[test]
fn recent_scenes_are_scoped_by_project_id_when_manifests_share_a_directory() {
    use myth_project::{ProjectDocument, ProjectScene, ProjectSession};

    let directory = Directory::new();
    let project_root = directory.folder("projects");
    let source = directory.file("projects/source.glb", b"unchanged shared source");
    let mut identities = Vec::new();
    let mut originals = vec![(source.clone(), fs::read(source).unwrap())];
    for name in ["first", "second"] {
        let scene_path = project_root.join(format!("{name}.mythscene"));
        myth_scene_io::SceneDocument::new()
            .save_to_file(&scene_path)
            .unwrap();
        let mut document = ProjectDocument::new(name);
        let entry = ProjectScene::new(name, format!("{name}.mythscene"));
        identities.push((document.project_id, entry.id));
        document.startup_scene = Some(entry.id);
        document.scenes.push(entry);
        let manifest = project_root.join(format!("{name}.myth-project.json"));
        let mut project = ProjectSession::create(&manifest, document).unwrap();
        project.save().unwrap();
        originals.push((manifest.clone(), fs::read(manifest).unwrap()));
        originals.push((scene_path.clone(), fs::read(scene_path).unwrap()));
    }
    let mut config = ProjectConfig::default();
    config.recent_scenes.extend(identities.iter().copied());
    save_project(&project_root, &config).unwrap();
    let first_load = load_project(&project_root);
    assert!(first_load.warning.is_none());
    assert_eq!(first_load.config.recent_scenes.len(), 2);
    assert_eq!(
        first_load.config.recent_scenes[&identities[0].0],
        identities[0].1
    );
    assert_eq!(
        first_load.config.recent_scenes[&identities[1].0],
        identities[1].1
    );

    let mut changed = first_load.config;
    let next_scene = myth_project::SceneId::new();
    changed.recent_scenes.insert(identities[0].0, next_scene);
    save_project(&project_root, &changed).unwrap();
    let reloaded = load_project(&project_root);
    assert!(reloaded.warning.is_none());
    assert_eq!(reloaded.config, changed);
    assert_eq!(
        reloaded.config.recent_scenes[&identities[1].0],
        identities[1].1
    );
    for (path, bytes) in originals {
        assert_eq!(
            fs::read(&path).unwrap(),
            bytes,
            "preferences rewrote {}",
            path.display()
        );
    }
    assert_no_temporary_files(&project_root);
}

#[test]
fn project_preferences_replace_atomically_and_remain_project_local() {
    let directory = Directory::new();
    let project_a = directory.folder("项目 A");
    let project_b = directory.folder("project B");
    let source = directory.file("项目 A/source.glb", b"original external resource");
    let scene = directory.file("项目 A/main.scene.json", b"original scene document");
    let recovery = directory.file(
        "项目 A/.myth-editor/recovery/existing.json",
        b"existing recovery metadata",
    );
    save_project(&project_a, &ProjectConfig::default()).unwrap();
    let expected = ProjectConfig {
        auto_recovery: false,
        recovery_keep: 7,
        viewport: myth_editor::viewport::controls::ViewportPreferences {
            show_grid: false,
            show_bounds: false,
            show_cameras: false,
            show_lights: false,
            show_camera_monitor: false,
            show_camera_paths: false,
        },
        ..ProjectConfig::default()
    };
    save_project(&project_a, &expected).unwrap();
    assert_eq!(load_project(&project_a).config, expected);
    assert!(load_project(&project_a).warning.is_none());
    assert_eq!(load_project(&project_b).config, ProjectConfig::default());
    assert!(!project_b.join(".myth-editor").exists());
    assert_eq!(fs::read(source).unwrap(), b"original external resource");
    assert_eq!(fs::read(scene).unwrap(), b"original scene document");
    assert_eq!(fs::read(recovery).unwrap(), b"existing recovery metadata");
    assert!(!project_a.join(".myth-editor/workspace.json").exists());
    assert_no_temporary_files(&project_a);
}

#[test]
fn workspace_remembers_relative_and_external_projects_and_can_clear_selection() {
    let directory = Directory::new();
    let startup = directory.folder("workspace");
    let internal = directory.folder("workspace/项目 A");
    let external = directory.folder("external project");
    remember_project(&startup, Some(Path::new("项目 A"))).unwrap();
    let first = load_workspace(&startup);
    assert!(first.warning.is_none());
    let remembered = first.config.last_project.unwrap();
    assert!(remembered.is_absolute());
    assert_eq!(
        fs::canonicalize(remembered).unwrap(),
        fs::canonicalize(internal).unwrap()
    );
    remember_project(&startup, Some(&external)).unwrap();
    let second = load_workspace(&startup);
    assert!(second.warning.is_none());
    assert_eq!(
        fs::canonicalize(second.config.last_project.unwrap()).unwrap(),
        fs::canonicalize(&external).unwrap()
    );
    assert!(!external.join(".myth-editor").exists());
    remember_project(&startup, None).unwrap();
    assert_eq!(load_workspace(&startup).config, WorkspaceConfig::default());
    assert!(!startup.join(".myth-editor/project.json").exists());
    assert_no_temporary_files(&startup);
}

#[test]
fn corrupted_or_unsupported_project_settings_warn_without_rewriting_the_file() {
    let directory = Directory::new();
    let cases = [
        "{ truncated",
        r#"{"schema_version":2,"auto_recovery":true,"recovery_keep":20}"#,
        r#"{"schema_version":1,"auto_recovery":true,"recovery_keep":0}"#,
        r#"{"schema_version":1,"auto_recovery":true,"recovery_keep":1001}"#,
        r#"{"schema_version":1,"auto_recovery":true,"recovery_keep":1.5}"#,
        r#"{"schema_version":1,"auto_recovery":"yes","recovery_keep":20}"#,
        r#"{"schema_version":1,"auto_recovery":true}"#,
        r#"{"schema_version":1,"auto_recovery":true,"recovery_keep":20,"unrecognized":0}"#,
        r#"{"schema_version":1,"auto_recovery":true,"auto_recovery":false,"recovery_keep":20}"#,
    ];
    for malformed in cases {
        let path = directory.file(".myth-editor/project.json", malformed.as_bytes());
        let loaded = load_project(&directory.0);
        assert_eq!(loaded.config, ProjectConfig::default(), "{malformed}");
        assert!(loaded.warning.unwrap().contains("project.json"));
        assert_eq!(fs::read(path).unwrap(), malformed.as_bytes());
    }
    let oversized = vec![b' '; 64 * 1024 + 1];
    let path = directory.file(".myth-editor/project.json", &oversized);
    let loaded = load_project(&directory.0);
    assert_eq!(loaded.config, ProjectConfig::default());
    assert!(loaded.warning.unwrap().contains("64 KiB"));
    assert_eq!(fs::read(path).unwrap(), oversized);
    assert_no_temporary_files(&directory.0);
}

#[test]
fn invalid_saves_keep_previous_preferences_and_do_not_publish_partial_data() {
    let directory = Directory::new();
    let project = directory.folder("project");
    let config = ProjectConfig {
        recovery_keep: 9,
        ..ProjectConfig::default()
    };
    save_project(&project, &config).unwrap();
    let bytes = fs::read(project.join(".myth-editor/project.json")).unwrap();
    for invalid in [
        ProjectConfig {
            recovery_keep: 0,
            ..config.clone()
        },
        ProjectConfig {
            recovery_keep: MAX_RECOVERY_KEEP + 1,
            ..config.clone()
        },
        ProjectConfig {
            schema_version: CONFIG_SCHEMA_VERSION + 1,
            ..config.clone()
        },
    ] {
        assert!(save_project(&project, &invalid).is_err());
        assert_eq!(
            fs::read(project.join(".myth-editor/project.json")).unwrap(),
            bytes
        );
        assert_eq!(load_project(&project).config, config);
    }
    let untouched = directory.folder("untouched");
    assert!(
        save_project(
            &untouched,
            &ProjectConfig {
                recovery_keep: 0,
                ..config
            }
        )
        .is_err()
    );
    assert!(!untouched.join(".myth-editor").exists());
    assert_no_temporary_files(&project);
}

#[test]
fn deleted_project_or_invalid_workspace_falls_back_without_touching_scene_settings() {
    let directory = Directory::new();
    let startup = directory.folder("startup");
    let selected = directory.folder("selected");
    save_project(
        &startup,
        &ProjectConfig {
            auto_recovery: false,
            ..ProjectConfig::default()
        },
    )
    .unwrap();
    remember_project(&startup, Some(&selected)).unwrap();
    let path = startup.join(".myth-editor/workspace.json");
    let prior = fs::read(&path).unwrap();
    fs::remove_dir(&selected).unwrap();
    let missing = load_workspace(&startup);
    assert_eq!(missing.config, WorkspaceConfig::default());
    assert!(missing.warning.is_some());
    assert_eq!(fs::read(&path).unwrap(), prior);
    assert!(!load_project(&startup).config.auto_recovery);
    for malformed in [
        r#"{"schema_version":2,"last_project":null}"#,
        r#"{"schema_version":1,"last_project":""}"#,
        r#"{"schema_version":1,"last_project":"\u0000"}"#,
        r#"{"schema_version":1,"last_project":null,"last_open_project":""}"#,
        r#"{"schema_version":1,"last_project":null,"global_path":"unexpected"}"#,
    ] {
        fs::write(&path, malformed).unwrap();
        assert!(load_workspace(&startup).warning.is_some());
        assert_eq!(fs::read(&path).unwrap(), malformed.as_bytes());
    }
}

#[test]
fn invalid_workspace_save_preserves_last_selection() {
    let directory = Directory::new();
    let selected = directory.folder("selected");
    remember_project(&directory.0, Some(&selected)).unwrap();
    let path = directory.0.join(".myth-editor/workspace.json");
    let bytes = fs::read(&path).unwrap();
    assert!(remember_project(&directory.0, Some(&directory.0.join("missing"))).is_err());
    for config in [
        WorkspaceConfig {
            schema_version: 0,
            ..WorkspaceConfig::default()
        },
        WorkspaceConfig {
            last_project: Some(PathBuf::new()),
            ..WorkspaceConfig::default()
        },
    ] {
        assert!(save_workspace(&directory.0, &config).is_err());
        assert_eq!(fs::read(&path).unwrap(), bytes);
    }
    assert_no_temporary_files(&directory.0);
}

#[test]
fn configuration_storage_must_be_a_directory_and_destination_must_be_a_file() {
    let directory = Directory::new();
    let root = directory.folder("file store");
    let store = directory.file("file store/.myth-editor", b"unrelated file");
    assert!(save_project(&root, &ProjectConfig::default()).is_err());
    assert!(load_project(&root).warning.is_some());
    assert_eq!(fs::read(store).unwrap(), b"unrelated file");
    let root = directory.folder("directory destination");
    let target = directory.folder("directory destination/.myth-editor/project.json");
    assert!(save_project(&root, &ProjectConfig::default()).is_err());
    assert!(load_project(&root).warning.is_some());
    assert!(target.is_dir());
    assert!(fs::read_dir(target).unwrap().next().is_none());
}

#[test]
fn configuration_links_cannot_redirect_writes_outside_the_selected_root() {
    let directory = Directory::new();
    let root = directory.folder("project");
    let outside = directory.folder("outside");
    let link = root.join(".myth-editor");
    #[cfg(windows)]
    let result = std::os::windows::fs::symlink_dir(&outside, &link);
    #[cfg(not(windows))]
    let result = std::os::unix::fs::symlink(&outside, &link);
    if let Err(error) = result {
        #[cfg(windows)]
        if error.kind() == std::io::ErrorKind::PermissionDenied
            || error.raw_os_error() == Some(1314)
        {
            eprintln!("symlink creation requires an unavailable Windows privilege: {error}");
            return;
        }
        panic!("failed to create test symlink: {error}");
    }
    assert!(load_project(&root).warning.is_some());
    assert!(save_project(&root, &ProjectConfig::default()).is_err());
    assert!(remember_project(&root, None).is_err());
    assert!(fs::read_dir(&outside).unwrap().next().is_none());
    let second = directory.folder("second project");
    directory.folder("second project/.myth-editor");
    let external_file = directory.file("outside/external.json", b"external configuration");
    let destination = second.join(".myth-editor/project.json");
    #[cfg(windows)]
    std::os::windows::fs::symlink_file(&external_file, &destination).unwrap();
    #[cfg(not(windows))]
    std::os::unix::fs::symlink(&external_file, &destination).unwrap();
    assert!(load_project(&second).warning.is_some());
    assert!(save_project(&second, &ProjectConfig::default()).is_err());
    assert_eq!(fs::read(external_file).unwrap(), b"external configuration");
}
