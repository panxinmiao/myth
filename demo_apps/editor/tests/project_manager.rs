//! Creation drafts, destination checks and recent-project history are independent
//! of the GPU/window lifecycle and cannot delete a user's project contents.
#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::PathBuf;

use myth_editor::project::config::{self, WorkspaceConfig};
use myth_editor::project::manager::{CreateProjectDraft, ProjectManagerState, ProjectTemplate};
use myth_editor::project::workspace;
use myth_project::{ProjectDocument, ProjectRendererSettings, ProjectSession};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-project-manager-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn project(&self, directory: &str, name: &str) -> ProjectSession {
        let mut project =
            ProjectSession::create_in_directory(self.0.join(directory), ProjectDocument::new(name))
                .unwrap();
        project.save().unwrap();
        project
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
                .starts_with("myth-project-manager-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn draft_and_cancel_do_not_create_folders_or_change_the_creation_snapshot() {
    let directory = Directory::new();
    let mut state = ProjectManagerState::default();
    state.begin_creation(&directory.0, ProjectTemplate::Basic3D);
    let draft = state.draft.as_mut().unwrap();
    assert!(draft.create_subdirectory);
    draft.name = "My display name / 项目".into();
    draft.directory_name = "project-on-disk".into();
    let request = draft.request();
    assert_eq!(
        request.destination().unwrap(),
        directory.0.join("project-on-disk")
    );
    draft.name = "Later edits".into();
    draft.directory_name = "different-directory".into();
    state.cancel_creation();
    assert!(state.draft.is_none());
    assert!(state.open);
    assert_eq!(request.name, "My display name / 项目");
    assert_eq!(
        request.destination().unwrap(),
        directory.0.join("project-on-disk")
    );
    assert_eq!(fs::read_dir(&directory.0).unwrap().count(), 0);
}

#[test]
fn destination_validation_rejects_conflicts_traversal_and_invalid_names_without_writing() {
    let directory = Directory::new();
    let draft = CreateProjectDraft::new(&directory.0, ProjectTemplate::Empty);
    let mut request = draft.request();
    for name in [
        "../escape",
        "nested/folder",
        "nested\\folder",
        ".",
        "..",
        "CON",
        "LPT1.txt",
        "name.",
        "name ",
        "bad:name",
        "",
    ] {
        request.directory_name = name.into();
        assert!(
            request.destination().is_err(),
            "accepted invalid directory name: {name}"
        );
    }
    request.directory_name = "reserved".into();
    fs::create_dir(directory.0.join("reserved")).unwrap();
    let source = directory.0.join("reserved/source.bin");
    fs::write(&source, "keep me").unwrap();
    assert!(
        request
            .destination()
            .unwrap_err()
            .contains("contains files")
    );
    assert_eq!(fs::read_to_string(&source).unwrap(), "keep me");
    request.directory_name = "source-file".into();
    fs::write(directory.0.join("source-file"), "not a directory").unwrap();
    assert!(request.destination().is_err());
    request.directory_name = "valid".into();
    request.name.clear();
    assert!(request.destination().is_err());
    request.name = "Valid".into();
    request.parent = directory.0.join("missing-parent");
    assert!(request.destination().is_err());
    assert!(!request.parent.exists());
}

#[tokio::test]
async fn wizard_creates_named_empty_and_basic_projects_with_standard_layout_and_optional_rust() {
    let directory = Directory::new();
    for template in [ProjectTemplate::Empty, ProjectTemplate::Basic3D] {
        let mut draft = CreateProjectDraft::new(&directory.0, template);
        draft.name = format!("Friendly {} title", template.label());
        draft.directory_name = format!("{}-folder", template.label());
        let request = draft.request();
        let path = request.destination().unwrap();
        assert!(!path.exists());
        let created =
            workspace::create_from_request(request.clone(), ProjectRendererSettings::default())
                .await
                .unwrap();
        assert_eq!(created.project.document().name, request.name);
        assert_eq!(created.project.root().file_name(), path.file_name());
        assert_eq!(created.project.document().scenes.len(), 1);
        assert!(created.project.document().startup_scene.is_some());
        assert_eq!(
            created.session.document.nodes.is_empty(),
            template == ProjectTemplate::Empty
        );
        assert!(!created.session.is_dirty());
        assert!(created.project.document().rust.is_none());
        for entry in [
            "project.myth-project.json",
            "README.md",
            ".gitignore",
            "scenes/main.mythscene",
        ] {
            assert!(path.join(entry).is_file(), "missing {entry}");
        }
        assert!(path.join("assets").is_dir());
        assert!(!path.join("code").exists());
        assert!(
            workspace::create_from_request(request, ProjectRendererSettings::default())
                .await
                .is_err()
        );
        assert_eq!(
            ProjectSession::open(&path).unwrap().document().name,
            created.project.document().name
        );
    }
}

#[tokio::test]
async fn explicit_empty_folder_mode_and_creation_time_collision_are_checked() {
    let directory = Directory::new();
    let parent = directory.0.join("chosen-empty-folder");
    fs::create_dir(&parent).unwrap();
    let mut draft = CreateProjectDraft::new(&parent, ProjectTemplate::Empty);
    draft.create_subdirectory = false;
    let request = draft.request();
    assert_eq!(request.destination().unwrap(), parent);
    let source = parent.join("new-file.txt");
    fs::write(&source, "appeared after validation").unwrap();
    assert!(
        workspace::create_from_request(request.clone(), ProjectRendererSettings::default())
            .await
            .is_err()
    );
    assert_eq!(
        fs::read_to_string(&source).unwrap(),
        "appeared after validation"
    );
    fs::remove_file(&source).unwrap();
    let created = workspace::create_from_request(request, ProjectRendererSettings::default())
        .await
        .unwrap();
    assert_eq!(
        fs::canonicalize(created.project.root()).unwrap(),
        fs::canonicalize(parent).unwrap()
    );
}

#[test]
fn recent_projects_persist_deduplicate_refresh_names_and_forget_without_deleting() {
    let directory = Directory::new();
    let first = directory.project("first", "First display name");
    let mut second = directory.project("second", "Second display name");
    for project in [&first, &second, &first] {
        config::remember_project_selection(&directory.0, Some(project.path()), project.root())
            .unwrap();
    }
    let loaded = config::load_workspace(&directory.0);
    assert!(loaded.warning.is_none());
    assert_eq!(loaded.config.recent_projects.len(), 2);
    assert_eq!(loaded.config.recent_projects[0].name, "First display name");
    second.document_mut().name = "Renamed display title".into();
    second.save().unwrap();
    config::remember_project_selection(&directory.0, Some(second.path()), second.root()).unwrap();
    let history = config::load_workspace(&directory.0).config.recent_projects;
    assert_eq!(history[0].name, "Renamed display title");
    let bytes = fs::read(second.path()).unwrap();
    let remaining = config::forget_recent_project(&directory.0, &history[0].path).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].name, "First display name");
    assert_eq!(fs::read(second.path()).unwrap(), bytes);
    assert!(ProjectSession::open(second.root()).is_ok());
    config::remember_project_selection(&directory.0, None, first.root()).unwrap();
    assert!(
        config::load_workspace(&directory.0)
            .config
            .project_to_reopen()
            .is_none()
    );
    assert_eq!(
        config::load_workspace(&directory.0).config.recent_projects,
        remaining
    );
}

#[test]
fn missing_last_project_does_not_erase_other_recent_projects_or_rewrite_preferences() {
    let directory = Directory::new();
    let first = directory.project("first", "First");
    let second = directory.project("second", "Second");
    for project in [&first, &second] {
        config::remember_project_selection(&directory.0, Some(project.path()), project.root())
            .unwrap();
    }
    let preferences = directory.0.join(".myth-editor/workspace.json");
    let bytes = fs::read(&preferences).unwrap();
    fs::remove_file(second.path()).unwrap();
    fs::remove_dir(second.root()).unwrap();
    let loaded = config::load_workspace(&directory.0);
    assert!(loaded.warning.is_some());
    assert!(loaded.config.project_to_reopen().is_none());
    assert_eq!(loaded.config.recent_projects.len(), 2);
    assert_eq!(loaded.config.recent_projects[0].name, "Second");
    assert!(!loaded.config.recent_projects[0].path.exists());
    assert_eq!(fs::read(&preferences).unwrap(), bytes);
    let remaining =
        config::forget_recent_project(&directory.0, &loaded.config.recent_projects[0].path)
            .unwrap();
    assert_eq!(remaining.len(), 1);
    assert!(first.path().is_file());
}

#[test]
fn recent_history_is_bounded_and_preserves_legacy_manifest_identity() {
    let directory = Directory::new();
    let mut config = WorkspaceConfig::default();
    for index in 0..config::MAX_RECENT_PROJECTS + 3 {
        let project = directory.project(&format!("project-{index}"), &format!("Project {index}"));
        config::record_recent_project(&mut config, &project);
    }
    assert_eq!(config.recent_projects.len(), config::MAX_RECENT_PROJECTS);
    assert_eq!(config.recent_projects[0].name, "Project 22");
    let mut first = ProjectSession::create(
        directory.0.join("first.myth-project.json"),
        ProjectDocument::new("Legacy first"),
    )
    .unwrap();
    first.save().unwrap();
    let mut second = ProjectSession::create(
        directory.0.join("second.myth-project.json"),
        ProjectDocument::new("Legacy second"),
    )
    .unwrap();
    second.save().unwrap();
    config::record_recent_project(&mut config, &first);
    config::record_recent_project(&mut config, &second);
    assert_ne!(
        config.recent_projects[0].path,
        config.recent_projects[1].path
    );
    config::save_workspace(&directory.0, &config).unwrap();
    assert_eq!(
        config::load_workspace(&directory.0).config.recent_projects,
        config.recent_projects
    );
}

#[test]
fn asset_favorites_are_persistent_and_scoped_to_the_selected_project() {
    let directory = Directory::new();
    let first = directory.project("first-favorites", "First");
    let second = directory.project("second-favorites", "Second");
    let mut settings = config::ProjectConfig::default();
    settings.asset_favorites.insert("asset-a".into());
    settings.asset_favorites.insert("asset-b".into());
    config::save_project(first.root(), &settings).unwrap();
    assert_eq!(
        config::load_project(first.root()).config.asset_favorites,
        settings.asset_favorites
    );
    assert!(
        config::load_project(second.root())
            .config
            .asset_favorites
            .is_empty()
    );
}
