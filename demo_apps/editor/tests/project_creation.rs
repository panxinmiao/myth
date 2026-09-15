//! Directory project creation publishes complete results and permits retries.
#![cfg(not(target_arch = "wasm32"))]

use std::path::{Path, PathBuf};

use myth_editor::demo_support::scenes::ShowcaseProject;
use myth_editor::project::{layout::StagedProject, workspace};
use myth_project::{ProjectDocument, ProjectRendererSettings, ProjectSession};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let root =
            std::env::temp_dir().join(format!("myth-project-creation-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn staging_directories(&self) -> Vec<PathBuf> {
        std::fs::read_dir(&self.0)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(".myth-project-create-")
            })
            .collect()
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
                .starts_with("myth-project-creation-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn empty(path: &Path) -> bool {
    !path.exists() || std::fs::read_dir(path).unwrap().next().is_none()
}

#[tokio::test]
async fn failed_demo_creation_leaves_no_project_files_and_the_directory_can_be_retried() {
    for already_exists in [false, true] {
        let directory = Directory::new();
        let target = directory.0.join("My Project");
        if already_exists {
            std::fs::create_dir(&target).unwrap();
        }
        let result = Box::pin(workspace::create_showcase_project(
            target.clone(),
            directory.0.join("missing-showcase-assets"),
            ShowcaseProject::Portrait,
            ProjectRendererSettings::default(),
        ))
        .await;
        assert!(result.is_err());
        assert!(empty(&target));
        assert!(directory.staging_directories().is_empty());

        let created = workspace::create_project(
            target.clone(),
            "Retried project".into(),
            ProjectRendererSettings::default(),
        )
        .await
        .unwrap();
        assert!(directory.staging_directories().is_empty());
        assert_eq!(
            std::fs::canonicalize(created.project.root()).unwrap(),
            std::fs::canonicalize(&target).unwrap(),
        );
        let scene_base = std::fs::canonicalize(target.join("scenes")).unwrap();
        assert_eq!(
            std::fs::canonicalize(&created.session.asset_base).unwrap(),
            scene_base
        );
        assert_eq!(
            std::fs::canonicalize(created.loaded.asset_base()).unwrap(),
            scene_base
        );
        let saved = created.session.path.as_ref().unwrap();
        assert_eq!(
            std::fs::canonicalize(saved.parent().unwrap()).unwrap(),
            scene_base
        );
        assert!(
            !std::fs::read_to_string(saved)
                .unwrap()
                .contains(".myth-project-create-")
        );
        assert!(!target.join("code").exists());
        assert!(ProjectSession::open(&target).is_ok());
    }
}

#[test]
fn staging_rejects_existing_content_without_creating_temporary_directories() {
    let directory = Directory::new();
    let target = directory.0.join("existing");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("user.txt"), "keep my content").unwrap();
    assert!(StagedProject::create(&target, ProjectDocument::new("Existing")).is_err());
    assert_eq!(
        std::fs::read_to_string(target.join("user.txt")).unwrap(),
        "keep my content"
    );
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 1);
    assert!(directory.staging_directories().is_empty());
}

#[test]
fn interrupted_build_cleans_only_its_temporary_directory() {
    let directory = Directory::new();
    let target = directory.0.join("interrupted");
    let (project, staging) =
        StagedProject::create(&target, ProjectDocument::new("Pending")).unwrap();
    let temporary = project.root().to_path_buf();
    std::fs::create_dir(temporary.join("code")).unwrap();
    std::fs::write(
        temporary.join("code/partial.rs"),
        "partial generated content",
    )
    .unwrap();
    let unrelated = directory.0.join("unrelated.txt");
    std::fs::write(&unrelated, "outside staging").unwrap();
    drop(staging);
    assert!(!temporary.exists());
    assert!(empty(&target));
    assert_eq!(
        std::fs::read_to_string(unrelated).unwrap(),
        "outside staging"
    );
    assert!(directory.staging_directories().is_empty());
}

#[test]
fn changed_destination_is_preserved_and_completed_staging_is_recoverable() {
    let directory = Directory::new();
    let target = directory.0.join("changed");
    let (mut project, staging) =
        StagedProject::create(&target, ProjectDocument::new("Ready")).unwrap();
    project.save().unwrap();
    let temporary = project.root().to_path_buf();
    std::fs::write(
        target.join("user.txt"),
        "created while project was building",
    )
    .unwrap();
    let error = staging.publish().unwrap_err().to_string();
    assert!(error.contains(&temporary.display().to_string()));
    assert!(error.contains("Open that directory to recover it"));
    assert_eq!(
        std::fs::read_to_string(target.join("user.txt")).unwrap(),
        "created while project was building"
    );
    assert_eq!(std::fs::read_dir(&target).unwrap().count(), 1);
    assert_eq!(
        ProjectSession::open(&temporary).unwrap().document().name,
        "Ready"
    );
    assert_eq!(directory.staging_directories(), vec![temporary]);
}

#[test]
fn unfinished_staging_is_not_reported_as_a_recoverable_complete_project() {
    let directory = Directory::new();
    let target = directory.0.join("unfinished");
    let (project, staging) =
        StagedProject::create(&target, ProjectDocument::new("Pending")).unwrap();
    let temporary = project.root().to_path_buf();
    let error = staging.publish().unwrap_err().to_string();
    assert!(!error.contains("completed project remains"));
    assert!(!temporary.exists());
    assert!(empty(&target));
}

#[test]
fn dropping_a_replaced_temporary_path_does_not_delete_its_new_contents() {
    let directory = Directory::new();
    let target = directory.0.join("destination");
    let (project, staging) =
        StagedProject::create(&target, ProjectDocument::new("Pending")).unwrap();
    let original = project.root().to_path_buf();
    let moved = directory.0.join("moved-temporary-project");
    std::fs::rename(&original, &moved).unwrap();
    std::fs::create_dir(&original).unwrap();
    std::fs::write(original.join("user.txt"), "replacement directory").unwrap();
    drop(staging);
    assert_eq!(
        std::fs::read_to_string(original.join("user.txt")).unwrap(),
        "replacement directory"
    );
    assert!(moved.join("README.md").is_file());
}
