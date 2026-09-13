use std::{
    fs,
    path::{Path, PathBuf},
};

use myth_project::{
    MAX_PROJECT_BYTES, PROJECT_SCHEMA_VERSION, ProjectDocument, ProjectId, ProjectScene,
    ProjectSession, SceneId,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let root = std::env::temp_dir().join(format!("myth-project-test-{}", ProjectId::new()));
        fs::create_dir(&root).unwrap();
        Self(root)
    }

    fn manifest(&self) -> PathBuf {
        self.0.join("test.myth-project.json")
    }

    fn scene(&self, relative: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, bytes).unwrap();
        path
    }

    fn project(&self) -> ProjectSession {
        ProjectSession::create(self.manifest(), ProjectDocument::new("Example")).unwrap()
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
                .starts_with("myth-project-test-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn one_scene() -> ProjectDocument {
    let mut document = ProjectDocument::new("Example");
    let scene = ProjectScene::new("Main", "scenes/main.mythscene");
    document.startup_scene = Some(scene.id);
    document.scenes.push(scene);
    document
}

#[test]
fn persistent_ids_use_uuid_strings_and_reject_malformed_inputs() {
    let project = ProjectId::new();
    let scene = SceneId::new();
    assert_ne!(scene, SceneId::new());
    assert_eq!(project.to_string().parse::<ProjectId>().unwrap(), project);
    assert_eq!(scene.to_string().parse::<SceneId>().unwrap(), scene);
    assert_eq!(
        serde_json::from_str::<ProjectId>(&serde_json::to_string(&project).unwrap()).unwrap(),
        project
    );
    assert!(serde_json::from_str::<SceneId>("\"display-name\"").is_err());
    assert!(serde_json::from_str::<ProjectId>("7").is_err());
}

#[test]
fn empty_project_can_be_saved_without_startup_scene() {
    let directory = Directory::new();
    let mut project = directory.project();
    let id = project.document().project_id;
    assert!(project.is_dirty());
    project.save().unwrap();
    assert!(!project.is_dirty());
    let reopened = ProjectSession::open(project.path()).unwrap();
    assert_eq!(reopened.document().project_id, id);
    assert_eq!(reopened.document().schema_version, PROJECT_SCHEMA_VERSION);
    assert!(reopened.document().scenes.is_empty());
    assert_eq!(reopened.document().startup_scene, None);
    assert!(!reopened.is_dirty());
}

#[test]
fn dirty_state_tracks_saved_content_and_clones_remain_isolated() {
    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    let mut candidate = project.clone();
    candidate.document_mut().name = "Changed".into();
    assert!(candidate.is_dirty());
    assert!(!project.is_dirty());
    assert_eq!(project.document().name, "Example");
    candidate.document_mut().name = "Example".into();
    assert!(!candidate.is_dirty());
}

#[test]
fn catalog_save_preserves_scene_contents_and_resource_base() {
    let directory = Directory::new();
    let bytes = b"{\"texture\":\"../textures/source.png\"}";
    let scene_path = directory.scene("scenes/main.mythscene", bytes);
    let resource_path = directory.scene("textures/source.png", b"original resource");
    let mut project = ProjectSession::create(directory.manifest(), one_scene()).unwrap();
    let id = project.document().scenes[0].id;
    project.save().unwrap();
    let reopened = ProjectSession::open(directory.manifest()).unwrap();
    let resolved = reopened.resolve_scene(id).unwrap();
    assert_eq!(
        fs::canonicalize(resolved.parent().unwrap()).unwrap(),
        fs::canonicalize(directory.0.join("scenes")).unwrap()
    );
    assert_eq!(
        fs::canonicalize(resolved).unwrap(),
        fs::canonicalize(&scene_path).unwrap()
    );
    assert_eq!(fs::read(scene_path).unwrap(), bytes);
    assert_eq!(fs::read(resource_path).unwrap(), b"original resource");
}

#[test]
fn rename_move_and_duplicate_preserve_the_correct_identities() {
    let directory = Directory::new();
    directory.scene("scenes/main.mythscene", b"main");
    let mut project = ProjectSession::create(directory.manifest(), one_scene()).unwrap();
    project.save().unwrap();
    let project_id = project.document().project_id;
    let main_id = project.document().scenes[0].id;
    directory.scene("scenes/moved.mythscene", b"main");
    let main = project.document_mut().scene_mut(main_id).unwrap();
    main.name = "Renamed".into();
    main.path = "scenes/moved.mythscene".into();
    let duplicate = ProjectScene::new("Copy", "scenes/copy.mythscene");
    let duplicate_id = duplicate.id;
    directory.scene("scenes/copy.mythscene", b"main");
    project.document_mut().scenes.push(duplicate);
    project.save().unwrap();
    let reopened = ProjectSession::open(directory.manifest()).unwrap();
    assert_eq!(reopened.document().project_id, project_id);
    assert_eq!(reopened.document().scene(main_id).unwrap().name, "Renamed");
    assert_ne!(main_id, duplicate_id);
    assert_eq!(reopened.document().startup_scene, Some(main_id));
}

#[test]
fn removing_a_catalog_entry_does_not_delete_any_file() {
    let directory = Directory::new();
    let source = directory.scene("scenes/main.mythscene", b"scene");
    let mut project = ProjectSession::create(directory.manifest(), one_scene()).unwrap();
    project.save().unwrap();
    project.document_mut().scenes.clear();
    project.document_mut().startup_scene = None;
    project.save().unwrap();
    assert_eq!(fs::read(source).unwrap(), b"scene");
    assert!(
        ProjectSession::open(project.path())
            .unwrap()
            .document()
            .scenes
            .is_empty()
    );
}

#[test]
fn moving_an_entire_project_rebases_catalog_paths_without_changing_ids() {
    let directory = Directory::new();
    let old = directory.0.join("old");
    let new = directory.0.join("new");
    fs::create_dir_all(old.join("scenes")).unwrap();
    fs::write(old.join("scenes/main.mythscene"), b"main").unwrap();
    let mut project =
        ProjectSession::create(old.join("move.myth-project.json"), one_scene()).unwrap();
    project.save().unwrap();
    let id = project.document().project_id;
    let scene_id = project.document().scenes[0].id;
    fs::rename(&old, &new).unwrap();
    let reopened = ProjectSession::open(new.join("move.myth-project.json")).unwrap();
    assert_eq!(reopened.document().project_id, id);
    assert_eq!(
        fs::canonicalize(reopened.resolve_scene(scene_id).unwrap()).unwrap(),
        fs::canonicalize(new.join("scenes/main.mythscene")).unwrap()
    );
}

#[test]
fn preflight_allows_pending_scene_writes_but_commit_requires_files() {
    let directory = Directory::new();
    let mut project = ProjectSession::create(directory.manifest(), one_scene()).unwrap();
    project.validate_for_save().unwrap();
    assert!(project.validate().is_err());
    assert!(project.save().is_err());
    assert!(!directory.manifest().exists());
    directory.scene("scenes/main.mythscene", b"ready");
    project.save().unwrap();
}

#[test]
fn open_rejects_deleted_scene_entries_and_keeps_the_manifest() {
    let directory = Directory::new();
    let scene = directory.scene("scenes/main.mythscene", b"scene");
    let mut project = ProjectSession::create(directory.manifest(), one_scene()).unwrap();
    project.save().unwrap();
    let original = fs::read(directory.manifest()).unwrap();
    fs::remove_file(scene).unwrap();
    assert!(ProjectSession::open(directory.manifest()).is_err());
    assert_eq!(fs::read(directory.manifest()).unwrap(), original);
}

#[test]
fn invalid_save_preserves_manifest_and_dirty_baseline() {
    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    let original = fs::read(project.path()).unwrap();
    project.document_mut().startup_scene = Some(SceneId::new());
    assert!(project.save().is_err());
    assert!(project.is_dirty());
    assert_eq!(fs::read(project.path()).unwrap(), original);
    project.document_mut().startup_scene = None;
    assert!(!project.is_dirty());
    assert!(fs::read_dir(&directory.0).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
}

#[test]
fn replaced_manifest_directory_preserves_saved_baseline() {
    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    project.document_mut().name = "Changed".into();
    fs::remove_file(project.path()).unwrap();
    fs::create_dir(project.path()).unwrap();
    assert!(project.save().is_err());
    assert!(project.is_dirty());
    assert!(project.path().is_dir());
}

#[cfg(windows)]
#[test]
fn failed_atomic_rename_preserves_bytes_and_removes_the_temporary_file() {
    use std::os::windows::fs::OpenOptionsExt;

    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    let original = fs::read(project.path()).unwrap();
    // Permit readers while denying delete/rename access to the destination.
    let held = fs::OpenOptions::new()
        .read(true)
        .share_mode(1)
        .open(project.path())
        .unwrap();
    project.document_mut().name = "Changed".into();
    assert!(project.save().is_err());
    assert!(project.is_dirty());
    assert_eq!(fs::read(project.path()).unwrap(), original);
    assert!(fs::read_dir(&directory.0).unwrap().all(|entry| {
        !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".tmp")
    }));
    drop(held);
    project.save().unwrap();
    assert!(!project.is_dirty());
    assert_eq!(
        ProjectSession::open(project.path())
            .unwrap()
            .document()
            .name,
        "Changed"
    );
}

#[test]
fn create_never_overwrites_an_existing_manifest() {
    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    let original = fs::read(project.path()).unwrap();
    assert!(ProjectSession::create(project.path(), ProjectDocument::new("Replacement")).is_err());
    assert_eq!(fs::read(project.path()).unwrap(), original);
}

#[test]
fn malformed_catalog_identity_and_startup_are_rejected() {
    let mut document = one_scene();
    let original = document.clone();
    document.project_id = "00000000-0000-0000-0000-000000000000".parse().unwrap();
    assert!(document.validate().is_err());
    document = original.clone();
    document.scenes[0].id = "00000000-0000-0000-0000-000000000000".parse().unwrap();
    assert!(document.validate().is_err());
    document = original.clone();
    document.startup_scene = None;
    assert!(document.validate().is_err());
    document.startup_scene = Some(SceneId::new());
    assert!(document.validate().is_err());
    document = original;
    let mut duplicate = document.scenes[0].clone();
    duplicate.path = "scenes/another.mythscene".into();
    document.scenes.push(duplicate);
    assert!(document.validate().is_err());
}

#[test]
fn unsupported_versions_unknown_fields_and_invalid_renderer_fail_closed() {
    let mut document = one_scene();
    document.schema_version += 1;
    assert!(document.validate().is_err());
    document.schema_version = PROJECT_SCHEMA_VERSION;
    document.renderer.anisotropy_clamp = 3;
    assert!(document.validate().is_err());
    for anisotropy in [1, 2, 4, 8, 16] {
        document.renderer.anisotropy_clamp = anisotropy;
        document.validate().unwrap();
    }
    let mut json = serde_json::to_value(&document).unwrap();
    json["unrecognized_future_feature"] = serde_json::json!(true);
    assert!(serde_json::from_value::<ProjectDocument>(json).is_err());
}

#[test]
fn catalog_paths_reject_traversal_platform_aliases_and_absolute_paths() {
    for path in [
        "",
        ".",
        "..",
        "../outside.mythscene",
        "scenes/../outside.mythscene",
        "/outside.mythscene",
        "C:/outside.mythscene",
        "C:outside.mythscene",
        "\\\\server\\scene.mythscene",
        "scenes\\..\\outside.mythscene",
        "scenes//main.mythscene",
        "scenes/./main.mythscene",
        "scenes/main.mythscene ",
        "scenes/main.mythscene.",
        "scenes/CON.mythscene",
        "scenes/nul",
        "scenes/LPT1.txt",
        "scenes/main:stream",
    ] {
        let mut document = one_scene();
        document.scenes[0].path = path.into();
        assert!(
            document.validate().is_err(),
            "unexpectedly accepted {path:?}"
        );
    }
}

#[test]
fn duplicate_case_paths_are_rejected_for_portability() {
    let mut document = one_scene();
    document
        .scenes
        .push(ProjectScene::new("Duplicate", "SCENES/Main.mythscene"));
    assert!(document.validate().is_err());
}

#[test]
fn destinations_are_checked_before_any_scene_is_written() {
    let directory = Directory::new();
    let outside = Directory::new();
    let project = directory.project();
    assert!(
        project
            .relative_scene_path(&outside.0.join("scene.mythscene"))
            .is_err()
    );
    assert!(
        project
            .resolve_scene_path(Path::new("../outside.mythscene"), false)
            .is_err()
    );
    assert!(project.relative_scene_path(project.path()).is_err());
    let destination = directory.0.join("scenes").join("pending.mythscene");
    let relative = project.relative_scene_path(&destination).unwrap();
    assert_eq!(relative.to_str().unwrap(), "scenes/pending.mythscene");
    assert!(!destination.exists());
    assert_eq!(
        project.resolve_scene_path(&relative, false).unwrap(),
        destination
    );
    assert!(project.resolve_scene_path(&relative, true).is_err());
}

#[test]
fn directories_cannot_masquerade_as_scene_or_manifest_files() {
    let directory = Directory::new();
    fs::create_dir_all(directory.0.join("scenes/main.mythscene")).unwrap();
    assert!(ProjectSession::create(directory.manifest(), one_scene()).is_err());
    fs::create_dir(directory.manifest()).unwrap();
    assert!(ProjectSession::open(directory.manifest()).is_err());
}

#[test]
fn manifest_read_and_write_have_bounded_size() {
    let directory = Directory::new();
    fs::write(
        directory.manifest(),
        vec![b' '; MAX_PROJECT_BYTES as usize + 1],
    )
    .unwrap();
    let error = ProjectSession::open(directory.manifest())
        .unwrap_err()
        .to_string();
    assert!(error.contains("1 MiB"));
    fs::remove_file(directory.manifest()).unwrap();
    let mut project = directory.project();
    let name = "x".repeat(512);
    for index in 0..2200 {
        let relative = format!("scene-{index}.mythscene");
        directory.scene(&relative, b"scene");
        project
            .document_mut()
            .scenes
            .push(ProjectScene::new(&name, relative));
    }
    project.document_mut().startup_scene = Some(project.document().scenes[0].id);
    assert!(project.save().unwrap_err().to_string().contains("1 MiB"));
    assert!(!directory.manifest().exists());
}

#[cfg(any(unix, windows))]
#[test]
fn hard_link_aliases_are_rejected_even_with_distinct_catalog_paths() {
    let directory = Directory::new();
    let first = directory.scene("scenes/main.mythscene", b"main");
    fs::hard_link(first, directory.0.join("scenes/alias.mythscene")).unwrap();
    let mut document = one_scene();
    document
        .scenes
        .push(ProjectScene::new("Alias", "scenes/alias.mythscene"));
    let error = ProjectSession::create(directory.manifest(), document)
        .unwrap_err()
        .to_string();
    assert!(error.contains("same file"));
}

#[cfg(any(unix, windows))]
#[test]
fn a_manifest_hard_link_cannot_be_added_as_a_scene() {
    let directory = Directory::new();
    let mut project = directory.project();
    project.save().unwrap();
    fs::hard_link(project.path(), directory.0.join("manifest-alias.mythscene")).unwrap();
    let scene = ProjectScene::new("Alias", "manifest-alias.mythscene");
    project.document_mut().startup_scene = Some(scene.id);
    project.document_mut().scenes.push(scene);
    assert!(
        project
            .validate_for_save()
            .unwrap_err()
            .to_string()
            .contains("same file")
    );
}

#[cfg(windows)]
#[test]
fn differently_cased_windows_root_is_accepted_without_hiding_links() {
    let directory = Directory::new();
    let outside = Directory::new();
    let project = directory.project();
    let alternate = PathBuf::from(directory.0.to_string_lossy().to_ascii_uppercase());
    let relative = project
        .relative_scene_path(&alternate.join("scenes/pending.mythscene"))
        .unwrap();
    assert_eq!(relative.to_str().unwrap(), "scenes/pending.mythscene");
    directory_link(&outside.0, &directory.0.join("scenes"));
    assert!(
        project
            .relative_scene_path(&alternate.join("scenes/pending.mythscene"))
            .is_err()
    );
}

#[cfg(any(unix, windows))]
fn directory_link(target: &Path, link: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(target, link).unwrap();
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // A directory junction needs no Developer Mode/admin symlink privilege.
        // Both arguments are owned temporary test paths, passed separately.
        let output = std::process::Command::new("cmd")
            .args(["/C", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .creation_flags(0x0800_0000)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "junction creation failed: {output:?}"
        );
    }
}

#[cfg(any(unix, windows))]
#[test]
fn linked_scene_ancestors_and_project_roots_are_rejected() {
    let directory = Directory::new();
    let outside = Directory::new();
    outside.scene("main.mythscene", b"outside");
    directory_link(&outside.0, &directory.0.join("scenes"));
    assert!(ProjectSession::create(directory.manifest(), one_scene()).is_err());
    let project = directory.project();
    assert!(
        project
            .resolve_scene_path(Path::new("scenes/pending.mythscene"), false)
            .is_err()
    );
    assert!(
        ProjectSession::create(
            directory.0.join("scenes/test.myth-project.json"),
            ProjectDocument::new("Escape")
        )
        .is_err()
    );
    assert_eq!(
        fs::read(outside.0.join("main.mythscene")).unwrap(),
        b"outside"
    );
}

#[cfg(unix)]
#[test]
fn symbolic_scene_and_manifest_files_are_rejected() {
    let directory = Directory::new();
    let outside = Directory::new();
    let source = outside.scene("source.mythscene", b"outside");
    fs::create_dir(directory.0.join("scenes")).unwrap();
    std::os::unix::fs::symlink(&source, directory.0.join("scenes/main.mythscene")).unwrap();
    assert!(ProjectSession::create(directory.manifest(), one_scene()).is_err());
    std::os::unix::fs::symlink(&source, directory.manifest()).unwrap();
    assert!(ProjectSession::open(directory.manifest()).is_err());
}
