//! Source metadata polling stays independent from authoring and resource reload.
#![cfg(not(target_arch = "wasm32"))]

use std::fs;
use std::path::PathBuf;
use std::time::{Duration, UNIX_EPOCH};

use myth_editor::project::assets::scene_dependencies;
use myth_editor::project::source_watch::SourceState;
use myth_editor::project::source_watch::capture;
use myth_editor::project::source_watch::poll;
use myth_scene_io::{AssetDocument, SceneDocument, TextureColorSpace, TextureDocument};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-source-watch-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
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
                .starts_with("myth-editor-source-watch-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn document_with_sources(uris: &[&str]) -> SceneDocument {
    let mut document = SceneDocument::new();
    for (index, uri) in uris.iter().enumerate() {
        document.assets.insert(
            format!("texture-{index}"),
            AssetDocument::Texture(TextureDocument::Image {
                uri: (*uri).into(),
                color_space: TextureColorSpace::Srgb,
                mipmaps: true,
            }),
        );
    }
    document
}

#[test]
fn captures_local_sources_and_external_paths_without_fetching_remote_uris() {
    let directory = Directory::new();
    let local = directory.file("project/textures/color.png", b"source bytes");
    let outside = directory.file("outside/studio.hdr", b"environment bytes");
    let document = document_with_sources(&[
        "textures/color.png",
        "textures/missing.png",
        "../outside/studio.hdr",
        "https://example.invalid/remote.png",
        "data:image/png;base64,AA==",
    ]);
    let before = document.clone();
    let snapshot = capture(&scene_dependencies(&document, &directory.0.join("project")));
    assert_eq!(snapshot.entries.len(), 3);
    assert!(matches!(
        snapshot.entries["textures/color.png"].state,
        SourceState::Available { bytes: 12, .. }
    ));
    assert_eq!(
        snapshot.entries["textures/missing.png"].state,
        SourceState::Missing
    );
    assert!(matches!(
        snapshot.entries["../outside/studio.hdr"].state,
        SourceState::Available { bytes: 17, .. }
    ));
    assert_eq!(document, before);
    assert_eq!(fs::read(local).unwrap(), b"source bytes");
    assert_eq!(fs::read(outside).unwrap(), b"environment bytes");
    let (next, changes) = poll(&snapshot);
    assert_eq!(next, snapshot);
    assert!(changes.is_empty());
}

#[test]
fn length_changes_return_each_affected_uri_once_and_advance_only_the_new_baseline() {
    let directory = Directory::new();
    let path = directory.file("images/source.png", b"original");
    let unaffected = directory.file("images/other.png", b"unchanged");
    let document = document_with_sources(&[
        "images/source.png",
        "images/../images/source.png",
        "images/other.png",
        "images/source.png",
    ]);
    let snapshot = capture(&scene_dependencies(&document, &directory.0));
    let frozen = snapshot.clone();
    fs::write(&path, b"different source length").unwrap();
    let (next, changes) = poll(&snapshot);
    assert_eq!(snapshot, frozen);
    assert_eq!(changes.len(), 2);
    assert_eq!(changes[0].uri, "images/../images/source.png");
    assert_eq!(changes[1].uri, "images/source.png");
    for change in changes {
        assert_eq!(
            fs::canonicalize(change.path).unwrap(),
            fs::canonicalize(&path).unwrap()
        );
        assert!(matches!(
            change.before,
            SourceState::Available { bytes: 8, .. }
        ));
        assert!(matches!(
            change.after,
            SourceState::Available { bytes: 23, .. }
        ));
    }
    assert!(poll(&next).1.is_empty());
    assert_eq!(fs::read(unaffected).unwrap(), b"unchanged");
}

#[test]
fn deletion_recreation_and_non_file_replacements_are_reported() {
    let directory = Directory::new();
    let path = directory.file("source.png", b"original");
    let document = document_with_sources(&["source.png"]);
    let snapshot = capture(&scene_dependencies(&document, &directory.0));
    fs::remove_file(&path).unwrap();
    let (missing, deleted) = poll(&snapshot);
    assert_eq!(deleted.len(), 1);
    assert_eq!(deleted[0].after, SourceState::Missing);
    assert!(poll(&missing).1.is_empty());
    fs::create_dir(&path).unwrap();
    let (inaccessible, blocked) = poll(&missing);
    assert_eq!(blocked.len(), 1);
    assert!(matches!(blocked[0].after, SourceState::Inaccessible(_)));
    fs::remove_dir(&path).unwrap();
    fs::write(&path, b"restored").unwrap();
    let (restored, available) = poll(&inaccessible);
    assert_eq!(available.len(), 1);
    assert!(matches!(available[0].before, SourceState::Inaccessible(_)));
    assert!(matches!(
        available[0].after,
        SourceState::Available { bytes: 8, .. }
    ));
    assert!(poll(&restored).1.is_empty());
}

#[test]
fn modification_time_is_checked_without_reading_or_hashing_source_contents() {
    let directory = Directory::new();
    let path = directory.file("source.png", b"before");
    let timestamp = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    let update_time = |time| {
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_times(fs::FileTimes::new().set_modified(time))
            .unwrap();
    };
    update_time(timestamp);
    let document = document_with_sources(&["source.png"]);
    let snapshot = capture(&scene_dependencies(&document, &directory.0));
    update_time(timestamp + Duration::from_mins(1));
    let (next, changes) = poll(&snapshot);
    assert_eq!(changes.len(), 1, "a timestamp-only change must be visible");
    assert_eq!(fs::read(&path).unwrap(), b"before");
    fs::write(&path, b"AFTER!").unwrap();
    update_time(timestamp + Duration::from_mins(1));
    assert_eq!(
        poll(&next),
        (next.clone(), Vec::new()),
        "same size and timestamp is an explicit metadata-only limitation"
    );
}

#[test]
fn recapturing_after_relink_replaces_watched_paths_without_reporting_stale_sources() {
    let directory = Directory::new();
    let old = directory.file("old.png", b"old source");
    let new = directory.file("new.png", b"replacement source");
    let original = document_with_sources(&["old.png"]);
    let original_snapshot = capture(&scene_dependencies(&original, &directory.0));
    let replacement =
        myth_editor::project::assets::relink_document(&original, "old.png", &new, &directory.0)
            .unwrap();
    let next = capture(&scene_dependencies(&replacement, &directory.0));
    assert!(original_snapshot.entries.contains_key("old.png"));
    assert!(!next.entries.contains_key("old.png"));
    assert_eq!(next.entries.len(), 1);
    fs::write(old, b"unreferenced source changed").unwrap();
    assert!(poll(&next).1.is_empty());
}
