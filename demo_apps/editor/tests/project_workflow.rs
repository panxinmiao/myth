//! Source path repair must finish loading before it can replace an editor session.
use std::path::PathBuf;

use myth_editor::project::assets as project_assets;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, MaterialDocument};

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-editor-project-flow-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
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
                .starts_with("myth-editor-project-flow-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

async fn imported(directory: &Directory) -> (EditorSession, String) {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/assets/prism_folio/prism_folio.glb");
    let original = directory.0.join("original.glb");
    std::fs::copy(source, &original).unwrap();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let (mut session, _) = workflow::import(session, original).await.unwrap();
    let mut edited = session.document.clone();
    let material = edited
        .assets
        .values_mut()
        .find_map(|asset| match asset {
            AssetDocument::Material(MaterialDocument::Gltf {
                overrides: Some(material),
                ..
            }) => match material.as_mut() {
                MaterialDocument::Physical(material) => Some(material),
                _ => None,
            },
            _ => None,
        })
        .unwrap();
    material.data.parameters.roughness = 0.27;
    session
        .apply_document("Edit imported material", edited)
        .unwrap();
    let uri = project_assets::scene_dependencies(&session.document, &session.asset_base)[0]
        .uri
        .clone();
    (session, uri)
}

#[tokio::test]
async fn repair_missing_glb_preserves_overrides_animation_and_one_undo_transaction() {
    let directory = Directory::new();
    let (session, uri) = imported(&directory).await;
    let before = session.document.clone();
    let bytes = std::fs::read(directory.0.join("original.glb")).unwrap();
    let replacement = directory.0.join("moved.glb");
    std::fs::write(&replacement, &bytes).unwrap();
    std::fs::remove_file(directory.0.join("original.glb")).unwrap();
    assert_eq!(
        project_assets::scene_dependencies(&before, &session.asset_base)[0].status,
        project_assets::DependencyStatus::Missing
    );
    let (mut repaired, loaded) = workflow::relink(session.clone(), &uri, &replacement)
        .await
        .unwrap();
    assert_eq!(repaired.document.animation, before.animation);
    assert_eq!(repaired.document.nodes, before.nodes);
    let mut only_old_uris = repaired.document.clone();
    for asset in only_old_uris.assets.values_mut() {
        asset.visit_uris_mut(&mut |value| *value = uri.clone());
    }
    assert_eq!(
        only_old_uris.assets, before.assets,
        "material overrides and resource identities must survive repair"
    );
    assert_eq!(loaded.bindings.animation, before.animation);
    assert_eq!(repaired.undo_label(), Some("Replace resource path"));
    let repaired_document = repaired.document.clone();
    assert!(repaired.undo());
    assert_eq!(repaired.document, before);
    assert!(repaired.redo());
    assert_eq!(repaired.document, repaired_document);
    assert_eq!(session.document, before);
    assert_eq!(std::fs::read(replacement).unwrap(), bytes);
}

#[tokio::test]
async fn invalid_replacement_leaves_the_callers_scene_and_source_files_unchanged() {
    let directory = Directory::new();
    let (session, uri) = imported(&directory).await;
    let before = session.document.clone();
    let original = std::fs::read(directory.0.join("original.glb")).unwrap();
    let invalid = directory.0.join("broken.glb");
    std::fs::write(&invalid, b"not a GLB").unwrap();
    assert!(
        workflow::relink(session.clone(), &uri, &invalid)
            .await
            .is_err()
    );
    assert_eq!(session.document, before);
    assert_eq!(session.undo_label(), Some("Edit imported material"));
    assert_eq!(
        std::fs::read(directory.0.join("original.glb")).unwrap(),
        original
    );
    assert_eq!(std::fs::read(invalid).unwrap(), b"not a GLB");
}

#[tokio::test]
async fn repairing_a_source_alias_then_repairing_again_updates_assets_and_baseline_together() {
    let directory = Directory::new();
    let (session, uri) = imported(&directory).await;
    let root = session.selected.clone().unwrap();
    let second = directory.0.join("second.glb");
    let alias = directory.0.join("alias.glb");
    let third = directory.0.join("third.glb");
    std::fs::copy(directory.0.join("original.glb"), &second).unwrap();
    std::fs::copy(&second, &third).unwrap();
    #[cfg(windows)]
    let link = std::os::windows::fs::symlink_file(&second, &alias);
    #[cfg(unix)]
    let link = std::os::unix::fs::symlink(&second, &alias);
    if let Err(error) = link {
        if error.raw_os_error() == Some(1314)
            || error.kind() == std::io::ErrorKind::PermissionDenied
        {
            return; // This host does not allow creating the link fixture.
        }
        panic!("source alias fixture failed: {error}");
    }
    let (repaired, _) = workflow::relink(session, &uri, &alias).await.unwrap();
    let imports = myth_editor::assets::reimport::imports(&repaired.document);
    assert_eq!(imports[0].source, second);
    let dependencies = project_assets::scene_dependencies(&repaired.document, &repaired.asset_base);
    assert_eq!(dependencies.len(), 1);
    assert_eq!(dependencies[0].path.as_ref(), Some(&second));
    let (repaired, _) = workflow::relink_import(repaired, &root, &third)
        .await
        .unwrap();
    assert_eq!(
        myth_editor::assets::reimport::imports(&repaired.document)[0].source,
        third
    );
    let dependencies = project_assets::scene_dependencies(&repaired.document, &repaired.asset_base);
    assert_eq!(dependencies.len(), 1);
    assert_eq!(dependencies[0].path.as_ref(), Some(&third));
}
