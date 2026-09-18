//! Build Gaussian content from an empty authored scene through editor commands.
#![allow(clippy::float_cmp)]

use std::path::{Path, PathBuf};

use myth_editor::assets::gaussian::import as gaussian_import;
use myth_editor::assets::gaussian::import::GaussianImportFormat;
use myth_editor::scene::session::EditorSession;
use myth_editor::scene::workflow;
use myth_scene_io::{AssetDocument, GaussianSourceDocument, SceneDocument};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-gaussian-import-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn session(&self) -> EditorSession {
        EditorSession::from_document(SceneDocument::new(), self.0.clone(), None).unwrap()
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
                .starts_with("myth-gaussian-import-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn only_asset(document: &SceneDocument) -> String {
    let assets: Vec<_> = document
        .assets
        .iter()
        .filter(|(_, value)| matches!(value, AssetDocument::Gaussian(_)))
        .collect();
    assert_eq!(assets.len(), 1);
    assets[0].0.clone()
}

#[test]
fn detection_requires_a_named_format_and_never_guesses_generic_binary() {
    for (name, expected) in [
        ("scan.PLY", GaussianImportFormat::Ply),
        ("scan.mgs", GaussianImportFormat::Mgs),
        ("scan.myth-gaussian", GaussianImportFormat::Native),
        ("canopy.surfels", GaussianImportFormat::MemoryGroveSurfels),
    ] {
        assert_eq!(
            GaussianImportFormat::detect(Path::new(name)),
            Some(expected)
        );
    }
    assert_eq!(
        GaussianImportFormat::detect(Path::new("arbitrary.bin")),
        None
    );
    assert_eq!(GaussianImportFormat::detect(Path::new("model.glb")), None);
}

#[tokio::test]
async fn external_ply_is_reusable_and_never_rewritten_on_save() {
    let directory = Directory::new();
    let source = directory.0.join("Small cloud.ply");
    std::fs::copy(repository().join("crates/myth_assets/tests/fixtures/spz_v4_producer_pair/playcanvas_3_1_4_sh3_binary.ply"), &source).unwrap();
    let source_bytes = std::fs::read(&source).unwrap();
    let (mut session, loaded) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let asset = only_asset(&session.document);
    assert_eq!(
        loaded
            .assets
            .gaussian_assets
            .get(loaded.bindings.assets.gaussians[&asset])
            .unwrap()
            .num_points(),
        12
    );
    assert_eq!(
        session.document.nodes[0].name.as_deref(),
        Some("Small cloud")
    );
    let first = session.document.clone();
    assert!(session.undo());
    assert!(session.document.nodes.is_empty());
    assert!(session.document.assets.is_empty());
    assert!(session.redo());
    assert_eq!(session.document, first);

    let (session, _) = gaussian_import::import(session, source.clone(), GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(only_asset(&session.document), asset);
    assert_eq!(session.document.nodes.len(), 2);
    assert_ne!(session.document.nodes[0].id, session.document.nodes[1].id);
    let destination = directory.0.join("saved.mythscene");
    let (saved, _) = workflow::save(session, destination.clone()).await.unwrap();
    assert!(
        matches!(&saved.document.assets[&asset], AssetDocument::Gaussian(GaussianSourceDocument::Ply { uri }) if uri == "Small cloud.ply")
    );
    assert_eq!(std::fs::read(&source).unwrap(), source_bytes);
    let (opened, _) = workflow::open(destination).await.unwrap();
    let (another, loaded) = gaussian_import::import(opened, source, GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(only_asset(&another.document), asset);
    assert_eq!(another.document.nodes.len(), 3);
    assert_eq!(loaded.bindings.assets.gaussians.len(), 1);
}

#[tokio::test]
async fn mgs_import_preserves_stream_source_and_survives_save_open() {
    let directory = Directory::new();
    let source = repository().join("tests/fixtures/mgs-1.0-fc/scene.mgs");
    let before = std::fs::read(&source).unwrap();
    let (session, loaded) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let asset = only_asset(&session.document);
    assert!(matches!(
        &session.document.assets[&asset],
        AssetDocument::Gaussian(GaussianSourceDocument::Mgs { .. })
    ));
    assert!(
        loaded
            .assets
            .gaussian_assets
            .get(loaded.bindings.assets.gaussians[&asset])
            .unwrap()
            .is_streaming_metadata()
    );
    let destination = directory.0.join("stream.mythscene");
    workflow::save(session, destination.clone()).await.unwrap();
    let (opened, _) = workflow::open(destination).await.unwrap();
    assert_eq!(only_asset(&opened.document), asset);
    let (instances, _) = gaussian_import::instantiate_asset(opened, &asset)
        .await
        .unwrap();
    assert_eq!(instances.document.nodes.len(), 2);
    let policy = myth_editor::scene::node_policy::PolicyIndex::new(&instances.document).unwrap();
    for node in &instances.document.nodes {
        assert!(policy.flags(&node.id).select_as_unit);
        assert!(!policy.flags(&node.id).locked);
    }
    assert_eq!(std::fs::read(source).unwrap(), before);
}

#[tokio::test]
async fn surfels_import_from_empty_scene_is_editable_shared_and_owned_after_save() {
    let directory = Directory::new();
    let source = directory.0.join("My leaves.surfels");
    std::fs::write(&source, showcase::grove::CANOPY_BYTES).unwrap();
    let (mut session, loaded) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let asset = only_asset(&session.document);
    assert!(session.document.behaviors.is_empty());
    assert_eq!(session.document.nodes.len(), 1);
    assert_eq!(
        loaded
            .assets
            .gaussian_assets
            .get(loaded.bindings.assets.gaussians[&asset])
            .unwrap()
            .num_points(),
        39_600
    );
    let info = gaussian_import::source_info(&session.document, &asset).unwrap();
    assert_eq!(info.name, "My leaves");
    assert_eq!(info.format, GaussianImportFormat::MemoryGroveSurfels);
    assert_eq!(info.content_sha256.as_ref().unwrap().len(), 64);
    let defaults = session.document.nodes[0].gaussian.clone().unwrap();
    assert!(defaults.cast_shadows);
    assert_eq!(
        defaults.native_surface.material.baked_radiance_strength,
        0.0
    );

    let mut edited = session.document.clone();
    edited.nodes[0].transform.translation = [2.0, 3.0, 4.0];
    edited.nodes[0]
        .gaussian
        .as_mut()
        .unwrap()
        .native_surface
        .material
        .roughness = 0.21;
    session.apply_document("Edit one instance", edited).unwrap();
    let (mut session, _) = gaussian_import::instantiate_asset(session, &asset)
        .await
        .unwrap();
    assert_eq!(session.document.nodes[1].transform.translation, [0.0; 3]);
    assert_eq!(
        session.document.nodes[1].gaussian.as_ref().unwrap(),
        &defaults
    );
    assert_eq!(
        session.document.nodes[0]
            .gaussian
            .as_ref()
            .unwrap()
            .native_surface
            .material
            .roughness,
        0.21
    );
    assert!(session.undo());
    assert_eq!(session.document.nodes.len(), 1);
    assert!(session.redo());
    assert_eq!(session.document.nodes.len(), 2);

    let destination = directory.0.join("leaves.mythscene");
    let (session, _) = workflow::save(session, destination.clone()).await.unwrap();
    assert!(
        matches!(&session.document.assets[&asset], AssetDocument::Gaussian(GaussianSourceDocument::Native { uri }) if uri.starts_with("leaves.mythscene.assets/"))
    );
    let (session, _) = gaussian_import::import(session, source.clone(), GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(
        only_asset(&session.document),
        asset,
        "re-importing the same surfels after Save reuses the owned asset"
    );
    assert_eq!(session.document.nodes.len(), 3);
    std::fs::remove_file(source).unwrap();
    let (mut reopened, _) = workflow::open(destination).await.unwrap();
    assert_eq!(
        gaussian_import::source_info(&reopened.document, &asset).unwrap(),
        info
    );
    while let Some(id) = reopened.document.nodes.first().map(|node| node.id.clone()) {
        reopened.selected = Some(id);
        reopened.delete_selected().unwrap();
    }
    assert_eq!(
        only_asset(&reopened.document),
        asset,
        "asset remains in the content library after the last instance is removed"
    );
    let (instantiated, _) = gaussian_import::instantiate_asset(reopened, &asset)
        .await
        .unwrap();
    assert_eq!(
        instantiated.document.nodes[0].gaussian.as_ref().unwrap(),
        &defaults
    );
    assert_eq!(
        instantiated.document.nodes[0].name.as_deref(),
        Some("My leaves")
    );
    workflow::save(instantiated, directory.0.join("saved-again.mythscene"))
        .await
        .unwrap();
}

#[tokio::test]
async fn native_and_explicit_surfels_import_validate_before_committing() {
    let directory = Directory::new();
    let source = directory.0.join("known-leaves.bin");
    std::fs::write(&source, showcase::grove::CANOPY_BYTES).unwrap();
    let original = directory.session();
    assert!(
        gaussian_import::import(original.clone(), source.clone(), GaussianImportFormat::Auto)
            .await
            .is_err()
    );
    let (imported, _) = gaussian_import::import(
        original.clone(),
        source,
        GaussianImportFormat::MemoryGroveSurfels,
    )
    .await
    .unwrap();
    let asset = only_asset(&imported.document);
    let AssetDocument::Gaussian(GaussianSourceDocument::Native { uri }) =
        &imported.document.assets[&asset]
    else {
        panic!("native asset")
    };
    let native = directory.0.join("copied.myth-gaussian");
    std::fs::copy(
        myth_scene_io::resolve_asset_uri(&imported.asset_base, uri).unwrap(),
        &native,
    )
    .unwrap();
    let (native_session, _) =
        gaussian_import::import(original.clone(), native, GaussianImportFormat::Auto)
            .await
            .unwrap();
    assert_eq!(native_session.document.nodes.len(), 1);

    for (filename, format) in [
        ("broken.surfels", GaussianImportFormat::Auto),
        ("broken.bin", GaussianImportFormat::MemoryGroveSurfels),
        ("broken.myth-gaussian", GaussianImportFormat::Auto),
        ("broken.ply", GaussianImportFormat::Auto),
        ("broken.mgs", GaussianImportFormat::Auto),
    ] {
        let path = directory.0.join(filename);
        std::fs::write(&path, b"not a Gaussian source").unwrap();
        assert!(
            gaussian_import::import(imported.clone(), path, format)
                .await
                .is_err(),
            "{filename}"
        );
        assert_eq!(imported.document.nodes.len(), 1);
        assert_eq!(imported.undo_label(), Some("Import Gaussian asset"));
    }
    assert!(
        gaussian_import::instantiate_asset(imported.clone(), "not-an-asset")
            .await
            .is_err()
    );
    assert_eq!(original.document, SceneDocument::new());
    assert!(!original.can_undo());
}

#[tokio::test]
async fn changed_surfels_create_a_new_asset_without_retargeting_existing_instances() {
    let directory = Directory::new();
    let source = directory.0.join("editable.surfels");
    let mut bytes = showcase::grove::CANOPY_BYTES.to_vec();
    std::fs::write(&source, &bytes).unwrap();
    let (session, _) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let original_asset = only_asset(&session.document);
    let original_node = session.document.nodes[0].clone();
    let palette_count = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    let first_position = 16 + palette_count * 12;
    let x = f32::from_le_bytes(
        bytes[first_position..first_position + 4]
            .try_into()
            .unwrap(),
    );
    bytes[first_position..first_position + 4].copy_from_slice(&(x + 0.1).to_le_bytes());
    std::fs::write(&source, &bytes).unwrap();
    let (changed, _) = gaussian_import::import(session, source, GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(changed.document.assets.len(), 2);
    assert_eq!(changed.document.nodes[0], original_node);
    let new_asset = &changed.document.nodes[1].gaussian.as_ref().unwrap().asset;
    assert_ne!(new_asset, &original_asset);
    assert_ne!(
        gaussian_import::source_info(&changed.document, &original_asset)
            .unwrap()
            .content_sha256,
        gaussian_import::source_info(&changed.document, new_asset)
            .unwrap()
            .content_sha256
    );
}

fn native_fixture(offset: f32) -> Vec<u8> {
    let mut surfels = showcase::grove::CANOPY_BYTES.to_vec();
    let palette_count = u32::from_le_bytes(surfels[12..16].try_into().unwrap()) as usize;
    let position = 16 + palette_count * 12;
    let x = f32::from_le_bytes(surfels[position..position + 4].try_into().unwrap());
    surfels[position..position + 4].copy_from_slice(&(x + offset).to_le_bytes());
    let asset = showcase::grove::load_canopy(&surfels, false).unwrap();
    myth::assets::native_gaussian::encode_gaussian(&asset).unwrap()
}

#[tokio::test]
async fn native_reimport_after_save_reuses_unchanged_content_and_isolates_changed_content() {
    let directory = Directory::new();
    let source = directory.0.join("editable.myth-gaussian");
    let initial_bytes = native_fixture(0.0);
    std::fs::write(&source, &initial_bytes).unwrap();
    let (session, _) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let original_asset = only_asset(&session.document);
    let original_node = session.document.nodes[0].clone();
    let info = gaussian_import::source_info(&session.document, &original_asset).unwrap();
    assert_eq!(info.format, GaussianImportFormat::Native);
    let destination = directory.0.join("saved.mythscene");
    let (saved, _) = workflow::save(session, destination.clone()).await.unwrap();
    assert!(
        matches!(&saved.document.assets[&original_asset], AssetDocument::Gaussian(GaussianSourceDocument::Native { uri }) if uri.starts_with("saved.mythscene.assets/"))
    );
    let (opened, _) = workflow::open(destination).await.unwrap();
    let (reused, _) = gaussian_import::import(opened, source.clone(), GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(only_asset(&reused.document), original_asset);
    assert_eq!(reused.document.nodes.len(), 2);
    let changed_bytes = native_fixture(0.25);
    assert_ne!(changed_bytes, initial_bytes);
    std::fs::write(&source, &changed_bytes).unwrap();
    let (changed, loaded) = gaussian_import::import(reused, source, GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(changed.document.assets.len(), 2);
    assert_eq!(changed.document.nodes.len(), 3);
    assert_eq!(changed.document.nodes[0], original_node);
    let new_asset = changed.document.nodes[2]
        .gaussian
        .as_ref()
        .unwrap()
        .asset
        .clone();
    assert_ne!(new_asset, original_asset);
    let source_info = gaussian_import::source_info(&changed.document, &new_asset).unwrap();
    assert_ne!(info.content_sha256, source_info.content_sha256);
    for (id, expected) in [
        (&original_asset, &initial_bytes),
        (&new_asset, &changed_bytes),
    ] {
        let asset = loaded
            .assets
            .gaussian_assets
            .get(loaded.bindings.assets.gaussians[id])
            .unwrap();
        assert_eq!(
            myth::assets::native_gaussian::encode_gaussian(&asset).unwrap(),
            *expected
        );
    }
    let (again, _) = gaussian_import::import(
        changed,
        source_info.original_source,
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    assert_eq!(again.document.assets.len(), 2);
    assert_eq!(
        again.document.nodes[3].gaussian.as_ref().unwrap().asset,
        new_asset
    );
}

#[tokio::test]
async fn changing_native_source_before_the_first_save_does_not_retarget_old_instances() {
    let directory = Directory::new();
    let source = directory.0.join("unsaved.myth-gaussian");
    let initial_bytes = native_fixture(0.0);
    std::fs::write(&source, &initial_bytes).unwrap();
    let (session, _) = gaussian_import::import(
        directory.session(),
        source.clone(),
        GaussianImportFormat::Auto,
    )
    .await
    .unwrap();
    let original_asset = only_asset(&session.document);
    std::fs::write(&source, native_fixture(0.5)).unwrap();
    let (changed, loaded) = gaussian_import::import(session, source, GaussianImportFormat::Auto)
        .await
        .unwrap();
    assert_eq!(changed.document.assets.len(), 2);
    let original = loaded
        .assets
        .gaussian_assets
        .get(loaded.bindings.assets.gaussians[&original_asset])
        .unwrap();
    assert_eq!(
        myth::assets::native_gaussian::encode_gaussian(&original).unwrap(),
        initial_bytes
    );
}
