//! Deferred Agent adoption must leave preparation read-only and make every
//! retained source locator portable, including meshless glTF import records.

use super::*;
use crate::assets::library::local::LocalLibrary;
use crate::assets::library::{self as assets, AssetMetadata, LibraryEntry};
use crate::scene::session::EditorSession;
use myth_scene_io::{SceneDocument, TextureColorSpace};
use std::collections::BTreeSet;
use std::fs;

struct TestDirectory(PathBuf);
impl TestDirectory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-agent-adoption-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn directory(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::create_dir(&path).unwrap();
        path
    }
    fn remove_directory(&self, path: &Path) {
        let resolved = fs::canonicalize(path).unwrap();
        let root = fs::canonicalize(&self.0).unwrap();
        assert!(resolved.starts_with(&root) && resolved != root);
        fs::remove_dir_all(resolved).unwrap();
    }
}
impl Drop for TestDirectory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-agent-adoption-")
        );
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source_model(directory: &Path, mesh: bool) -> PathBuf {
    let path = directory.join("model.gltf");
    let document = if mesh {
        let positions = [0.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        let uvs = [0.0_f32, 0.0, 1.0, 0.0, 0.0, 1.0];
        let bytes: Vec<u8> = positions
            .into_iter()
            .chain(uvs)
            .flat_map(f32::to_le_bytes)
            .chain([0_u16, 1, 2].into_iter().flat_map(u16::to_le_bytes))
            .collect();
        fs::write(directory.join("mesh.bin"), bytes).unwrap();
        fs::create_dir(directory.join("textures")).unwrap();
        image::RgbaImage::from_pixel(2, 2, image::Rgba([64, 128, 192, 255]))
            .save(directory.join("textures/color.png"))
            .unwrap();
        json!({
            "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"name":"Triangle","mesh":0}],
            "buffers":[{"uri":"mesh.bin","byteLength":66}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},
                {"buffer":0,"byteOffset":36,"byteLength":24},{"buffer":0,"byteOffset":60,"byteLength":6}],
            "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5126,"count":3,"type":"VEC2"},
                {"bufferView":2,"componentType":5123,"count":3,"type":"SCALAR"}],
            "images":[{"uri":"textures/color.png"}],"textures":[{"source":0}],
            "materials":[{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}}}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0,"TEXCOORD_0":1},"indices":2,"material":0}]}]
        })
    } else {
        json!({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
            "nodes":[{"name":"Locator","translation":[1,2,3],"children":[1]},{"name":"Child"}]})
    };
    fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    path
}

fn publish_model(root: &Path, path: &Path) -> LibraryEntry {
    let staged = assets::stage_file(
        root,
        path,
        LibraryKind::Model,
        AssetMetadata {
            name: "Shared model".into(),
            ..Default::default()
        },
        TextureColorSpace::Srgb,
    )
    .unwrap();
    let id = staged.entry.id.clone();
    staged.publish().unwrap().entries.remove(&id).unwrap()
}

async fn prepare_local(
    mut session: EditorSession,
    local: &LocalLibrary,
    entry: &LibraryEntry,
) -> EditorSession {
    let resolved = assets::resolve_entry(&local.root, &entry.id, &entry.revision).unwrap();
    let (placed, _) = workflow::import(session, resolved.path).await.unwrap();
    session = placed;
    record_pending(
        &mut session.document,
        PendingLocal {
            library: local.id.clone(),
            id: entry.id.clone(),
            revision: entry.revision.clone(),
        },
    )
    .unwrap();
    session
}

fn assert_project_locators(document: &SceneDocument, base: &Path, project: &Path) {
    let project = fs::canonicalize(project).unwrap();
    for import in crate::assets::reimport::imports(document) {
        assert!(
            fs::canonicalize(import.source)
                .unwrap()
                .starts_with(&project),
            "reimport source must be project-owned"
        );
    }
    for (_, uri) in crate::assets::browser::model_sources(document).unwrap() {
        let path = myth_scene_io::resolve_asset_uri(base, &uri).unwrap();
        assert!(
            fs::canonicalize(path).unwrap().starts_with(&project),
            "retained model source must be project-owned"
        );
    }
    for asset in document.assets.values() {
        asset.clone().visit_uris_mut(&mut |uri| {
            let path = myth_scene_io::resolve_asset_uri(base, uri).unwrap();
            assert!(
                fs::canonicalize(path).unwrap().starts_with(&project),
                "runtime source must be project-owned"
            );
        });
    }
}

#[tokio::test]
async fn deferred_model_apply_relinks_dependencies_and_import_baselines_before_source_goes_offline()
{
    let test = TestDirectory::new();
    let project = test.directory("project");
    let shared = test.directory("shared");
    let source = test.directory("source");
    let mut locals = LocalLibraries::default();
    let local = locals.register(&shared, "Props").unwrap();
    let entry = publish_model(&shared, &source_model(&source, true));
    let original =
        EditorSession::from_document(SceneDocument::new(), project.clone(), None).unwrap();
    let candidate = prepare_local(original.clone(), &local, &entry).await;
    assert!(
        assets::read_catalog(&project).unwrap().entries.is_empty(),
        "preparation must not publish project assets"
    );
    assert!(!project.join("assets/library").exists());
    assert_eq!(pending_local(&candidate.document).unwrap().len(), 1);
    assert_eq!(original.document, SceneDocument::new());
    let portable =
        materialize_local_assets(candidate.document, &project, &project, &locals).unwrap();
    assert!(!portable.editor_metadata.contains_key(PENDING_LOCAL));
    assert_project_locators(&portable, &project, &project);
    let catalog = assets::read_catalog(&project).unwrap();
    assert_eq!(catalog.entries.len(), 1);
    assert_eq!(
        catalog.entries.values().next().unwrap().files.len(),
        3,
        "glTF, buffer and image dependency are copied together"
    );
    test.remove_directory(&shared);
    test.remove_directory(&source);
    workflow::instantiate_document(&portable, &project)
        .await
        .unwrap();
    let session = EditorSession::from_document(portable, project.clone(), None).unwrap();
    let scene_path = project.join("saved.mythscene");
    let (saved, _) = workflow::save(session, scene_path.clone()).await.unwrap();
    let (reopened, _) = workflow::open(scene_path).await.unwrap();
    assert_eq!(reopened.document.nodes, saved.document.nodes);
    assert_project_locators(&reopened.document, &project, &project);
}

#[tokio::test]
async fn meshless_models_with_identical_asset_ids_in_two_libraries_adopt_separate_sources() {
    let test = TestDirectory::new();
    let project = test.directory("project");
    let shared_a = test.directory("shared-a");
    let shared_b = test.directory("shared-b");
    let source = test.directory("source");
    let entry = publish_model(&shared_a, &source_model(&source, false));
    let entries = Path::new("assets/library/entries").join(&entry.id);
    for member in &entry.files {
        let destination = shared_b.join(&entries).join(&member.path);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        fs::copy(shared_a.join(&entries).join(&member.path), destination).unwrap();
    }
    fs::copy(
        shared_a.join("assets/library/index.json"),
        shared_b.join("assets/library/index.json"),
    )
    .unwrap();
    let mut locals = LocalLibraries::default();
    let first = locals.register(&shared_a, "First library").unwrap();
    let second = locals.register(&shared_b, "Second library").unwrap();
    let session =
        EditorSession::from_document(SceneDocument::new(), project.clone(), None).unwrap();
    let session = prepare_local(session, &first, &entry).await;
    let candidate = prepare_local(session, &second, &entry).await;
    assert!(
        candidate.document.assets.is_empty(),
        "these meshless imports intentionally have no resource anchors"
    );
    assert!(assets::read_catalog(&project).unwrap().entries.is_empty());
    let portable =
        materialize_local_assets(candidate.document, &project, &project, &locals).unwrap();
    assert!(!portable.editor_metadata.contains_key(PENDING_LOCAL));
    let catalog = assets::read_catalog(&project).unwrap();
    assert_eq!(
        catalog.entries.len(),
        2,
        "library identity prevents bare-ID collisions"
    );
    let origins: BTreeSet<_> = catalog
        .entries
        .values()
        .map(|entry| entry.origin.as_ref().unwrap().library_id.clone())
        .collect();
    assert_eq!(origins, BTreeSet::from([first.id, second.id]));
    assert_project_locators(&portable, &project, &project);
    test.remove_directory(&shared_a);
    test.remove_directory(&shared_b);
    test.remove_directory(&source);
    workflow::instantiate_document(&portable, &project)
        .await
        .unwrap();
    assert_eq!(
        crate::assets::browser::model_sources(&portable)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(crate::assets::reimport::imports(&portable).len(), 2);
}
