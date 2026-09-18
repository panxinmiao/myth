//! Real CPU runtime loads exercise the same resource/session path as library use.
#![allow(clippy::float_cmp)]

use super::*;
use crate::assets::library::{AssetMetadata, LibraryFile};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use myth::assets::native_image::NativeTextureSettings;
use myth::resources::{ColorSpace, ImageHandle, Texture};
use myth_scene_io::{SssProfileDocument, TextureColorSpace, TextureSlotDocument};
use serde_json::json;
use std::collections::BTreeSet;
use std::path::PathBuf;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-library-usage-test-{}",
            uuid::Uuid::new_v4()
        ));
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
                .starts_with("myth-editor-library-usage-test-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn entry(kind: LibraryKind, source: &str) -> LibraryEntry {
    LibraryEntry {
        id: uuid::Uuid::new_v4().to_string(),
        revision: "verified-by-storage".into(),
        kind,
        metadata: AssetMetadata {
            name: "User library asset".into(),
            ..Default::default()
        },
        source: source.into(),
        color_space: TextureColorSpace::Linear,
        files: vec![],
        root_asset: None,
        facts: LibraryFacts::default(),
        origin: None,
    }
}

fn empty_session(directory: &Directory) -> EditorSession {
    EditorSession::from_document(SceneDocument::new(), directory.0.clone(), None).unwrap()
}

fn png(directory: &Directory) -> PathBuf {
    let path = directory.0.join("surface.png");
    image::RgbaImage::from_pixel(2, 2, image::Rgba([128, 64, 32, 255]))
        .save(&path)
        .unwrap();
    path
}

fn native_environment(directory: &Directory, cube: bool) -> PathBuf {
    use myth::assets::native_image::encode_image;
    use myth::resources::{Image, ImageDimension, PixelFormat};
    let layers = if cube { 6 } else { 1 };
    let image = Image::new(
        2,
        2,
        layers,
        ImageDimension::D2,
        PixelFormat::Rgba8Unorm,
        Some(vec![128; (2 * 2 * layers * 4) as usize]),
    );
    let path = directory.0.join("environment.myth-image");
    std::fs::write(&path, encode_image(&image).unwrap()).unwrap();
    path
}

#[tokio::test]
async fn native_environment_reuses_scene_asset_and_bindings_are_one_undo() {
    for cube in [false, true] {
        let directory = Directory::new();
        let path = native_environment(&directory, cube);
        let original_bytes = std::fs::read(&path).unwrap();
        let source = entry(LibraryKind::Environment, "environment.myth-image");
        let initial = empty_session(&directory);
        let before = initial.document.clone();
        let (mut applied, loaded, imported) = apply_environment(
            initial,
            ResolvedEntry {
                entry: source.clone(),
                path: path.clone(),
            },
            EnvironmentImportTarget::Both,
        )
        .await
        .unwrap();
        assert_eq!(applied.document.assets.len(), 1);
        assert_eq!(
            applied.document.settings.environment.texture.as_deref(),
            Some(imported.id.as_str())
        );
        let myth_scene_io::BackgroundDocument::Texture {
            texture, mapping, ..
        } = &applied.document.settings.background
        else {
            panic!("background");
        };
        assert_eq!(texture, &imported.id);
        assert_eq!(
            *mapping,
            if cube {
                myth_scene_io::BackgroundMappingDocument::Cube
            } else {
                myth_scene_io::BackgroundMappingDocument::Equirectangular
            }
        );
        let binding =
            environment::binding(&applied.document.editor_metadata, &imported.id).unwrap();
        assert_eq!(binding.asset_id, source.id);
        let handle = loaded.bindings.assets.textures[&imported.id];
        assert_eq!(
            loaded.assets.textures.get(handle).unwrap().view_dimension,
            if cube {
                wgpu::TextureViewDimension::Cube
            } else {
                wgpu::TextureViewDimension::D2
            }
        );
        let saved = applied.document.clone();
        assert!(applied.undo());
        assert_eq!(applied.document, before);
        assert!(!applied.undo());
        assert!(applied.redo());
        assert_eq!(applied.document, saved);
        let (mut reused, _, second) = apply_environment(
            applied,
            ResolvedEntry {
                entry: source.clone(),
                path: path.clone(),
            },
            EnvironmentImportTarget::Ibl,
        )
        .await
        .unwrap();
        assert_eq!(second.id, imported.id);
        assert_eq!(reused.document, saved);
        assert!(reused.undo());
        assert_eq!(
            reused.document, before,
            "reapplying the same map adds no history step"
        );
        assert_eq!(std::fs::read(&path).unwrap(), original_bytes);
    }
}

#[tokio::test]
async fn environment_apply_rejects_ordinary_assets_and_atomic_procedural_sky_conflicts() {
    let directory = Directory::new();
    let path = png(&directory);
    let session = empty_session(&directory);
    assert!(
        apply_environment(
            session.clone(),
            ResolvedEntry {
                entry: entry(LibraryKind::Texture, "surface.png"),
                path
            },
            EnvironmentImportTarget::Ibl
        )
        .await
        .is_err()
    );
    let mut runtime = myth::scene::Scene::new();
    runtime
        .background
        .set_mode(myth::scene::BackgroundMode::Procedural(
            myth::scene::ProceduralSkyParams::default(),
        ));
    let mut sky = session.document.clone();
    sky.settings =
        myth_scene_io::SceneSettingsDocument::capture(&runtime, |_| unreachable!()).unwrap();
    let sky = EditorSession::from_document(sky, directory.0.clone(), None).unwrap();
    let original = sky.document.clone();
    for target in [
        EnvironmentImportTarget::Ibl,
        EnvironmentImportTarget::Background,
    ] {
        let result = apply_environment(
            sky.clone(),
            ResolvedEntry {
                entry: entry(LibraryKind::Environment, "missing.hdr"),
                path: directory.0.join("missing.hdr"),
            },
            target,
        )
        .await;
        let error = result.err().expect("sky conflict").to_string();
        assert!(error.contains("Procedural sky"), "{error}");
        assert_eq!(sky.document, original);
        assert!(!sky.can_undo());
    }
}

#[tokio::test]
async fn repeated_local_environment_proposal_reuses_adopted_project_identity() {
    let directory = Directory::new();
    let path = native_environment(&directory, true);
    let mut shared = entry(LibraryKind::Environment, "environment.myth-image");
    shared.origin = Some(crate::assets::library::LibraryOrigin {
        library_id: uuid::Uuid::new_v4().to_string(),
        asset_id: shared.id.clone(),
        revision: shared.revision.clone(),
    });
    let mut adopted = shared.clone();
    adopted.id = uuid::Uuid::new_v4().to_string();
    adopted.revision = "project-owned-revision".into();
    let (first, _, texture) = apply_environment(
        empty_session(&directory),
        ResolvedEntry {
            entry: adopted,
            path: path.clone(),
        },
        EnvironmentImportTarget::Both,
    )
    .await
    .unwrap();
    let before = first.document.clone();
    let (second, _, reused) = apply_environment(
        first,
        ResolvedEntry {
            entry: shared.clone(),
            path: path.clone(),
        },
        EnvironmentImportTarget::Ibl,
    )
    .await
    .unwrap();
    assert_eq!(reused.id, texture.id);
    assert_eq!(second.document, before);
    assert_eq!(second.document.assets.len(), 1);
    let mut other_library = shared.clone();
    other_library.origin.as_mut().unwrap().library_id = uuid::Uuid::new_v4().to_string();
    assert!(
        environment::existing(&second.document, &other_library).is_none(),
        "bare source IDs never alias between libraries"
    );
    shared.origin.as_mut().unwrap().revision = "new-source-revision".into();
    assert!(
        environment::existing(&second.document, &shared).is_none(),
        "a new source revision is a distinct resource"
    );
}

#[tokio::test]
async fn texture_use_loads_real_pixels_preserves_encoding_and_undo_does_not_delete_source() {
    let directory = Directory::new();
    let path = png(&directory);
    let source_bytes = std::fs::read(&path).unwrap();
    let original = empty_session(&directory);
    let before = original.document.clone();
    let (mut candidate, loaded, imported) = instantiate(
        original.clone(),
        ResolvedEntry {
            entry: entry(LibraryKind::Texture, "surface.png"),
            path: path.clone(),
        },
    )
    .await
    .unwrap();
    assert_eq!(original.document, before);
    assert_eq!(imported.kind, LibraryKind::Texture);
    assert!(
        candidate.document.nodes.is_empty(),
        "adding a texture must not place a scene object"
    );
    let AssetDocument::Texture(TextureDocument::Image {
        color_space, uri, ..
    }) = &candidate.document.assets[&imported.id]
    else {
        panic!("image texture")
    };
    assert_eq!(*color_space, TextureColorSpace::Linear);
    let resolved = myth_scene_io::resolve_asset_uri(&candidate.asset_base, uri).unwrap();
    assert_eq!(
        std::fs::canonicalize(resolved).unwrap(),
        std::fs::canonicalize(&path).unwrap()
    );
    let handle = loaded.bindings.assets.textures[&imported.id];
    assert_eq!(
        loaded.assets.textures.get(handle).unwrap().color_space,
        ColorSpace::Linear
    );
    assert!(candidate.undo());
    assert_eq!(candidate.document, before);
    assert!(!candidate.undo(), "one use is one Undo");
    assert_eq!(std::fs::read(&path).unwrap(), source_bytes);

    let broken = directory.0.join("broken.png");
    std::fs::write(&broken, b"invalid image bytes").unwrap();
    assert!(
        instantiate(
            original.clone(),
            ResolvedEntry {
                entry: entry(LibraryKind::Texture, "broken.png"),
                path: broken
            }
        )
        .await
        .is_err()
    );
    assert_eq!(original.document, before);
}

fn animated_gltf(directory: &Directory) -> PathBuf {
    let values: [f32; 8] = [0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 1.0, 0.0];
    let bytes: Vec<_> = values.into_iter().flat_map(f32::to_le_bytes).collect();
    let document = json!({
        "asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],
        "nodes":[{"name":"Animated assembly","children":[1]},{"name":"Child"}],
        "buffers":[{"byteLength":bytes.len(),"uri":format!("data:application/octet-stream;base64,{}",STANDARD.encode(bytes))}],
        "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":8},{"buffer":0,"byteOffset":8,"byteLength":24}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":2,"type":"SCALAR","min":[0],"max":[1]},
            {"bufferView":1,"componentType":5126,"count":2,"type":"VEC3"}],
        "animations":[{"name":"Move","samplers":[{"input":0,"output":1,"interpolation":"LINEAR"}],
            "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]}]
    });
    let path = directory.0.join("animated.gltf");
    std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    path
}

#[tokio::test]
async fn repeated_model_instances_have_distinct_nodes_clips_and_bindings_with_one_undo_each() {
    let directory = Directory::new();
    let path = animated_gltf(&directory);
    let bytes = std::fs::read(&path).unwrap();
    let source = entry(LibraryKind::Model, "animated.gltf");
    let initial = empty_session(&directory);
    let initial_document = initial.document.clone();
    let (first, first_loaded, first_asset) = instantiate(
        initial,
        ResolvedEntry {
            entry: source.clone(),
            path: path.clone(),
        },
    )
    .await
    .unwrap();
    assert!(first_loaded.node(&first_asset.id).is_some());
    let first_document = first.document.clone();
    let first_ids: BTreeSet<_> = first
        .document
        .nodes
        .iter()
        .map(|node| node.id.clone())
        .collect();
    let first_clips: BTreeSet<_> = first.document.animation.clips.keys().cloned().collect();
    assert_eq!(first_clips.len(), 1);
    let (mut second, loaded, second_asset) = instantiate(
        first,
        ResolvedEntry {
            entry: source,
            path: path.clone(),
        },
    )
    .await
    .unwrap();
    assert_ne!(first_asset.id, second_asset.id);
    assert_eq!(second.document.nodes.len(), first_ids.len() * 2);
    assert_eq!(second.document.animation.clips.len(), 2);
    assert_eq!(second.document.animation.players.len(), 2);
    let policy = crate::scene::node_policy::PolicyIndex::new(&second.document).unwrap();
    assert!(policy.flags(&first_asset.id).select_as_unit);
    assert!(policy.flags(&second_asset.id).select_as_unit);
    let second_ids: BTreeSet<_> = second
        .document
        .nodes
        .iter()
        .filter(|node| !first_ids.contains(&node.id))
        .map(|node| node.id.clone())
        .collect();
    assert_eq!(second_ids.len(), first_ids.len());
    for (root, owned_ids) in [
        (&first_asset.id, &first_ids),
        (&second_asset.id, &second_ids),
    ] {
        let player = &second.document.animation.players[root];
        assert_eq!(player.actions.len(), 1);
        for action in player.actions.values() {
            assert_eq!(first_clips.contains(&action.clip), root == &first_asset.id);
            assert!(action.targets.iter().all(|id| owned_ids.contains(id)));
            assert!(action.targets.iter().all(|id| loaded.node(id).is_some()));
        }
        assert_eq!(
            second
                .document
                .nodes
                .iter()
                .find(|node| &node.id == root)
                .unwrap()
                .name
                .as_deref(),
            Some("User library asset")
        );
    }
    assert_eq!(loaded.bindings.animation, second.document.animation);
    assert!(second.undo());
    assert_eq!(second.document, first_document);
    assert!(second.undo());
    assert_eq!(second.document, initial_document);
    assert!(!second.undo());
    assert_eq!(std::fs::read(path).unwrap(), bytes);
}

fn material_bundle() -> SceneDocument {
    let mut bundle = SceneDocument::new();
    bundle.assets.insert(
        "map".into(),
        AssetDocument::Texture(TextureDocument::Image {
            uri: "surface.png".into(),
            color_space: TextureColorSpace::Srgb,
            mipmaps: false,
        }),
    );
    bundle.assets.insert(
        "profile".into(),
        AssetDocument::SssProfile(SssProfileDocument {
            scatter_color: [0.7, 0.2, 0.1],
            scatter_radius: 0.6,
        }),
    );
    let mut material = MaterialDocument::physical([0.8, 0.5, 0.2, 1.0], 0.31, 0.4);
    let MaterialDocument::Physical(physical) = &mut material else {
        unreachable!()
    };
    physical.sss_profile = Some("profile".into());
    physical.data.textures.insert(
        "map".into(),
        TextureSlotDocument {
            asset: Some("map".into()),
            offset: [0.25, 0.125],
            scale: [2.0, 3.0],
            rotation: 0.4,
            ..Default::default()
        },
    );
    bundle
        .assets
        .insert("material".into(), AssetDocument::Material(material));
    bundle
}

#[tokio::test]
async fn material_bundle_remaps_conflicting_ids_uv_and_sss_and_loads_without_auto_binding() {
    let directory = Directory::new();
    png(&directory);
    let bundle = material_bundle();
    let path = directory.0.join("material.mythscene");
    bundle.save_to_file(&path).unwrap();
    let mut source = entry(LibraryKind::Material, "material.mythscene");
    source.root_asset = Some("material".into());
    source.files = ["material.mythscene", "surface.png"]
        .into_iter()
        .map(|name| LibraryFile {
            path: name.into(),
            bytes: 0,
            sha256: String::new(),
        })
        .collect();
    let mut original_document = bundle.clone();
    // These IDs already exist in the destination, with independently authored values.
    original_document.assets.insert(
        "material".into(),
        AssetDocument::Material(MaterialDocument::unlit([0.1, 0.3, 0.9, 1.0])),
    );
    original_document.assets.insert(
        "map".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 4,
            squares: 2,
        }),
    );
    original_document.assets.insert(
        "profile".into(),
        AssetDocument::SssProfile(SssProfileDocument {
            scatter_color: [0.2; 3],
            scatter_radius: 0.1,
        }),
    );
    let original =
        EditorSession::from_document(original_document.clone(), directory.0.clone(), None).unwrap();
    let (mut candidate, loaded, imported) = instantiate(
        original,
        ResolvedEntry {
            entry: source,
            path,
        },
    )
    .await
    .unwrap();
    assert_ne!(imported.id, "material");
    assert_eq!(candidate.document.assets.len(), 6);
    assert!(candidate.document.nodes.is_empty());
    for (id, asset) in &original_document.assets {
        assert_eq!(&candidate.document.assets[id], asset);
    }
    let AssetDocument::Material(MaterialDocument::Physical(actual)) =
        &candidate.document.assets[&imported.id]
    else {
        panic!("physical material")
    };
    let AssetDocument::Material(MaterialDocument::Physical(expected)) = &bundle.assets["material"]
    else {
        unreachable!()
    };
    let map = actual.data.textures["map"].asset.as_deref().unwrap();
    let profile = actual.sss_profile.as_deref().unwrap();
    assert_ne!(map, "map");
    assert_ne!(profile, "profile");
    assert_eq!(candidate.document.assets[profile], bundle.assets["profile"]);
    let mut expected_slot = expected.data.textures["map"].clone();
    expected_slot.asset = Some(map.into());
    assert_eq!(actual.data.textures["map"], expected_slot);
    assert_eq!(actual.data.parameters, expected.data.parameters);
    assert!(loaded.bindings.assets.materials.contains_key(&imported.id));
    assert!(loaded.bindings.assets.textures.contains_key(map));
    assert!(loaded.bindings.assets.sss_profiles.contains_key(profile));
    assert_ne!(
        loaded.bindings.assets.sss_profiles[profile],
        loaded.bindings.assets.sss_profiles["profile"]
    );
    assert!(candidate.undo());
    assert_eq!(candidate.document, original_document);
    assert!(!candidate.undo());
}

#[tokio::test]
async fn replacement_material_version_validates_dependencies_and_loads_without_touching_old_payload()
 {
    use crate::assets::library::{lifecycle, storage};

    let directory = Directory::new();
    png(&directory);
    let project = directory.0.join("project");
    std::fs::create_dir(&project).unwrap();
    let mut bundle = material_bundle();
    let mut staged = storage::stage_bundle(
        &project,
        &bundle,
        &directory.0,
        "material",
        AssetMetadata {
            name: "Surface".into(),
            ..Default::default()
        },
    )
    .unwrap();
    staged.entry.facts = validate_import(&staged.entry, staged.path()).await.unwrap();
    let initial = staged
        .publish()
        .unwrap()
        .entries
        .into_values()
        .next()
        .unwrap();
    let original_path = storage::resolve_entry(&project, &initial.id, &initial.revision)
        .unwrap()
        .path;
    let original_bytes = std::fs::read(&original_path).unwrap();
    bundle.assets.insert(
        "profile".into(),
        AssetDocument::SssProfile(SssProfileDocument {
            scatter_color: [0.15, 0.25, 0.35],
            scatter_radius: 0.4,
        }),
    );
    let mut staged = lifecycle::stage_replacement_bundle(
        &project,
        &initial.id,
        &initial.revision,
        &bundle,
        &directory.0,
        "material",
    )
    .unwrap();
    let facts = validate_import(staged.entry(), staged.path())
        .await
        .unwrap();
    staged.entry_mut().facts = facts;
    let empty = SceneDocument::new();
    let catalog = staged
        .publish(&lifecycle::ReferenceContext::new(&empty, &project, None))
        .unwrap();
    let updated = &catalog.entries[&initial.id];
    let resolved = storage::resolve_entry(&project, &updated.id, &updated.revision).unwrap();
    assert!(updated.source.starts_with("versions/"));
    assert_eq!(std::fs::read(&original_path).unwrap(), original_bytes);
    let (session, loaded, imported) = instantiate(empty_session(&directory), resolved)
        .await
        .unwrap();
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        &session.document.assets[&imported.id]
    else {
        panic!("expected physical material");
    };
    let texture = material.data.textures["map"].asset.as_ref().unwrap();
    assert!(loaded.bindings.assets.textures.contains_key(texture));
    let profile = material.sss_profile.as_ref().unwrap();
    assert_eq!(session.document.assets[profile], bundle.assets["profile"]);
    let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
        &session.document.assets[texture]
    else {
        panic!("expected image dependency");
    };
    assert!(uri.contains("/versions/"));
}

fn native(uri: &str, image: &str, view: &str) -> AssetDocument {
    AssetDocument::Texture(TextureDocument::Native {
        uri: uri.into(),
        image_id: image.into(),
        texture_id: view.into(),
        settings: NativeTextureSettings::from_texture(&Texture::new_2d(
            None,
            ImageHandle::default(),
        ))
        .unwrap(),
    })
}

#[test]
fn native_texture_identity_remapping_preserves_internal_sharing_without_aliasing_the_scene() {
    let mut scene = SceneDocument::new();
    scene.assets.insert(
        "existing".into(),
        native("original/image.myth-image", "shared-image", "shared-view-a"),
    );
    let mut bundle = SceneDocument::new();
    bundle.assets.insert(
        "a".into(),
        native("library/image.myth-image", "shared-image", "shared-view-a"),
    );
    bundle.assets.insert(
        "b".into(),
        native("library/image.myth-image", "shared-image", "shared-view-b"),
    );
    bundle.assets.insert(
        "alias_a".into(),
        native("library/image.myth-image", "shared-image", "shared-view-a"),
    );
    let mut material = MaterialDocument::physical([1.0; 4], 0.5, 0.0);
    let MaterialDocument::Physical(value) = &mut material else {
        unreachable!()
    };
    for (slot, asset) in [
        ("map", "a"),
        ("emissive_map", "b"),
        ("specular_map", "alias_a"),
    ] {
        value.data.textures.insert(
            slot.into(),
            TextureSlotDocument {
                asset: Some(asset.into()),
                ..Default::default()
            },
        );
    }
    bundle
        .assets
        .insert("root".into(), AssetDocument::Material(material));
    let original = scene.clone();
    let (merged, root) = merge_material_bundle(&scene, &bundle, "root").unwrap();
    assert_eq!(scene, original);
    assert_eq!(merged.assets["existing"], scene.assets["existing"]);
    let AssetDocument::Material(MaterialDocument::Physical(value)) = &merged.assets[&root] else {
        unreachable!()
    };
    let identities: Vec<_> = ["map", "emissive_map", "specular_map"]
        .map(|slot| {
            let id = value.data.textures[slot].asset.as_deref().unwrap();
            let AssetDocument::Texture(TextureDocument::Native {
                image_id,
                texture_id,
                uri,
                ..
            }) = &merged.assets[id]
            else {
                unreachable!()
            };
            assert_eq!(uri, "library/image.myth-image");
            (image_id.clone(), texture_id.clone())
        })
        .into_iter()
        .collect();
    assert!(
        identities
            .iter()
            .all(|(image, view)| image != "shared-image" && !view.starts_with("shared-view"))
    );
    assert_eq!(identities[0].0, identities[1].0);
    assert_eq!(identities[1].0, identities[2].0);
    assert_eq!(identities[0].1, identities[2].1);
    assert_ne!(identities[0].1, identities[1].1);
    let (twice, _) = merge_material_bundle(&merged, &bundle, "root").unwrap();
    twice.validate().unwrap();
    assert_eq!(
        twice.assets.len(),
        scene.assets.len() + bundle.assets.len() * 2
    );
}

#[test]
fn opaque_custom_materials_are_rejected_without_partial_resource_merge() {
    let mut bundle = SceneDocument::new();
    let custom: MaterialDocument = serde_json::from_value(json!({"type":"custom","data":{
        "name":"Custom","codec":"user.custom","version":1,"parameters":{},"texture_assets":[],
        "contract":{"shader_name":"Custom","shader_source":null,"template_mode":"template","defines":{},"settings":{},
            "uniform_bytes":[],"uniform_usage":0,"bindings_wgsl":"","bindings":[],"visited_textures":[]}
    }})).unwrap();
    bundle
        .assets
        .insert("root".into(), AssetDocument::Material(custom));
    bundle.validate().unwrap();
    let original = SceneDocument::new();
    let error = merge_material_bundle(&original, &bundle, "root").unwrap_err();
    assert!(error.to_string().contains("custom materials"), "{error}");
    assert!(original.assets.is_empty());
}

#[tokio::test]
async fn saved_scenes_share_library_sources_after_project_move_and_original_removal() {
    use crate::assets::library::{read_catalog, resolve_entry, stage_file};
    let directory = Directory::new();
    let original = animated_gltf(&directory);
    let project = directory.0.join("project");
    let scenes = project.join("scenes");
    std::fs::create_dir_all(&scenes).unwrap();
    let mut staged = stage_file(
        &project,
        &original,
        LibraryKind::Model,
        AssetMetadata {
            name: "Shared animated model".into(),
            ..Default::default()
        },
        TextureColorSpace::Linear,
    )
    .unwrap();
    staged.entry.facts = validate_import(&staged.entry, staged.path()).await.unwrap();
    let id = staged.entry.id.clone();
    let catalog = staged.publish().unwrap();
    let revision = catalog.entries[&id].revision.clone();
    std::fs::remove_file(&original).unwrap();
    for name in ["first", "second"] {
        let initial =
            EditorSession::from_document(SceneDocument::new(), scenes.clone(), None).unwrap();
        assert!(
            initial.document.nodes.is_empty(),
            "importing to the library is not placement"
        );
        let resolved = resolve_entry(&project, &id, &revision).unwrap();
        let (placed, _, _) = instantiate(initial, resolved).await.unwrap();
        let (saved, _) = workflow::save(placed, scenes.join(format!("{name}.mythscene")))
            .await
            .unwrap();
        assert!(!saved.is_dirty());
    }
    let moved = directory.0.join("moved-project");
    assert_eq!(project.parent(), Some(directory.0.as_path()));
    assert_eq!(moved.parent(), Some(directory.0.as_path()));
    std::fs::rename(&project, &moved).unwrap();
    assert_eq!(read_catalog(&moved).unwrap(), catalog);
    resolve_entry(&moved, &id, &revision).unwrap();
    for name in ["first", "second"] {
        let (session, loaded) =
            workflow::open(moved.join("scenes").join(format!("{name}.mythscene")))
                .await
                .unwrap();
        assert_eq!(session.document.animation.clips.len(), 1);
        assert_eq!(loaded.bindings.animation, session.document.animation);
        assert!(
            session
                .document
                .nodes
                .iter()
                .any(|node| node.name.as_deref() == Some("Shared animated model"))
        );
        let mut document = session.document.clone();
        for asset in document.assets.values_mut() {
            asset
                .map_uris(|uri| {
                    let path = myth_scene_io::resolve_asset_uri(&session.asset_base, uri)?;
                    assert!(std::path::absolute(path).unwrap().starts_with(&moved));
                    Ok(uri.to_owned())
                })
                .unwrap();
        }
    }
}
