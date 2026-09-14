//! Project metadata and URI transactions against real temporary directories.
#![cfg(not(target_arch = "wasm32"))]

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use myth::assets::native_image::NativeTextureSettings;
use myth::resources::{ImageHandle, Texture};
use myth_editor::animation::editor as animation_editor;
use myth_editor::project::assets::DependencyStatus;
use myth_editor::project::assets::ProjectAssetKind;
use myth_editor::project::assets::ScanLimits;
use myth_editor::project::assets::relink_document;
use myth_editor::project::assets::scan_project;
use myth_editor::project::assets::scene_dependencies;
use myth_editor::project::assets::scene_file_dependencies;
use myth_editor::scene::session::EditorSession;
use myth_scene_io::{
    AssetDocument, CustomMaterialDocument, GaussianSourceDocument, GeometryDocument,
    MaterialDocument, MaterialSettingsDocument, SceneDocument, ShaderMaterialContract,
    ShaderTemplateDocument, TextureColorSpace, TextureDocument,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-project-assets-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn folder(&self, relative: &str) -> PathBuf {
        let path = self.0.join(relative);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn file(&self, relative: &str, contents: &[u8]) -> PathBuf {
        let path = self.0.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, contents).unwrap();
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
                .starts_with("myth-editor-project-assets-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn saved_animation_dependencies_report_missing_payload_without_losing_authored_curves() {
    let directory = Directory::new();
    let session = EditorSession::new(directory.0.clone()).unwrap();
    let document = animation_editor::create_rotation_clip(
        &session.document,
        session.selected.as_deref().unwrap(),
    )
    .unwrap();
    let path = directory.0.join("saved.myth-scene.json");
    document.save_to_file(&path).unwrap();
    let dependencies = scene_file_dependencies(&document, &directory.0, Some(&path)).unwrap();
    let native = dependencies
        .iter()
        .find(|dependency| {
            dependency
                .assets
                .iter()
                .any(|id| id.starts_with("saved-animation:"))
        })
        .unwrap();
    assert_eq!(native.status, DependencyStatus::Available);
    let payload = native.path.as_ref().unwrap();
    assert!(payload.starts_with(&directory.0));
    std::fs::remove_file(payload).unwrap();
    let missing = scene_file_dependencies(&document, &directory.0, Some(&path)).unwrap();
    assert!(missing.iter().any(|dependency| {
        dependency.path.as_ref() == Some(payload) && dependency.status == DependencyStatus::Missing
    }));
    assert!(SceneDocument::read_from_file(&path).is_err());
    // Already hydrated authoring data can regenerate a missing saved payload.
    document.save_to_file(&path).unwrap();
    assert_eq!(
        SceneDocument::read_from_file(&path).unwrap().animation,
        document.animation
    );
}

fn source_image(uri: &str) -> AssetDocument {
    AssetDocument::Texture(TextureDocument::Image {
        uri: uri.into(),
        color_space: TextureColorSpace::Srgb,
        mipmaps: true,
    })
}

#[test]
fn project_scan_classifies_assets_and_excludes_build_metadata_and_recovery_trees() {
    let directory = Directory::new();
    let project = directory.folder("project");
    let expected = [
        ("models/model.GLB", ProjectAssetKind::Model),
        ("models/model.gltf", ProjectAssetKind::Model),
        ("images/壁画 color.PNG", ProjectAssetKind::Image),
        ("lighting/studio.hdr", ProjectAssetKind::Environment),
        ("scenes/main.myth-scene.json", ProjectAssetKind::Scene),
        ("scenes/alternate.scene.json", ProjectAssetKind::Scene),
        ("scenes/catalog-main.mythscene", ProjectAssetKind::Scene),
        ("scenes/目录场景.MyThScEnE", ProjectAssetKind::Scene),
        ("shaders/material.wgsl", ProjectAssetKind::Shader),
        (
            "scene.assets/geometry.myth-geometry",
            ProjectAssetKind::NativeGeometry,
        ),
        (
            "scene.assets/image.myth-image",
            ProjectAssetKind::NativeImage,
        ),
        (
            "scene.assets/clip.myth-animation",
            ProjectAssetKind::NativeAnimation,
        ),
        ("scans/capture.ply", ProjectAssetKind::Gaussian),
        ("scans/stream.mgs", ProjectAssetKind::Gaussian),
    ];
    for (path, _) in expected {
        directory.file(&format!("project/{path}"), b"unchanged source bytes");
    }
    for folder in [".git", "target", "node_modules", ".myth-editor"] {
        for index in 0..20 {
            directory.file(&format!("project/{folder}/{index}.glb"), b"ignored");
        }
    }
    directory.file("project/package.json", b"{}");
    directory.file("project/example.myth-project.json", b"{}");
    directory.file("project/scenes/old.mythscene.bak", b"backup");
    directory.file("project/readme.md", b"notes");
    let index = scan_project(&project, ScanLimits::default()).unwrap();
    assert_eq!(index.assets.len(), expected.len());
    assert!(!index.truncated);
    assert!(index.errors.is_empty());
    assert!(index.visited < 50, "ignored trees must not be walked");
    for (relative, kind) in expected {
        let asset = index
            .assets
            .iter()
            .find(|asset| asset.relative_path == Path::new(relative))
            .unwrap();
        assert_eq!(asset.kind, kind);
        assert_eq!(asset.bytes, 22);
        assert!(asset.path.starts_with(&index.root));
        assert_eq!(
            std::fs::read(&asset.path).unwrap(),
            b"unchanged source bytes"
        );
    }
    assert!(
        index
            .assets
            .windows(2)
            .all(|pair| pair[0].relative_path < pair[1].relative_path)
    );
    assert!(!index.root.to_string_lossy().starts_with("\\\\?\\"));
}

#[test]
fn lut_discovery_keeps_generic_binary_buffers_out_of_the_import_list() {
    let directory = Directory::new();
    let recognized = [
        "grading/film.CUBE",
        "luts/neutral.bin",
        "lighting/LUTS/portrait.BIN",
    ];
    let ignored = [
        "models/buffer.bin",
        "models/character/glTF.BIN",
        "grading/arbitrary.bin",
        "luts/nested/buffer.bin",
        "not-luts/lookup.bin",
    ];
    for path in recognized.into_iter().chain(ignored) {
        directory.file(
            path,
            b"source bytes are not parsed or rewritten while scanning",
        );
    }
    let index = scan_project(&directory.0, ScanLimits::default()).unwrap();
    assert!(!index.truncated);
    assert!(index.errors.is_empty());
    assert_eq!(index.assets.len(), recognized.len());
    for path in recognized {
        let asset = index
            .assets
            .iter()
            .find(|asset| asset.relative_path == Path::new(path))
            .unwrap();
        assert_eq!(asset.kind, ProjectAssetKind::Lut);
    }
    for path in recognized.into_iter().chain(ignored) {
        assert_eq!(
            std::fs::read(directory.0.join(path)).unwrap(),
            b"source bytes are not parsed or rewritten while scanning"
        );
    }
}

#[test]
fn scan_budgets_bound_work_and_report_incomplete_depth_or_entry_results() {
    let directory = Directory::new();
    for path in [
        "one.glb",
        "two.png",
        "three.wgsl",
        "nested/deeper/scene.json",
    ] {
        directory.file(path, b"source");
    }
    let entries = scan_project(
        &directory.0,
        ScanLimits {
            max_entries: 1,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(entries.assets.len(), 1);
    assert!(entries.truncated);
    let visited = scan_project(
        &directory.0,
        ScanLimits {
            max_visited: 2,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(visited.visited, 2);
    assert!(visited.truncated);
    let shallow = scan_project(
        &directory.0,
        ScanLimits {
            max_depth: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(shallow.truncated);
    assert_eq!(shallow.assets.len(), 3);
    assert!(
        shallow
            .assets
            .iter()
            .all(|asset| asset.relative_path.components().count() == 1)
    );
    assert!(
        scan_project(
            &directory.0,
            ScanLimits {
                max_entries: 0,
                ..Default::default()
            }
        )
        .is_err()
    );
    assert!(scan_project(&directory.0.join("one.glb"), ScanLimits::default()).is_err());
    assert!(scan_project(&directory.0.join("missing"), ScanLimits::default()).is_err());
}

fn uri_document() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "geometry".into(),
        AssetDocument::Geometry(GeometryDocument::GltfPrimitive {
            uri: "models/missing.glb".into(),
            node_index: 2,
        }),
    );
    document.assets.insert(
        "model-texture".into(),
        AssetDocument::Texture(TextureDocument::Gltf {
            uri: "models/missing.glb".into(),
            node_index: 2,
            slot: "map".into(),
        }),
    );
    document.assets.insert(
        "model-material".into(),
        AssetDocument::Material(MaterialDocument::Gltf {
            uri: "models/missing.glb".into(),
            node_index: 2,
            overrides: Some(Box::new(MaterialDocument::physical(
                [0.2, 0.3, 0.4, 1.0],
                0.23,
                0.7,
            ))),
        }),
    );
    document
        .assets
        .insert("image".into(), source_image("images/color.png"));
    document.assets.insert(
        "hdr".into(),
        AssetDocument::Texture(TextureDocument::Hdr {
            uri: "../outside/studio.hdr".into(),
        }),
    );
    document.assets.insert(
        "native-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: "scene.assets/shared.myth-geometry".into(),
            geometry_id: "geometry-data".into(),
        }),
    );
    document.assets.insert(
        "native-image".into(),
        AssetDocument::Texture(TextureDocument::Native {
            uri: "scene.assets/shared.myth-image".into(),
            image_id: "image-data".into(),
            texture_id: "texture-view".into(),
            settings: NativeTextureSettings::from_texture(&Texture::new_2d(
                None,
                ImageHandle::default(),
            ))
            .unwrap(),
        }),
    );
    document.assets.insert(
        "gaussian".into(),
        AssetDocument::Gaussian(GaussianSourceDocument::Mgs {
            uri: "scans/cloud.mgs".into(),
        }),
    );
    // Inline shader text and opaque codec parameters must not be guessed to be
    // URI fields. Custom shader texture references resolve through asset IDs.
    document.assets.insert(
        "custom-shader".into(),
        AssetDocument::Material(MaterialDocument::Custom(Box::new(CustomMaterialDocument {
            name: Some("Inline shader".into()),
            codec: "test.inline".into(),
            version: 1,
            parameters: serde_json::json!({"source_name": "do-not-stat-me.wgsl"}),
            texture_assets: BTreeSet::from(["image".into()]),
            contract: ShaderMaterialContract {
                shader_name: "inline-fixture".into(),
                shader_source: Some("// models/missing.glb is a comment, not a dependency".into()),
                template_mode: ShaderTemplateDocument::MaterialBody,
                defines: BTreeMap::new(),
                settings: MaterialSettingsDocument::default(),
                uniform_bytes: Vec::new(),
                uniform_usage: wgpu::BufferUsages::UNIFORM.bits(),
                bindings_wgsl: String::new(),
                bindings: Vec::new(),
                visited_textures: vec!["image".into()],
            },
        }))),
    );
    document.validate().unwrap();
    document
}

#[test]
fn dependencies_group_shared_model_sources_and_cover_native_and_external_files() {
    let directory = Directory::new();
    let project = directory.folder("project");
    directory.file("project/images/color.png", b"image");
    directory.file("outside/studio.hdr", b"environment");
    directory.file("project/scene.assets/shared.myth-image", b"native image");
    directory.folder("project/scans/cloud.mgs");
    let document = uri_document();
    let before = document.clone();
    let dependencies = scene_dependencies(&document, &project);
    assert_eq!(dependencies.len(), 6);
    let source = dependencies
        .iter()
        .find(|dependency| dependency.uri == "models/missing.glb")
        .unwrap();
    assert_eq!(source.status, DependencyStatus::Missing);
    assert_eq!(
        source.assets,
        vec!["geometry", "model-material", "model-texture"]
    );
    assert!(
        source
            .path
            .as_ref()
            .unwrap()
            .ends_with("models/missing.glb")
    );
    let image = dependencies
        .iter()
        .find(|dependency| dependency.uri == "images/color.png")
        .unwrap();
    assert_eq!(image.status, DependencyStatus::Available);
    let environment = dependencies
        .iter()
        .find(|dependency| dependency.uri.ends_with("studio.hdr"))
        .unwrap();
    assert_eq!(environment.status, DependencyStatus::Available);
    assert!(!environment.path.as_ref().unwrap().starts_with(&project));
    assert_eq!(
        dependencies
            .iter()
            .find(|dependency| dependency.uri.ends_with(".myth-geometry"))
            .unwrap()
            .status,
        DependencyStatus::Missing
    );
    assert_eq!(
        dependencies
            .iter()
            .find(|dependency| dependency.uri.ends_with(".myth-image"))
            .unwrap()
            .status,
        DependencyStatus::Available
    );
    assert_eq!(
        dependencies
            .iter()
            .find(|dependency| Path::new(&dependency.uri)
                .extension()
                .is_some_and(|extension| extension.eq_ignore_ascii_case("mgs")))
            .unwrap()
            .status,
        DependencyStatus::Inaccessible
    );
    assert!(!dependencies.iter().any(|dependency| {
        Path::new(&dependency.uri)
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("wgsl"))
    }));
    assert_eq!(document, before);
}

#[test]
fn unsupported_uri_schemes_are_not_misreported_as_missing_local_files() {
    let directory = Directory::new();
    let mut document = SceneDocument::new();
    for (index, uri) in [
        "https://example.invalid/color.png",
        "file:///unhandled.png",
        "data:image/png;base64,not-decoded",
        "asset://project/color",
    ]
    .iter()
    .enumerate()
    {
        document
            .assets
            .insert(format!("asset-{index}"), source_image(uri));
    }
    let dependencies = scene_dependencies(&document, &directory.0);
    assert_eq!(dependencies.len(), 4);
    assert!(dependencies.iter().all(|dependency| dependency.status
        == DependencyStatus::UnsupportedUri
        && dependency.path.is_none()
        && dependency.detail.is_some()));
    // Files elsewhere are valid dependencies; the project root is a browser
    // boundary, not a restriction on the scene's source references.
    let outside = directory.file("outside.png", b"external image");
    let project = directory.folder("project");
    document.assets.clear();
    document.assets.insert(
        "external".into(),
        source_image(&outside.to_string_lossy().replace('\\', "/")),
    );
    assert_eq!(
        scene_dependencies(&document, &project)[0].status,
        DependencyStatus::Available
    );
}

#[test]
fn relinking_changes_all_exact_source_references_but_preserves_overrides_and_authoring() {
    let directory = Directory::new();
    let project = directory.folder("project");
    let replacement = directory.file(
        "outside/新 model.glb",
        b"replacement resource is never rewritten",
    );
    let old = directory.file(
        "project/models/missing.glb",
        b"original resource is never rewritten",
    );
    let session = EditorSession::new(project.clone()).unwrap();
    let mut original = animation_editor::create_rotation_clip(
        &session.document,
        session.selected.as_deref().unwrap(),
    )
    .unwrap();
    let source_assets = uri_document().assets;
    original.assets.extend(source_assets);
    let before = original.clone();
    let result = relink_document(&original, "models/missing.glb", &replacement, &project).unwrap();
    let sources = scene_dependencies(&result, &project);
    let replacement_source = sources
        .iter()
        .find(|dependency| dependency.uri == "../outside/新 model.glb")
        .unwrap();
    assert_eq!(replacement_source.status, DependencyStatus::Available);
    assert_eq!(
        replacement_source.assets,
        vec!["geometry", "model-material", "model-texture"]
    );
    assert!(
        !sources
            .iter()
            .any(|dependency| dependency.uri == "models/missing.glb")
    );
    assert_eq!(result.animation, original.animation);
    assert_eq!(result.nodes, original.nodes);
    assert_eq!(result.settings, original.settings);
    assert_eq!(result.behaviors, original.behaviors);
    assert_eq!(result.world_markers, original.world_markers);
    for id in [
        "image",
        "hdr",
        "native-image",
        "native-geometry",
        "gaussian",
        "custom-shader",
    ] {
        assert_eq!(result.assets[id], original.assets[id]);
    }
    let AssetDocument::Material(MaterialDocument::Gltf {
        overrides: previous,
        node_index: previous_index,
        ..
    }) = &original.assets["model-material"]
    else {
        panic!("glTF material");
    };
    let AssetDocument::Material(MaterialDocument::Gltf {
        overrides,
        node_index,
        ..
    }) = &result.assets["model-material"]
    else {
        panic!("glTF material");
    };
    assert_eq!(overrides, previous);
    assert_eq!(node_index, previous_index);
    assert_eq!(
        std::fs::read(old).unwrap(),
        b"original resource is never rewritten"
    );
    assert_eq!(
        std::fs::read(replacement).unwrap(),
        b"replacement resource is never rewritten"
    );
    assert_eq!(original, before);
}

#[test]
fn relink_rejects_absent_or_directory_replacements_and_stale_uri_selection() {
    let directory = Directory::new();
    let document = uri_document();
    let before = document.clone();
    let valid = directory.file("valid.glb", b"resource");
    assert!(
        relink_document(
            &document,
            "models/missing.glb",
            &directory.0.join("absent.glb"),
            &directory.0
        )
        .is_err()
    );
    assert!(relink_document(&document, "models/missing.glb", &directory.0, &directory.0).is_err());
    assert!(relink_document(&document, "no-longer-referenced.glb", &valid, &directory.0).is_err());
    assert_eq!(document, before);
    let relative = relink_document(
        &document,
        "models/missing.glb",
        Path::new("valid.glb"),
        &directory.0,
    )
    .unwrap();
    assert!(
        scene_dependencies(&relative, &directory.0)
            .iter()
            .any(|dependency| dependency.uri == "valid.glb"
                && dependency.status == DependencyStatus::Available)
    );
}

#[test]
fn scanning_never_follows_links_outside_the_root_or_back_into_a_cycle() {
    let directory = Directory::new();
    let project = directory.folder("project");
    let outside = directory.folder("outside");
    directory.file("project/inside.glb", b"inside");
    directory.file("outside/private.glb", b"outside");
    let link = project.join("linked");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&outside, &link).unwrap();
    #[cfg(windows)]
    if let Err(error) = std::os::windows::fs::symlink_dir(&outside, &link) {
        if error.kind() == std::io::ErrorKind::PermissionDenied
            || error.raw_os_error() == Some(1314)
        {
            eprintln!(
                "Skipping symlink-specific assertions: Windows does not grant symlink creation on this host"
            );
            return;
        }
        panic!("creating test symlink failed: {error}");
    }
    let cycle = project.join("cycle");
    #[cfg(unix)]
    std::os::unix::fs::symlink(&project, &cycle).unwrap();
    #[cfg(windows)]
    std::os::windows::fs::symlink_dir(&project, &cycle).unwrap();
    let index = scan_project(&project, ScanLimits::default()).unwrap();
    assert_eq!(index.assets.len(), 1);
    assert_eq!(index.assets[0].relative_path, Path::new("inside.glb"));
    assert_eq!(index.skipped_links, 2);
    assert!(!index.truncated);
    assert_eq!(
        std::fs::read(outside.join("private.glb")).unwrap(),
        b"outside"
    );
    assert!(scan_project(&link, ScanLimits::default()).is_err());
}
