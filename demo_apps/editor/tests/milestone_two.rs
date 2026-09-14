//! M2 application transactions, resource imports and persistence without a GPU.
#![cfg(not(target_arch = "wasm32"))]
#![allow(clippy::float_cmp)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use myth::resources::texture::TextureSource;
use myth::resources::{ColorSpace, Input, PhysicalFeatures};
use myth_editor::scene::session::EditorSession;
use myth_editor::animation::editor as animation_editor;
use myth_editor::behavior::editor as logic_editor;
use myth_editor::assets::materials::editor as material_editor;
use myth_editor::scene::workflow;
use myth_scene_io::{
    AnimationLoopMode, AssetDocument, BehaviorDocument, DayNightCycleParams, DayNightCycleState,
    LightKindDocument, MaterialDocument, PhysicalMaterialDocument, SceneDocument,
    TextureColorSpace, TextureDocument, behavior_json_value,
};

struct Directory(PathBuf);

impl Directory {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "myth-editor-milestone-two-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn child(&self, name: &str) -> PathBuf {
        let path = self.0.join(name);
        std::fs::create_dir(&path).unwrap();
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
                .starts_with("myth-editor-milestone-two-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn material_id(document: &SceneDocument, node: &str) -> String {
    document
        .nodes
        .iter()
        .find(|item| item.id == node)
        .unwrap()
        .mesh
        .as_ref()
        .unwrap()
        .material
        .clone()
}

fn physical<'a>(document: &'a SceneDocument, asset: &str) -> &'a PhysicalMaterialDocument {
    let AssetDocument::Material(MaterialDocument::Physical(material)) = &document.assets[asset]
    else {
        panic!("expected the authored Physical material");
    };
    material
}

fn add_day_night(document: &mut SceneDocument) {
    let sun = document
        .nodes
        .iter()
        .find(|node| {
            node.light
                .as_ref()
                .is_some_and(|light| matches!(light.kind, LightKindDocument::Directional))
        })
        .unwrap()
        .id
        .clone();
    let params = DayNightCycleParams {
        latitude: 31.2,
        time_speed: 0.4,
        auto_tick: true,
        sun_day_intensity: 4.5,
        ..Default::default()
    };
    document.behaviors.push(BehaviorDocument {
        id: "milestone_two-behavior-1".into(),
        owner: myth_scene_io::BehaviorOwner::default(),
        enabled: true,
        phase: myth_scene_io::BehaviorPhase::default(),
        type_id: "myth.day-night-cycle".into(),
        version: 1,
        params: behavior_json_value(&params).unwrap(),
        state: Some(
            behavior_json_value(&DayNightCycleState {
                time_of_day: 18.75,
                day_count: 16.25,
            })
            .unwrap(),
        ),
        node_refs: BTreeMap::from([("sun".into(), sun)]),
        asset_refs: BTreeMap::new(),
    });
    logic_editor::validate_logic_edit(document).unwrap();
}

#[tokio::test]
async fn animation_material_and_logic_share_one_undoable_save_and_reopen_transaction() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let initial = session.document.clone();
    let cube = session.selected.clone().unwrap();
    let other = initial
        .nodes
        .iter()
        .find(|node| node.id != cube && node.mesh.is_some())
        .unwrap()
        .id
        .clone();
    let shared_material = material_id(&initial, &cube);
    let shared = material_editor::assign_material(&initial, &other, &shared_material).unwrap();
    let (mut draft, private_material) = material_editor::make_unique(&shared, &cube).unwrap();
    assert_eq!(material_id(&draft, &other), shared_material);
    assert_eq!(material_id(&draft, &cube), private_material);
    draft = animation_editor::create_rotation_clip(&draft, &cube).unwrap();
    let player = draft.animation.players.get_mut(&cube).unwrap();
    player.time_scale = 0.75;
    let action = player.actions.values_mut().next().unwrap();
    action.start_time = 0.75;
    action.time_scale = -0.5;
    action.weight = 0.8;
    action.loop_mode = AnimationLoopMode::PingPong;

    draft.assets.insert(
        "m2-checker".into(),
        AssetDocument::Texture(TextureDocument::Checkerboard {
            size: 8,
            squares: 2,
        }),
    );
    let AssetDocument::Material(MaterialDocument::Physical(material)) =
        draft.assets.get_mut(&private_material).unwrap()
    else {
        panic!("starter material is Physical");
    };
    // This is the complete authored asset submitted by the Inspector's Apply
    // transaction, including extension flags and UV data beyond basic PBR.
    material_editor::set_feature(&mut material.features, PhysicalFeatures::CLEARCOAT, true);
    material_editor::set_feature(&mut material.features, PhysicalFeatures::IRIDESCENCE, true);
    material_editor::set_feature(&mut material.features, PhysicalFeatures::TRANSMISSION, true);
    material.data.parameters.roughness = 0.27;
    material.data.parameters.clearcoat = 0.65;
    material.data.parameters.clearcoat_roughness = 0.2;
    material.data.parameters.iridescence = 0.4;
    material.data.parameters.iridescence_ior = 1.4;
    material.data.parameters.transmission = 0.3;
    material.data.parameters.thickness = 0.6;
    material.data.parameters.attenuation_color = [0.7, 0.8, 0.9];
    material.data.parameters.attenuation_distance = 3.0;
    material.data.auto_sync_texture_to_uniforms = true;
    let map = material.data.textures.entry("map".into()).or_default();
    map.offset = [0.1, 0.2];
    map.scale = [2.0, 3.0];
    draft = material_editor::assign_texture(&draft, &private_material, "map", Some("m2-checker"))
        .unwrap();
    add_day_night(&mut draft);
    draft.validate().unwrap();
    assert_eq!(
        physical(&draft, &private_material).data.textures["map"].offset,
        [0.1, 0.2]
    );
    let expected_material = physical(&draft, &private_material).clone();

    let mut realized = workflow::instantiate_document(&draft, &session.asset_base)
        .await
        .unwrap();
    // Opening a scene resolves complete material defaults for the Inspector;
    // use that same canonical representation for an exact roundtrip assertion.
    workflow::resolve_inspector_assets(&mut draft, &mut realized).unwrap();
    // Canonicalization must not quietly discard edits and then make a lossy
    // roundtrip appear correct by comparing against its own normalized output.
    let canonical_material = physical(&draft, &private_material);
    assert_eq!(
        canonical_material.data.parameters,
        expected_material.data.parameters
    );
    assert_eq!(canonical_material.features, expected_material.features);
    assert_eq!(
        canonical_material.data.textures["map"],
        expected_material.data.textures["map"]
    );
    assert_eq!(
        canonical_material.data.auto_sync_texture_to_uniforms,
        expected_material.data.auto_sync_texture_to_uniforms
    );
    let authored = draft.clone();
    assert!(session.apply_document("Apply M2 authoring", draft).unwrap());
    assert_eq!(session.undo_label(), Some("Apply M2 authoring"));
    assert!(session.undo());
    assert_eq!(session.document, initial);
    assert!(!session.can_undo());
    assert!(session.redo());
    assert_eq!(session.document, authored);
    assert!(!session.can_redo());

    let handle = realized.node(&cube).unwrap();
    assert_eq!(
        realized
            .scene
            .node(handle)
            .unwrap()
            .transform
            .rotation
            .to_array(),
        authored.animation.rest_transforms[&cube].rotation
    );
    let material = realized
        .assets
        .materials
        .get(realized.scene.meshes[handle].material)
        .unwrap();
    let physical_runtime = material.as_physical().unwrap();
    assert_eq!(physical_runtime.uniforms().clearcoat, 0.65);
    assert_eq!(physical_runtime.uniforms().transmission, 0.3);
    assert!(physical_runtime.has_feature(PhysicalFeatures::IRIDESCENCE));
    assert_eq!(realized.snapshot().unwrap().behaviors, authored.behaviors);

    let mut preview = workflow::instantiate_preview(&session.document, &session.asset_base)
        .await
        .unwrap();
    let preview_cube = preview.node(&cube).unwrap();
    let initial_preview_rotation = preview.scene.node(preview_cube).unwrap().transform.rotation;
    preview.scene.update(&Input::default(), 0.5);
    assert_ne!(
        preview.scene.node(preview_cube).unwrap().transform.rotation,
        initial_preview_rotation
    );
    assert_ne!(preview.snapshot().unwrap().behaviors, authored.behaviors);
    assert_eq!(session.document, authored);
    drop(preview);

    let path = directory.0.join("milestone-two.myth-scene.json");
    let (mut saved, saved_runtime) = workflow::save(session, path.clone()).await.unwrap();
    assert!(!saved.is_dirty());
    assert_eq!(saved.document.animation, authored.animation);
    assert_eq!(saved.document.behaviors, authored.behaviors);
    assert_eq!(
        saved.document.assets[&private_material],
        authored.assets[&private_material]
    );
    assert!(saved.undo());
    assert_eq!(saved.document, initial);
    assert!(saved.redo());
    assert!(!saved.is_dirty());
    drop(saved_runtime);

    let (reopened, mut loaded) = workflow::open(path).await.unwrap();
    assert!(!reopened.is_dirty());
    assert_eq!(reopened.document.animation, authored.animation);
    assert_eq!(reopened.document.behaviors, authored.behaviors);
    assert_eq!(
        reopened.document.assets[&private_material],
        authored.assets[&private_material]
    );
    let cube_handle = loaded.node(&cube).unwrap();
    let other_handle = loaded.node(&other).unwrap();
    assert_eq!(
        loaded.scene.meshes[cube_handle].material,
        loaded.bindings.assets.materials[&private_material]
    );
    assert_eq!(
        loaded.scene.meshes[other_handle].material,
        loaded.bindings.assets.materials[&shared_material]
    );
    assert_ne!(
        loaded.scene.meshes[cube_handle].material,
        loaded.scene.meshes[other_handle].material
    );
    let texture = loaded.bindings.assets.textures["m2-checker"];
    let material = loaded
        .assets
        .materials
        .get(loaded.scene.meshes[cube_handle].material)
        .unwrap();
    let mut references_checker = false;
    material.visit_textures(&mut |source| {
        references_checker |= matches!(source, TextureSource::Asset(handle) if *handle == texture);
    });
    assert!(references_checker);
    assert_eq!(loaded.snapshot().unwrap().behaviors, authored.behaviors);
}

fn write_png(path: &Path) -> Vec<u8> {
    image::RgbaImage::from_fn(4, 4, |x, y| {
        image::Rgba([x as u8 * 40, y as u8 * 40, 190, 255])
    })
    .save(path)
    .unwrap();
    std::fs::read(path).unwrap()
}

#[tokio::test]
async fn texture_import_assignment_and_save_as_keep_srgb_intent_and_source_bytes() {
    let directory = Directory::new();
    let source_dir = directory.child("source");
    let destination = directory.child("project");
    let source = source_dir.join("color.png");
    let original_bytes = write_png(&source);
    let starter = EditorSession::new(source_dir).unwrap();
    let original = starter.document.clone();
    let cube = starter.selected.clone().unwrap();
    let material = material_id(&starter.document, &cube);
    let (mut session, loaded) =
        workflow::import_texture(starter.clone(), source.clone(), false, false)
            .await
            .unwrap();
    assert_eq!(starter.document, original);
    assert_eq!(std::fs::read(&source).unwrap(), original_bytes);
    let texture = session
        .document
        .assets
        .keys()
        .find(|id| !original.assets.contains_key(*id))
        .unwrap()
        .clone();
    assert!(matches!(
        &session.document.assets[&texture],
        AssetDocument::Texture(TextureDocument::Image {
            color_space: TextureColorSpace::Srgb,
            mipmaps: true,
            ..
        })
    ));
    assert!(loaded.bindings.assets.textures.contains_key(&texture));
    assert_eq!(
        loaded
            .assets
            .textures
            .get(loaded.bindings.assets.textures[&texture])
            .unwrap()
            .color_space,
        ColorSpace::Srgb
    );
    assert!(session.undo());
    assert_eq!(session.document, original);
    assert!(session.redo());
    let assigned =
        material_editor::assign_texture(&session.document, &material, "map", Some(&texture))
            .unwrap();
    session
        .apply_document("Assign imported base color", assigned)
        .unwrap();
    let path = destination.join("textured.myth-scene.json");
    let (saved, _) = workflow::save(session, path.clone()).await.unwrap();
    assert!(!saved.is_dirty());
    assert_eq!(std::fs::read(&source).unwrap(), original_bytes);
    let AssetDocument::Texture(TextureDocument::Image {
        uri,
        color_space,
        mipmaps,
    }) = &saved.document.assets[&texture]
    else {
        panic!("unmodified external image should remain an Image source");
    };
    assert_eq!(uri, "../source/color.png");
    assert_eq!(*color_space, TextureColorSpace::Srgb);
    assert!(*mipmaps);
    let (reopened, runtime) = workflow::open(path).await.unwrap();
    assert_eq!(
        physical(&reopened.document, &material).data.textures["map"]
            .asset
            .as_ref(),
        Some(&texture)
    );
    assert!(runtime.bindings.assets.textures.contains_key(&texture));
    assert_eq!(
        runtime
            .assets
            .textures
            .get(runtime.bindings.assets.textures[&texture])
            .unwrap()
            .color_space,
        ColorSpace::Srgb
    );
    assert_eq!(std::fs::read(&source).unwrap(), original_bytes);
}

#[tokio::test]
async fn failed_texture_import_preserves_the_callers_scene_and_history() {
    let directory = Directory::new();
    let mut session = EditorSession::new(directory.0.clone()).unwrap();
    let cube = session.selected.clone().unwrap();
    let animation = animation_editor::create_rotation_clip(&session.document, &cube).unwrap();
    session
        .apply_document("Keep authored animation", animation)
        .unwrap();
    let before = session.document.clone();
    let before_selection = session.selected.clone();
    let before_history = session.undo_label().map(str::to_owned);
    let broken = directory.0.join("broken.png");
    std::fs::write(&broken, b"not a PNG image").unwrap();
    for path in [broken.clone(), directory.0.join("missing.png")] {
        assert!(
            workflow::import_texture(session.clone(), path, false, false)
                .await
                .is_err()
        );
        assert_eq!(session.document, before);
        assert_eq!(session.selected, before_selection);
        assert_eq!(session.undo_label(), before_history.as_deref());
        assert!(session.is_dirty());
    }
    assert_eq!(std::fs::read(&broken).unwrap(), b"not a PNG image");
    assert!(session.undo());
    assert!(session.document.animation.clips.is_empty());
    assert!(session.redo());
    assert_eq!(session.document, before);
}
