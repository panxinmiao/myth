//! Scene material assets and an isolated, real engine material sample scene.
//! The browser emits the same document transactions as the mesh Inspector.

use std::collections::BTreeSet;
use std::path::Path;

use egui::Ui;
use myth::prelude::{Camera, Light, Transform, Vec3};
use myth_scene_io::{
    AssetDocument, BackgroundDocument, CameraDocument, LightDocument, LoadedScene,
    MaterialDocument, MeshDocument, NodeDocument, Result, SceneDocument, SceneIoError,
    TextureSlotDocument, ToneMappingDocumentMode, TransformDocument,
};

use crate::assets::materials::editor as material_editor;
use crate::assets::materials::editor::MaterialCommand;
use crate::assets::materials::editor::MaterialKind;
use crate::ui::display_name;

pub use crate::assets::materials::editor::rename_material;

pub const PREVIEW_SPHERE: &str = "material-preview-sphere";
pub const PREVIEW_CAMERA: &str = "material-preview-camera";

#[derive(Clone, Debug, Default)]
pub struct MaterialAssetsUiState {
    search: String,
    new_kind: MaterialKind,
    error: Option<String>,
    profiles: crate::assets::materials::sss_profiles::ProfileBrowserState,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MaterialUsage {
    pub mesh_nodes: Vec<String>,
    pub logic_references: Vec<String>,
}

impl MaterialUsage {
    #[must_use]
    pub fn total(&self) -> usize {
        self.mesh_nodes.len() + self.logic_references.len()
    }

    fn description(&self) -> String {
        self.mesh_nodes
            .iter()
            .map(|node| format!("Mesh: {node}"))
            .chain(
                self.logic_references
                    .iter()
                    .map(|reference| format!("SceneLogic: {reference}")),
            )
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

#[must_use]
pub fn material_name<'a>(document: &'a SceneDocument, id: &str) -> Option<&'a str> {
    match document.assets.get(id) {
        Some(AssetDocument::Material(material)) => material_editor::authored_name(material),
        _ => None,
    }
}

/// Count real scene bindings, including registered behavior references.
#[must_use]
pub fn material_usage(document: &SceneDocument, id: &str) -> MaterialUsage {
    MaterialUsage {
        mesh_nodes: document
            .nodes
            .iter()
            .filter_map(|node| {
                node.mesh
                    .as_ref()
                    .filter(|mesh| mesh.material == id)
                    .map(|_| node.id.clone())
            })
            .collect(),
        logic_references: document
            .behaviors
            .iter()
            .enumerate()
            .flat_map(|(index, behavior)| {
                behavior
                    .asset_refs
                    .iter()
                    .filter(move |(_, reference)| reference.asset == id)
                    .map(move |(name, _)| format!("{} #{index} / {name}", behavior.type_id))
            })
            .collect(),
    }
}

/// Delete only an unused material. Referenced textures remain scene assets, and
/// the complete validator guards references added by future scene components.
pub fn delete_material(document: &SceneDocument, id: &str) -> Result<SceneDocument> {
    if !matches!(document.assets.get(id), Some(AssetDocument::Material(_))) {
        return Err(invalid("the selected asset is not a material"));
    }
    let usage = material_usage(document, id);
    if usage.total() != 0 {
        return Err(invalid(format!(
            "Material '{id}' still has {} scene references:\n{}",
            usage.total(),
            usage.description()
        )));
    }
    let mut candidate = document.clone();
    candidate.assets.remove(id);
    candidate.validate()?;
    Ok(candidate)
}

fn kind_label(material: &MaterialDocument) -> &'static str {
    match material {
        MaterialDocument::Physical(_) => "PBR",
        MaterialDocument::Phong(_) => "Phong",
        MaterialDocument::Unlit(_) => "Unlit",
        MaterialDocument::Custom(_) => "Registered",
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => kind_label(material),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => "glTF",
    }
}

fn queue_document(
    state: &mut MaterialAssetsUiState,
    commands: &mut Vec<MaterialCommand>,
    result: Result<SceneDocument>,
    label: &str,
) {
    match result {
        Ok(document) => {
            state.error = None;
            commands.push(MaterialCommand::ReplaceDocument {
                label: label.into(),
                document: Box::new(document),
            });
        }
        Err(error) => state.error = Some(error.to_string()),
    }
}

fn queue_created(
    state: &mut MaterialAssetsUiState,
    commands: &mut Vec<MaterialCommand>,
    result: Result<(SceneDocument, String)>,
    label: &str,
) {
    match result {
        Ok((document, id)) => {
            queue_document(state, commands, Ok(document), label);
            commands.push(MaterialCommand::SelectAsset(id));
        }
        Err(error) => state.error = Some(error.to_string()),
    }
}

/// `editable` must be false during file operations or any unapplied panel draft.
/// Selection remains available so all resources share the existing Inspector.
pub fn draw(
    ui: &mut Ui,
    state: &mut MaterialAssetsUiState,
    document: &SceneDocument,
    selected_asset: Option<&str>,
    selected_node: Option<&str>,
    editable: bool,
) -> Vec<MaterialCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.strong("SCENE MATERIALS");
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text("Search name or asset ID")
                .desired_width(210.0),
        );
        ui.add_enabled_ui(editable, |ui| {
            egui::ComboBox::from_id_salt("create_scene_material_kind")
                .selected_text(state.new_kind.label())
                .show_ui(ui, |ui| {
                    for kind in [
                        MaterialKind::Physical,
                        MaterialKind::Phong,
                        MaterialKind::Unlit,
                    ] {
                        ui.selectable_value(&mut state.new_kind, kind, kind.label());
                    }
                });
            if ui.button("New material").clicked() {
                let result = material_editor::create_material(document, state.new_kind, None);
                queue_created(state, &mut commands, result, "Create scene material");
            }
        });
    });
    let selected_material = selected_asset
        .filter(|id| matches!(document.assets.get(*id), Some(AssetDocument::Material(_))));
    let mesh = selected_node.and_then(|id| {
        document
            .nodes
            .iter()
            .find(|node| node.id == id && node.mesh.is_some())
    });
    if let Some(id) = selected_material {
        let usage = material_usage(document, id);
        ui.horizontal_wrapped(|ui| {
            ui.add_enabled_ui(editable, |ui| {
                if ui
                    .add_enabled(
                        sphere_preview_unavailable(document, id).is_none(),
                        egui::Button::new("Open workbench"),
                    )
                    .on_disabled_hover_text(
                        sphere_preview_unavailable(document, id).unwrap_or_default(),
                    )
                    .on_hover_text("Edit and preview material drafts in an independent workbench")
                    .clicked()
                {
                    commands.push(MaterialCommand::PreviewMaterial(id.into()));
                }
                if ui.button("Duplicate").clicked() {
                    queue_created(
                        state,
                        &mut commands,
                        material_editor::duplicate_material(document, id, None),
                        "Duplicate scene material",
                    );
                }
                let already_assigned = mesh
                    .and_then(|node| node.mesh.as_ref())
                    .is_some_and(|mesh| mesh.material == id);
                if ui
                    .add_enabled(
                        mesh.is_some() && !already_assigned,
                        egui::Button::new("Apply to selected mesh"),
                    )
                    .on_hover_text(mesh.map_or_else(
                        || "Select a mesh in the hierarchy".into(),
                        |node| display_name::node_name(node.name.as_deref(), &node.id),
                    ))
                    .clicked()
                    && let Some(node) = mesh
                {
                    queue_document(
                        state,
                        &mut commands,
                        material_editor::assign_material(document, &node.id, id),
                        "Apply scene material to mesh",
                    );
                }
                if ui
                    .add_enabled(usage.total() == 0, egui::Button::new("Delete unused"))
                    .on_hover_text(if usage.total() == 0 {
                        "Remove this unused material; Undo restores it".into()
                    } else {
                        usage.description()
                    })
                    .clicked()
                {
                    queue_document(
                        state,
                        &mut commands,
                        delete_material(document, id),
                        "Delete unused material",
                    );
                }
            });
        });
    }
    ui.weak("Select a material to edit its properties or name in the Inspector. Apply changes updates every mesh using that asset.");
    if !editable {
        ui.weak("Finish pending edits or the current operation before managing materials.");
    }
    egui::CollapsingHeader::new("SSS profiles")
        .id_salt("scene_sss_profiles")
        .show(ui, |ui| {
            commands.extend(crate::assets::materials::sss_profiles::draw_browser(
                ui,
                &mut state.profiles,
                document,
                selected_asset,
                selected_node,
                editable,
            ));
        });
    let query = state.search.to_lowercase();
    let rows: Vec<_> = document
        .assets
        .iter()
        .filter_map(|(id, asset)| {
            let AssetDocument::Material(material) = asset else {
                return None;
            };
            let full = display_name::node_name(material_editor::authored_name(material), id);
            (query.is_empty() || full.to_lowercase().contains(&query))
                .then_some((id, material, full))
        })
        .collect();
    egui::ScrollArea::vertical()
        .id_salt("scene_material_assets")
        .show_rows(ui, 28.0, rows.len(), |ui, range| {
            for index in range {
                let (id, material, full) = &rows[index];
                let usage = material_usage(document, id);
                ui.push_id(id, |ui| {
                    ui.horizontal(|ui| {
                        let mut selection = selected_asset.map(str::to_owned);
                        if display_name::selectable_value(
                            ui,
                            &mut selection,
                            Some((*id).clone()),
                            id,
                            full,
                        )
                        .clicked()
                        {
                            commands.push(MaterialCommand::SelectAsset((*id).clone()));
                        }
                        ui.weak(kind_label(material));
                        ui.weak(format!("{} uses", usage.total()))
                            .on_hover_text(usage.description());
                    });
                });
            }
        });
    if rows.is_empty() {
        ui.weak("No matching scene materials.");
    }
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    commands
}

fn material_dependencies(material: &MaterialDocument, required: &mut BTreeSet<String>) {
    let slots: Option<&std::collections::BTreeMap<String, TextureSlotDocument>> = match material {
        MaterialDocument::Physical(value) => {
            required.extend(value.sss_profile.iter().cloned());
            Some(&value.data.textures)
        }
        MaterialDocument::Phong(value) => Some(&value.textures),
        MaterialDocument::Unlit(value) => Some(&value.textures),
        MaterialDocument::Gltf { overrides, .. } => {
            if let Some(overrides) = overrides {
                material_dependencies(overrides, required);
            }
            None
        }
        MaterialDocument::Custom(value) => {
            required.extend(value.texture_assets.iter().cloned());
            None
        }
    };
    if let Some(slots) = slots {
        required.extend(slots.values().filter_map(|slot| slot.asset.clone()));
    }
}

/// Some registered shaders require their authored geometry and have no sphere sample.
#[must_use]
pub fn sphere_preview_unavailable(
    document: &SceneDocument,
    material_id: &str,
) -> Option<&'static str> {
    let Some(AssetDocument::Material(material)) = document.assets.get(material_id) else {
        return None;
    };
    let material = match material {
        MaterialDocument::Gltf {
            overrides: Some(material),
            ..
        } => material.as_ref(),
        material => material,
    };
    if crate::demo_support::requires_emitter_geometry(material) {
        Some(
            "This material requires GPU light emitter geometry. Use Viewport preview to inspect it in the scene.",
        )
    } else {
        None
    }
}

fn preview_asset_id(document: &SceneDocument, name: &str) -> String {
    (0..=document.assets.len())
        .map(|index| format!("material-preview/{name}/{index}"))
        .find(|id| !document.assets.contains_key(id))
        .expect("a finite asset map leaves a free ID")
}

fn pose_towards(position: Vec3, target: Vec3) -> Result<TransformDocument> {
    let mut transform = Transform::new();
    transform.position = position;
    transform.look_at(target, Vec3::Y);
    TransformDocument::from_runtime(&transform)
}

/// Build a sample using the actual authored shader, texture slots and settings.
/// Only material dependencies and an optional scene environment are copied;
/// animation, logic, source-layout metadata and authored nodes are excluded.
pub fn preview_document(document: &SceneDocument, material_id: &str) -> Result<SceneDocument> {
    let Some(AssetDocument::Material(material)) = document.assets.get(material_id) else {
        return Err(invalid(
            "select a scene material before opening its preview",
        ));
    };
    preview_document_with_material(document, material_id, material)
}

/// Preview a draft without cloning or changing the author's scene. Only the
/// draft's dependency closure is copied into the isolated sample document.
pub fn preview_document_with_material(
    document: &SceneDocument,
    material_id: &str,
    material: &MaterialDocument,
) -> Result<SceneDocument> {
    preview_document_with_options(document, material_id, material, true)
}

pub fn preview_document_with_options(
    document: &SceneDocument,
    material_id: &str,
    material: &MaterialDocument,
    include_environment: bool,
) -> Result<SceneDocument> {
    if let Some(reason) = sphere_preview_unavailable(document, material_id) {
        return Err(invalid(reason));
    }
    let mut preview = SceneDocument::new();
    let mut required = BTreeSet::from([material_id.to_owned()]);
    material_dependencies(material, &mut required);
    if include_environment {
        required.extend(document.settings.environment.texture.iter().cloned());
    }
    for id in required {
        if id == material_id {
            preview
                .assets
                .insert(id, AssetDocument::Material(material.clone()));
            continue;
        }
        let asset = document
            .assets
            .get(&id)
            .ok_or_else(|| invalid(format!("material preview dependency '{id}' is missing")))?;
        preview.assets.insert(id, asset.clone());
    }
    let sphere_geometry = preview_asset_id(&preview, "sphere");
    preview.assets.insert(
        sphere_geometry.clone(),
        AssetDocument::Geometry(myth_scene_io::GeometryDocument::Sphere {
            radius: 1.0,
            width_segments: 96,
            height_segments: 64,
        }),
    );
    let floor_geometry = preview_asset_id(&preview, "floor");
    preview.assets.insert(
        floor_geometry.clone(),
        AssetDocument::Geometry(myth_scene_io::GeometryDocument::Plane { size: [20.0; 2] }),
    );
    let floor_material = preview_asset_id(&preview, "floor-material");
    preview.assets.insert(
        floor_material.clone(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.17, 0.19, 0.22, 1.0],
            0.75,
            0.0,
        )),
    );
    let mut sphere = NodeDocument::new(PREVIEW_SPHERE);
    sphere.name = Some("Material preview sphere".into());
    sphere.mesh = Some(MeshDocument::new(sphere_geometry, material_id));
    let mut floor = NodeDocument::new("material-preview-floor");
    floor.mesh = Some(MeshDocument::new(floor_geometry, floor_material));
    floor.transform.translation = [0.0, -1.03, 0.0];
    floor.transform.rotation = glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2).to_array();
    let mut camera = NodeDocument::new(PREVIEW_CAMERA);
    camera.camera = Some(CameraDocument::from_runtime(&Camera::new_perspective(
        38.0, 1.0, 0.05,
    ))?);
    camera.transform = pose_towards(Vec3::new(3.0, 1.55, 4.2), Vec3::new(0.0, -0.05, 0.0))?;
    preview.nodes.extend([sphere, floor, camera]);
    for (id, position, color, intensity, area) in [
        ("key", [-3.5, 4.5, 4.0], [1.0, 0.96, 0.9], 3.0, false),
        ("fill", [4.0, 1.8, 2.0], [0.75, 0.85, 1.0], 0.8, false),
        ("rim", [0.0, 3.0, -4.0], [1.0, 0.9, 0.8], 1.4, false),
        ("softbox", [-3.0, 2.5, 2.5], [1.0, 0.97, 0.93], 9.0, true),
    ] {
        let mut node = NodeDocument::new(format!("material-preview-light-{id}"));
        let color = Vec3::from_array(color);
        let light = if area {
            Light::new_rect_area(color, intensity, 3.0, 4.0, 15.0)
        } else {
            Light::new_directional(color, intensity)
        };
        node.light = Some(LightDocument::from_runtime(&light)?);
        node.transform = pose_towards(Vec3::from_array(position), Vec3::ZERO)?;
        preview.nodes.push(node);
    }
    preview.roots = preview.nodes.iter().map(|node| node.id.clone()).collect();
    preview.active_camera = Some(PREVIEW_CAMERA.into());
    if include_environment {
        preview
            .settings
            .environment
            .texture
            .clone_from(&document.settings.environment.texture);
    }
    preview.settings.environment.rotation = document.settings.environment.rotation;
    preview.settings.environment.intensity = 1.0;
    preview.settings.environment.ambient = [0.04; 3];
    preview.settings.background = BackgroundDocument::Gradient {
        top: [0.12, 0.14, 0.18, 1.0],
        bottom: [0.04, 0.05, 0.07, 1.0],
    };
    preview.settings.background_uniforms.color_top = [0.12, 0.14, 0.18, 1.0];
    preview.settings.background_uniforms.color_bottom = [0.04, 0.05, 0.07, 1.0];
    preview.settings.tone_mapping.mode = ToneMappingDocumentMode::AgxNone;
    preview.settings.tone_mapping.exposure = 1.0;
    preview.settings.ssao.enabled = true;
    preview.settings.ssss_enabled = document.settings.ssss_enabled;
    preview.validate()?;
    Ok(preview)
}

/// Realize the sample into independent scene/resource storage for engine render.
/// The caller installs this only in its preview slot after successful loading.
pub async fn instantiate_preview(
    document: &SceneDocument,
    material_id: &str,
    base: &Path,
) -> Result<LoadedScene> {
    let preview = preview_document(document, material_id)?;
    crate::scene::workflow::instantiate_document(&preview, base).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::{
        BehaviorAssetKind, BehaviorAssetReference, BehaviorDocument, TextureDocument,
    };

    struct TestDirectory(std::path::PathBuf);

    impl TestDirectory {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "myth-editor-material-assets-test-{}",
                uuid::Uuid::new_v4()
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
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
                    .starts_with("myth-editor-material-assets-test-")
            );
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn scene() -> SceneDocument {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "shared".into(),
            AssetDocument::Material(MaterialDocument::physical(
                [0.22, 0.46, 0.8, 1.0],
                0.23,
                0.7,
            )),
        );
        document.assets.insert(
            "geometry".into(),
            AssetDocument::Geometry(myth_scene_io::GeometryDocument::Box { size: [1.0; 3] }),
        );
        for id in ["first", "second"] {
            let mut node = NodeDocument::new(id);
            node.mesh = Some(MeshDocument::new("geometry", "shared"));
            document.nodes.push(node);
            document.roots.push(id.into());
        }
        document
    }

    #[test]
    fn names_are_display_metadata_and_duplicate_binding_is_independent() {
        let original = scene();
        let name = "材质_很长的中文名称_🦀_polished_blue_material_with_complete_authoring_name";
        let renamed = rename_material(&original, "shared", name).unwrap();
        assert_eq!(material_name(&renamed, "shared"), Some(name));
        assert_eq!(renamed.nodes, original.nodes);
        assert_eq!(
            renamed.assets.keys().collect::<Vec<_>>(),
            original.assets.keys().collect::<Vec<_>>()
        );
        assert!(material_name(&original, "shared").is_none());
        let (copied, id) = material_editor::duplicate_material(&renamed, "shared", None).unwrap();
        let assigned = material_editor::assign_material(&copied, "first", &id).unwrap();
        assert_eq!(
            material_usage(&assigned, "shared").mesh_nodes,
            vec!["second"]
        );
        assert_eq!(material_usage(&assigned, &id).mesh_nodes, vec!["first"]);
        assert_eq!(assigned.assets[&id], renamed.assets["shared"]);
        assert_eq!(
            SceneDocument::from_json(&assigned.to_json().unwrap()).unwrap(),
            assigned
        );
        assert!(rename_material(&original, "missing", name).is_err());
        assert!(rename_material(&original, "geometry", name).is_err());
    }

    #[test]
    fn deletion_protects_mesh_and_logic_references_and_retains_textures() {
        let mut document = scene();
        assert_eq!(material_usage(&document, "shared").total(), 2);
        assert!(delete_material(&document, "shared").is_err());
        document.nodes.clear();
        document.roots.clear();
        document.behaviors.push(BehaviorDocument {
            id: "material_assets-behavior-1".into(),
            owner: myth_scene_io::BehaviorOwner::default(),
            enabled: true,
            phase: myth_scene_io::BehaviorPhase::default(),
            type_id: "test.material-consumer".into(),
            version: 1,
            params: serde_json::json!({}),
            state: None,
            node_refs: std::collections::BTreeMap::default(),
            asset_refs: [(
                "surface".into(),
                BehaviorAssetReference {
                    asset: "shared".into(),
                    kind: BehaviorAssetKind::Material,
                },
            )]
            .into(),
        });
        assert_eq!(material_usage(&document, "shared").total(), 1);
        assert!(delete_material(&document, "shared").is_err());
        document.behaviors.clear();
        document.assets.insert(
            "shared_texture".into(),
            AssetDocument::Texture(TextureDocument::Checkerboard {
                size: 8,
                squares: 2,
            }),
        );
        let document =
            material_editor::assign_texture(&document, "shared", "map", Some("shared_texture"))
                .unwrap();
        let removed = delete_material(&document, "shared").unwrap();
        assert!(!removed.assets.contains_key("shared"));
        assert_eq!(
            removed.assets["shared_texture"],
            document.assets["shared_texture"]
        );
        assert!(document.assets.contains_key("shared"));
    }

    #[test]
    fn gltf_rename_duplicate_and_preview_preserve_original_source_and_overrides() {
        let mut document = scene();
        let AssetDocument::Material(original) = document.assets.remove("shared").unwrap() else {
            panic!("material")
        };
        document.assets.insert(
            "shared".into(),
            AssetDocument::Material(MaterialDocument::Gltf {
                uri: "models/original.glb".into(),
                node_index: 7,
                overrides: Some(Box::new(original)),
            }),
        );
        let document = rename_material(&document, "shared", "Blue imported enamel").unwrap();
        let (duplicate, id) =
            material_editor::duplicate_material(&document, "shared", None).unwrap();
        let preview = preview_document(&duplicate, &id).unwrap();
        assert_eq!(preview.assets[&id], duplicate.assets[&id]);
        let AssetDocument::Material(MaterialDocument::Gltf {
            uri,
            node_index,
            overrides: Some(overrides),
        }) = &preview.assets[&id]
        else {
            panic!("retained source")
        };
        assert_eq!(uri, "models/original.glb");
        assert_eq!(*node_index, 7);
        assert_eq!(
            material_editor::authored_name(overrides),
            Some("Blue imported enamel")
        );
        assert_eq!(duplicate.assets["shared"], document.assets["shared"]);
    }

    #[test]
    fn preview_contains_only_required_assets_and_fresh_studio_nodes() {
        let mut document = scene();
        document.assets.insert(
            "texture".into(),
            AssetDocument::Texture(TextureDocument::Checkerboard {
                size: 8,
                squares: 2,
            }),
        );
        document.assets.insert(
            "unrelated_missing".into(),
            AssetDocument::Texture(TextureDocument::Image {
                uri: "does-not-exist.png".into(),
                color_space: myth_scene_io::TextureColorSpace::Srgb,
                mipmaps: false,
            }),
        );
        document.editor_metadata.insert(
            "unrelated-import".into(),
            serde_json::json!({ "not": "preview behavior" }),
        );
        let document =
            material_editor::assign_texture(&document, "shared", "map", Some("texture")).unwrap();
        let original = document.clone();
        let preview = preview_document(&document, "shared").unwrap();
        assert_eq!(document, original);
        assert_eq!(preview.assets["shared"], document.assets["shared"]);
        assert!(preview.assets.contains_key("texture"));
        assert!(!preview.assets.contains_key("unrelated_missing"));
        assert!(!preview.assets.contains_key("geometry"));
        assert!(preview.animation.clips.is_empty());
        assert!(preview.animation.players.is_empty());
        assert!(preview.behaviors.is_empty());
        assert!(preview.editor_metadata.is_empty());
        assert!(preview.world_markers.is_empty());
        assert_eq!(preview.active_camera.as_deref(), Some(PREVIEW_CAMERA));
        assert!(
            preview
                .nodes
                .iter()
                .find(|node| node.id == PREVIEW_CAMERA)
                .unwrap()
                .camera
                .is_some()
        );
        assert_eq!(
            preview
                .nodes
                .iter()
                .find(|node| node.id == PREVIEW_SPHERE)
                .unwrap()
                .mesh
                .as_ref()
                .unwrap()
                .material,
            "shared"
        );
        assert!(
            preview
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count()
                >= 3
        );
        assert!(preview_document(&document, "geometry").is_err());
    }

    #[test]
    fn idle_asset_browser_preserves_long_names_and_emits_no_transaction() {
        let mut document = scene();
        let name = "相同前缀的完整材质名称_012345678901234567890123456789_末尾A";
        document = rename_material(&document, "shared", name).unwrap();
        let (document, _) = material_editor::duplicate_material(&document, "shared", None).unwrap();
        let original = document.clone();
        let mut state = MaterialAssetsUiState::default();
        let context = egui::Context::default();
        for _ in 0..3 {
            let _ = context.run_ui(egui::RawInput::default(), |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    assert!(
                        draw(
                            ui,
                            &mut state,
                            &document,
                            Some("shared"),
                            Some("first"),
                            true
                        )
                        .is_empty()
                    );
                });
            });
        }
        assert_eq!(document, original);
        assert_eq!(material_name(&document, "shared"), Some(name));
    }

    #[tokio::test]
    async fn preview_instantiates_real_geometry_and_material_without_mutating_authoring() {
        let document = scene();
        let original = document.clone();
        let authoring =
            crate::scene::workflow::instantiate_document(&document, &std::env::temp_dir())
                .await
                .unwrap();
        let mut preview = instantiate_preview(&document, "shared", &std::env::temp_dir())
            .await
            .unwrap();
        assert_ne!(authoring.scene.id(), preview.scene.id());
        let sphere = preview
            .scene
            .mesh(preview.node(PREVIEW_SPHERE).unwrap())
            .unwrap();
        assert_eq!(sphere.material, preview.bindings.assets.materials["shared"]);
        let material = preview.assets.materials.get(sphere.material).unwrap();
        let myth::resources::MaterialType::Physical(value) = &material.data else {
            panic!("physical material")
        };
        assert_eq!(
            value.uniforms().color.to_array().map(f32::to_bits),
            [0.22, 0.46, 0.8, 1.0].map(f32::to_bits)
        );
        drop(material);
        preview
            .scene
            .edit_node_transform(preview.node(PREVIEW_SPHERE).unwrap(), |pose| {
                pose.position = Vec3::new(10.0, 0.0, 0.0);
            });
        assert_eq!(document, original);
        assert!(authoring.node(PREVIEW_SPHERE).is_none());
    }

    #[tokio::test]
    async fn asset_creation_rename_assignment_undo_and_save_as_preserve_shared_resources() {
        let directory = TestDirectory::new();
        let texture_file = directory.0.join("surface.png");
        image::RgbaImage::from_pixel(2, 2, image::Rgba([64, 128, 200, 255]))
            .save(&texture_file)
            .unwrap();
        let texture_before = std::fs::read(&texture_file).unwrap();
        let mut original = scene();
        original.assets.insert(
            "image".into(),
            AssetDocument::Texture(TextureDocument::Image {
                uri: "surface.png".into(),
                color_space: myth_scene_io::TextureColorSpace::Srgb,
                mipmaps: false,
            }),
        );
        original =
            material_editor::assign_texture(&original, "shared", "map", Some("image")).unwrap();
        let mut session = crate::scene::session::EditorSession::from_document(
            original.clone(),
            directory.0.clone(),
            None,
        )
        .unwrap();
        let (candidate, unbound) =
            material_editor::create_material(&original, MaterialKind::Unlit, None).unwrap();
        let (candidate, independent) =
            material_editor::duplicate_material(&candidate, "shared", Some("first")).unwrap();
        let candidate =
            rename_material(&candidate, &independent, "Independent blue enamel").unwrap();
        session
            .apply_document("Create and apply scene materials", candidate)
            .unwrap();
        assert!(session.undo());
        assert_eq!(session.document, original);
        assert!(session.redo());
        assert_eq!(material_usage(&session.document, &unbound).total(), 0);
        let (session, _) = crate::scene::workflow::save(session, directory.0.join("first.json"))
            .await
            .unwrap();
        let destination = directory.0.join("other");
        std::fs::create_dir(&destination).unwrap();
        let second_file = destination.join("second.json");
        let (mut session, _) = crate::scene::workflow::save(session, second_file.clone())
            .await
            .unwrap();
        let (opened, _) = crate::scene::workflow::open(second_file).await.unwrap();
        assert_eq!(
            material_name(&opened.document, &independent),
            Some("Independent blue enamel")
        );
        assert_eq!(
            material_usage(&opened.document, "shared").mesh_nodes,
            vec!["second"]
        );
        assert_eq!(
            material_usage(&opened.document, &independent).mesh_nodes,
            vec!["first"]
        );
        assert!(opened.document.assets.contains_key(&unbound));
        let AssetDocument::Texture(TextureDocument::Image { uri, .. }) =
            &opened.document.assets["image"]
        else {
            panic!("shared source image")
        };
        assert_eq!(
            std::fs::canonicalize(destination.join(uri)).unwrap(),
            std::fs::canonicalize(&texture_file).unwrap()
        );
        assert_eq!(std::fs::read(texture_file).unwrap(), texture_before);
        assert!(
            session.undo(),
            "Save As preserves the resource-management transaction"
        );
        assert_eq!(material_usage(&session.document, "shared").total(), 2);
        assert!(!session.document.assets.contains_key(&independent));
        crate::scene::workflow::instantiate_document(&session.document, &session.asset_base)
            .await
            .unwrap();
    }
}
