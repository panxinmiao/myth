//! Portable SSS profile assets. Registry slots are allocated by scene IO rather
//! than authored as GPU IDs; display names live in editor metadata.

use std::collections::BTreeMap;

use egui::Ui;
use myth::resources::PhysicalFeatures;
use myth_scene_io::{
    AssetDocument, MaterialDocument, Result, SceneDocument, SceneIoError, SssProfileDocument,
};

use crate::ui::display_name;
use crate::assets::materials::editor::MaterialCommand;

const NAMES_KEY: &str = "myth.editor.sss-profile-names.v1";

#[derive(Clone, Debug, Default)]
pub struct ProfileBrowserState {
    search: String,
    error: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct ProfileInspectorState {
    drafts: BTreeMap<String, ProfileDraft>,
    error: Option<String>,
}

#[derive(Clone, Debug)]
struct ProfileDraft {
    source: SssProfileDocument,
    edited: SssProfileDocument,
    source_name: String,
    name: String,
}

impl ProfileInspectorState {
    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.drafts
            .values()
            .any(|draft| draft.source != draft.edited || draft.source_name != draft.name)
    }

    /// Document installation, Undo and deletion reconcile even hidden drafts.
    pub fn reconcile(&mut self, document: &SceneDocument) {
        self.drafts.retain(|id, draft| {
            let Some(AssetDocument::SssProfile(source)) = document.assets.get(id) else {
                return false;
            };
            let name = profile_name(document, id).unwrap_or_default();
            if source != &draft.source || name != draft.source_name {
                draft.source = source.clone();
                draft.edited = source.clone();
                draft.source_name = name.into();
                draft.name = name.into();
            }
            true
        });
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileUsage {
    pub materials: Vec<String>,
    pub logic_references: Vec<String>,
}

impl ProfileUsage {
    #[must_use]
    pub fn total(&self) -> usize {
        self.materials.len() + self.logic_references.len()
    }

    fn description(&self) -> String {
        self.materials
            .iter()
            .map(|id| format!("Material: {id}"))
            .chain(
                self.logic_references
                    .iter()
                    .map(|id| format!("SceneLogic: {id}")),
            )
            .collect::<Vec<_>>()
            .join("\n")
    }
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

#[must_use]
pub fn profile_name<'a>(document: &'a SceneDocument, id: &str) -> Option<&'a str> {
    document.editor_metadata.get(NAMES_KEY)?.get(id)?.as_str()
}

#[must_use]
pub fn profile_label(document: &SceneDocument, id: &str) -> String {
    display_name::node_name(profile_name(document, id), id)
}

fn set_name(document: &mut SceneDocument, id: &str, name: &str) -> Result<()> {
    let value = document
        .editor_metadata
        .entry(NAMES_KEY.into())
        .or_insert_with(|| serde_json::json!({}));
    let names = value.as_object_mut().ok_or_else(|| {
        invalid("SSS profile name metadata must be an object; existing metadata was preserved")
    })?;
    if name.is_empty() {
        names.remove(id);
    } else {
        names.insert(id.into(), serde_json::Value::String(name.into()));
    }
    if names.is_empty() {
        document.editor_metadata.remove(NAMES_KEY);
    }
    Ok(())
}

fn profile<'a>(document: &'a SceneDocument, id: &str) -> Result<&'a SssProfileDocument> {
    match document.assets.get(id) {
        Some(AssetDocument::SssProfile(value)) => Ok(value),
        _ => Err(invalid("the selected asset is not an SSS profile")),
    }
}

fn next_id(document: &SceneDocument) -> Result<String> {
    if document
        .assets
        .values()
        .filter(|asset| matches!(asset, AssetDocument::SssProfile(_)))
        .count()
        >= 255
    {
        return Err(invalid("a scene can contain at most 255 SSS profiles"));
    }
    Ok((1..=document.assets.len().saturating_add(1))
        .map(|index| format!("sss-profile/{index}"))
        .find(|id| !document.assets.contains_key(id))
        .expect("the document cannot occupy every candidate asset ID"))
}

/// Skin scattering parameters used by the portrait showcase.
#[must_use]
pub fn portrait_skin() -> SssProfileDocument {
    SssProfileDocument::from_runtime(showcase::portrait::skin_profile().to_gpu_data())
        .expect("valid shared portrait skin preset")
}

pub fn create_profile(
    document: &SceneDocument,
    name: &str,
    value: SssProfileDocument,
) -> Result<(SceneDocument, String)> {
    value.validate()?;
    let id = next_id(document)?;
    let mut candidate = document.clone();
    candidate
        .assets
        .insert(id.clone(), AssetDocument::SssProfile(value));
    set_name(&mut candidate, &id, name)?;
    candidate.validate()?;
    Ok((candidate, id))
}

pub fn duplicate_profile(document: &SceneDocument, id: &str) -> Result<(SceneDocument, String)> {
    let name = format!("{} copy", profile_name(document, id).unwrap_or(id));
    create_profile(document, &name, profile(document, id)?.clone())
}

/// Rename a display label without changing the asset ID or its bindings.
pub fn rename_profile(document: &SceneDocument, id: &str, name: &str) -> Result<SceneDocument> {
    edit_profile(document, id, name, profile(document, id)?.clone())
}

pub fn edit_profile(
    document: &SceneDocument,
    id: &str,
    name: &str,
    value: SssProfileDocument,
) -> Result<SceneDocument> {
    profile(document, id)?;
    value.validate()?;
    let mut candidate = document.clone();
    candidate
        .assets
        .insert(id.into(), AssetDocument::SssProfile(value));
    set_name(&mut candidate, id, name)?;
    candidate.validate()?;
    Ok(candidate)
}

fn uses_profile(material: &MaterialDocument, id: &str) -> bool {
    match material {
        MaterialDocument::Physical(value) => value.sss_profile.as_deref() == Some(id),
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => uses_profile(value, id),
        _ => false,
    }
}

/// Disabled SSS features and unused materials still retain authored references.
#[must_use]
pub fn profile_usage(document: &SceneDocument, id: &str) -> ProfileUsage {
    ProfileUsage {
        materials: document
            .assets
            .iter()
            .filter_map(|(asset_id, asset)| match asset {
                AssetDocument::Material(material) if uses_profile(material, id) => {
                    Some(asset_id.clone())
                }
                _ => None,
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

pub fn delete_profile(document: &SceneDocument, id: &str) -> Result<SceneDocument> {
    profile(document, id)?;
    let usage = profile_usage(document, id);
    if usage.total() != 0 {
        return Err(invalid(format!(
            "SSS profile '{id}' still has {} references:\n{}",
            usage.total(),
            usage.description()
        )));
    }
    let mut candidate = document.clone();
    candidate.assets.remove(id);
    set_name(&mut candidate, id, "")?;
    candidate.validate()?;
    Ok(candidate)
}

fn physical_mut(
    material: &mut MaterialDocument,
) -> Result<&mut myth_scene_io::PhysicalMaterialDocument> {
    match material {
        MaterialDocument::Physical(value) => Ok(value),
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => physical_mut(value),
        _ => Err(invalid(
            "SSS profiles require an editable Physical / PBR material",
        )),
    }
}

/// Bind a profile and enable the material's SSS feature. Clearing a binding also
/// disables that feature; unrelated PBR flags and source wrappers are preserved.
pub fn bind_material(
    document: &SceneDocument,
    material_id: &str,
    profile_id: Option<&str>,
) -> Result<SceneDocument> {
    if let Some(id) = profile_id {
        profile(document, id)?;
    }
    let mut candidate = document.clone();
    let Some(AssetDocument::Material(material)) = candidate.assets.get_mut(material_id) else {
        return Err(invalid("the selected asset is not a material"));
    };
    let material = physical_mut(material)?;
    material.sss_profile = profile_id.map(str::to_owned);
    if profile_id.is_some() {
        material.features |= PhysicalFeatures::SSS.bits();
    } else {
        material.features &= !PhysicalFeatures::SSS.bits();
    }
    candidate.validate()?;
    Ok(candidate)
}

fn queue_result(
    error: &mut Option<String>,
    commands: &mut Vec<MaterialCommand>,
    result: Result<SceneDocument>,
    label: &str,
) {
    match result {
        Ok(document) => {
            *error = None;
            commands.push(MaterialCommand::ReplaceDocument {
                label: label.into(),
                document: Box::new(document),
            });
        }
        Err(value) => *error = Some(value.to_string()),
    }
}

fn queue_created(
    state: &mut ProfileBrowserState,
    commands: &mut Vec<MaterialCommand>,
    result: Result<(SceneDocument, String)>,
    label: &str,
) {
    match result {
        Ok((document, id)) => {
            queue_result(&mut state.error, commands, Ok(document), label);
            commands.push(MaterialCommand::SelectAsset(id));
        }
        Err(value) => state.error = Some(value.to_string()),
    }
}

/// Asset lifecycle operations use the same document transactions as materials.
pub fn draw_browser(
    ui: &mut Ui,
    state: &mut ProfileBrowserState,
    document: &SceneDocument,
    selected_asset: Option<&str>,
    selected_node: Option<&str>,
    editable: bool,
) -> Vec<MaterialCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .hint_text("Search SSS profiles")
                .desired_width(190.0),
        );
        ui.add_enabled_ui(editable, |ui| {
            if ui.button("New SSS profile").clicked() {
                queue_created(
                    state,
                    &mut commands,
                    create_profile(
                        document,
                        "SSS profile",
                        SssProfileDocument {
                            scatter_color: [1.0; 3],
                            scatter_radius: 0.1,
                        },
                    ),
                    "Create SSS profile",
                );
            }
            if ui.button("Portrait skin preset").clicked() {
                queue_created(
                    state,
                    &mut commands,
                    create_profile(document, "Portrait skin", portrait_skin()),
                    "Create portrait skin SSS profile",
                );
            }
        });
    });
    if let Some(id) = selected_asset
        .filter(|id| matches!(document.assets.get(*id), Some(AssetDocument::SssProfile(_))))
    {
        let usage = profile_usage(document, id);
        let material = selected_node
            .and_then(|id| document.nodes.iter().find(|node| node.id == id))
            .and_then(|node| node.mesh.as_ref())
            .map(|mesh| mesh.material.as_str());
        let can_bind = material.and_then(|id| document.assets.get(id)).is_some_and(
            |asset| matches!(asset, AssetDocument::Material(value) if is_physical(value)),
        );
        ui.add_enabled_ui(editable, |ui| {
            ui.horizontal_wrapped(|ui| {
                if ui.button("Duplicate SSS profile").clicked() {
                    queue_created(state, &mut commands, duplicate_profile(document, id), "Duplicate SSS profile");
                }
                if ui.add_enabled(usage.total() == 0, egui::Button::new("Delete unused SSS profile"))
                    .on_hover_text(if usage.total() == 0 { "Remove the unused profile asset".into() } else { usage.description() }).clicked() {
                    queue_result(&mut state.error, &mut commands, delete_profile(document, id), "Delete unused SSS profile");
                }
                if ui.add_enabled(can_bind, egui::Button::new("Bind to selected mesh material"))
                    .on_hover_text("Enables SSS on the shared PBR material. All meshes using that material share this profile.").clicked()
                    && let Some(material) = material {
                    queue_result(&mut state.error, &mut commands, bind_material(document, material, Some(id)), "Bind material SSS profile");
                }
            });
        });
    }
    let query = state.search.to_lowercase();
    egui::ScrollArea::vertical()
        .id_salt("sss_profile_assets")
        .max_height(112.0)
        .show(ui, |ui| {
            for (id, asset) in &document.assets {
                if !matches!(asset, AssetDocument::SssProfile(_)) {
                    continue;
                }
                let label = profile_label(document, id);
                if !query.is_empty() && !label.to_lowercase().contains(&query) {
                    continue;
                }
                ui.push_id(id, |ui| {
                    ui.horizontal(|ui| {
                        let mut selected = selected_asset.map(str::to_owned);
                        if display_name::selectable_value(
                            ui,
                            &mut selected,
                            Some(id.clone()),
                            id,
                            &label,
                        )
                        .clicked()
                        {
                            commands.push(MaterialCommand::SelectAsset(id.clone()));
                        }
                        let usage = profile_usage(document, id);
                        ui.weak(format!("{} uses", usage.total()))
                            .on_hover_text(usage.description());
                    });
                });
            }
        });
    ui.weak("Select a profile to edit its name, scatter color and radius in the Inspector.");
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    commands
}

fn is_physical(material: &MaterialDocument) -> bool {
    match material {
        MaterialDocument::Physical(_) => true,
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => is_physical(value),
        _ => false,
    }
}

/// Explicit Apply/Revert, shared with the material Inspector's pending-edit
/// guard. Viewing a profile never normalizes HDR colors or large radii.
pub fn draw_inspector(
    ui: &mut Ui,
    state: &mut ProfileInspectorState,
    document: &SceneDocument,
    id: &str,
    editable: bool,
) -> Vec<MaterialCommand> {
    state.reconcile(document);
    let mut commands = Vec::new();
    let Ok(source) = profile(document, id) else {
        return commands;
    };
    let name = profile_name(document, id).unwrap_or_default();
    let draft = state
        .drafts
        .entry(id.into())
        .or_insert_with(|| ProfileDraft {
            source: source.clone(),
            edited: source.clone(),
            source_name: name.into(),
            name: name.into(),
        });
    ui.strong("SSS profile");
    display_name::label(ui, id);
    let usage = profile_usage(document, id);
    ui.weak(format!(
        "{} material / SceneLogic references",
        usage.total()
    ))
    .on_hover_text(usage.description());
    ui.weak("Shared scattering profile; registry slots are rebuilt when the scene loads.");
    if !document.settings.ssss_enabled {
        ui.colored_label(
            egui::Color32::LIGHT_YELLOW,
            "Scene SSSS is disabled. Enable it in Render to preview scattering.",
        );
    }
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal(|ui| {
            ui.label("Name");
            ui.text_edit_singleline(&mut draft.name);
        });
        ui.horizontal(|ui| {
            ui.label("Scatter color (linear RGB)");
            for component in &mut draft.edited.scatter_color {
                ui.add(
                    egui::DragValue::new(component)
                        .speed(0.01)
                        .range(0.0..=f32::MAX),
                );
            }
        });
        ui.horizontal(|ui| {
            ui.label("Scatter radius");
            ui.add(
                egui::DragValue::new(&mut draft.edited.scatter_radius)
                    .speed(0.01)
                    .range(0.0..=f32::MAX),
            );
        });
        if ui.button("Use portrait skin values").clicked() {
            draft.edited = portrait_skin();
        }
        let changed = draft.source != draft.edited || draft.source_name != draft.name;
        ui.horizontal(|ui| {
            if ui
                .add_enabled(changed, egui::Button::new("Apply changes"))
                .clicked()
            {
                queue_result(
                    &mut state.error,
                    &mut commands,
                    edit_profile(document, id, &draft.name, draft.edited.clone()),
                    "Edit SSS profile",
                );
            }
            if ui
                .add_enabled(changed, egui::Button::new("Revert draft"))
                .clicked()
            {
                draft.edited = draft.source.clone();
                draft.name.clone_from(&draft.source_name);
            }
        });
        if changed {
            ui.colored_label(
                egui::Color32::LIGHT_YELLOW,
                "Draft changes are not saved until Apply.",
            );
        }
    });
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    commands
}
