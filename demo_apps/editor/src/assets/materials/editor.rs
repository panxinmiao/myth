//! Document-only material and texture authoring. Runtime reconstruction and I/O
//! are owned by the application, after the egui pass has returned its commands.

use std::collections::BTreeMap;

use egui::Ui;
use myth::resources::PhysicalFeatures;
use myth_scene_io::{
    AssetDocument, MaterialAlphaMode, MaterialData, MaterialDocument, MaterialSettingsDocument,
    MaterialSide, PhongMaterialDocument, PhysicalMaterialDocument, Result, SceneDocument,
    SceneIoError, TextureColorSpace, TextureDocument,
};

use crate::ui::display_name;

const UNLIT_SLOTS: &[&str] = &["map"];
const PHONG_SLOTS: &[&str] = &["map", "normal_map", "specular_map", "emissive_map"];
const PHYSICAL_SLOTS: &[&str] = &[
    "map",
    "normal_map",
    "roughness_map",
    "metalness_map",
    "emissive_map",
    "ao_map",
    "specular_map",
    "specular_intensity_map",
    "clearcoat_map",
    "clearcoat_roughness_map",
    "clearcoat_normal_map",
    "sheen_color_map",
    "sheen_roughness_map",
    "iridescence_map",
    "iridescence_thickness_map",
    "anisotropy_map",
    "transmission_map",
    "thickness_map",
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaterialKind {
    #[default]
    Physical,
    Phong,
    Unlit,
}

impl MaterialKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Physical => "Physical / PBR",
            Self::Phong => "Phong",
            Self::Unlit => "Unlit",
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct MaterialUiState {
    new_kind: MaterialKind,
    error: Option<String>,
    drafts: BTreeMap<String, AssetDraft>,
    profiles: crate::assets::materials::sss_profiles::ProfileInspectorState,
}

#[derive(Clone, Debug)]
struct AssetDraft {
    source: AssetDocument,
    edited: AssetDocument,
}

impl MaterialUiState {
    #[must_use]
    pub fn asset_has_draft(&self, id: &str) -> bool {
        self.drafts
            .get(id)
            .is_some_and(|draft| draft.source != draft.edited)
    }
    /// Read the current draft for an isolated preview; this never applies it.
    pub fn preview_document(
        &self,
        document: &SceneDocument,
        id: &str,
        include_environment: bool,
    ) -> Result<SceneDocument> {
        let source = document
            .assets
            .get(id)
            .ok_or_else(|| invalid("Material no longer exists"))?;
        let asset = self
            .drafts
            .get(id)
            .filter(|draft| &draft.source == source)
            .map_or(source, |draft| &draft.edited);
        let AssetDocument::Material(material) = asset else {
            return Err(invalid("Select a material to preview"));
        };
        crate::assets::materials::library::preview_document_with_options(
            document,
            id,
            material,
            include_environment,
        )
    }

    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.drafts
            .values()
            .any(|draft| draft.source != draft.edited)
            || self.profiles.has_pending_changes()
    }

    /// Reconcile every cached draft after a document is installed, including
    /// drafts whose Inspector is currently hidden. Unrelated drafts survive.
    pub fn reconcile(&mut self, document: &SceneDocument) {
        self.profiles.reconcile(document);
        self.drafts.retain(|id, draft| {
            let Some(source) = document.assets.get(id) else {
                return false;
            };
            if &draft.source != source {
                draft.source = source.clone();
                draft.edited = source.clone();
            }
            true
        });
    }
}

#[derive(Debug)]
pub enum MaterialCommand {
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    SelectAsset(String),
    /// Render an isolated material sample without replacing authoring state.
    PreviewMaterial(String),
    ImportTexture {
        hdr: bool,
    },
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

fn next_asset_id(document: &SceneDocument, prefix: &str) -> String {
    // Among N + 1 distinct candidates, a map containing N assets must leave at
    // least one unused. Bound the search by the document rather than infinity.
    (1..=document.assets.len().saturating_add(1))
        .map(|index| format!("{prefix}/{index}"))
        .find(|id| !document.assets.contains_key(id))
        .expect("the finite document cannot occupy every asset ID")
}

/// Create an independent material, optionally assigning it to one mesh instance.
pub fn create_material(
    document: &SceneDocument,
    kind: MaterialKind,
    bind_node: Option<&str>,
) -> Result<(SceneDocument, String)> {
    let mut candidate = document.clone();
    let id = next_asset_id(document, "material");
    let mut material = match kind {
        MaterialKind::Physical => MaterialDocument::physical([0.8, 0.8, 0.8, 1.0], 0.5, 0.0),
        MaterialKind::Phong => MaterialDocument::Phong(PhongMaterialDocument::default()),
        MaterialKind::Unlit => MaterialDocument::unlit([0.8, 0.8, 0.8, 1.0]),
    };
    set_name(&mut material, format!("{} material", kind.label()));
    candidate
        .assets
        .insert(id.clone(), AssetDocument::Material(material));
    if let Some(node) = bind_node {
        assign_in_place(&mut candidate, node, &id)?;
    }
    candidate.validate()?;
    Ok((candidate, id))
}

fn set_name(material: &mut MaterialDocument, name: String) {
    match material {
        MaterialDocument::Physical(value) => value.data.name = Some(name),
        MaterialDocument::Phong(value) => value.name = Some(name),
        MaterialDocument::Unlit(value) => value.name = Some(name),
        MaterialDocument::Custom(value) => value.name = Some(name),
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => set_name(value, name),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => {}
    }
}

/// Authored display names never replace the stable scene asset ID.
#[must_use]
pub fn authored_name(material: &MaterialDocument) -> Option<&str> {
    match material {
        MaterialDocument::Physical(value) => value.data.name.as_deref(),
        MaterialDocument::Phong(value) => value.name.as_deref(),
        MaterialDocument::Unlit(value) => value.name.as_deref(),
        MaterialDocument::Custom(value) => value.name.as_deref(),
        MaterialDocument::Gltf { overrides, .. } => overrides.as_deref().and_then(authored_name),
    }
}

/// Rename one shared scene asset while retaining its ID, bindings and source.
pub fn rename_material(document: &SceneDocument, id: &str, name: &str) -> Result<SceneDocument> {
    let mut candidate = document.clone();
    let Some(AssetDocument::Material(material)) = candidate.assets.get_mut(id) else {
        return Err(invalid("the selected asset is not a material"));
    };
    let name = (!name.is_empty()).then(|| name.to_owned());
    match effective_material_mut(material)? {
        MaterialDocument::Physical(value) => value.data.name = name,
        MaterialDocument::Phong(value) => value.name = name,
        MaterialDocument::Unlit(value) => value.name = name,
        MaterialDocument::Custom(value) => value.name = name,
        MaterialDocument::Gltf { .. } => {
            return Err(invalid("nested glTF materials cannot be renamed"));
        }
    }
    candidate.validate()?;
    Ok(candidate)
}

fn assign_in_place(document: &mut SceneDocument, node: &str, asset: &str) -> Result<()> {
    if !matches!(document.assets.get(asset), Some(AssetDocument::Material(_))) {
        return Err(invalid(format!("'{asset}' is not a material asset")));
    }
    let mesh = document
        .nodes
        .iter_mut()
        .find(|value| value.id == node)
        .and_then(|value| value.mesh.as_mut())
        .ok_or_else(|| invalid(format!("node '{node}' has no mesh")))?;
    mesh.material = asset.into();
    Ok(())
}

/// Change one mesh's binding without modifying the shared material itself.
pub fn assign_material(document: &SceneDocument, node: &str, asset: &str) -> Result<SceneDocument> {
    let mut candidate = document.clone();
    assign_in_place(&mut candidate, node, asset)?;
    candidate.validate()?;
    Ok(candidate)
}

/// Clone the complete material description, including glTF source and overrides.
/// Texture/image assets remain shared; only the requested mesh is rebound.
pub fn make_unique(document: &SceneDocument, node: &str) -> Result<(SceneDocument, String)> {
    let source = document
        .nodes
        .iter()
        .find(|value| value.id == node)
        .and_then(|value| value.mesh.as_ref())
        .ok_or_else(|| invalid(format!("node '{node}' has no mesh")))?;
    duplicate_material(document, &source.material, Some(node))
}

/// Duplicate an unbound resource or create a private copy for the selected mesh.
pub fn duplicate_material(
    document: &SceneDocument,
    source: &str,
    bind_node: Option<&str>,
) -> Result<(SceneDocument, String)> {
    let Some(AssetDocument::Material(material)) = document.assets.get(source) else {
        return Err(invalid(format!("'{source}' is not a material asset")));
    };
    let mut candidate = document.clone();
    let id = next_asset_id(document, &format!("{source}/copy"));
    candidate
        .assets
        .insert(id.clone(), AssetDocument::Material(material.clone()));
    if let Some(node) = bind_node {
        assign_in_place(&mut candidate, node, &id)?;
    }
    candidate.validate()?;
    Ok((candidate, id))
}

fn effective_material_mut(material: &mut MaterialDocument) -> Result<&mut MaterialDocument> {
    match material {
        MaterialDocument::Gltf {
            overrides: Some(overrides),
            ..
        } => Ok(overrides),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => Err(invalid(
            "load and normalize the glTF material before editing its properties",
        )),
        material => Ok(material),
    }
}

/// Assign or clear a slot while retaining its authored UV transform. The final
/// document validates both the slot name and the referenced asset's type.
pub fn assign_texture(
    document: &SceneDocument,
    material: &str,
    slot: &str,
    texture: Option<&str>,
) -> Result<SceneDocument> {
    if let Some(id) = texture
        && !document.assets.get(id).is_some_and(is_material_texture)
    {
        return Err(invalid("material texture slots require a 2D texture asset"));
    }
    let mut candidate = document.clone();
    let Some(AssetDocument::Material(material)) = candidate.assets.get_mut(material) else {
        return Err(invalid("the selected asset is not a material"));
    };
    let slots = match effective_material_mut(material)? {
        MaterialDocument::Physical(value) => &mut value.data.textures,
        MaterialDocument::Phong(value) => &mut value.textures,
        MaterialDocument::Unlit(value) => &mut value.textures,
        _ => {
            return Err(invalid(
                "registered custom materials own their texture binding schema",
            ));
        }
    };
    slots.entry(slot.into()).or_default().asset = texture.map(str::to_owned);
    candidate.validate()?;
    Ok(candidate)
}

fn queue_result(
    state: &mut MaterialUiState,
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

fn queue_new(
    state: &mut MaterialUiState,
    commands: &mut Vec<MaterialCommand>,
    result: Result<(SceneDocument, String)>,
    label: &str,
) {
    match result {
        Ok((document, id)) => {
            queue_result(state, commands, Ok(document), label);
            commands.push(MaterialCommand::SelectAsset(id));
        }
        Err(error) => state.error = Some(error.to_string()),
    }
}

/// Draw component-style material controls, or texture metadata for a selected
/// texture asset. A selected resource takes precedence over the mesh binding.
pub fn draw(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    selected_asset: Option<&str>,
    editable: bool,
) -> Vec<MaterialCommand> {
    draw_with_permissions(
        ui,
        state,
        document,
        selected_node,
        selected_asset,
        editable,
        editable,
    )
}

/// Keep the material draft editable while another panel prevents structural
/// scene commands. Deliberate Apply remains a separate document transaction.
pub fn draw_with_permissions(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    selected_asset: Option<&str>,
    editable: bool,
    structural_editable: bool,
) -> Vec<MaterialCommand> {
    draw_panel(
        ui,
        state,
        document,
        selected_node,
        selected_asset,
        editable,
        structural_editable,
        true,
    )
}

/// Always-visible workbench actions share the Inspector's actual draft.
pub fn draw_draft_actions(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    document: &SceneDocument,
    id: &str,
    editable: bool,
) -> Vec<MaterialCommand> {
    state.reconcile(document);
    let changed = state.asset_has_draft(id);
    let mut apply = false;
    let mut revert = false;
    ui.horizontal_wrapped(|ui| {
        apply = ui
            .add_enabled(editable && changed, egui::Button::new("Apply changes"))
            .clicked();
        revert = ui
            .add_enabled(editable && changed, egui::Button::new("Revert draft"))
            .clicked();
    });
    let mut commands = Vec::new();
    if let Some(draft) = state.drafts.get_mut(id) {
        if revert {
            draft.edited = draft.source.clone();
        }
        if apply {
            let mut candidate = document.clone();
            candidate.assets.insert(id.into(), draft.edited.clone());
            let result = candidate.validate().map(|()| candidate);
            queue_result(state, &mut commands, result, "Edit material");
        }
    }
    commands
}

pub fn draw_in_workbench(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    selected_asset: Option<&str>,
    editable: bool,
    structural_editable: bool,
) -> Vec<MaterialCommand> {
    draw_panel(
        ui,
        state,
        document,
        selected_node,
        selected_asset,
        editable,
        structural_editable,
        false,
    )
}

#[allow(clippy::too_many_arguments)] // Two presentations share one draft editor.
fn draw_panel(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    selected_asset: Option<&str>,
    editable: bool,
    structural_editable: bool,
    show_workbench_entry: bool,
) -> Vec<MaterialCommand> {
    state.reconcile(document);
    let mut commands = Vec::new();
    let pending = state.has_pending_changes();
    let mesh_node = selected_node.and_then(|id| {
        document
            .nodes
            .iter()
            .find(|node| node.id == id && node.mesh.is_some())
    });
    let material_id = selected_asset
        .filter(|id| matches!(document.assets.get(*id), Some(AssetDocument::Material(_))))
        .or_else(|| {
            mesh_node.and_then(|node| node.mesh.as_ref().map(|mesh| mesh.material.as_str()))
        });

    if pending {
        ui.weak(
            "Apply or revert material drafts before creating, copying, or assigning resources.",
        );
    }
    ui.add_enabled_ui(structural_editable && !pending, |ui| {
        ui.horizontal(|ui| {
            egui::ComboBox::from_id_salt("new_material_kind")
                .selected_text(state.new_kind.label())
                .width(140.0)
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
                let result = create_material(
                    document,
                    state.new_kind,
                    mesh_node.map(|node| node.id.as_str()),
                );
                queue_new(state, &mut commands, result, "Create material");
            }
        });
        ui.horizontal(|ui| {
            if ui.button("Import texture").clicked() {
                commands.push(MaterialCommand::ImportTexture { hdr: false });
            }
            if ui.button("Import HDR").clicked() {
                commands.push(MaterialCommand::ImportTexture { hdr: true });
            }
        });
        if let Some(node) = mesh_node {
            let mesh = node.mesh.as_ref().expect("filtered mesh node");
            ui.horizontal(|ui| {
                ui.label("Mesh material");
                let mut assignment = mesh.material.clone();
                display_name::combo_box(
                    ui,
                    "mesh_material_assignment",
                    &asset_label(&document.assets, &mesh.material),
                    |ui| {
                        for (id, asset) in &document.assets {
                            if matches!(asset, AssetDocument::Material(_))
                                && display_name::selectable_value(
                                    ui,
                                    &mut assignment,
                                    id.clone(),
                                    id,
                                    &asset_label(&document.assets, id),
                                )
                                .clicked()
                                && id != &mesh.material
                            {
                                queue_result(
                                    state,
                                    &mut commands,
                                    assign_material(document, &node.id, id),
                                    "Assign material",
                                );
                                commands.push(MaterialCommand::SelectAsset(id.clone()));
                            }
                        }
                    },
                );
            });
        }
    });

    if let Some(id) = selected_asset
        && matches!(document.assets.get(id), Some(AssetDocument::SssProfile(_)))
    {
        ui.separator();
        commands.extend(crate::assets::materials::sss_profiles::draw_inspector(
            ui,
            &mut state.profiles,
            document,
            id,
            editable,
        ));
    } else if let Some(id) = selected_asset
        && let Some(AssetDocument::Texture(texture)) = document.assets.get(id)
    {
        ui.separator();
        ui.strong("Texture");
        display_name::label(ui, id);
        let source = AssetDocument::Texture(texture.clone());
        let applied = edit_asset(ui, state, id, &source, editable, |ui, asset| {
            if let AssetDocument::Texture(texture) = asset {
                texture_inspector(ui, texture);
            }
        });
        if let Some(edited) = applied
            && commands.is_empty()
        {
            let mut candidate = document.clone();
            candidate.assets.insert(id.into(), edited);
            let result = candidate.validate().map(|()| candidate);
            queue_result(state, &mut commands, result, "Edit texture settings");
        }
    } else if let Some(id) = material_id
        && let Some(AssetDocument::Material(material)) = document.assets.get(id)
    {
        ui.separator();
        ui.strong("Material");
        display_name::label(ui, &asset_label(&document.assets, id));
        let uses = document
            .nodes
            .iter()
            .filter(|node| node.mesh.as_ref().is_some_and(|mesh| mesh.material == id))
            .count();
        ui.weak(format!("Shared by {uses} mesh instance(s)"));
        if show_workbench_entry {
            let unavailable =
                crate::assets::materials::library::sphere_preview_unavailable(document, id);
            if ui
                .add_enabled(
                    editable && unavailable.is_none(),
                    egui::Button::new("Open workbench"),
                )
                .on_disabled_hover_text(unavailable.unwrap_or_default())
                .clicked()
            {
                commands.push(MaterialCommand::PreviewMaterial(id.into()));
            }
        }
        ui.add_enabled_ui(structural_editable && !pending, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Duplicate asset").clicked() {
                    queue_new(
                        state,
                        &mut commands,
                        duplicate_material(document, id, None),
                        "Duplicate material",
                    );
                }
                if let Some(node) = mesh_node
                    && ui.button("Make unique for mesh").clicked()
                {
                    queue_new(
                        state,
                        &mut commands,
                        duplicate_material(document, id, Some(&node.id)),
                        "Make material unique",
                    );
                }
            });
        });
        let source = AssetDocument::Material(material.clone());
        let applied = edit_asset(ui, state, id, &source, editable, |ui, asset| {
            if let AssetDocument::Material(material) = asset {
                material_inspector(ui, material, document);
            }
        });
        if let Some(edited) = applied
            && commands.is_empty()
        {
            let mut candidate = document.clone();
            candidate.assets.insert(id.into(), edited);
            let result = candidate.validate().map(|()| candidate);
            queue_result(state, &mut commands, result, "Edit material");
        }
    } else {
        ui.weak("Select a mesh, material, texture, or SSS profile in the content browser.");
    }
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    commands
}

fn edit_asset(
    ui: &mut Ui,
    state: &mut MaterialUiState,
    id: &str,
    source: &AssetDocument,
    editable: bool,
    inspector: impl FnOnce(&mut Ui, &mut AssetDocument),
) -> Option<AssetDocument> {
    let draft = state.drafts.entry(id.into()).or_insert_with(|| AssetDraft {
        source: source.clone(),
        edited: source.clone(),
    });
    // Undo, reload and successful Apply replace the draft's baseline. Drafts for
    // other assets remain available when navigating the content browser.
    if &draft.source != source {
        draft.source = source.clone();
        draft.edited = source.clone();
    }
    let mut applied = None;
    ui.add_enabled_ui(editable, |ui| {
        ui.weak("Change properties, then Apply to update the scene.");
        inspector(ui, &mut draft.edited);
        let changed = draft.edited != draft.source;
        ui.separator();
        ui.horizontal(|ui| {
            if ui
                .add_enabled(changed, egui::Button::new("Apply changes"))
                .clicked()
            {
                applied = Some(draft.edited.clone());
            }
            if ui
                .add_enabled(changed, egui::Button::new("Revert draft"))
                .clicked()
            {
                draft.edited = draft.source.clone();
            }
        });
        if changed {
            ui.colored_label(
                egui::Color32::LIGHT_YELLOW,
                "Draft changes are not saved until Apply.",
            );
        }
    });
    applied
}

fn material_inspector(ui: &mut Ui, material: &mut MaterialDocument, document: &SceneDocument) {
    let assets = &document.assets;
    match material {
        MaterialDocument::Unlit(value) => {
            material_name(ui, &mut value.name, "Unlit");
            color4(ui, "Color", &mut value.parameters.color);
            scalar(ui, "Opacity", &mut value.parameters.opacity, 0.0..=1.0);
            scalar(
                ui,
                "Alpha cutoff",
                &mut value.parameters.alpha_test,
                0.0..=1.0,
            );
            common_data(ui, value, UNLIT_SLOTS, assets);
        }
        MaterialDocument::Phong(value) => {
            material_name(ui, &mut value.name, "Phong");
            color4(ui, "Color", &mut value.parameters.color);
            color3(ui, "Specular", &mut value.parameters.specular);
            scalar(
                ui,
                "Shininess",
                &mut value.parameters.shininess,
                0.0..=1000.0,
            );
            color3(ui, "Emissive", &mut value.parameters.emissive);
            scalar(
                ui,
                "Emission strength",
                &mut value.parameters.emissive_intensity,
                0.0..=1.0e6,
            );
            scalar(ui, "Opacity", &mut value.parameters.opacity, 0.0..=1.0);
            scalar(
                ui,
                "Alpha cutoff",
                &mut value.parameters.alpha_test,
                0.0..=1.0,
            );
            vector2(ui, "Normal scale", &mut value.parameters.normal_scale);
            common_data(ui, value, PHONG_SLOTS, assets);
        }
        MaterialDocument::Physical(value) => {
            material_name(ui, &mut value.data.name, "Physical / PBR");
            physical_parameters(ui, value, document);
            common_data(ui, &mut value.data, PHYSICAL_SLOTS, assets);
        }
        MaterialDocument::Gltf {
            uri,
            node_index,
            overrides,
        } => {
            display_name::label(ui, &format!("glTF source: {uri}"));
            ui.weak(format!("Primitive {node_index}"));
            if let Some(value) = overrides {
                material_inspector(ui, value, document);
            } else {
                ui.weak("Source material is preserved. Reopen the scene to resolve editable properties.");
            }
        }
        MaterialDocument::Custom(value) => {
            material_name(ui, &mut value.name, "Registered material");
            display_name::label(
                ui,
                &format!("Registered material: {} v{}", value.codec, value.version),
            );
            display_name::label(ui, &format!("Shader: {}", value.contract.shader_name));
            ui.weak("This material's registered codec owns its parameters and rendering contract.");
            egui::CollapsingHeader::new("Parameters (read only)").show(ui, |ui| {
                let mut text = format!("{:#}", value.parameters);
                ui.add(
                    egui::TextEdit::multiline(&mut text)
                        .font(egui::TextStyle::Monospace)
                        .desired_width(f32::INFINITY)
                        .interactive(false),
                );
            });
            egui::CollapsingHeader::new("Shader contract").show(ui, |ui| {
                ui.label(format!("Template: {:?}", value.contract.template_mode));
                ui.label(format!(
                    "Uniform bytes: {}",
                    value.contract.uniform_bytes.len()
                ));
                ui.label(format!("Bindings: {}", value.contract.bindings.len()));
                for (name, define) in &value.contract.defines {
                    display_name::label(ui, &format!("{name} = {define}"));
                }
                for id in &value.texture_assets {
                    display_name::label(ui, &format!("Texture: {id}"));
                }
            });
        }
    }
}

fn material_name(ui: &mut Ui, name: &mut Option<String>, kind: &str) {
    ui.weak(kind);
    let mut text = name.clone().unwrap_or_default();
    ui.horizontal(|ui| {
        ui.label("Name");
        if ui.text_edit_singleline(&mut text).changed() {
            *name = (!text.is_empty()).then_some(text);
        }
    });
}

fn feature(ui: &mut Ui, bits: &mut u32, flag: PhysicalFeatures, label: &str) -> bool {
    let mut enabled = *bits & flag.bits() != 0;
    if ui.checkbox(&mut enabled, label).changed() {
        set_feature(bits, flag, enabled);
    }
    enabled
}

/// Toggle exactly the requested feature, preserving unrelated extension bits.
pub fn set_feature(bits: &mut u32, flag: PhysicalFeatures, enabled: bool) {
    if enabled {
        *bits |= flag.bits();
    } else {
        *bits &= !flag.bits();
    }
}

fn physical_parameters(
    ui: &mut Ui,
    material: &mut PhysicalMaterialDocument,
    document: &SceneDocument,
) {
    let assets = &document.assets;
    let value = &mut material.data.parameters;
    color4(ui, "Base color", &mut value.color);
    scalar(ui, "Roughness", &mut value.roughness, 0.0..=1.0);
    scalar(ui, "Metalness", &mut value.metalness, 0.0..=1.0);
    color3(ui, "Emissive", &mut value.emissive);
    scalar(
        ui,
        "Emission strength",
        &mut value.emissive_intensity,
        0.0..=1.0e6,
    );
    scalar(ui, "Opacity", &mut value.opacity, 0.0..=1.0);
    scalar(ui, "Alpha cutoff", &mut value.alpha_test, 0.0..=1.0);
    vector2(ui, "Normal scale", &mut value.normal_scale);
    scalar(ui, "AO intensity", &mut value.ao_map_intensity, 0.0..=10.0);
    egui::CollapsingHeader::new("PBR extensions").show(ui, |ui| {
        feature(
            ui,
            &mut material.features,
            PhysicalFeatures::IBL,
            "Image-based lighting",
        );
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::IOR,
            "Index of refraction",
        ) {
            scalar(ui, "IOR", &mut value.ior, 1.0..=3.0);
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::SPECULAR,
            "Specular",
        ) {
            color3(ui, "Specular color", &mut value.specular_color);
            scalar(
                ui,
                "Specular intensity",
                &mut value.specular_intensity,
                0.0..=1.0,
            );
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::CLEARCOAT,
            "Clearcoat",
        ) {
            scalar(ui, "Clearcoat weight", &mut value.clearcoat, 0.0..=1.0);
            scalar(
                ui,
                "Clearcoat roughness",
                &mut value.clearcoat_roughness,
                0.0..=1.0,
            );
            vector2(ui, "Coat normal scale", &mut value.clearcoat_normal_scale);
        }
        if feature(ui, &mut material.features, PhysicalFeatures::SHEEN, "Sheen") {
            color3(ui, "Sheen color", &mut value.sheen_color);
            scalar(ui, "Sheen roughness", &mut value.sheen_roughness, 0.0..=1.0);
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::IRIDESCENCE,
            "Iridescence",
        ) {
            scalar(ui, "Iridescence weight", &mut value.iridescence, 0.0..=1.0);
            scalar(ui, "Film IOR", &mut value.iridescence_ior, 1.0..=3.0);
            scalar(
                ui,
                "Min thickness (nm)",
                &mut value.iridescence_thickness_min,
                0.0..=2000.0,
            );
            scalar(
                ui,
                "Max thickness (nm)",
                &mut value.iridescence_thickness_max,
                value.iridescence_thickness_min..=2000.0,
            );
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::ANISOTROPY,
            "Anisotropy",
        ) {
            vector2(ui, "Direction / strength", &mut value.anisotropy_vector);
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::TRANSMISSION,
            "Transmission",
        ) {
            scalar(
                ui,
                "Transmission weight",
                &mut value.transmission,
                0.0..=1.0,
            );
            scalar(ui, "Thickness", &mut value.thickness, 0.0..=1.0e6);
            color3(ui, "Attenuation color", &mut value.attenuation_color);
            scalar(
                ui,
                "Attenuation distance",
                &mut value.attenuation_distance,
                -1.0..=1.0e6,
            );
            ui.weak("A negative attenuation distance disables absorption.");
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::DISPERSION,
            "Dispersion",
        ) {
            scalar(ui, "Dispersion amount", &mut value.dispersion, 0.0..=10.0);
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::SSS,
            "Subsurface scattering",
        ) {
            let full = material.sss_profile.as_deref().map_or_else(
                || "No profile".into(),
                |id| crate::assets::materials::sss_profiles::profile_label(document, id),
            );
            display_name::combo_box(ui, "sss_profile", &full, |ui| {
                display_name::selectable_value(
                    ui,
                    &mut material.sss_profile,
                    None,
                    None::<&str>,
                    "No profile",
                );
                for (id, asset) in assets {
                    if matches!(asset, AssetDocument::SssProfile(_)) {
                        display_name::selectable_value(
                            ui,
                            &mut material.sss_profile,
                            Some(id.clone()),
                            Some(id),
                            &crate::assets::materials::sss_profiles::profile_label(document, id),
                        );
                    }
                }
            });
            ui.weak("Manage shared profiles in Materials → SSS profiles.");
        }
        if feature(
            ui,
            &mut material.features,
            PhysicalFeatures::SSR,
            "Screen-space reflections",
        ) {
            ui.horizontal(|ui| {
                ui.label("SSR channel");
                ui.add(egui::DragValue::new(&mut material.ssr_id).range(0..=255));
            });
        }
    });
}

fn settings_inspector(ui: &mut Ui, settings: &mut MaterialSettingsDocument) {
    egui::CollapsingHeader::new("Rendering").show(ui, |ui| {
        egui::ComboBox::from_id_salt("material_alpha_mode")
            .selected_text(format!("{:?}", settings.alpha_mode))
            .show_ui(ui, |ui| {
                for mode in [
                    MaterialAlphaMode::Opaque,
                    MaterialAlphaMode::Mask,
                    MaterialAlphaMode::Blend,
                    MaterialAlphaMode::BlendMask,
                ] {
                    ui.selectable_value(&mut settings.alpha_mode, mode, format!("{mode:?}"));
                }
            });
        egui::ComboBox::from_id_salt("material_side")
            .selected_text(format!("{:?} side", settings.side))
            .show_ui(ui, |ui| {
                for side in [
                    MaterialSide::Front,
                    MaterialSide::Back,
                    MaterialSide::Double,
                ] {
                    ui.selectable_value(&mut settings.side, side, format!("{side:?}"));
                }
            });
        ui.checkbox(&mut settings.depth_test, "Depth test");
        ui.checkbox(&mut settings.depth_write, "Depth write");
        ui.checkbox(&mut settings.alpha_to_coverage, "Alpha to coverage");
    });
}

fn common_data<P: Default>(
    ui: &mut Ui,
    data: &mut MaterialData<P>,
    slot_names: &[&str],
    assets: &BTreeMap<String, AssetDocument>,
) {
    settings_inspector(ui, &mut data.settings);
    egui::CollapsingHeader::new("Textures")
        .default_open(true)
        .show(ui, |ui| {
            ui.checkbox(
                &mut data.auto_sync_texture_to_uniforms,
                "Auto-sync UV transforms",
            );
            for &name in slot_names {
                let mut slot = data.textures.get(name).cloned().unwrap_or_default();
                let before = slot.clone();
                ui.push_id(name, |ui| {
                    let full = format!(
                        "{}  ·  {}",
                        slot_label(name),
                        slot.asset.as_deref().unwrap_or("None")
                    );
                    egui::CollapsingHeader::new(display_name::short_name(&full))
                        .id_salt(("texture_slot", name))
                        .show(ui, |ui| {
                            let selected = slot.asset.as_deref().unwrap_or("None").to_owned();
                            display_name::combo_box(ui, "texture_asset", &selected, |ui| {
                                display_name::selectable_value(
                                    ui,
                                    &mut slot.asset,
                                    None,
                                    None::<&str>,
                                    "None",
                                );
                                for (id, asset) in assets {
                                    if is_material_texture(asset) {
                                        display_name::selectable_value(
                                            ui,
                                            &mut slot.asset,
                                            Some(id.clone()),
                                            Some(id),
                                            id,
                                        );
                                    }
                                }
                            });
                            if let Some(id) = &slot.asset
                                && let Some(AssetDocument::Texture(texture)) = assets.get(id)
                            {
                                texture_metadata(ui, texture);
                            }
                            vector2(ui, "Offset", &mut slot.offset);
                            vector2(ui, "Scale", &mut slot.scale);
                            let mut degrees = slot.rotation.to_degrees();
                            if scalar(ui, "Rotation (degrees)", &mut degrees, -3600.0..=3600.0) {
                                slot.rotation = degrees.to_radians();
                            }
                            egui::ComboBox::from_id_salt("uv_channel")
                                .selected_text(format!("UV{}", slot.channel))
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(&mut slot.channel, 0, "UV0");
                                    ui.selectable_value(&mut slot.channel, 1, "UV1");
                                });
                            let mut clear_matrix = false;
                            if let Some(matrix) = data.texture_matrices.get_mut(name) {
                                ui.weak("An explicit UV matrix overrides the slot transform.");
                                egui::Grid::new("uv_matrix").num_columns(3).show(ui, |ui| {
                                    for row in 0..3 {
                                        for column in 0..3 {
                                            ui.add(
                                                egui::DragValue::new(&mut matrix[column * 3 + row])
                                                    .speed(0.01),
                                            );
                                        }
                                        ui.end_row();
                                    }
                                });
                                clear_matrix = ui.button("Use slot transform").clicked();
                            }
                            if clear_matrix {
                                data.texture_matrices.remove(name);
                            }
                        })
                        .header_response
                        .on_hover_text(full);
                });
                // Do not dirty a document by merely drawing an absent slot.
                if slot != before {
                    data.textures.insert(name.into(), slot);
                }
            }
        });
}

fn slot_label(name: &str) -> &str {
    match name {
        "map" => "Base color",
        "normal_map" => "Normal",
        "roughness_map" => "Roughness",
        "metalness_map" => "Metalness",
        "emissive_map" => "Emission",
        "ao_map" => "Occlusion",
        _ => name,
    }
}

fn asset_label(assets: &BTreeMap<String, AssetDocument>, id: &str) -> String {
    let name = match assets.get(id) {
        Some(AssetDocument::Material(material)) => authored_name(material),
        _ => None,
    };
    display_name::node_name(name, id)
}

fn is_material_texture(asset: &AssetDocument) -> bool {
    let AssetDocument::Texture(texture) = asset else {
        return false;
    };
    match texture {
        TextureDocument::Lut { .. } => false,
        TextureDocument::Native { settings, .. } => {
            wgpu::TextureViewDimension::from(settings.view_dimension)
                == wgpu::TextureViewDimension::D2
        }
        _ => true,
    }
}

/// Display source and sampler intent without claiming to have loaded GPU pixels.
pub fn texture_metadata(ui: &mut Ui, texture: &TextureDocument) {
    match texture {
        TextureDocument::Image {
            uri,
            color_space,
            mipmaps,
        } => {
            display_name::label(ui, uri);
            ui.weak(format!(
                "Color: {color_space:?} · generate mipmaps: {mipmaps}"
            ));
            ui.weak("Sampler: engine image-loader defaults");
        }
        TextureDocument::Hdr { uri } => {
            display_name::label(ui, uri);
            ui.weak("HDR · linear color · environment source");
        }
        TextureDocument::Lut { uri } => {
            display_name::label(ui, uri);
            ui.weak("External 3D color-grading LUT · linear color");
            ui.weak("Assign in Render → Tone mapping / color grading.");
        }
        TextureDocument::Gltf {
            uri,
            node_index,
            slot,
        } => {
            display_name::label(ui, uri);
            display_name::label(ui, &format!("Primitive {node_index} · {slot}"));
            ui.weak("Sampler and color-space intent are retained from glTF.");
        }
        TextureDocument::Checkerboard { size, squares } => {
            ui.weak(format!(
                "Procedural checkerboard · {size} × {size} · {squares} squares"
            ));
        }
        TextureDocument::Native {
            uri,
            image_id,
            texture_id,
            settings,
        } => {
            display_name::label(ui, uri);
            display_name::label(ui, &format!("Image: {image_id}"));
            display_name::label(ui, &format!("Texture view: {texture_id}"));
            ui.weak(format!(
                "{:?} · {:?} · mipmaps: {}",
                settings.color_space, settings.view_dimension, settings.generate_mipmaps
            ));
            let sampler = &settings.sampler;
            ui.weak(format!(
                "Address U/V/W: {:?} / {:?} / {:?}",
                sampler.address_mode_u, sampler.address_mode_v, sampler.address_mode_w
            ));
            ui.weak(format!(
                "Filter min/mag/mip: {:?} / {:?} / {:?}",
                sampler.min_filter, sampler.mag_filter, sampler.mipmap_filter
            ));
            ui.weak(format!(
                "LOD: {} – {} · anisotropy: {:?}",
                sampler.lod_min_clamp, sampler.lod_max_clamp, sampler.anisotropy_clamp
            ));
            if sampler.compare.is_some() || sampler.border_color.is_some() {
                ui.weak(format!(
                    "Compare: {:?} · border: {:?}",
                    sampler.compare, sampler.border_color
                ));
            }
        }
    }
}

fn texture_inspector(ui: &mut Ui, texture: &mut TextureDocument) {
    texture_metadata(ui, texture);
    match texture {
        TextureDocument::Image {
            color_space,
            mipmaps,
            ..
        } => {
            egui::ComboBox::from_id_salt("image_color_space")
                .selected_text(format!("{color_space:?}"))
                .show_ui(ui, |ui| {
                    ui.selectable_value(color_space, TextureColorSpace::Srgb, "sRGB (color)");
                    ui.selectable_value(color_space, TextureColorSpace::Linear, "Linear (data)");
                });
            ui.checkbox(mipmaps, "Generate mipmaps");
            ui.weak("Use sRGB for color maps; linear for normals and material data.");
        }
        TextureDocument::Checkerboard { size, squares } => {
            ui.horizontal(|ui| {
                ui.label("Resolution");
                ui.add(
                    egui::DragValue::new(size)
                        .range(1..=8192)
                        .clamp_existing_to_range(false),
                );
            });
            ui.horizontal(|ui| {
                ui.label("Squares");
                ui.add(
                    egui::DragValue::new(squares)
                        .range(1..=(*size).max(1))
                        .clamp_existing_to_range(false),
                );
            });
        }
        _ => {}
    }
}

fn color3(ui: &mut Ui, label: &str, value: &mut [f32; 3]) {
    ui.horizontal(|ui| {
        ui.label(label);
        // egui converts through another color representation while drawing;
        // roundoff from that conversion is not an authored edit.
        let mut displayed = *value;
        if ui.color_edit_button_rgb(&mut displayed).changed() {
            *value = displayed;
        }
    });
}

fn color4(ui: &mut Ui, label: &str, value: &mut [f32; 4]) {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut displayed = *value;
        if ui
            .color_edit_button_rgba_unmultiplied(&mut displayed)
            .changed()
        {
            *value = displayed;
        }
    });
}

fn scalar(ui: &mut Ui, label: &str, value: &mut f32, range: std::ops::RangeInclusive<f32>) -> bool {
    ui.horizontal(|ui| {
        ui.label(label);
        let mut displayed = *value;
        let changed = ui
            .add(
                egui::DragValue::new(&mut displayed)
                    .speed(0.01)
                    .range(range)
                    .clamp_existing_to_range(false),
            )
            .changed();
        if changed {
            *value = displayed;
        }
        changed
    })
    .inner
}

fn vector2(ui: &mut Ui, label: &str, value: &mut [f32; 2]) {
    ui.horizontal(|ui| {
        ui.label(label);
        for coordinate in value {
            ui.add(egui::DragValue::new(coordinate).speed(0.01));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene_io::{GeometryDocument, MeshDocument, NodeDocument};

    #[test]
    fn draft_preview_uses_draft_dependencies_without_applying_to_shared_scene() {
        let mut session = crate::scene::session::EditorSession::from_document(
            shared_scene(),
            std::env::temp_dir(),
            None,
        )
        .unwrap();
        let before = session.document.clone();
        let candidate = assign_texture(&before, "material", "map", Some("texture")).unwrap();
        let edited = candidate.assets["material"].clone();
        let mut state = MaterialUiState::default();
        state.drafts.insert(
            "material".into(),
            AssetDraft {
                source: before.assets["material"].clone(),
                edited: edited.clone(),
            },
        );
        let preview = state.preview_document(&before, "material", false).unwrap();
        assert_eq!(preview.assets["material"], edited);
        assert!(preview.assets.contains_key("texture"));
        assert!(!preview.nodes.iter().any(|node| node.id == "first"));
        assert!(state.has_pending_changes());
        assert_eq!(session.document, before);
        assert!(!session.can_undo());
        session.apply_document("Edit material", candidate).unwrap();
        state.reconcile(&session.document);
        assert!(!state.has_pending_changes());
        assert_eq!(
            state
                .preview_document(&session.document, "material", false)
                .unwrap(),
            preview
        );
        assert!(session.undo());
        state.reconcile(&session.document);
        assert_eq!(session.document, before);
        assert_ne!(
            state
                .preview_document(&session.document, "material", false)
                .unwrap(),
            preview
        );
    }

    fn shared_scene() -> SceneDocument {
        let mut scene = SceneDocument::new();
        scene.assets.insert(
            "geometry".into(),
            AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
        );
        scene.assets.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.2)),
        );
        scene.assets.insert(
            "texture".into(),
            AssetDocument::Texture(TextureDocument::Checkerboard {
                size: 16,
                squares: 4,
            }),
        );
        for id in ["first", "second"] {
            let mut node = NodeDocument::new(id);
            node.mesh = Some(MeshDocument::new("geometry", "material"));
            scene.nodes.push(node);
            scene.roots.push(id.into());
        }
        scene.validate().unwrap();
        scene
    }

    #[test]
    fn making_material_unique_preserves_shared_texture_and_other_mesh() {
        let scene = assign_texture(&shared_scene(), "material", "map", Some("texture")).unwrap();
        let (unique, id) = make_unique(&scene, "first").unwrap();
        assert_eq!(unique.nodes[0].mesh.as_ref().unwrap().material, id);
        assert_eq!(unique.nodes[1].mesh.as_ref().unwrap().material, "material");
        assert_eq!(unique.assets[&id], scene.assets["material"]);
        assert_eq!(unique.assets.len(), scene.assets.len() + 1);
        assert_eq!(scene.nodes[0].mesh.as_ref().unwrap().material, "material");
    }

    #[test]
    fn assignment_validates_asset_types_and_texture_slot_names() {
        let scene = shared_scene();
        assert!(assign_material(&scene, "first", "texture").is_err());
        assert!(assign_texture(&scene, "material", "map", Some("geometry")).is_err());
        assert!(assign_texture(&scene, "material", "map", Some("missing")).is_err());
        assert!(assign_texture(&scene, "material", "wrong_slot", Some("texture")).is_err());
        let assigned = assign_texture(&scene, "material", "normal_map", Some("texture")).unwrap();
        let cleared = assign_texture(&assigned, "material", "normal_map", None).unwrap();
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            &cleared.assets["material"]
        else {
            panic!("physical material");
        };
        assert!(material.data.textures["normal_map"].asset.is_none());
    }

    #[test]
    fn gltf_overrides_keep_original_source_when_cloned_and_edited() {
        let mut scene = shared_scene();
        let AssetDocument::Material(material) = scene.assets.remove("material").unwrap() else {
            panic!("material");
        };
        scene.assets.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::Gltf {
                uri: "models/example.glb".into(),
                node_index: 7,
                overrides: Some(Box::new(material)),
            }),
        );
        let (unique, id) = make_unique(&scene, "first").unwrap();
        let edited = assign_texture(&unique, &id, "map", Some("texture")).unwrap();
        let AssetDocument::Material(MaterialDocument::Gltf {
            uri,
            node_index,
            overrides: Some(overrides),
        }) = &edited.assets[&id]
        else {
            panic!("source wrapper");
        };
        assert_eq!(uri, "models/example.glb");
        assert_eq!(*node_index, 7);
        let MaterialDocument::Physical(material) = overrides.as_ref() else {
            panic!("physical override");
        };
        assert_eq!(
            material.data.textures["map"].asset.as_deref(),
            Some("texture")
        );
        assert_eq!(edited.assets["material"], scene.assets["material"]);
    }

    #[test]
    fn new_material_can_be_unbound_or_assigned_without_replacing_other_materials() {
        let scene = shared_scene();
        for kind in [
            MaterialKind::Physical,
            MaterialKind::Phong,
            MaterialKind::Unlit,
        ] {
            let (created, id) = create_material(&scene, kind, None).unwrap();
            assert_eq!(created.nodes, scene.nodes);
            let bound = assign_material(&created, "second", &id).unwrap();
            assert_eq!(bound.nodes[1].mesh.as_ref().unwrap().material, id);
            assert_eq!(bound.nodes[0].mesh.as_ref().unwrap().material, "material");
        }
        assert!(create_material(&scene, MaterialKind::Unlit, Some("missing")).is_err());
    }

    #[test]
    fn extension_toggles_preserve_other_features_and_parameters() {
        let mut scene = shared_scene();
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            scene.assets.get_mut("material").unwrap()
        else {
            panic!("physical");
        };
        let original = material.features;
        material.data.parameters.transmission = 0.8;
        set_feature(&mut material.features, PhysicalFeatures::TRANSMISSION, true);
        set_feature(&mut material.features, PhysicalFeatures::CLEARCOAT, true);
        set_feature(
            &mut material.features,
            PhysicalFeatures::TRANSMISSION,
            false,
        );
        assert_eq!(
            material.features,
            original | PhysicalFeatures::CLEARCOAT.bits()
        );
        assert_eq!(
            material.data.parameters.transmission.to_bits(),
            0.8_f32.to_bits()
        );
        scene.validate().unwrap();
    }

    #[test]
    fn drawing_material_controls_does_not_dirty_the_document() {
        let mut document = shared_scene();
        let AssetDocument::Material(MaterialDocument::Physical(material)) =
            document.assets.get_mut("material").unwrap()
        else {
            panic!("physical material");
        };
        material.data.parameters.color = [0.22, 0.46, 0.8, 1.0];
        material.data.parameters.emissive = [0.17, 0.21, 2.5];
        // These finite authored values are legal in Scene IO even though the
        // common editing ranges are narrower. Viewing must not clamp them.
        material.data.parameters.roughness = 1.25;
        material.data.parameters.metalness = -0.1;
        material.data.parameters.emissive_intensity = 2.0e6;
        document.validate().unwrap();
        let context = egui::Context::default();
        let mut state = MaterialUiState::default();
        for _ in 0..3 {
            let _ = context.run_ui(egui::RawInput::default(), |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    let commands = draw(ui, &mut state, &document, Some("first"), None, true);
                    assert!(commands.is_empty());
                });
            });
            assert!(!state.has_pending_changes());
            assert_eq!(state.drafts["material"].edited, document.assets["material"]);
        }
    }

    #[test]
    fn viewing_maximum_checkerboard_preserves_texture_settings() {
        let mut document = shared_scene();
        document.assets.insert(
            "texture".into(),
            AssetDocument::Texture(TextureDocument::Checkerboard {
                size: 8192,
                squares: 7000,
            }),
        );
        document.validate().unwrap();
        let context = egui::Context::default();
        let mut state = MaterialUiState::default();
        let _ = context.run_ui(egui::RawInput::default(), |root| {
            egui::CentralPanel::default().show_inside(root, |ui| {
                let commands = draw(ui, &mut state, &document, None, Some("texture"), true);
                assert!(commands.is_empty());
            });
        });
        assert!(!state.has_pending_changes());
        assert_eq!(state.drafts["texture"].edited, document.assets["texture"]);
    }

    #[test]
    fn reconcile_clears_hidden_applied_drafts_and_preserves_unrelated_edits() {
        let original = shared_scene();
        let (mut document, other_id) =
            create_material(&original, MaterialKind::Unlit, None).unwrap();
        let mut state = MaterialUiState::default();
        for id in ["material", other_id.as_str()] {
            let source = document.assets[id].clone();
            let edited = AssetDocument::Material(MaterialDocument::unlit([0.2, 0.3, 0.4, 1.0]));
            state
                .drafts
                .insert(id.into(), AssetDraft { source, edited });
        }
        let unrelated = state.drafts[&other_id].edited.clone();
        document
            .assets
            .insert("material".into(), state.drafts["material"].edited.clone());
        state.reconcile(&document);
        assert_eq!(
            state.drafts["material"].source,
            state.drafts["material"].edited
        );
        assert_eq!(state.drafts[&other_id].edited, unrelated);
        assert!(state.has_pending_changes());

        document.assets.remove(&other_id);
        state.reconcile(&document);
        assert!(!state.drafts.contains_key(&other_id));
        assert!(!state.has_pending_changes());
    }
}
