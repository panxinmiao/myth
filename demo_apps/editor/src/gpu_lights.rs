//! GPU field factories are ordinary document edits, usable in an empty scene.
//! The generic Grid/Volume renderer lives in myth_gpu_lights; Lumen Tides is an
//! explicitly named, separate choreography retained for showcase reproduction.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;

use egui::Ui;
use myth::prelude::Vec4;
use myth_gpu_lights::{Palette, Parameters, Pattern};
use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorDocument, BehaviorOwner,
    BehaviorPhase, GeometryDocument, MaterialDocument, MeshDocument, NodeDocument, Result,
    SceneDocument, SceneIoError, behavior_json_value,
};
use sha2::{Digest, Sha256};
use showcase::editor_support::lumen::{LumenParameters, Preset};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FieldKind {
    #[default]
    Grid,
    Volume,
    LumenTides,
}

impl FieldKind {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Grid => "GPU Grid light field",
            Self::Volume => "GPU Volume light field",
            Self::LumenTides => "Lumen Tides choreography",
        }
    }
}

#[must_use]
pub fn is_field_type(type_id: &str) -> bool {
    matches!(
        type_id,
        myth_gpu_lights::TYPE_ID | showcase::editor_support::lumen::TYPE_ID
    )
}

/// Reject unsupported producer combinations before touching the document or
/// allocating resources. The current FrameComposer stores a single GPU hook.
pub fn validate_field_count(document: &SceneDocument) -> Result<()> {
    if document
        .behaviors
        .iter()
        .filter(|behavior| is_field_type(&behavior.type_id))
        .count()
        > 1
    {
        return Err(invalid(
            "This scene already has more than one GPU light producer. Keep one Grid, Volume or Lumen Tides field per scene.",
        ));
    }
    Ok(())
}

fn require_available(document: &SceneDocument) -> Result<()> {
    document.validate()?;
    if document
        .behaviors
        .iter()
        .any(|behavior| is_field_type(&behavior.type_id))
    {
        return Err(invalid(
            "This scene already has a GPU light field. Edit or delete its existing field before creating another; Grid, Volume and Lumen Tides currently share one GPU producer slot.",
        ));
    }
    Ok(())
}

/// Create only geometry, material, emitter node and its behavior. No environment,
/// camera, model, scene lighting or renderer settings are replaced.
pub fn create(
    document: &SceneDocument,
    parameters: &Parameters,
) -> Result<(SceneDocument, String)> {
    require_available(document)?;
    parameters.validate()?;
    let material = myth_gpu_lights::emitter_material(parameters)?;
    let mut registries = myth_scene_io::SceneRegistries::default();
    myth_gpu_lights::register(&mut registries)?;
    let custom = registries.materials.capture(&material, &mut |_| {
        Err(invalid("GPU field materials have no textures"))
    })?;
    add_field(
        document,
        FieldParts {
            name: match parameters.pattern {
                Pattern::Grid => "GPU Grid light field",
                Pattern::Volume => "GPU Volume light field",
            },
            geometry: myth_gpu_lights::emitter_geometry(),
            material: MaterialDocument::Custom(Box::new(custom)),
            type_id: myth_gpu_lights::TYPE_ID,
            params: behavior_json_value(parameters)?,
            lumen: false,
        },
    )
}

/// Instantiate Lumen's specific river, arch and aisle light pattern without
/// loading its architecture, camera, environment, preset or demonstration file.
pub fn create_lumen(
    document: &SceneDocument,
    parameters: &LumenParameters,
) -> Result<(SceneDocument, String)> {
    require_available(document)?;
    parameters.validate()?;
    let material = showcase::lumen_gpu::emitter_material(parameters.count);
    material
        .as_custom::<showcase::lumen_gpu::EmitterMaterial>()
        .expect("shared emitter material")
        .set_field(Vec4::new(
            parameters.time,
            parameters.preset.index() as f32,
            parameters.count as f32,
            0.0,
        ));
    let mut registries = myth_scene_io::SceneRegistries::default();
    showcase::editor_support::lumen::register(&mut registries)?;
    let custom = registries.materials.capture(&material, &mut |_| {
        Err(invalid("Lumen emitters have no textures"))
    })?;
    add_field(
        document,
        FieldParts {
            name: "Lumen Tides choreography",
            geometry: showcase::lumen_gpu::emitter_geometry(
                showcase::lumen_gpu::DESKTOP_LIGHT_COUNT,
            ),
            material: MaterialDocument::Custom(Box::new(custom)),
            type_id: showcase::editor_support::lumen::TYPE_ID,
            params: behavior_json_value(parameters)?,
            lumen: true,
        },
    )
}

struct FieldParts {
    name: &'static str,
    geometry: myth::prelude::Geometry,
    material: MaterialDocument,
    type_id: &'static str,
    params: serde_json::Value,
    lumen: bool,
}

fn add_field(document: &SceneDocument, parts: FieldParts) -> Result<(SceneDocument, String)> {
    let prefix = format!("gpu-field/{}", uuid::Uuid::new_v4());
    let node_id = format!("{prefix}/emitters");
    let geometry_id = format!("{prefix}/geometry");
    let material_id = format!("{prefix}/material");
    let path = stage_geometry(&parts.geometry)?;
    let mut candidate = document.clone();
    candidate.assets.insert(
        geometry_id.clone(),
        AssetDocument::Geometry(GeometryDocument::Native {
            uri: path.to_string_lossy().replace('\\', "/"),
            geometry_id: if parts.lumen {
                "lumen-emitters-v1"
            } else {
                "gpu-field-emitters-v1"
            }
            .into(),
        }),
    );
    candidate
        .assets
        .insert(material_id.clone(), AssetDocument::Material(parts.material));
    let mut node = NodeDocument::new(&node_id);
    node.name = Some(parts.name.into());
    let mut mesh = MeshDocument::new(geometry_id, &material_id);
    mesh.cast_shadows = false;
    mesh.receive_shadows = false;
    node.mesh = Some(mesh);
    candidate.nodes.push(node);
    candidate.roots.push(node_id.clone());
    candidate.behaviors.push(BehaviorDocument {
        id: format!("{prefix}/behavior"),
        owner: BehaviorOwner::Node(node_id.clone()),
        enabled: true,
        phase: BehaviorPhase::AfterAnimation,
        type_id: parts.type_id.into(),
        version: 1,
        params: parts.params,
        state: None,
        node_refs: if parts.lumen {
            BTreeMap::from([("emitters".into(), node_id.clone())])
        } else {
            BTreeMap::default()
        },
        asset_refs: BTreeMap::from([(
            "emitters".into(),
            BehaviorAssetReference {
                asset: material_id,
                kind: BehaviorAssetKind::Material,
            },
        )]),
    });
    candidate.validate()?;
    Ok((candidate, node_id))
}

#[must_use]
pub fn field_for_node<'a>(document: &'a SceneDocument, node: &str) -> Option<&'a BehaviorDocument> {
    document.behaviors.iter().find(|behavior| {
        is_field_type(&behavior.type_id)
            && (behavior.owner == BehaviorOwner::Node(node.into())
                || behavior
                    .node_refs
                    .get("emitters")
                    .is_some_and(|id| id == node))
    })
}

pub fn update(
    document: &SceneDocument,
    node: &str,
    parameters: &Parameters,
) -> Result<SceneDocument> {
    parameters.validate()?;
    replace_parameters(
        document,
        node,
        myth_gpu_lights::TYPE_ID,
        behavior_json_value(parameters)?,
    )
}

pub fn update_lumen(
    document: &SceneDocument,
    node: &str,
    parameters: &LumenParameters,
) -> Result<SceneDocument> {
    parameters.validate()?;
    replace_parameters(
        document,
        node,
        showcase::editor_support::lumen::TYPE_ID,
        behavior_json_value(parameters)?,
    )
}

fn replace_parameters(
    document: &SceneDocument,
    node: &str,
    type_id: &str,
    params: serde_json::Value,
) -> Result<SceneDocument> {
    validate_field_count(document)?;
    let behavior = field_for_node(document, node)
        .filter(|behavior| behavior.type_id == type_id)
        .ok_or_else(|| invalid("Selected node does not own the requested GPU light field"))?;
    let mut candidate = document.clone();
    candidate
        .behaviors
        .iter_mut()
        .find(|entry| entry.id == behavior.id)
        .expect("cloned behavior")
        .params = params;
    // The behavior is authoritative. Runtime preparation synchronizes its
    // material uniforms in editing and playback without changing asset IDs.
    candidate.validate()?;
    Ok(candidate)
}

/// Unsaved native geometry is staged by content hash. Ordinary workflow.save
/// relocates it into scene.assets; authored and Undo documents keep stable URIs.
fn stage_geometry(geometry: &myth::prelude::Geometry) -> Result<PathBuf> {
    let bytes = myth::assets::native_geometry::encode_geometry(geometry)
        .map_err(|error| invalid(format!("GPU field geometry: {error}")))?;
    let directory = std::env::temp_dir().join("myth-editor-gpu-field-assets");
    std::fs::create_dir_all(&directory)?;
    let path = directory.join(format!("{:x}.myth-geometry", Sha256::digest(&bytes)));
    if path.is_file() {
        if std::fs::read(&path)? != bytes {
            return Err(invalid("GPU geometry cache content differs from its hash"));
        }
        return Ok(path);
    }
    let temporary = directory.join(format!("{}.tmp", uuid::Uuid::new_v4()));
    let result = (|| -> Result<()> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        file.write_all(&bytes)?;
        file.sync_all()?;
        drop(file);
        if let Err(error) = std::fs::rename(&temporary, &path) {
            if std::fs::read(&path).ok().as_deref() != Some(bytes.as_slice()) {
                return Err(error.into());
            }
            std::fs::remove_file(&temporary)?;
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result?;
    Ok(path)
}

fn invalid(message: impl Into<String>) -> SceneIoError {
    SceneIoError::Invalid(message.into())
}

#[derive(Clone, Debug, PartialEq)]
enum DraftParameters {
    Generic(Parameters),
    Lumen(LumenParameters),
}

#[derive(Clone, Debug)]
struct Draft {
    node: String,
    source: BehaviorDocument,
    parameters: DraftParameters,
}

#[derive(Clone, Debug, Default)]
pub struct GpuLightsUiState {
    kind: FieldKind,
    draft: Option<Draft>,
    error: Option<String>,
}

impl GpuLightsUiState {
    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft
            .as_ref()
            .is_some_and(|draft| match &draft.parameters {
                DraftParameters::Generic(parameters) => {
                    !serde_json::from_value::<Parameters>(draft.source.params.clone())
                        .is_ok_and(|source| &source == parameters)
                }
                DraftParameters::Lumen(parameters) => {
                    !serde_json::from_value::<LumenParameters>(draft.source.params.clone())
                        .is_ok_and(|source| &source == parameters)
                }
            })
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| field_for_node(document, &draft.node) != Some(&draft.source))
        {
            self.draft = None;
        }
    }
}

#[derive(Debug)]
pub enum Command {
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    SelectNode(String),
}

/// Optional complete panel. Its commands use the same apply_document/Undo path
/// as other component edits; the generic SceneLogic Inspector also edits fields.
pub fn draw(
    ui: &mut Ui,
    state: &mut GpuLightsUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    editable: bool,
) -> Vec<Command> {
    state.reconcile(document);
    let mut commands = Vec::new();
    ui.strong("GPU LIGHT FIELDS");
    ui.small("Grid and Volume distribute point lights within editable dimensions. Lumen Tides is the original river-and-arch choreography.");
    let pending = state.has_pending_changes();
    ui.add_enabled_ui(editable && !pending, |ui| {
        ui.horizontal_wrapped(|ui| {
            egui::ComboBox::from_id_salt("gpu_field_kind")
                .selected_text(state.kind.label())
                .show_ui(ui, |ui| {
                    for kind in [FieldKind::Grid, FieldKind::Volume, FieldKind::LumenTides] {
                        ui.selectable_value(&mut state.kind, kind, kind.label());
                    }
                });
            let available = require_available(document);
            let response = ui.add_enabled(available.is_ok(), egui::Button::new("Create field"));
            let response = if let Err(error) = available {
                response.on_hover_text(error.to_string())
            } else {
                response
            };
            if response.clicked() {
                let result = match state.kind {
                    FieldKind::Grid => create(document, &Parameters::default()),
                    FieldKind::Volume => create(
                        document,
                        &Parameters {
                            pattern: Pattern::Volume,
                            ..Parameters::default()
                        },
                    ),
                    FieldKind::LumenTides => create_lumen(document, &LumenParameters::default()),
                };
                match result {
                    Ok((document, node)) => {
                        commands.push(Command::ReplaceDocument {
                            label: "Create GPU light field".into(),
                            document: Box::new(document),
                        });
                        commands.push(Command::SelectNode(node));
                        state.error = None;
                    }
                    Err(error) => state.error = Some(error.to_string()),
                }
            }
        });
    });
    if !pending {
        let next = selected_node
            .and_then(|node| field_for_node(document, node).map(|behavior| (node, behavior)));
        if state.draft.as_ref().map(|draft| draft.node.as_str()) != next.map(|(node, _)| node) {
            state.draft = next.and_then(|(node, behavior)| {
                let parameters = if behavior.type_id == myth_gpu_lights::TYPE_ID {
                    serde_json::from_value(behavior.params.clone()).map(DraftParameters::Generic)
                } else {
                    serde_json::from_value(behavior.params.clone()).map(DraftParameters::Lumen)
                };
                match parameters {
                    Ok(parameters) => Some(Draft {
                        node: node.into(),
                        source: behavior.clone(),
                        parameters,
                    }),
                    Err(error) => {
                        state.error = Some(error.to_string());
                        None
                    }
                }
            });
        }
    }
    let mut reset = false;
    if let Some(draft) = &mut state.draft {
        ui.separator();
        let name = document
            .nodes
            .iter()
            .find(|node| node.id == draft.node)
            .and_then(|node| node.name.as_deref())
            .unwrap_or(&draft.node);
        ui.add(egui::Label::new(name).truncate())
            .on_hover_text(name);
        if selected_node != Some(draft.node.as_str()) {
            ui.weak("Apply or reset this field's draft before editing another selection.");
        }
        ui.add_enabled_ui(editable, |ui| {
            match &mut draft.parameters {
                DraftParameters::Generic(parameters) => {
                    draw_parameters(ui, parameters);
                }
                DraftParameters::Lumen(parameters) => {
                    draw_lumen_parameters(ui, parameters);
                }
            }
            ui.horizontal(|ui| {
                if ui.button("Apply field").clicked() {
                    let result = match &draft.parameters {
                        DraftParameters::Generic(parameters) => {
                            update(document, &draft.node, parameters)
                        }
                        DraftParameters::Lumen(parameters) => {
                            update_lumen(document, &draft.node, parameters)
                        }
                    };
                    match result {
                        Ok(document) => {
                            commands.push(Command::ReplaceDocument {
                                label: "Edit GPU light field".into(),
                                document: Box::new(document),
                            });
                            state.error = None;
                            reset = true;
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
                reset |= ui.button("Reset draft").clicked();
            });
        });
        ui.weak("Use the node's Transform to position the field. Delete its node to remove the field. Light-field shadows are not generated.");
    } else {
        ui.weak("Select an emitter node to edit its field. One GPU light producer is supported per scene.");
    }
    if reset {
        state.draft = None;
    }
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    commands
}

pub fn draw_parameters(ui: &mut Ui, parameters: &mut Parameters) -> bool {
    let before = parameters.clone();
    egui::ComboBox::from_id_salt("field_pattern")
        .selected_text(match parameters.pattern {
            Pattern::Grid => "Grid",
            Pattern::Volume => "Volume",
        })
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut parameters.pattern, Pattern::Grid, "Grid");
            ui.selectable_value(&mut parameters.pattern, Pattern::Volume, "Volume");
        });
    egui::ComboBox::from_id_salt("field_palette")
        .selected_text(format!("{:?}", parameters.palette))
        .show_ui(ui, |ui| {
            for palette in [Palette::Warm, Palette::Cool, Palette::Custom] {
                ui.selectable_value(&mut parameters.palette, palette, format!("{palette:?}"));
            }
        });
    if parameters.palette == Palette::Custom {
        for (label, color) in [
            ("Start color", &mut parameters.color_start),
            ("End color", &mut parameters.color_end),
        ] {
            ui.horizontal(|ui| {
                ui.label(label);
                ui.color_edit_button_rgb(color);
            });
        }
    }
    ui.horizontal(|ui| {
        ui.label("Count");
        ui.add(egui::DragValue::new(&mut parameters.count).range(1..=myth_gpu_lights::MAX_LIGHTS));
    });
    ui.horizontal(|ui| {
        ui.label("Dimensions");
        for value in &mut parameters.extent {
            ui.add(
                egui::DragValue::new(value)
                    .speed(0.05)
                    .range(0.001..=1000.0),
            );
        }
    });
    scalar(
        ui,
        "Loop time",
        &mut parameters.time,
        0.0..=11.999_999,
        0.01,
    );
    scalar(ui, "Speed", &mut parameters.speed, -100.0..=100.0, 0.01);
    scalar(ui, "Motion", &mut parameters.motion, 0.0..=1.0, 0.01);
    scalar(
        ui,
        "Intensity per light",
        &mut parameters.intensity,
        0.0..=1000.0,
        0.01,
    );
    scalar(ui, "Range", &mut parameters.range, 0.001..=1000.0, 0.01);
    scalar(
        ui,
        "Marker size",
        &mut parameters.emitter_size,
        0.001..=1.0,
        0.001,
    );
    ui.checkbox(&mut parameters.paused, "Pause motion");
    ui.checkbox(&mut parameters.local_lights, "Local illumination");
    ui.checkbox(&mut parameters.show_emitters, "Visible markers");
    *parameters != before
}

pub fn draw_lumen_parameters(ui: &mut Ui, parameters: &mut LumenParameters) -> bool {
    let before = parameters.clone();
    ui.weak("Lumen Tides: a fixed river, vaulted canopy and two side aisles. Transform positions the complete choreography.");
    egui::ComboBox::from_id_salt("lumen_palette")
        .selected_text(format!("{:?}", parameters.preset))
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut parameters.preset, Preset::Tide, "Tide");
            ui.selectable_value(&mut parameters.preset, Preset::Afterglow, "Afterglow");
        });
    egui::ComboBox::from_id_salt("lumen_count")
        .selected_text(parameters.count.to_string())
        .show_ui(ui, |ui| {
            ui.selectable_value(&mut parameters.count, 512, "512 lights");
            ui.selectable_value(&mut parameters.count, 2048, "2048 lights");
        });
    scalar(
        ui,
        "Loop time",
        &mut parameters.time,
        0.0..=11.999_999,
        0.01,
    );
    scalar(ui, "Speed", &mut parameters.speed, -100.0..=100.0, 0.01);
    ui.checkbox(&mut parameters.paused, "Pause motion");
    ui.checkbox(&mut parameters.local_lights, "Local illumination");
    *parameters != before
}

fn scalar(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    speed: f64,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(egui::DragValue::new(value).range(range).speed(speed));
    });
}
