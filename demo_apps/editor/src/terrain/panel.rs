use myth_scene_io::{AssetDocument, SceneDocument, TerrainContentPrototypeDocument};
use myth_terrain::edit::{TerrainBrush, TerrainBrushOperation};
use std::collections::BTreeMap;

#[derive(Debug, Clone)]
pub enum TerrainCommand {
    Load,
    LoadSelected,
    SaveRecovery,
    Brush(TerrainBrush),
    Undo,
    Redo,
    Preview,
    Apply,
    Discard,
    BindingsChanged,
}
#[derive(Debug, Clone)]
pub struct TerrainUiState {
    pub source_path: String,
    pub recovery_path: String,
    pub output_directory: String,
    pub target_node: String,
    pub bindings_target: Option<String>,
    pub prototype_slots: Vec<String>,
    pub content_bindings: BTreeMap<String, TerrainContentPrototypeDocument>,
    pub center: [i64; 2],
    pub radius: f64,
    pub height_delta: f64,
    pub layer_id: u32,
    pub weight: u8,
    pub namespace: String,
    pub density: u8,
    pub excluded: bool,
    pub mode: u8,
    pub loaded: bool,
    pub pending: bool,
    pub preview: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub status: String,
}
impl Default for TerrainUiState {
    fn default() -> Self {
        Self {
            source_path: String::new(),
            recovery_path: String::new(),
            output_directory: String::new(),
            target_node: String::new(),
            bindings_target: None,
            prototype_slots: Vec::new(),
            content_bindings: BTreeMap::new(),
            center: [0; 2],
            radius: 4.0,
            height_delta: 1.0,
            layer_id: 1,
            weight: 255,
            namespace: String::new(),
            density: 255,
            excluded: false,
            mode: 0,
            loaded: false,
            pending: false,
            preview: false,
            can_undo: false,
            can_redo: false,
            status: String::new(),
        }
    }
}
pub fn draw(
    ui: &mut egui::Ui,
    state: &mut TerrainUiState,
    document: &SceneDocument,
    editable: bool,
) -> Vec<TerrainCommand> {
    let mut commands = Vec::new();
    ui.heading("Terrain");
    ui.label("Load a source terrain, sample JSON or complete terrain recovery file.");
    ui.add_enabled_ui(editable, |ui| {
        ui.horizontal(|ui| {
            ui.label("Source / recovery");
            ui.text_edit_singleline(&mut state.source_path);
            if ui.button("Load").clicked() {
                commands.push(TerrainCommand::Load);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Target");
            egui::ComboBox::from_id_salt("terrain-target")
                .selected_text(if state.target_node.is_empty() {
                    "New terrain"
                } else {
                    state.target_node.as_str()
                })
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.target_node, String::new(), "New terrain");
                    for node in &document.nodes {
                        if node.terrain.is_some() {
                            ui.selectable_value(
                                &mut state.target_node,
                                node.id.clone(),
                                node.name.as_deref().unwrap_or(&node.id),
                            );
                        }
                    }
                });
            if ui
                .add_enabled(
                    !state.target_node.is_empty(),
                    egui::Button::new("Load target source"),
                )
                .clicked()
            {
                commands.push(TerrainCommand::LoadSelected);
            }
        });
        ui.horizontal(|ui| {
            ui.label("Build directory");
            ui.text_edit_singleline(&mut state.output_directory);
        });
        ui.horizontal(|ui| {
            ui.label("Recovery destination");
            ui.text_edit_singleline(&mut state.recovery_path);
        });
        if state.bindings_target.as_deref() != Some(state.target_node.as_str()) {
            let was_initialized = state.bindings_target.is_some();
            state.content_bindings = document
                .nodes
                .iter()
                .find(|node| node.id == state.target_node)
                .and_then(|node| node.terrain.as_ref())
                .map(|terrain| terrain.content_bindings.clone())
                .unwrap_or_default();
            state.bindings_target = Some(state.target_node.clone());
            if was_initialized && state.loaded {
                state.preview = false;
                commands.push(TerrainCommand::BindingsChanged);
            }
        }
        ui.add_enabled_ui(state.loaded, |ui| {
            if !state.prototype_slots.is_empty() {
                ui.separator();
                ui.label("Surface prototype bindings");
                let mut changed = false;
                for slot in &state.prototype_slots {
                    let binding = state
                        .content_bindings
                        .entry(slot.clone())
                        .or_insert_with(|| TerrainContentPrototypeDocument {
                            geometry: String::new(),
                            material: String::new(),
                        });
                    ui.push_id(slot, |ui| {
                        ui.label(slot);
                        ui.horizontal(|ui| {
                            egui::ComboBox::from_id_salt("prototype-geometry")
                                .selected_text(if binding.geometry.is_empty() {
                                    "Select geometry"
                                } else {
                                    &binding.geometry
                                })
                                .show_ui(ui, |ui| {
                                    for (id, asset) in &document.assets {
                                        if matches!(asset, AssetDocument::Geometry(_)) {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut binding.geometry,
                                                    id.clone(),
                                                    id,
                                                )
                                                .changed();
                                        }
                                    }
                                });
                            egui::ComboBox::from_id_salt("prototype-material")
                                .selected_text(if binding.material.is_empty() {
                                    "Select material"
                                } else {
                                    &binding.material
                                })
                                .show_ui(ui, |ui| {
                                    for (id, asset) in &document.assets {
                                        if matches!(asset, AssetDocument::Material(_)) {
                                            changed |= ui
                                                .selectable_value(
                                                    &mut binding.material,
                                                    id.clone(),
                                                    id,
                                                )
                                                .changed();
                                        }
                                    }
                                });
                        });
                    });
                }
                if changed {
                    state.preview = false;
                    commands.push(TerrainCommand::BindingsChanged);
                }
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.label("Global cell X / Z");
                ui.add(egui::DragValue::new(&mut state.center[0]));
                ui.add(egui::DragValue::new(&mut state.center[1]));
                ui.label("Radius m");
                ui.add(
                    egui::DragValue::new(&mut state.radius)
                        .range(0.0..=100_000.0)
                        .speed(0.25),
                );
            });
            ui.horizontal_wrapped(|ui| {
                for (mode, name) in [
                    (0, "Height"),
                    (1, "Hole"),
                    (2, "Solid"),
                    (3, "Weight"),
                    (4, "Distribution"),
                ] {
                    ui.selectable_value(&mut state.mode, mode, name);
                }
            });
            let operation = match state.mode {
                1 => TerrainBrushOperation::Coverage { value: 1 },
                2 => TerrainBrushOperation::Coverage { value: 0 },
                3 => {
                    ui.horizontal(|ui| {
                        ui.label("Layer ID");
                        ui.add(egui::DragValue::new(&mut state.layer_id));
                        ui.label("Weight");
                        ui.add(egui::DragValue::new(&mut state.weight));
                    });
                    TerrainBrushOperation::Weight {
                        layer_id: state.layer_id,
                        value: state.weight,
                    }
                }
                4 => {
                    ui.horizontal(|ui| {
                        ui.label("Namespace UUID");
                        ui.text_edit_singleline(&mut state.namespace);
                        ui.label("Density");
                        ui.add(egui::DragValue::new(&mut state.density));
                        ui.checkbox(&mut state.excluded, "Excluded");
                    });
                    TerrainBrushOperation::Distribution {
                        namespace: state.namespace.clone(),
                        density: state.density,
                        excluded: Some(state.excluded),
                    }
                }
                _ => {
                    ui.horizontal(|ui| {
                        ui.label("Height change m");
                        ui.add(egui::DragValue::new(&mut state.height_delta).speed(0.1));
                    });
                    TerrainBrushOperation::HeightDelta {
                        meters: state.height_delta,
                    }
                }
            };
            ui.horizontal(|ui| {
                if ui.button("Apply brush").clicked() {
                    commands.push(TerrainCommand::Brush(TerrainBrush {
                        center_base_cell: state.center,
                        radius_m: state.radius,
                        operation,
                    }));
                }
                if ui
                    .add_enabled(state.can_undo, egui::Button::new("Undo brush"))
                    .clicked()
                {
                    commands.push(TerrainCommand::Undo);
                }
                if ui
                    .add_enabled(state.can_redo, egui::Button::new("Redo brush"))
                    .clicked()
                {
                    commands.push(TerrainCommand::Redo);
                }
                if ui.button("Build preview").clicked() {
                    commands.push(TerrainCommand::Preview);
                }
                if ui
                    .add_enabled(state.preview, egui::Button::new("Apply to scene"))
                    .clicked()
                {
                    commands.push(TerrainCommand::Apply);
                }
                if ui.button("Save recovery").clicked() {
                    commands.push(TerrainCommand::SaveRecovery);
                }
                if ui.button("Discard workspace").clicked() {
                    commands.push(TerrainCommand::Discard);
                }
            });
        });
    });
    if !state.status.is_empty() {
        ui.label(&state.status);
    }
    commands
}
