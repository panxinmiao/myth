//! Metadata-driven behavior fields. This module displays data and never loads code.

use egui::Ui;
use myth_scene_io::{
    AssetDocument, BehaviorAssetKind, BehaviorAssetReference, BehaviorDocument, BehaviorFieldKind,
    BehaviorOwner, BehaviorOwnerPolicy, BehaviorPhase, BehaviorTypeDescriptor, SceneDocument,
};
use serde_json::{Value, json};

use crate::ui::display_name;

pub fn draw_metadata(
    ui: &mut Ui,
    behavior: &mut BehaviorDocument,
    document: &SceneDocument,
    policy: BehaviorOwnerPolicy,
) -> bool {
    let before = (behavior.enabled, behavior.phase, behavior.owner.clone());
    ui.checkbox(&mut behavior.enabled, "Enabled during Play");
    ui.horizontal(|ui| {
        ui.label("Execution phase");
        egui::ComboBox::from_id_salt("behavior_phase")
            .selected_text(match behavior.phase {
                BehaviorPhase::BeforeAnimation => "Before animation",
                BehaviorPhase::AfterAnimation => "After animation",
            })
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut behavior.phase, BehaviorPhase::BeforeAnimation, "Before animation");
                ui.selectable_value(&mut behavior.phase, BehaviorPhase::AfterAnimation, "After animation");
            }).response.on_hover_text("Animation controls run before sampling; camera follow and final pose adjustments run after animation.");
    });
    ui.horizontal(|ui| {
        ui.label("Owner");
        let label = match &behavior.owner {
            BehaviorOwner::Scene => "Scene".into(),
            BehaviorOwner::Node(id) => node_label(document, id),
        };
        display_name::combo_box(ui, "behavior_owner", &label, |ui| {
            if policy != BehaviorOwnerPolicy::Node {
                display_name::selectable_value(
                    ui,
                    &mut behavior.owner,
                    BehaviorOwner::Scene,
                    "scene",
                    "Scene",
                );
            }
            if policy != BehaviorOwnerPolicy::Scene {
                for node in &document.nodes {
                    display_name::selectable_value(
                        ui,
                        &mut behavior.owner,
                        BehaviorOwner::Node(node.id.clone()),
                        &node.id,
                        &node_label(document, &node.id),
                    );
                }
            }
        });
    });
    before != (behavior.enabled, behavior.phase, behavior.owner.clone())
}

pub fn draw_references(
    ui: &mut Ui,
    behavior: &mut BehaviorDocument,
    document: &SceneDocument,
    descriptor: &BehaviorTypeDescriptor,
) -> bool {
    let mut changed = false;
    for field in &descriptor.node_refs {
        let mut selected = behavior.node_refs.get(&field.name).cloned();
        let old = selected.clone();
        ui.horizontal(|ui| {
            ui.label(required_label(&field.label, field.required));
            let label = selected
                .as_deref()
                .map_or_else(|| "None".into(), |id| node_label(document, id));
            display_name::combo_box(ui, ("behavior_node", &field.name), &label, |ui| {
                display_name::selectable_value(ui, &mut selected, None, "none", "None");
                for node in &document.nodes {
                    display_name::selectable_value(
                        ui,
                        &mut selected,
                        Some(node.id.clone()),
                        &node.id,
                        &node_label(document, &node.id),
                    );
                }
            });
        });
        if selected != old {
            if let Some(id) = selected {
                behavior.node_refs.insert(field.name.clone(), id);
            } else {
                behavior.node_refs.remove(&field.name);
            }
            changed = true;
        }
    }
    for field in &descriptor.asset_refs {
        let mut selected = behavior
            .asset_refs
            .get(&field.name)
            .map(|reference| reference.asset.clone());
        let old = selected.clone();
        ui.horizontal(|ui| {
            ui.label(required_label(&field.label, field.required));
            let label = selected.clone().unwrap_or_else(|| "None".into());
            display_name::combo_box(ui, ("behavior_asset", &field.name), &label, |ui| {
                display_name::selectable_value(ui, &mut selected, None, "none", "None");
                for (id, asset) in &document.assets {
                    if asset_matches(asset, field.kind) {
                        display_name::selectable_value(ui, &mut selected, Some(id.clone()), id, id);
                    }
                }
            });
        });
        if selected != old {
            if let Some(asset) = selected {
                behavior.asset_refs.insert(
                    field.name.clone(),
                    BehaviorAssetReference {
                        asset,
                        kind: field.kind,
                    },
                );
            } else {
                behavior.asset_refs.remove(&field.name);
            }
            changed = true;
        }
    }
    changed
}

pub fn draw_fields(
    ui: &mut Ui,
    behavior: &mut BehaviorDocument,
    descriptor: &BehaviorTypeDescriptor,
) -> bool {
    let Some(params) = behavior.params.as_object_mut() else {
        ui.colored_label(
            egui::Color32::LIGHT_RED,
            "Parameters must be a JSON object. Use raw JSON to repair them.",
        );
        return false;
    };
    let mut changed = false;
    for field in &descriptor.fields {
        ui.push_id(&field.name, |ui| {
            let value = params.get(&field.name).cloned().unwrap_or(Value::Null);
            let mut next = None;
            ui.horizontal_wrapped(|ui| {
                ui.label(&field.label).on_hover_text(&field.description);
                match &field.kind {
                    BehaviorFieldKind::Bool => {
                        let mut current = value.as_bool().unwrap_or(false);
                        if ui.checkbox(&mut current, "").changed() {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Float { min, max, step } => {
                        let mut current = value.as_f64().unwrap_or(0.0);
                        if ui
                            .add(
                                egui::DragValue::new(&mut current)
                                    .speed(*step)
                                    .range(min.unwrap_or(-f64::MAX)..=max.unwrap_or(f64::MAX))
                                    .clamp_existing_to_range(false),
                            )
                            .changed()
                        {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Int { min, max } => {
                        let mut current = value.as_i64().unwrap_or(0);
                        if ui
                            .add(
                                egui::DragValue::new(&mut current)
                                    .range(min.unwrap_or(i64::MIN)..=max.unwrap_or(i64::MAX))
                                    .clamp_existing_to_range(false),
                            )
                            .changed()
                        {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::String => {
                        let mut current = value.as_str().unwrap_or_default().to_owned();
                        if ui
                            .add(egui::TextEdit::singleline(&mut current).desired_width(180.0))
                            .changed()
                        {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Enum { variants } => {
                        let mut current = value.as_str().unwrap_or_default().to_owned();
                        let old = current.clone();
                        display_name::combo_box(ui, "enum", &old, |ui| {
                            for variant in variants {
                                display_name::selectable_value(
                                    ui,
                                    &mut current,
                                    variant.clone(),
                                    variant,
                                    variant,
                                );
                            }
                        });
                        if current != old {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Vec3 => {
                        let mut current = array::<3>(&value);
                        let mut edited = false;
                        for (index, component) in current.iter_mut().enumerate() {
                            edited |= ui
                                .add(
                                    egui::DragValue::new(component)
                                        .speed(0.02)
                                        .prefix(["X ", "Y ", "Z "][index]),
                                )
                                .changed();
                        }
                        if edited {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Color3 => {
                        let mut current = array::<3>(&value);
                        if ui.color_edit_button_rgb(&mut current).changed() {
                            next = Some(json!(current));
                        }
                    }
                    BehaviorFieldKind::Color4 => {
                        let mut current = array::<4>(&value);
                        if ui
                            .color_edit_button_rgba_unmultiplied(&mut current)
                            .changed()
                        {
                            next = Some(json!(current));
                        }
                    }
                }
            });
            if let Some(next) = next {
                params.insert(field.name.clone(), next);
                changed = true;
            }
        });
    }
    changed
}

fn array<const N: usize>(value: &Value) -> [f32; N] {
    std::array::from_fn(|index| value.get(index).and_then(Value::as_f64).unwrap_or(0.0) as f32)
}

fn required_label(label: &str, required: bool) -> String {
    if required {
        format!("{label} *")
    } else {
        label.into()
    }
}

fn asset_matches(asset: &AssetDocument, kind: BehaviorAssetKind) -> bool {
    matches!(
        (asset, kind),
        (AssetDocument::Geometry(_), BehaviorAssetKind::Geometry)
            | (AssetDocument::Material(_), BehaviorAssetKind::Material)
            | (AssetDocument::Texture(_), BehaviorAssetKind::Texture)
            | (AssetDocument::Gaussian(_), BehaviorAssetKind::Gaussian)
    )
}

#[must_use]
pub fn node_label(document: &SceneDocument, id: &str) -> String {
    display_name::node_name(
        document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.name.as_deref()),
        id,
    )
}
