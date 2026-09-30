//! Authored SceneLogic data. Applying a draft emits one document transaction;
//! the application restores registered code in an isolated runtime instance.

use std::collections::BTreeMap;

use egui::{Color32, RichText, Ui};
use myth_scene_io::{
    BehaviorDocument, DayNightCycleParams, DayNightCycleState, LightKindDocument, NodeId, Result,
    SceneDocument, SceneIoError, behavior_json_value,
};

use crate::display_name;

const DAY_NIGHT: &str = "myth.day-night-cycle";

#[derive(Clone, Debug, Default)]
pub struct LogicUiState {
    selected: Option<usize>,
    associated_only: bool,
    draft: Option<LogicDraft>,
    error: Option<String>,
}

impl LogicUiState {
    #[cfg(test)]
    pub(crate) fn test_selection_and_draft(
        &self,
    ) -> (Option<usize>, Option<BehaviorDocument>, Option<String>, bool) {
        (
            self.selected,
            self.draft.as_ref().map(|draft| draft.source.clone()),
            self.draft.as_ref().map(|draft| draft.json.clone()),
            self.has_pending_changes(),
        )
    }

    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft.as_ref().is_some_and(LogicDraft::changed)
    }

    /// Observe completed document transactions even while this panel is hidden.
    /// Preserve a draft while its source is unchanged, including a failed Apply.
    pub fn reconcile(&mut self, document: &SceneDocument) {
        let Some(draft) = &self.draft else {
            return;
        };
        let current = self
            .selected
            .and_then(|index| document.behaviors.get(index));
        if current != Some(&draft.source) {
            self.draft = current.map(LogicDraft::new);
            self.error = None;
            if current.is_none() {
                self.selected = None;
            }
        }
    }
}

#[derive(Clone, Debug)]
struct LogicDraft {
    source: BehaviorDocument,
    original_json: String,
    json: String,
    raw: bool,
}

impl LogicDraft {
    fn new(source: &BehaviorDocument) -> Self {
        let json = serde_json::to_string_pretty(source).expect("behavior values serialize");
        Self {
            source: source.clone(),
            original_json: json.clone(),
            json,
            raw: source.type_id != DAY_NIGHT,
        }
    }

    fn changed(&self) -> bool {
        if self.json == self.original_json {
            return false;
        }
        // Compare both sides through the same JSON parser. Its default float
        // parser may round a serialized f32-as-f64 number by one f64 ULP; that
        // must not make freshly opened or reset drafts appear edited.
        let original: BehaviorDocument = serde_json::from_str(&self.original_json)
            .expect("the original behavior serialized successfully");
        !serde_json::from_str::<BehaviorDocument>(&self.json).is_ok_and(|value| value == original)
    }
}

#[derive(Debug)]
pub enum LogicCommand {
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    Select(NodeId),
}

/// Draw either all scene behaviors or only those declaring a reference to the
/// selected node. Logic is scene-owned; a node reference does not imply ownership.
pub fn draw(
    ui: &mut Ui,
    state: &mut LogicUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    editable: bool,
) -> Vec<LogicCommand> {
    state.reconcile(document);
    let pending = state.has_pending_changes();
    let mut commands = Vec::new();
    ui.label(RichText::new("SCENE LOGIC").strong());
    ui.small("Configuration is authored here. Logic executes during Play.");
    ui.add_enabled_ui(!pending, |ui| {
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut state.associated_only, false, "All behaviors");
            ui.selectable_value(&mut state.associated_only, true, "Selected node");
        });
    });

    let mut visible: Vec<_> = document
        .behaviors
        .iter()
        .enumerate()
        .filter(|(_, behavior)| {
            !state.associated_only
                || selected_node
                    .is_some_and(|selected| behavior.node_refs.values().any(|id| id == selected))
        })
        .map(|(index, _)| index)
        .collect();
    // Selecting another scene node must not discard a draft through the
    // associated-node filter. Keep its behavior visible until Apply or Reset.
    if pending
        && let Some(index) = state.selected
        && !visible.contains(&index)
    {
        visible.push(index);
        visible.sort_unstable();
    }
    if state.selected.is_none_or(|index| !visible.contains(&index)) {
        state.selected = visible.first().copied();
        state.draft = None;
    }
    for &index in &visible {
        let behavior = &document.behaviors[index];
        let title = if behavior.type_id == DAY_NIGHT {
            format!("{}. Day / Night Cycle", index + 1)
        } else {
            format!("{}. {}", index + 1, behavior.type_id)
        };
        let old_selected = state.selected;
        if ui
            .add_enabled_ui(!pending || state.selected == Some(index), |ui| {
                display_name::selectable_value(
                    ui,
                    &mut state.selected,
                    Some(index),
                    (index, &behavior.type_id),
                    &title,
                )
            })
            .inner
            .clicked()
            && old_selected != Some(index)
        {
            state.selected = Some(index);
            state.draft = None;
            state.error = None;
        }
    }
    if visible.is_empty() {
        ui.weak(if state.associated_only {
            "No behavior references this node. Use All behaviors to view scene logic."
        } else {
            "No scene logic. Add a Day / Night Cycle to begin."
        });
    }
    if ui
        .add_enabled(
            editable && !pending,
            egui::Button::new("+ Day / Night Cycle"),
        )
        .clicked()
    {
        match add_day_night(document, selected_node) {
            Ok(candidate) => {
                state.selected = Some(candidate.behaviors.len() - 1);
                state.associated_only = false;
                state.draft = None;
                state.error = None;
                commands.push(replace("Add Day / Night Cycle", candidate));
            }
            Err(error) => state.error = Some(error.to_string()),
        }
    }
    ui.separator();

    if let Some(index) = state.selected
        && let Some(source) = document.behaviors.get(index)
    {
        if state
            .draft
            .as_ref()
            .is_none_or(|draft| draft.source != *source)
        {
            state.draft = Some(LogicDraft::new(source));
        }
        let draft = state.draft.as_mut().expect("current behavior has a draft");
        display_name::label(ui, &source.type_id);
        ui.weak(format!(
            "Codec version {}  |  Order {}",
            source.version,
            index + 1
        ));
        if source.type_id == DAY_NIGHT {
            ui.small("Controls bound directional lights and an existing procedural sky.");
            if document
                .behaviors
                .iter()
                .filter(|b| b.type_id == DAY_NIGHT)
                .count()
                > 1
            {
                ui.colored_label(
                    Color32::YELLOW,
                    "Multiple cycles update the procedural sky in execution order.",
                );
            }
        } else {
            ui.small("Data for a codec registered by this application. Applying JSON does not load code.");
        }
        ui.add_enabled_ui(editable, |ui| {
            if source.type_id == DAY_NIGHT {
                ui.checkbox(&mut draft.raw, "Edit raw JSON");
            }
            if draft.raw {
                ui.small(
                    "Codec type and version are fixed. Edit params, state and named references.",
                );
                ui.add(
                    egui::TextEdit::multiline(&mut draft.json)
                        .code_editor()
                        .desired_rows(16)
                        .desired_width(f32::INFINITY),
                );
            } else if let Err(error) = draw_day_night(ui, draft, document) {
                ui.colored_label(Color32::LIGHT_RED, error.to_string());
                ui.small("Use Edit raw JSON to repair the draft, or Reset draft.");
            }
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(draft.changed(), egui::Button::new("Apply"))
                    .clicked()
                {
                    match replace_behavior_json(document, index, &draft.json) {
                        Ok(candidate) => {
                            state.error = None;
                            if candidate == *document {
                                // A different JSON spelling can denote the same
                                // codec value; acknowledge Apply without waiting
                                // for a document change that will never occur.
                                *draft = LogicDraft::new(source);
                            } else {
                                commands.push(replace("Edit SceneLogic", candidate));
                            }
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
                if ui.button("Reset draft").clicked() {
                    *draft = LogicDraft::new(source);
                    state.error = None;
                }
                if ui
                    .add_enabled(!draft.changed(), egui::Button::new("Remove behavior"))
                    .clicked()
                {
                    let mut candidate = document.clone();
                    candidate.behaviors.remove(index);
                    match candidate.validate() {
                        Ok(()) => commands.push(replace("Remove SceneLogic", candidate)),
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
            });
        });
        if draft.changed() {
            ui.small(
                "Unapplied draft. Apply or Reset before switching behaviors or saving the scene.",
            );
        }
        if !source.node_refs.is_empty() || !source.asset_refs.is_empty() {
            ui.separator();
            ui.label("Declared references");
            for (name, id) in &source.node_refs {
                if display_name::small_button(
                    ui,
                    ("logic_node_ref", index, name, id),
                    &format!("{name}: {}", node_label(document, id)),
                )
                .clicked()
                {
                    commands.push(LogicCommand::Select(id.clone()));
                }
            }
            for (name, reference) in &source.asset_refs {
                display_name::label(
                    ui,
                    &format!("{name}: {} ({:?})", reference.asset, reference.kind),
                );
            }
        }
    }
    if let Some(error) = &state.error {
        ui.separator();
        ui.colored_label(Color32::LIGHT_RED, error);
    }
    commands
}

fn replace(label: &str, document: SceneDocument) -> LogicCommand {
    LogicCommand::ReplaceDocument {
        label: label.into(),
        document: Box::new(document),
    }
}

fn draw_day_night(ui: &mut Ui, draft: &mut LogicDraft, document: &SceneDocument) -> Result<()> {
    let mut behavior: BehaviorDocument = serde_json::from_str(&draft.json)?;
    let mut params: DayNightCycleParams = serde_json::from_value(behavior.params.clone())?;
    let mut clock: DayNightCycleState = serde_json::from_value(
        behavior
            .state
            .clone()
            .ok_or_else(|| invalid("clock state is required"))?,
    )?;
    let before = (params.clone(), clock.clone(), behavior.node_refs.clone());
    egui::CollapsingHeader::new("Clock and location")
        .default_open(true)
        .show(ui, |ui| {
            ui.checkbox(&mut params.auto_tick, "Advance clock during Play")
                .on_hover_text(
                    "Stopping the clock still evaluates sky and light values at the chosen time.",
                );
            number(
                ui,
                "Time of day (hours)",
                &mut clock.time_of_day,
                0.0..=23.999,
                0.02,
            );
            number(
                ui,
                "Day count",
                &mut clock.day_count,
                f32::MIN..=f32::MAX,
                0.1,
            );
            number(
                ui,
                "Latitude (degrees)",
                &mut params.latitude,
                -90.0..=90.0,
                0.1,
            );
            number(
                ui,
                "Hours / second",
                &mut params.time_speed,
                f32::MIN..=f32::MAX,
                0.01,
            );
            ui.weak("Negative speed runs the clock backward. Day count controls lunar phase.");
        });
    egui::CollapsingHeader::new("Sun and moon")
        .default_open(true)
        .show(ui, |ui| {
            light_reference(ui, document, &mut behavior, "sun");
            light_reference(ui, document, &mut behavior, "moon");
            number(
                ui,
                "Sun intensity",
                &mut params.sun_day_intensity,
                0.0..=f32::MAX,
                0.1,
            );
            number(
                ui,
                "Moon intensity",
                &mut params.moon_night_intensity,
                0.0..=f32::MAX,
                0.01,
            );
            number(
                ui,
                "Sun distance",
                &mut params.sun_distance,
                0.001..=f32::MAX,
                1.0,
            );
            number(
                ui,
                "Moon distance",
                &mut params.moon_distance,
                0.001..=f32::MAX,
                1.0,
            );
        });
    if before != (params.clone(), clock.clone(), behavior.node_refs.clone()) {
        behavior.params = behavior_json_value(&params)?;
        behavior.state = Some(behavior_json_value(&clock)?);
        draft.json = serde_json::to_string_pretty(&behavior)?;
    }
    Ok(())
}

fn number(
    ui: &mut Ui,
    label: &str,
    value: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    speed: f64,
) {
    ui.horizontal(|ui| {
        ui.label(label);
        ui.add(
            egui::DragValue::new(value)
                .range(range)
                .clamp_existing_to_range(false)
                .speed(speed),
        );
    });
}

fn light_reference(
    ui: &mut Ui,
    document: &SceneDocument,
    behavior: &mut BehaviorDocument,
    name: &str,
) {
    let mut selected = behavior.node_refs.get(name).cloned();
    ui.horizontal(|ui| {
        ui.label(if name == "sun" {
            "Sun light"
        } else {
            "Moon light"
        });
        let full = selected
            .as_deref()
            .map_or_else(|| "None".into(), |id| node_label(document, id));
        display_name::combo_box(ui, ("logic_light", name), &full, |ui| {
            display_name::selectable_value(ui, &mut selected, None, None::<&str>, "None");
            for node in &document.nodes {
                if node
                    .light
                    .as_ref()
                    .is_some_and(|light| matches!(light.kind, LightKindDocument::Directional))
                {
                    display_name::selectable_value(
                        ui,
                        &mut selected,
                        Some(node.id.clone()),
                        Some(&node.id),
                        &node_label(document, &node.id),
                    );
                }
            }
        });
    });
    if let Some(id) = selected {
        behavior.node_refs.insert(name.into(), id);
    } else {
        behavior.node_refs.remove(name);
    }
}

fn node_label(document: &SceneDocument, id: &str) -> String {
    display_name::node_name(
        document
            .nodes
            .iter()
            .find(|node| node.id == id)
            .and_then(|node| node.name.as_deref()),
        id,
    )
}

/// Validate registered schemas before issuing any runtime work. Directional
/// reference types can be checked on document data without loading resources.
pub fn validate_logic_edit(document: &SceneDocument) -> Result<()> {
    document.validate()?;
    crate::workflow::registries()
        .behaviors
        .validate(&document.behaviors)?;
    let mut writers = BTreeMap::new();
    for (index, behavior) in document.behaviors.iter().enumerate() {
        if behavior.type_id != DAY_NIGHT {
            continue;
        }
        for (name, id) in &behavior.node_refs {
            if !document.nodes.iter().any(|node| {
                node.id == *id
                    && node
                        .light
                        .as_ref()
                        .is_some_and(|light| matches!(light.kind, LightKindDocument::Directional))
            }) {
                return Err(invalid(format!(
                    "{name} must reference a directional light: '{id}'"
                )));
            }
            if let Some((previous_index, previous_name)) = writers.insert(id, (index, name)) {
                return Err(invalid(format!(
                    "light '{id}' is already controlled by behavior {} ({previous_name}); behavior {} ({name}) conflicts",
                    previous_index + 1,
                    index + 1
                )));
            }
        }
    }
    Ok(())
}

fn add_day_night(document: &SceneDocument, selected_node: Option<&str>) -> Result<SceneDocument> {
    let mut candidate = document.clone();
    let mut behavior = BehaviorDocument {
        type_id: DAY_NIGHT.into(),
        version: 1,
        params: behavior_json_value(&DayNightCycleParams::default())?,
        state: Some(behavior_json_value(&DayNightCycleState::default())?),
        node_refs: BTreeMap::new(),
        asset_refs: BTreeMap::new(),
    };
    if let Some(id) = selected_node
        && document.nodes.iter().any(|node| {
            node.id == id
                && node
                    .light
                    .as_ref()
                    .is_some_and(|light| matches!(light.kind, LightKindDocument::Directional))
        })
        && !document
            .behaviors
            .iter()
            .filter(|item| item.type_id == DAY_NIGHT)
            .any(|item| item.node_refs.values().any(|other| other == id))
    {
        behavior.node_refs.insert("sun".into(), id.into());
    }
    candidate.behaviors.push(behavior);
    validate_logic_edit(&candidate)?;
    Ok(candidate)
}

fn replace_behavior_json(
    document: &SceneDocument,
    index: usize,
    json: &str,
) -> Result<SceneDocument> {
    let original = document
        .behaviors
        .get(index)
        .ok_or_else(|| invalid("behavior was removed"))?;
    let behavior: BehaviorDocument = serde_json::from_str(json)?;
    if behavior.type_id != original.type_id || behavior.version != original.version {
        return Err(invalid(
            "codec type and version cannot be changed by a data edit",
        ));
    }
    let mut candidate = document.clone();
    candidate.behaviors[index] = behavior;
    validate_logic_edit(&candidate)?;
    if candidate.behaviors[index].type_id == DAY_NIGHT {
        // Only this explicitly applied behavior is normalized to its codec's
        // f32 representation; other behaviors and authored fields stay intact.
        let value = &mut candidate.behaviors[index];
        let params: DayNightCycleParams = serde_json::from_value(value.params.clone())?;
        let clock: DayNightCycleState = serde_json::from_value(
            value
                .state
                .clone()
                .ok_or_else(|| invalid("clock state is required"))?,
        )?;
        value.params = behavior_json_value(&params)?;
        value.state = Some(behavior_json_value(&clock)?);
    }
    Ok(candidate)
}

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("SceneLogic: {message}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::scene::Light;
    use myth_scene_io::{LightDocument, NodeDocument};
    use serde_json::json;

    fn scene_with_lights() -> SceneDocument {
        let mut document = SceneDocument::new();
        for id in ["sun", "moon"] {
            let mut node = NodeDocument::new(id);
            node.light = Some(
                LightDocument::from_runtime(&Light::new_directional(glam::Vec3::ONE, 1.0)).unwrap(),
            );
            document.nodes.push(node);
            document.roots.push(id.into());
        }
        document
    }

    #[tokio::test]
    async fn day_night_form_document_survives_io_and_runtime_restore() {
        let mut document = add_day_night(&scene_with_lights(), Some("sun")).unwrap();
        document.behaviors[0]
            .node_refs
            .insert("moon".into(), "moon".into());
        document.behaviors[0].params["latitude"] = behavior_json_value(&31.2_f32).unwrap();
        document.behaviors[0].params["time_speed"] = json!(-0.5);
        document.behaviors[0].state = Some(json!({"time_of_day": 18.75, "day_count": 42.5}));
        validate_logic_edit(&document).unwrap();
        let decoded = SceneDocument::from_json(&document.to_json().unwrap()).unwrap();
        let mut loaded = decoded
            .instantiate_with_registries(".", &crate::workflow::registries())
            .await
            .unwrap();
        let snapshot = loaded.snapshot().unwrap();
        assert_eq!(snapshot.behaviors, document.behaviors);
    }

    #[test]
    fn conflicts_and_wrong_light_kinds_leave_the_original_document_unchanged() {
        let original = add_day_night(&scene_with_lights(), Some("sun")).unwrap();
        let mut behavior = original.behaviors[0].clone();
        behavior.node_refs.insert("moon".into(), "sun".into());
        assert!(
            replace_behavior_json(&original, 0, &serde_json::to_string(&behavior).unwrap())
                .is_err()
        );
        assert_eq!(original.behaviors[0].node_refs.len(), 1);

        let mut wrong_kind = original.clone();
        wrong_kind.nodes[0].light.as_mut().unwrap().kind = LightKindDocument::Point { range: 10.0 };
        assert!(validate_logic_edit(&wrong_kind).is_err());
        let mut dangling = original.clone();
        dangling.behaviors[0]
            .node_refs
            .insert("moon".into(), "missing".into());
        assert!(validate_logic_edit(&dangling).is_err());
        let mut two_writers = original.clone();
        two_writers.behaviors.push(original.behaviors[0].clone());
        assert!(validate_logic_edit(&two_writers).is_err());
    }

    #[test]
    fn invalid_params_and_clock_are_rejected_before_a_command_is_emitted() {
        let original = add_day_night(&scene_with_lights(), None).unwrap();
        for invalid_params in [json!(91.0), json!(null), json!("north")] {
            let mut behavior = original.behaviors[0].clone();
            behavior.params["latitude"] = invalid_params;
            assert!(
                replace_behavior_json(&original, 0, &serde_json::to_string(&behavior).unwrap())
                    .is_err()
            );
        }
        for state in [None, Some(json!({"time_of_day": 24.0, "day_count": 0.0}))] {
            let mut behavior = original.behaviors[0].clone();
            behavior.state = state;
            assert!(
                replace_behavior_json(&original, 0, &serde_json::to_string(&behavior).unwrap())
                    .is_err()
            );
        }
        assert!(replace_behavior_json(&original, 0, "{").is_err());
    }

    #[test]
    fn raw_json_cannot_change_codec_identity_or_bypass_unknown_registration() {
        let original = add_day_night(&scene_with_lights(), None).unwrap();
        let mut unknown = original.behaviors[0].clone();
        unknown.type_id = "project.unregistered".into();
        let json = serde_json::to_string(&unknown).unwrap();
        assert!(replace_behavior_json(&original, 0, &json).is_err());
        let mut document = original.clone();
        document.behaviors[0] = unknown;
        assert!(matches!(
            replace_behavior_json(&document, 0, &json),
            Err(SceneIoError::Unsupported(_))
        ));
        let mut wrong_version = original.behaviors[0].clone();
        wrong_version.version = 2;
        assert!(
            replace_behavior_json(
                &original,
                0,
                &serde_json::to_string(&wrong_version).unwrap()
            )
            .is_err()
        );
    }

    #[test]
    fn adding_a_cycle_only_binds_an_available_directional_selection() {
        let document = add_day_night(&scene_with_lights(), Some("sun")).unwrap();
        assert_eq!(document.behaviors[0].node_refs["sun"], "sun");
        let second = add_day_night(&document, Some("sun")).unwrap();
        assert!(second.behaviors[1].node_refs.is_empty());
        let missing = add_day_night(&scene_with_lights(), Some("missing")).unwrap();
        assert!(missing.behaviors[0].node_refs.is_empty());
    }

    #[test]
    fn completed_apply_reconciles_even_while_a_panel_is_hidden() {
        let original = add_day_night(&scene_with_lights(), Some("sun")).unwrap();
        let mut draft = LogicDraft::new(&original.behaviors[0]);
        let mut edited = original.behaviors[0].clone();
        edited.params["latitude"] = json!(31.2);
        draft.json = serde_json::to_string_pretty(&edited).unwrap();
        let mut state = LogicUiState {
            selected: Some(0),
            associated_only: true,
            draft: Some(draft),
            error: None,
        };
        state.reconcile(&original);
        assert!(state.has_pending_changes());
        let ctx = egui::Context::default();
        let _ = ctx.run_ui(egui::RawInput::default(), |root| {
            egui::CentralPanel::default().show_inside(root, |ui| {
                assert!(draw(ui, &mut state, &original, Some("moon"), true).is_empty());
            });
        });
        assert!(state.has_pending_changes());
        assert_eq!(state.selected, Some(0));
        let applied =
            replace_behavior_json(&original, 0, &state.draft.as_ref().unwrap().json).unwrap();
        assert_eq!(
            applied.behaviors[0].params["latitude"],
            behavior_json_value(&31.2_f32).unwrap()
        );
        assert_eq!(
            applied.behaviors[0].node_refs,
            original.behaviors[0].node_refs
        );
        state.reconcile(&applied);
        assert!(!state.has_pending_changes());
        assert_eq!(state.draft.as_ref().unwrap().source, applied.behaviors[0]);
    }

    #[test]
    fn opening_and_reformatting_a_draft_do_not_mark_float_rounding_as_an_edit() {
        let document = add_day_night(&scene_with_lights(), None).unwrap();
        let mut draft = LogicDraft::new(&document.behaviors[0]);
        assert!(!draft.changed());
        draft.json = serde_json::to_string(&document.behaviors[0]).unwrap();
        assert!(!draft.changed());
        let mut changed = document.behaviors[0].clone();
        changed.params["time_speed"] = json!(1.0);
        draft.json = serde_json::to_string(&changed).unwrap();
        assert!(draft.changed());
    }
}
