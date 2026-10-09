//! Authored SceneLogic data. Applying a draft emits one document transaction;
//! the application restores registered code in an isolated runtime instance.

use std::collections::BTreeMap;
use std::sync::Arc;

use egui::{Color32, RichText, Ui};
use myth_scene_io::{
    BehaviorCatalog, BehaviorDocument, BehaviorOwner, BehaviorOwnerPolicy, BehaviorTypeDescriptor,
    DayNightCycleParams, DayNightCycleState, LightKindDocument, NodeId, Result, SceneDocument,
    SceneIoError, behavior_json_value,
};

use crate::ui::display_name;

const DAY_NIGHT: &str = "myth.day-night-cycle";

#[derive(Clone, Debug)]
pub struct LogicUiState {
    selected: Option<String>,
    associated_only: bool,
    draft: Option<LogicDraft>,
    error: Option<String>,
    catalog: Arc<BehaviorCatalog>,
    new_type: Option<String>,
    new_behavior: Option<BehaviorDocument>,
}

impl Default for LogicUiState {
    fn default() -> Self {
        Self {
            selected: None,
            associated_only: false,
            draft: None,
            error: None,
            catalog: Arc::new(crate::scene::workflow::builtin_behavior_catalog()),
            new_type: None,
            new_behavior: None,
        }
    }
}

impl LogicUiState {
    #[cfg(test)]
    pub(crate) fn test_selection_and_draft(
        &self,
    ) -> (
        Option<String>,
        Option<BehaviorDocument>,
        Option<String>,
        bool,
    ) {
        (
            self.selected.clone(),
            self.draft.as_ref().map(|draft| draft.source.clone()),
            self.draft.as_ref().map(|draft| draft.json.clone()),
            self.has_pending_changes(),
        )
    }

    pub fn select_behavior(&mut self, id: &str) {
        self.selected = Some(id.into());
        self.associated_only = false;
        self.draft = None;
    }

    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft.as_ref().is_some_and(LogicDraft::changed)
    }

    /// Install a host's metadata catalog. This never loads code or discards an
    /// unapplied behavior draft; newly compiled types appear on the next frame.
    pub fn set_catalog(&mut self, catalog: BehaviorCatalog) -> Result<()> {
        catalog.validate()?;
        self.catalog = Arc::new(catalog);
        self.new_type = None;
        self.new_behavior = None;
        Ok(())
    }

    pub fn reset_catalog(&mut self) {
        self.catalog = Arc::new(crate::scene::workflow::builtin_behavior_catalog());
        self.new_type = None;
        self.new_behavior = None;
    }

    #[must_use]
    pub fn catalog(&self) -> &BehaviorCatalog {
        &self.catalog
    }

    #[must_use]
    pub fn selected_behavior(&self) -> Option<&str> {
        self.selected.as_deref()
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        let Some(id) = self.selected.as_deref() else {
            return;
        };
        let current = document.behaviors.iter().find(|behavior| behavior.id == id);
        if self
            .draft
            .as_ref()
            .is_some_and(|draft| current != Some(&draft.source))
        {
            self.draft = current.map(LogicDraft::new);
            self.error = None;
        }
        if current.is_none() {
            self.selected = None;
            self.draft = None;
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
            raw: false,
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
    CreateType,
    ProjectCode,
    ViewSource(String),
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    Select(NodeId),
}

/// Edit behavior data by stable instance ID. Host catalog metadata controls the
/// fields and creation choices; unavailable implementations remain editable.
pub fn draw(
    ui: &mut Ui,
    state: &mut LogicUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    editable: bool,
) -> Vec<LogicCommand> {
    state.reconcile(document);
    let pending = state.has_pending_changes();
    let catalog = Arc::new(crate::scene::workflow::inspection_behavior_catalog(
        document,
        &state.catalog,
    ));
    let mut commands = Vec::new();
    ui.label(RichText::new("SCENE LOGIC").strong());
    ui.small("Behavior configuration is authored here. Code runs during Play.");
    ui.horizontal_wrapped(|ui| {
        if ui
            .button("New Rust behavior...")
            .on_hover_text(
                "Create a project Rust behavior type, then Build to make it available below",
            )
            .clicked()
        {
            commands.push(LogicCommand::CreateType);
        }
        if ui
            .button("Project code")
            .on_hover_text("View the project's entry point and behavior registration code")
            .clicked()
        {
            commands.push(LogicCommand::ProjectCode);
        }
    });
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
                || selected_node.is_some_and(|selected| {
                    matches!(&behavior.owner, BehaviorOwner::Node(owner) if owner == selected)
                        || behavior.node_refs.values().any(|id| id == selected)
                })
        })
        .map(|(index, _)| index)
        .collect();
    if pending
        && let Some(index) = document
            .behaviors
            .iter()
            .position(|behavior| Some(&behavior.id) == state.selected.as_ref())
        && !visible.contains(&index)
    {
        visible.push(index);
        visible.sort_unstable();
    }
    if state.selected.as_ref().is_none_or(|id| {
        !visible
            .iter()
            .any(|&index| document.behaviors[index].id == *id)
    }) {
        state.selected = visible
            .first()
            .map(|&index| document.behaviors[index].id.clone());
        state.draft = None;
    }
    for &index in &visible {
        let behavior = &document.behaviors[index];
        let descriptor = find_descriptor(&catalog, behavior);
        let title = format!(
            "{}. {}{}",
            index + 1,
            if behavior.enabled { "" } else { "Disabled · " },
            descriptor.map_or(behavior.type_id.as_str(), |descriptor| descriptor
                .name
                .as_str())
        );
        let old = state.selected.clone();
        if ui
            .add_enabled_ui(
                !pending || state.selected.as_ref() == Some(&behavior.id),
                |ui| {
                    display_name::selectable_value(
                        ui,
                        &mut state.selected,
                        Some(behavior.id.clone()),
                        &behavior.id,
                        &title,
                    )
                },
            )
            .inner
            .clicked()
            && state.selected != old
        {
            state.draft = None;
            state.error = None;
        }
    }
    if visible.is_empty() {
        ui.weak(if state.associated_only {
            "No behavior is owned by or references this node."
        } else {
            "No behavior instances."
        });
    }
    add_panel(
        ui,
        state,
        document,
        selected_node,
        editable && !pending,
        &mut commands,
    );
    ui.separator();
    if let Some(index) = document
        .behaviors
        .iter()
        .position(|behavior| Some(&behavior.id) == state.selected.as_ref())
    {
        let source = &document.behaviors[index];
        let descriptor = find_descriptor(&catalog, source);
        if state
            .draft
            .as_ref()
            .is_none_or(|draft| draft.source != *source)
        {
            state.draft = Some(LogicDraft::new(source));
        }
        let draft = state.draft.as_mut().expect("selected behavior draft");
        ui.horizontal_wrapped(|ui| {
            display_name::label(ui, &source.type_id).on_hover_text(format!(
                "Instance {} · codec version {}",
                source.id, source.version
            ));
            if ui
                .button("View source")
                .on_hover_text("View the source for this behavior type without applying its draft")
                .clicked()
            {
                commands.push(LogicCommand::ViewSource(source.type_id.clone()));
            }
        });
        if let Some(descriptor) = descriptor {
            ui.small(&descriptor.description);
            if find_descriptor(
                &crate::scene::workflow::registries().behaviors.catalog(),
                source,
            )
            .is_none()
            {
                ui.colored_label(Color32::YELLOW, "Project host metadata is available. Use Play project with that host to execute this behavior; Viewport preview retains its data without running it.");
            }
        } else {
            ui.colored_label(Color32::YELLOW, "Implementation unavailable in the selected host catalog. Data can be edited and saved; execution requires its registered implementation.");
        }
        ui.add_enabled_ui(editable, |ui| {
            let result = draw_behavior(ui, draft, document, descriptor);
            if let Err(error) = result { ui.colored_label(Color32::LIGHT_RED, error.to_string()); }
            ui.horizontal_wrapped(|ui| {
                if ui.add_enabled(draft.changed(), egui::Button::new("Apply")).clicked() {
                    match edit_behavior(document, &source.id, &draft.json, &catalog) {
                        Ok(candidate) => {
                            state.error = None;
                            if candidate == *document { *draft = LogicDraft::new(source); }
                            else { commands.push(replace("Edit behavior", candidate)); }
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
                if ui.button("Reset draft").clicked() { *draft = LogicDraft::new(source); state.error = None; }
                if ui.add_enabled(!draft.changed(), egui::Button::new("Duplicate behavior"))
                    .on_hover_text("Create a disabled copy with a new instance ID and the same owner and references").clicked() {
                    match duplicate_behavior(document, &source.id) {
                        Ok(candidate) => commands.push(replace("Duplicate behavior", candidate)),
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
                if ui.add_enabled(!draft.changed(), egui::Button::new("Remove behavior")).clicked() {
                    match remove_behavior(document, &source.id) {
                        Ok(candidate) => commands.push(replace("Remove behavior", candidate)),
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
            });
            ui.horizontal(|ui| {
                for (label, step, allowed) in [("Move earlier", -1, index > 0), ("Move later", 1, index + 1 < document.behaviors.len())] {
                    if ui.add_enabled(allowed && !draft.changed(), egui::Button::new(label)).clicked() {
                        match reorder_behavior(document, &source.id, step) {
                            Ok(candidate) => commands.push(replace("Reorder behavior", candidate)),
                            Err(error) => state.error = Some(error.to_string()),
                        }
                    }
                }
            });
        });
        if draft.changed() {
            ui.small("Unapplied draft. Apply or Reset before switching behaviors or saving.");
        }
        if !source.node_refs.is_empty() {
            ui.collapsing("Select referenced nodes", |ui| {
                for (name, id) in &source.node_refs {
                    if display_name::small_button(
                        ui,
                        (&source.id, name, id),
                        &format!("{name}: {}", node_label(document, id)),
                    )
                    .clicked()
                    {
                        commands.push(LogicCommand::Select(id.clone()));
                    }
                }
            });
        }
    }
    if let Some(error) = &state.error {
        ui.colored_label(Color32::LIGHT_RED, error);
    }
    commands
}

fn find_descriptor<'a>(
    catalog: &'a BehaviorCatalog,
    behavior: &BehaviorDocument,
) -> Option<&'a BehaviorTypeDescriptor> {
    catalog.types.iter().find(|descriptor| {
        descriptor.type_id == behavior.type_id && descriptor.version == behavior.version
    })
}

fn draw_behavior(
    ui: &mut Ui,
    draft: &mut LogicDraft,
    document: &SceneDocument,
    descriptor: Option<&BehaviorTypeDescriptor>,
) -> Result<()> {
    let parsed = serde_json::from_str::<BehaviorDocument>(&draft.json);
    let mut value = match parsed {
        Ok(mut value) => {
            let policy = descriptor.map_or(BehaviorOwnerPolicy::Any, |descriptor| descriptor.owner);
            if crate::behavior::inspector::draw_metadata(ui, &mut value, document, policy) {
                draft.json = serde_json::to_string_pretty(&value)?;
            }
            Some(value)
        }
        Err(error) => {
            ui.colored_label(Color32::LIGHT_RED, error.to_string());
            None
        }
    };
    if descriptor.is_some() {
        ui.checkbox(&mut draft.raw, "Edit raw JSON");
    }
    if draft.raw || descriptor.is_none() || value.is_none() {
        ui.small("Instance ID, codec type and version are fixed. Edit owner, phase, parameters and declared references.");
        ui.add(
            egui::TextEdit::multiline(&mut draft.json)
                .code_editor()
                .desired_rows(14)
                .desired_width(f32::INFINITY),
        );
    } else if value
        .as_ref()
        .is_some_and(|value| value.type_id == DAY_NIGHT)
    {
        draw_day_night(ui, draft, document)?;
    } else if let (Some(value), Some(descriptor)) = (&mut value, descriptor) {
        let mut changed = crate::behavior::inspector::draw_fields(ui, value, descriptor);
        changed |= crate::behavior::inspector::draw_references(ui, value, document, descriptor);
        if changed {
            draft.json = serde_json::to_string_pretty(value)?;
        }
    }

    Ok(())
}

fn add_panel(
    ui: &mut Ui,
    state: &mut LogicUiState,
    document: &SceneDocument,
    selected_node: Option<&str>,
    editable: bool,
    commands: &mut Vec<LogicCommand>,
) {
    let catalog = Arc::clone(&state.catalog);
    egui::CollapsingHeader::new("Add behavior instance")
        .default_open(true)
        .show(ui, |ui| {
            if state.new_type.as_ref().is_none_or(|id| {
                !catalog
                    .types
                    .iter()
                    .any(|descriptor| &descriptor.type_id == id)
            }) {
                state.new_type = catalog
                    .types
                    .first()
                    .map(|descriptor| descriptor.type_id.clone());
                state.new_behavior = None;
            }
            let old = state.new_type.clone();
            let label = catalog
                .types
                .iter()
                .find(|descriptor| Some(&descriptor.type_id) == state.new_type.as_ref())
                .map_or("No registered types", |descriptor| descriptor.name.as_str());
            ui.horizontal_wrapped(|ui| {
                display_name::combo_box(ui, "new_behavior_type", label, |ui| {
                    for descriptor in &catalog.types {
                        display_name::selectable_value(
                            ui,
                            &mut state.new_type,
                            Some(descriptor.type_id.clone()),
                            &descriptor.type_id,
                            &descriptor.name,
                        );
                    }
                });
                if let Some(type_id) = &state.new_type
                    && ui
                        .button("View source")
                        .on_hover_text("View this type's source before adding an instance")
                        .clicked()
                {
                    commands.push(LogicCommand::ViewSource(type_id.clone()));
                }
            });
            if state.new_type != old {
                state.new_behavior = None;
            }
            let Some(descriptor) = catalog
                .types
                .iter()
                .find(|descriptor| Some(&descriptor.type_id) == state.new_type.as_ref())
            else {
                return;
            };
            ui.add_enabled_ui(editable, |ui| {
                if state.new_behavior.is_none() {
                    let node = selected_node
                        .or_else(|| document.nodes.first().map(|node| node.id.as_str()));
                    let owner = match descriptor.owner {
                        BehaviorOwnerPolicy::Scene => BehaviorOwner::Scene,
                        BehaviorOwnerPolicy::Node => node.map_or(BehaviorOwner::Scene, |node| {
                            BehaviorOwner::Node(node.into())
                        }),
                        BehaviorOwnerPolicy::Any => {
                            if state.associated_only {
                                node.map_or(BehaviorOwner::Scene, |node| {
                                    BehaviorOwner::Node(node.into())
                                })
                            } else {
                                BehaviorOwner::Scene
                            }
                        }
                    };
                    match descriptor.create_document(owner) {
                        Ok(behavior) => state.new_behavior = Some(behavior),
                        Err(error) => {
                            ui.weak(error.to_string());
                            return;
                        }
                    }
                }
                let behavior = state.new_behavior.as_mut().expect("new instance");
                ui.push_id("new_behavior", |ui| {
                    crate::behavior::inspector::draw_metadata(
                        ui,
                        behavior,
                        document,
                        descriptor.owner,
                    );
                    crate::behavior::inspector::draw_references(ui, behavior, document, descriptor);
                });
                let valid = descriptor.validate_document(behavior);
                let response = ui.add_enabled(valid.is_ok(), egui::Button::new("Add instance"));
                let response = if let Err(error) = valid {
                    response.on_hover_text(error.to_string())
                } else {
                    response
                };
                if response.clicked() {
                    let mut candidate = document.clone();
                    candidate.behaviors.push(behavior.clone());
                    match validate_logic_edit_with_catalog(&candidate, &catalog) {
                        Ok(()) => {
                            state.selected = Some(behavior.id.clone());
                            state.associated_only = false;
                            state.new_behavior = None;
                            state.draft = None;
                            state.error = None;
                            commands.push(replace("Add behavior", candidate));
                        }
                        Err(error) => state.error = Some(error.to_string()),
                    }
                }
            });
        });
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
    let registries = crate::scene::workflow::registries();
    validate_logic_edit_with_catalog(document, &registries.behaviors.catalog())
}

pub fn validate_logic_edit_with_catalog(
    document: &SceneDocument,
    catalog: &BehaviorCatalog,
) -> Result<()> {
    document.validate()?;
    for behavior in &document.behaviors {
        if let Some(descriptor) = find_descriptor(catalog, behavior) {
            descriptor.validate_document(behavior)?;
        }
    }
    // A catalog describes data, not executable code. Validate local codecs that
    // are available, while preserving project-specific/unknown implementations.
    let registries = crate::scene::workflow::registries();
    let local_catalog = registries.behaviors.catalog();
    let known: Vec<_> = document
        .behaviors
        .iter()
        .filter(|behavior| find_descriptor(&local_catalog, behavior).is_some())
        .cloned()
        .collect();
    registries.behaviors.validate(&known)?;
    let mut writers = BTreeMap::new();
    for (index, behavior) in document.behaviors.iter().enumerate() {
        if behavior.type_id != DAY_NIGHT || behavior.version != 1 {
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
            if behavior.enabled
                && let Some((previous_index, previous_name)) = writers.insert(id, (index, name))
            {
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

#[cfg(test)]
fn add_day_night(document: &SceneDocument, selected_node: Option<&str>) -> Result<SceneDocument> {
    let mut candidate = document.clone();
    let mut behavior = BehaviorDocument::new(
        DAY_NIGHT,
        1,
        behavior_json_value(&DayNightCycleParams::default())?,
    );
    behavior.state = Some(behavior_json_value(&DayNightCycleState::default())?);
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

#[cfg(test)]
fn replace_behavior_json(
    document: &SceneDocument,
    index: usize,
    json: &str,
) -> Result<SceneDocument> {
    let id = &document
        .behaviors
        .get(index)
        .ok_or_else(|| invalid("behavior was removed"))?
        .id;
    edit_behavior(
        document,
        id,
        json,
        &crate::scene::workflow::registries().behaviors.catalog(),
    )
}

pub fn edit_behavior(
    document: &SceneDocument,
    id: &str,
    json: &str,
    catalog: &BehaviorCatalog,
) -> Result<SceneDocument> {
    let index = document
        .behaviors
        .iter()
        .position(|behavior| behavior.id == id)
        .ok_or_else(|| invalid("behavior was removed"))?;
    let original = &document.behaviors[index];
    let behavior: BehaviorDocument = serde_json::from_str(json)?;
    if behavior.id != original.id
        || behavior.type_id != original.type_id
        || behavior.version != original.version
    {
        return Err(invalid(
            "instance ID, codec type and version cannot be changed by a data edit",
        ));
    }
    let mut candidate = document.clone();
    candidate.behaviors[index] = behavior;
    validate_logic_edit_with_catalog(&candidate, catalog)?;
    if candidate.behaviors[index].type_id == DAY_NIGHT && candidate.behaviors[index].version == 1 {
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

pub fn duplicate_behavior(document: &SceneDocument, id: &str) -> Result<SceneDocument> {
    let index = document
        .behaviors
        .iter()
        .position(|behavior| behavior.id == id)
        .ok_or_else(|| invalid("behavior was removed"))?;
    let mut candidate = document.clone();
    let mut copy = candidate.behaviors[index].clone();
    copy.id = uuid::Uuid::new_v4().to_string();
    copy.enabled = false;
    candidate.behaviors.insert(index + 1, copy);
    candidate.validate()?;
    Ok(candidate)
}

pub fn remove_behavior(document: &SceneDocument, id: &str) -> Result<SceneDocument> {
    if !document.behaviors.iter().any(|behavior| behavior.id == id) {
        return Err(invalid("behavior was removed"));
    }
    let mut candidate = document.clone();
    candidate.behaviors.retain(|behavior| behavior.id != id);
    candidate.validate()?;
    Ok(candidate)
}

pub fn reorder_behavior(
    document: &SceneDocument,
    id: &str,
    direction: i32,
) -> Result<SceneDocument> {
    let index = document
        .behaviors
        .iter()
        .position(|behavior| behavior.id == id)
        .ok_or_else(|| invalid("behavior was removed"))?;
    let other = match direction {
        -1 => index.checked_sub(1),
        1 => index
            .checked_add(1)
            .filter(|&index| index < document.behaviors.len()),
        _ => return Err(invalid("reorder direction must be -1 or 1")),
    }
    .ok_or_else(|| invalid("behavior is already at the edge of the execution order"))?;
    let mut candidate = document.clone();
    candidate.behaviors.swap(index, other);
    candidate.validate()?;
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

    fn project_descriptor() -> BehaviorTypeDescriptor {
        use myth_scene_io::{
            BehaviorFieldDescriptor as Field, BehaviorFieldKind as Kind, BehaviorNodeField,
        };
        BehaviorTypeDescriptor {
            type_id: "project.camera-tool".into(),
            version: 1,
            name: "Project camera tool".into(),
            description: "Configured by a separately compiled host".into(),
            owner: BehaviorOwnerPolicy::Node,
            default_phase: myth_scene_io::BehaviorPhase::AfterAnimation,
            defaults: json!({"active":true,"speed":1.25,"count":42,"label":"Camera A","mode":"Smooth","offset":[1.5,2.5,3.5],"tint":[0.3,0.5,0.7],"overlay":[0.2,0.4,0.6,0.8]}),
            default_state: None,
            fields: [
                ("active", Kind::Bool),
                (
                    "speed",
                    Kind::Float {
                        min: Some(0.0),
                        max: Some(10.0),
                        step: 0.05,
                    },
                ),
                (
                    "count",
                    Kind::Int {
                        min: Some(0),
                        max: Some(100),
                    },
                ),
                ("label", Kind::String),
                (
                    "mode",
                    Kind::Enum {
                        variants: vec!["Smooth".into(), "Immediate".into()],
                    },
                ),
                ("offset", Kind::Vec3),
                ("tint", Kind::Color3),
                ("overlay", Kind::Color4),
            ]
            .into_iter()
            .map(|(name, kind)| Field {
                name: name.into(),
                label: name.into(),
                description: name.into(),
                kind,
            })
            .collect(),
            node_refs: vec![BehaviorNodeField {
                name: "target".into(),
                label: "Target node".into(),
                required: true,
            }],
            asset_refs: Vec::new(),
        }
    }

    fn project_document() -> (SceneDocument, BehaviorCatalog) {
        let descriptor = project_descriptor();
        let mut document = scene_with_lights();
        let mut behavior = descriptor
            .create_document(BehaviorOwner::Node("sun".into()))
            .unwrap();
        behavior.node_refs.insert("target".into(), "moon".into());
        document.behaviors.push(behavior);
        (
            document,
            BehaviorCatalog {
                types: vec![descriptor],
                ..BehaviorCatalog::default()
            },
        )
    }

    #[test]
    fn behavior_selection_and_unapplied_draft_follow_ids_across_insertions_and_reordering() {
        let (mut document, catalog) = project_document();
        let selected = document.behaviors[0].id.clone();
        let mut state = LogicUiState::default();
        state.set_catalog(catalog).unwrap();
        state.selected = Some(selected.clone());
        let mut draft = LogicDraft::new(&document.behaviors[0]);
        let mut edited = document.behaviors[0].clone();
        edited.params["speed"] = json!(2.5);
        draft.json = serde_json::to_string(&edited).unwrap();
        state.draft = Some(draft);
        let inserted = BehaviorDocument::new("project.other", 1, json!({}));
        document.behaviors.insert(0, inserted);
        state.reconcile(&document);
        assert_eq!(state.selected_behavior(), Some(selected.as_str()));
        assert!(state.has_pending_changes());
        document.behaviors.swap(0, 1);
        state.reconcile(&document);
        assert_eq!(
            serde_json::from_str::<BehaviorDocument>(&state.draft.as_ref().unwrap().json).unwrap(),
            edited
        );
        document
            .behaviors
            .retain(|behavior| behavior.id != selected);
        state.reconcile(&document);
        assert_eq!(state.selected_behavior(), None);
        assert!(!state.has_pending_changes());
    }

    #[test]
    fn project_catalog_validates_edits_without_registering_or_executing_project_code() {
        let (document, catalog) = project_document();
        let original = &document.behaviors[0];
        for invalid_value in [json!(-1.0), json!("fast"), json!(null)] {
            let mut edited = original.clone();
            edited.params["speed"] = invalid_value;
            assert!(
                edit_behavior(
                    &document,
                    &original.id,
                    &serde_json::to_string(&edited).unwrap(),
                    &catalog
                )
                .is_err()
            );
        }
        let mut edited = original.clone();
        edited.owner = BehaviorOwner::Scene;
        assert!(
            edit_behavior(
                &document,
                &original.id,
                &serde_json::to_string(&edited).unwrap(),
                &catalog
            )
            .is_err()
        );
        edited = original.clone();
        edited.node_refs.clear();
        assert!(
            edit_behavior(
                &document,
                &original.id,
                &serde_json::to_string(&edited).unwrap(),
                &catalog
            )
            .is_err()
        );
        edited = original.clone();
        edited.id = uuid::Uuid::new_v4().to_string();
        assert!(
            edit_behavior(
                &document,
                &original.id,
                &serde_json::to_string(&edited).unwrap(),
                &catalog
            )
            .is_err()
        );
        edited = original.clone();
        edited.enabled = false;
        edited.params["speed"] = json!(2.5);
        let applied = edit_behavior(
            &document,
            &original.id,
            &serde_json::to_string(&edited).unwrap(),
            &catalog,
        )
        .unwrap();
        assert_eq!(applied.behaviors[0], edited);
        assert_eq!(document.behaviors[0], *original);
    }

    #[test]
    fn metadata_catalog_refresh_preserves_draft_and_unknown_data_roundtrips() {
        let (document, catalog) = project_document();
        let mut state = LogicUiState {
            selected: Some(document.behaviors[0].id.clone()),
            draft: Some(LogicDraft::new(&document.behaviors[0])),
            ..LogicUiState::default()
        };
        let mut changed = document.behaviors[0].clone();
        changed.enabled = false;
        state.draft.as_mut().unwrap().json = serde_json::to_string(&changed).unwrap();
        state.set_catalog(catalog.clone()).unwrap();
        assert!(state.has_pending_changes());
        assert_eq!(state.catalog(), &catalog);
        state.reset_catalog();
        assert!(state.has_pending_changes());
        assert_eq!(
            state.selected_behavior(),
            Some(document.behaviors[0].id.as_str())
        );
        let edited = edit_behavior(
            &document,
            &changed.id,
            &serde_json::to_string(&changed).unwrap(),
            state.catalog(),
        )
        .unwrap();
        assert_eq!(
            SceneDocument::from_json(&edited.to_json().unwrap())
                .unwrap()
                .behaviors,
            edited.behaviors
        );
    }

    #[test]
    fn behavior_duplicate_remove_and_reorder_are_undoable_without_changing_instance_ids() {
        let (document, _) = project_document();
        let original = document.behaviors[0].clone();
        let mut session = crate::scene::session::EditorSession::from_document(
            document.clone(),
            std::env::temp_dir(),
            None,
        )
        .unwrap();
        let duplicate = duplicate_behavior(&session.document, &original.id).unwrap();
        let copy = duplicate.behaviors[1].clone();
        assert_ne!(copy.id, original.id);
        assert!(!copy.enabled);
        assert_eq!(copy.owner, original.owner);
        assert_eq!(copy.node_refs, original.node_refs);
        session
            .apply_document("Duplicate behavior", duplicate)
            .unwrap();
        session
            .apply_document(
                "Reorder behavior",
                reorder_behavior(&session.document, &copy.id, -1).unwrap(),
            )
            .unwrap();
        assert_eq!(session.document.behaviors[0].id, copy.id);
        session
            .apply_document(
                "Remove behavior",
                remove_behavior(&session.document, &original.id).unwrap(),
            )
            .unwrap();
        assert_eq!(session.document.behaviors.len(), 1);
        assert!(session.undo());
        assert!(session.undo());
        assert!(session.undo());
        assert_eq!(session.document, document);
    }

    #[test]
    fn generic_inspector_widgets_preserve_all_parameter_kinds_on_idle_frames() {
        let (document, catalog) = project_document();
        let mut state = LogicUiState::default();
        state.set_catalog(catalog).unwrap();
        let context = egui::Context::default();
        for _ in 0..3 {
            let _ = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(600.0, 1500.0),
                    )),
                    ..Default::default()
                },
                |ui| {
                    assert!(draw(ui, &mut state, &document, Some("sun"), true).is_empty());
                },
            );
            assert!(!state.has_pending_changes());
            assert_eq!(
                serde_json::from_str::<BehaviorDocument>(&state.draft.as_ref().unwrap().json)
                    .unwrap(),
                document.behaviors[0]
            );
        }
    }

    struct LogicHarness {
        context: egui::Context,
        state: LogicUiState,
        shapes: Vec<egui::epaint::ClippedShape>,
        editable: bool,
    }

    impl LogicHarness {
        fn frame(
            &mut self,
            document: &SceneDocument,
            events: Vec<egui::Event>,
        ) -> Vec<LogicCommand> {
            let before = self.state.clone();
            let mut first = None;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(600.0, 1500.0),
                    )),
                    events,
                    focused: true,
                    ..Default::default()
                },
                |ui| {
                    let mut state = before.clone();
                    let commands = draw(ui, &mut state, document, Some("sun"), self.editable);
                    if first.is_none() {
                        first = Some((state, commands));
                    }
                },
            );
            let (state, commands) = first.unwrap();
            self.state = state;
            self.shapes = output.shapes;
            commands
        }

        fn text_point(&self, text: &str) -> egui::Pos2 {
            self.text_point_n(text, 0)
        }

        fn text_point_n(&self, text: &str, index: usize) -> egui::Pos2 {
            fn point(shape: &egui::Shape, text: &str) -> Option<egui::Pos2> {
                match shape {
                    egui::Shape::Text(value) if value.galley.job.text == text => {
                        Some(value.pos + value.galley.rect.center().to_vec2())
                    }
                    egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| point(shape, text)),
                    _ => None,
                }
            }
            self.shapes
                .iter()
                .filter_map(|shape| {
                    point(&shape.shape, text).filter(|point| shape.clip_rect.contains(*point))
                })
                .nth(index)
                .unwrap_or_else(|| panic!("visible widget '{text}'"))
        }

        fn click(&mut self, document: &SceneDocument, text: &str) -> Vec<LogicCommand> {
            let position = self.text_point(text);
            self.click_at(document, position)
        }

        fn click_at(
            &mut self,
            document: &SceneDocument,
            position: egui::Pos2,
        ) -> Vec<LogicCommand> {
            let mut commands = Vec::new();
            for pressed in [true, false] {
                commands.extend(self.frame(
                    document,
                    vec![
                        egui::Event::PointerMoved(position),
                        egui::Event::PointerButton {
                            pos: position,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                ));
            }
            commands
        }
    }

    #[test]
    fn catalog_add_ui_requires_typed_reference_then_emits_one_owned_behavior() {
        let document = scene_with_lights();
        let descriptor = project_descriptor();
        let mut state = LogicUiState::default();
        state
            .set_catalog(BehaviorCatalog {
                types: vec![descriptor.clone()],
                ..BehaviorCatalog::default()
            })
            .unwrap();
        let mut harness = LogicHarness {
            context: egui::Context::default(),
            state,
            shapes: Vec::new(),
            editable: true,
        };
        for _ in 0..3 {
            assert!(harness.frame(&document, Vec::new()).is_empty());
        }
        assert!(
            harness.click(&document, "Add instance").is_empty(),
            "required target is missing"
        );
        assert!(harness.click(&document, "None").is_empty());
        assert!(harness.frame(&document, Vec::new()).is_empty());
        assert!(harness.click(&document, "moon").is_empty());
        assert!(harness.frame(&document, Vec::new()).is_empty());
        let commands = harness.click(&document, "Add instance");
        let [
            LogicCommand::ReplaceDocument {
                document: candidate,
                ..
            },
        ] = commands.as_slice()
        else {
            panic!("one add transaction: {commands:?}");
        };
        assert_eq!(candidate.behaviors.len(), 1);
        let behavior = &candidate.behaviors[0];
        assert_eq!(behavior.owner, BehaviorOwner::Node("sun".into()));
        assert_eq!(behavior.phase, myth_scene_io::BehaviorPhase::AfterAnimation);
        assert_eq!(behavior.node_refs["target"], "moon");
        assert_eq!(behavior.params, descriptor.defaults);
        assert_eq!(
            harness.state.selected_behavior(),
            Some(behavior.id.as_str())
        );
        assert!(document.behaviors.is_empty());
    }

    #[test]
    fn temporarily_invalid_raw_json_remains_visible_and_can_be_reset() {
        let (document, catalog) = project_document();
        let mut state = LogicUiState::default();
        state.set_catalog(catalog).unwrap();
        state.selected = Some(document.behaviors[0].id.clone());
        let mut draft = LogicDraft::new(&document.behaviors[0]);
        draft.raw = true;
        draft.json = "{".into();
        state.draft = Some(draft);
        let mut harness = LogicHarness {
            context: egui::Context::default(),
            state,
            shapes: Vec::new(),
            editable: true,
        };
        for _ in 0..3 {
            assert!(harness.frame(&document, Vec::new()).is_empty());
        }
        harness.text_point("{");
        assert!(harness.state.has_pending_changes());
        assert!(harness.click(&document, "Reset draft").is_empty());
        assert!(!harness.state.has_pending_changes());
        assert_eq!(
            harness.state.draft.as_ref().unwrap().source,
            document.behaviors[0]
        );
    }

    #[test]
    fn source_entry_points_work_before_instances_exist_in_read_only_scene() {
        let document = scene_with_lights();
        let original = document.clone();
        let mut state = LogicUiState::default();
        state
            .set_catalog(BehaviorCatalog {
                types: vec![project_descriptor()],
                ..BehaviorCatalog::default()
            })
            .unwrap();
        let mut harness = LogicHarness {
            context: egui::Context::default(),
            state,
            shapes: Vec::new(),
            editable: false,
        };
        for _ in 0..3 {
            assert!(harness.frame(&document, Vec::new()).is_empty());
        }
        harness.text_point("Add behavior instance");
        assert!(matches!(
            harness.click(&document, "New Rust behavior...").as_slice(),
            [LogicCommand::CreateType]
        ));
        assert!(matches!(
            harness.click(&document, "Project code").as_slice(),
            [LogicCommand::ProjectCode]
        ));
        assert!(matches!(
            harness.click(&document, "View source").as_slice(),
            [LogicCommand::ViewSource(type_id)] if type_id == "project.camera-tool"
        ));
        assert_eq!(document, original);
        assert!(harness.state.draft.is_none());
        assert!(!harness.state.has_pending_changes());
    }

    #[test]
    fn viewing_selected_behavior_source_preserves_invalid_draft_and_author_document() {
        let (document, catalog) = project_document();
        let original = document.clone();
        let mut state = LogicUiState::default();
        state.set_catalog(catalog).unwrap();
        state.selected = Some(document.behaviors[0].id.clone());
        let mut draft = LogicDraft::new(&document.behaviors[0]);
        draft.raw = true;
        draft.json = "{".into();
        state.draft = Some(draft);
        let mut harness = LogicHarness {
            context: egui::Context::default(),
            state,
            shapes: Vec::new(),
            editable: false,
        };
        for _ in 0..3 {
            assert!(harness.frame(&document, Vec::new()).is_empty());
        }
        let source_position = harness.text_point_n("View source", 1);
        assert!(matches!(
            harness.click_at(&document, source_position).as_slice(),
            [LogicCommand::ViewSource(type_id)] if type_id == "project.camera-tool"
        ));
        assert!(matches!(
            harness.click(&document, "New Rust behavior...").as_slice(),
            [LogicCommand::CreateType]
        ));
        assert!(harness.state.has_pending_changes());
        assert_eq!(harness.state.draft.as_ref().unwrap().json, "{");
        assert_eq!(
            harness.state.draft.as_ref().unwrap().source,
            document.behaviors[0]
        );
        assert_eq!(document, original);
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
            .instantiate_with_registries(".", &crate::scene::workflow::registries())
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
    fn raw_json_cannot_change_codec_identity_but_unknown_data_remains_editable() {
        let original = add_day_night(&scene_with_lights(), None).unwrap();
        let mut unknown = original.behaviors[0].clone();
        unknown.type_id = "project.unregistered".into();
        let json = serde_json::to_string(&unknown).unwrap();
        assert!(replace_behavior_json(&original, 0, &json).is_err());
        let mut document = original.clone();
        document.behaviors[0] = unknown;
        assert_eq!(
            replace_behavior_json(&document, 0, &json).unwrap(),
            document
        );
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
            selected: Some(original.behaviors[0].id.clone()),
            associated_only: true,
            draft: Some(draft),
            error: None,
            ..LogicUiState::default()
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
        assert_eq!(
            state.selected.as_deref(),
            Some(original.behaviors[0].id.as_str())
        );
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
