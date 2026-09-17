//! Shot drafts and commands. The application owns document transactions and jobs.

use myth_scene_io::SceneDocument;

use super::document::{self, MAX_SHOTS, PrevisDocument, Shot};
use super::framing::FramingParameters;
use super::library_panel::LibraryUiState;
use super::proxies::ProxyKind;
use crate::animation::inspection::{ActionSelection, MAX_INSPECTION_ACTIONS};
use crate::ui::display_name;

#[derive(Debug)]
pub enum PrevisAction {
    Apply {
        label: String,
        document: Box<SceneDocument>,
        expected_metadata: Option<serde_json::Value>,
    },
    Preview {
        shot: Shot,
        frame: u32,
    },
    Restore,
    Export {
        shot: Shot,
    },
    CancelExport,
    AddProxy(ProxyKind),
    FrameSubject {
        camera: String,
        subject: String,
        settings: FramingParameters,
    },
}

#[derive(Clone, Debug, Default)]
struct FramingUiState {
    subject: Option<String>,
    settings: FramingParameters,
}

#[derive(Clone, Default)]
pub struct PrevisUiState {
    pub library: LibraryUiState,
    pub selected_shot: Option<String>,
    pub frame: u32,
    pub preview_active: bool,
    pub preview_loading: bool,
    pub preview_image: Option<egui::TextureHandle>,
    pub preview_caption: String,
    pub export_progress: Option<(u32, u32)>,
    pub status: String,
    draft: Option<Shot>,
    source: Option<Shot>,
    error: Option<String>,
    framing: FramingUiState,
}

impl std::fmt::Debug for PrevisUiState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrevisUiState")
            .field("library", &self.library)
            .field("selected_shot", &self.selected_shot)
            .field("frame", &self.frame)
            .field("preview_active", &self.preview_active)
            .field("preview_loading", &self.preview_loading)
            .field("has_preview_image", &self.preview_image.is_some())
            .field("preview_caption", &self.preview_caption)
            .field("export_progress", &self.export_progress)
            .field("status", &self.status)
            .field("draft", &self.draft)
            .field("source", &self.source)
            .field("error", &self.error)
            .field("framing", &self.framing)
            .finish()
    }
}

impl PrevisUiState {
    #[must_use]
    pub fn has_pending_changes(&self) -> bool {
        self.draft != self.source
    }

    /// Accept an installed draft only when it is visible in the authoring
    /// document. Failed Apply therefore keeps the user's pending work intact.
    pub fn reconcile(&mut self, document: &SceneDocument) {
        if let Ok(previs) = document::read(document) {
            self.reconcile_shots(&previs);
        }
    }

    fn reconcile_shots(&mut self, previs: &PrevisDocument) {
        let saved = self
            .selected_shot
            .as_ref()
            .and_then(|id| previs.shots.iter().find(|shot| shot.id == *id));
        if self.has_pending_changes() {
            if saved.is_some() && saved == self.draft.as_ref() {
                self.source = saved.cloned();
                self.error = None;
            }
            return;
        }
        if saved != self.source.as_ref() || self.draft.is_none() {
            self.select(saved.or_else(|| previs.shots.first()));
        }
    }

    fn select(&mut self, shot: Option<&Shot>) {
        self.selected_shot = shot.map(|shot| shot.id.clone());
        self.draft = shot.cloned();
        self.source = shot.cloned();
        self.frame = shot.map_or(0, |shot| shot.start_frame);
        self.error = None;
    }

    fn new_draft(&mut self, shot: Shot) {
        self.selected_shot = Some(shot.id.clone());
        self.frame = shot.start_frame;
        self.draft = Some(shot);
        self.source = None;
        self.error = None;
    }

    fn command(
        &mut self,
        document: &SceneDocument,
        previs: &PrevisDocument,
        label: &str,
    ) -> Option<PrevisAction> {
        match document::write(document, previs) {
            Ok(candidate) => {
                self.error = None;
                Some(PrevisAction::Apply {
                    label: label.into(),
                    document: Box::new(candidate),
                    expected_metadata: document
                        .editor_metadata
                        .get(document::METADATA_KEY)
                        .cloned(),
                })
            }
            Err(error) => {
                self.error = Some(error);
                None
            }
        }
    }
}

pub fn draw(
    ui: &mut egui::Ui,
    state: &mut PrevisUiState,
    document: &SceneDocument,
    editable: bool,
    busy: bool,
) -> Vec<PrevisAction> {
    let mut commands = Vec::new();
    egui::ScrollArea::vertical().id_salt("previs_panel").show(ui, |ui| {
        draw_job_status(ui, state, &mut commands);
        let previs = match document::read(document) {
            Ok(previs) => previs,
            Err(error) => {
                ui.colored_label(egui::Color32::LIGHT_RED, error);
                return;
            }
        };
        state.reconcile_shots(&previs);
        let idle = editable && !busy && !state.preview_loading && state.export_progress.is_none();
        draw_shot_list(ui, state, document, &previs, idle, &mut commands);
        let Some(draft) = state.draft.as_mut() else {
            ui.weak("Create a Shot to choose a scene camera, animation actions and output range.");
            return;
        };
        ui.add_enabled_ui(idle, |ui| draw_draft(ui, document, draft));
        let structural_error = draft.validate().err();
        let reference_error = document::validate_references(document, draft).err();
        let pending = state.has_pending_changes();
        let saved = state.selected_shot.as_ref().and_then(|id| previs.shots.iter().find(|shot| shot.id == *id));
        let conflict = pending && saved != state.source.as_ref();
        ui.horizontal_wrapped(|ui| {
            if ui.add_enabled(idle && pending && !conflict && structural_error.is_none(), egui::Button::new("Save Shot")).clicked() {
                let mut next = previs.clone();
                let draft = state.draft.as_ref().expect("shown draft").clone();
                if let Some(shot) = next.shots.iter_mut().find(|shot| shot.id == draft.id) {
                    *shot = draft;
                } else {
                    next.shots.push(draft);
                }
                commands.extend(state.command(document, &next, "Save Shot"));
            }
            if ui.add_enabled(idle && pending, egui::Button::new("Revert draft")).clicked() {
                state.select(saved.or_else(|| previs.shots.first()));
            }
            ui.weak(if pending { "Unsaved Shot draft" } else { "Shot saved in scene · Undo supported" });
        });
        if let Some(error) = structural_error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        } else if let Some(error) = reference_error.as_ref() {
            ui.colored_label(egui::Color32::YELLOW, error);
            ui.weak("This Shot can be saved; repair its references before preview or export.");
        }
        if conflict {
            ui.colored_label(egui::Color32::YELLOW, "The saved Shot changed while this draft was open. Revert the draft to load the current Shot.");
        }
        if let Some(error) = &state.error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        }
        if let Some(shot) = saved {
            ui.separator();
            draw_transport(ui, state, shot, idle && !pending && reference_error.is_none(), &mut commands);
            draw_framing(ui, &mut state.framing, document, shot, idle && !pending, &mut commands);
        }
        ui.weak("Save the scene to persist Shots. Sampling is static: no SceneLogic, Behaviors or simulation.");
    });
    commands
}

fn draw_shot_list(
    ui: &mut egui::Ui,
    state: &mut PrevisUiState,
    document: &SceneDocument,
    previs: &PrevisDocument,
    idle: bool,
    commands: &mut Vec<PrevisAction>,
) {
    let pending = state.has_pending_changes();
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(
            !pending && !state.preview_loading && state.export_progress.is_none(),
            |ui| {
                let current_name = state
                    .draft
                    .as_ref()
                    .map_or("Select Shot", |shot| shot.name.as_str());
                egui::ComboBox::from_id_salt("previs_shot")
                    .selected_text(display_name::short_name(current_name))
                    .width(185.0)
                    .truncate()
                    .show_ui(ui, |ui| {
                        for shot in &previs.shots {
                            if ui
                                .selectable_label(
                                    state.selected_shot.as_deref() == Some(shot.id.as_str()),
                                    display_name::short_name(&shot.name),
                                )
                                .on_hover_text(&shot.name)
                                .clicked()
                            {
                                state.select(Some(shot));
                            }
                        }
                    });
            },
        );
        if ui
            .add_enabled(
                idle && !pending && previs.shots.len() < MAX_SHOTS,
                egui::Button::new("New Shot"),
            )
            .clicked()
        {
            let camera = document
                .active_camera
                .as_ref()
                .filter(|id| {
                    document
                        .nodes
                        .iter()
                        .any(|node| node.id == **id && node.camera.is_some())
                })
                .cloned()
                .or_else(|| {
                    document
                        .nodes
                        .iter()
                        .find(|node| node.camera.is_some())
                        .map(|node| node.id.clone())
                })
                .unwrap_or_default();
            state.new_draft(Shot {
                name: format!("Shot {}", previs.shots.len() + 1),
                camera,
                ..Shot::default()
            });
        }
        if ui
            .add_enabled(
                idle && !pending && state.draft.is_some() && previs.shots.len() < MAX_SHOTS,
                egui::Button::new("Duplicate"),
            )
            .clicked()
        {
            let mut shot = state.draft.as_ref().expect("selected Shot").clone();
            shot.id = uuid::Uuid::new_v4().to_string();
            // Leave room for the suffix even for names at the byte limit.
            while shot.name.len() > 250 {
                shot.name.pop();
            }
            shot.name.push_str(" Copy");
            state.new_draft(shot);
        }
        if ui
            .add_enabled(
                idle && !pending && state.source.is_some(),
                egui::Button::new("Delete Shot"),
            )
            .clicked()
        {
            let mut next = previs.clone();
            next.shots
                .retain(|shot| Some(&shot.id) != state.selected_shot.as_ref());
            commands.extend(state.command(document, &next, "Delete Shot"));
        }
        if ui.button("Browse built-in assets").clicked() {
            state.library.open = true;
        }
    });
}

fn draw_framing(
    ui: &mut egui::Ui,
    state: &mut FramingUiState,
    document: &SceneDocument,
    shot: &Shot,
    editable: bool,
    commands: &mut Vec<PrevisAction>,
) {
    ui.collapsing("Frame subject", |ui| {
        let subjects = framing_subjects(document);
        if state
            .subject
            .as_ref()
            .is_none_or(|id| !subjects.contains(id))
        {
            state.subject = subjects.first().cloned();
        }
        ui.add_enabled_ui(editable, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label("Subject");
                let label = state
                    .subject
                    .as_deref()
                    .map_or_else(|| "Choose object".into(), |id| node_name(document, id));
                display_name::combo_box(ui, "previs_frame_subject", &label, |ui| {
                    for node in document.nodes.iter().filter(|node| subjects.contains(&node.id)) {
                        let full = display_name::node_name(node.name.as_deref(), &node.id);
                        display_name::selectable_value(
                            ui,
                            &mut state.subject,
                            Some(node.id.clone()),
                            &node.id,
                            &full,
                        );
                    }
                });
                ui.label("Fill");
                ui.add(
                    egui::Slider::new(&mut state.settings.occupancy, 0.2..=0.95)
                        .max_decimals(2),
                )
                .on_hover_text("Maximum portion of the image occupied by the subject's world bounds.");
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("View from");
                for (label, direction) in [
                    ("Front", [0.0, 0.0, -1.0]),
                    ("Back", [0.0, 0.0, 1.0]),
                    ("Left", [-1.0, 0.0, 0.0]),
                    ("Right", [1.0, 0.0, 0.0]),
                    ("Three-quarter", [1.0, 0.45, -1.0]),
                ] {
                    if ui.small_button(label).clicked() {
                        state.settings.subject_to_camera = direction;
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Camera direction (world)")
                    .on_hover_text("Direction from the subject center toward the camera. Front is world -Z.");
                for (axis, value) in ["X ", "Y ", "Z "]
                    .into_iter()
                    .zip(&mut state.settings.subject_to_camera)
                {
                    ui.add(egui::DragValue::new(value).speed(0.05).prefix(axis));
                }
            });
            if ui
                .add_enabled(state.subject.is_some(), egui::Button::new("Frame with Shot camera"))
                .clicked()
            {
                let mut settings = state.settings.clone();
                settings.width = shot.width;
                settings.height = shot.height;
                commands.push(PrevisAction::FrameSubject {
                    camera: shot.camera.clone(),
                    subject: state.subject.clone().expect("enabled subject"),
                    settings,
                });
            }
        });
        ui.weak("Uses the saved Shot's output size and the camera lens. Changes camera position and rotation in one Undo.");
        ui.weak("Static primitive bounds · animation keys unchanged · occlusion not tested");
        if !editable {
            ui.weak("Save or revert the Shot draft and finish pending work before framing.");
        }
    });
}

fn framing_subjects(document: &SceneDocument) -> std::collections::BTreeSet<String> {
    let parents: std::collections::BTreeMap<_, _> = document
        .nodes
        .iter()
        .flat_map(|node| {
            node.children
                .iter()
                .map(move |child| (child.as_str(), node))
        })
        .collect();
    let mut subjects = std::collections::BTreeSet::new();
    for node in document.nodes.iter().filter(|node| node.mesh.is_some()) {
        let mut current = Some(node);
        while let Some(node) = current {
            if !subjects.insert(node.id.clone()) {
                break;
            }
            current = parents.get(node.id.as_str()).copied();
        }
    }
    subjects
}

fn draw_draft(ui: &mut egui::Ui, document: &SceneDocument, shot: &mut Shot) {
    ui.horizontal_wrapped(|ui| {
        ui.label("Name");
        ui.add(egui::TextEdit::singleline(&mut shot.name).desired_width(180.0));
        ui.label("Camera");
        let current_name = camera_name(document, &shot.camera);
        display_name::combo_box(ui, "previs_camera", &current_name, |ui| {
            for node in document.nodes.iter().filter(|node| node.camera.is_some()) {
                let full = display_name::node_name(node.name.as_deref(), &node.id);
                display_name::selectable_value(
                    ui,
                    &mut shot.camera,
                    node.id.clone(),
                    &node.id,
                    &full,
                );
            }
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Frames");
        ui.add(
            egui::DragValue::new(&mut shot.start_frame)
                .range(0..=document::MAX_ABSOLUTE_FRAME - 1)
                .prefix("Start "),
        );
        ui.add(
            egui::DragValue::new(&mut shot.end_frame)
                .range(1..=document::MAX_ABSOLUTE_FRAME)
                .prefix("End "),
        )
        .on_hover_text("Exclusive end: 0..120 contains frames 0 through 119.");
        ui.add(
            egui::DragValue::new(&mut shot.fps)
                .range(1..=120)
                .suffix(" FPS"),
        );
        ui.add(
            egui::DragValue::new(&mut shot.width)
                .range(64..=4096)
                .prefix("W "),
        );
        ui.add(
            egui::DragValue::new(&mut shot.height)
                .range(64..=4096)
                .prefix("H "),
        );
        ui.weak(format!(
            "{} frames · {:.2} s",
            shot.frame_count(),
            shot.duration_seconds()
        ));
    });
    ui.horizontal_wrapped(|ui| {
        ui.label("Animation source");
        let selected_name = shot.sequence.as_ref().map_or_else(
            || "Clip actions / static".to_owned(),
            |id| {
                document.animation.sequences.get(id).map_or_else(
                    || format!("Missing sequence [{id}]"),
                    |sequence| sequence.name.clone(),
                )
            },
        );
        display_name::combo_box(ui, "shot_sequence", &selected_name, |ui| {
            let before = shot.sequence.clone();
            ui.selectable_value(&mut shot.sequence, None, "Clip actions / static");
            for (id, sequence) in &document.animation.sequences {
                display_name::selectable_value(
                    ui,
                    &mut shot.sequence,
                    Some(id.clone()),
                    id,
                    &sequence.name,
                );
            }
            if before != shot.sequence && shot.sequence.is_some() {
                shot.actions.clear();
            }
        });
    });
    if shot.sequence.is_some() {
        ui.weak("The Shot samples this sequence at its output frame time. Section ranges, looping and fades use the sequence settings.");
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label("Actions");
        ui.add_enabled_ui(shot.actions.len() < MAX_INSPECTION_ACTIONS, |ui| {
            ui.menu_button("Add action", |ui| {
                if document.animation.players.is_empty() {
                    ui.weak("No animation players in this scene.");
                }
                egui::ScrollArea::vertical()
                    .max_height(180.0)
                    .show(ui, |ui| {
                        for (player_id, player) in &document.animation.players {
                            let label = node_name(document, player_id);
                            ui.push_id(player_id, |ui| {
                                ui.menu_button(display_name::short_name(&label), |ui| {
                                    for action in player.actions.keys() {
                                        let already_selected =
                                            shot.actions.iter().any(|selection| {
                                                selection.player == *player_id
                                                    && selection.action == *action
                                            });
                                        if ui
                                            .add_enabled(
                                                !already_selected,
                                                egui::Button::new(display_name::short_name(action)),
                                            )
                                            .on_hover_text(action)
                                            .clicked()
                                        {
                                            shot.actions.push(ActionSelection {
                                                player: player_id.clone(),
                                                action: action.clone(),
                                            });
                                            ui.close();
                                        }
                                    }
                                })
                                .response
                                .on_hover_text(&label);
                            });
                        }
                    });
            });
        });
        if shot.actions.is_empty() {
            ui.weak("Static authored pose");
        }
        let mut remove = None;
        for (index, action) in shot.actions.iter().enumerate() {
            ui.push_id(index, |ui| {
                let full = format!(
                    "{} / {}",
                    node_name(document, &action.player),
                    action.action
                );
                ui.label(display_name::compact_name(&full, 26))
                    .on_hover_text(&full);
                if ui
                    .small_button("×")
                    .on_hover_text("Remove action reference")
                    .clicked()
                {
                    remove = Some(index);
                }
            });
        }
        if let Some(index) = remove {
            shot.actions.remove(index);
        }
    });
}

fn node_name(document: &SceneDocument, id: &str) -> String {
    document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .map_or_else(
            || format!("Missing [{id}]"),
            |node| display_name::node_name(node.name.as_deref(), id),
        )
}

fn camera_name(document: &SceneDocument, id: &str) -> String {
    if id.is_empty() {
        "Choose scene camera".into()
    } else {
        node_name(document, id)
    }
}

fn draw_transport(
    ui: &mut egui::Ui,
    state: &mut PrevisUiState,
    shot: &Shot,
    ready: bool,
    commands: &mut Vec<PrevisAction>,
) {
    state.frame = state.frame.clamp(shot.start_frame, shot.end_frame - 1);
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(ready, |ui| {
            ui.add(
                egui::Slider::new(&mut state.frame, shot.start_frame..=shot.end_frame - 1)
                    .text("Frame"),
            );
            ui.weak(format!("{:.3} s", state.frame as f32 / shot.fps as f32));
            if ui
                .button("Preview frame")
                .on_hover_text(
                    "Render this saved Shot at one exact frame in an independent preview window.",
                )
                .clicked()
            {
                commands.push(PrevisAction::Preview {
                    shot: shot.clone(),
                    frame: state.frame,
                });
            }
            if ui.button("Export video").clicked() {
                commands.push(PrevisAction::Export { shot: shot.clone() });
            }
        });
    });
}

fn draw_job_status(ui: &mut egui::Ui, state: &PrevisUiState, commands: &mut Vec<PrevisAction>) {
    if let Some((completed, total)) = state.export_progress {
        ui.horizontal(|ui| {
            ui.add(
                egui::ProgressBar::new(completed as f32 / total.max(1) as f32)
                    .text(format!("Export {completed}/{total}")),
            );
            if ui.button("Cancel export").clicked() {
                commands.push(PrevisAction::CancelExport);
            }
        });
    }
    if state.preview_active || state.preview_loading {
        ui.horizontal(|ui| {
            if state.preview_loading {
                ui.spinner();
                ui.label("Rendering Shot frame…");
            } else {
                ui.weak("Static Shot preview open");
            }
            if ui
                .button("Restore")
                .on_hover_text("Close the static preview and cancel its pending render.")
                .clicked()
            {
                commands.push(PrevisAction::Restore);
            }
        });
    }
    if !state.status.is_empty() {
        ui.label(&state.status);
    }
}

/// A static image of the Shot output. Its camera and runtime never replace the
/// editor viewport; closing this window is also available while a job is pending.
pub fn draw_preview_window(ctx: &egui::Context, state: &mut PrevisUiState) -> Vec<PrevisAction> {
    let mut commands = Vec::new();
    if !state.preview_active && !state.preview_loading {
        return commands;
    }
    let mut open = true;
    let maximum = ctx.content_rect().size() * 0.8;
    egui::Window::new("Shot Preview")
        .id(egui::Id::new("previs_preview_window"))
        .open(&mut open)
        .resizable(true)
        .default_size(egui::vec2(900.0, 560.0))
        .max_size(maximum)
        .show(ctx, |ui| {
            ui.label(&state.preview_caption);
            if state.preview_loading {
                ui.spinner();
                ui.label("Rendering a static frame…");
            }
            if let Some(texture) = &state.preview_image {
                let original = texture.size_vec2();
                let bounds = egui::vec2(
                    ui.available_width().min(maximum.x).max(64.0),
                    (maximum.y - 90.0).max(64.0),
                );
                let scale = (bounds.x / original.x).min(bounds.y / original.y).min(1.0);
                ui.add(egui::Image::new(texture).fit_to_exact_size(original * scale));
            }
            ui.weak("Static frame · scene camera · no simulation");
            if ui.button("Restore").clicked() {
                commands.push(PrevisAction::Restore);
            }
        });
    if !open {
        commands.push(PrevisAction::Restore);
    }
    commands
}

/// Shared entry point for the content browser, Window menu and Shot workspace.
pub fn draw_library_window(
    ctx: &egui::Context,
    state: &mut PrevisUiState,
    editable: bool,
) -> Vec<PrevisAction> {
    let editable = editable
        && !state.has_pending_changes()
        && !state.preview_loading
        && state.export_progress.is_none();
    super::library_panel::draw(ctx, &mut state.library, editable)
        .map(PrevisAction::AddProxy)
        .into_iter()
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_draft_survives_failed_apply_and_clears_only_when_installed() {
        let document = SceneDocument::new();
        let mut state = PrevisUiState::default();
        state.new_draft(Shot::default());
        let draft = state.draft.clone().unwrap();
        state.reconcile(&document);
        assert!(state.has_pending_changes());
        assert_eq!(state.draft.as_ref(), Some(&draft));
        let saved = document::write(
            &document,
            &PrevisDocument {
                shots: vec![draft.clone()],
                ..PrevisDocument::default()
            },
        )
        .unwrap();
        state.reconcile(&saved);
        assert!(!state.has_pending_changes());
        assert_eq!(state.draft.as_ref(), Some(&draft));
        state.reconcile(&document); // Undo creation.
        assert!(state.draft.is_none());
        assert!(!state.has_pending_changes());
    }

    #[test]
    fn external_shot_edit_does_not_silently_replace_a_pending_draft() {
        let mut previs = PrevisDocument {
            shots: vec![Shot::default()],
            ..PrevisDocument::default()
        };
        let mut state = PrevisUiState::default();
        state.reconcile_shots(&previs);
        state.draft.as_mut().unwrap().name = "My pending edit".into();
        previs.shots[0].name = "Changed externally".into();
        state.reconcile_shots(&previs);
        assert_eq!(state.draft.as_ref().unwrap().name, "My pending edit");
        assert_ne!(state.source.as_ref(), previs.shots.first());
        assert!(state.has_pending_changes());
    }

    #[test]
    fn shot_controls_keep_disjoint_actions_and_clear_them_when_selecting_a_sequence() {
        use myth_scene_io::{AnimationActionDocument, AnimationPlayerDocument, NodeDocument};

        fn frame(
            context: &egui::Context,
            document: &SceneDocument,
            shot: &mut Shot,
            events: Vec<egui::Event>,
        ) -> egui::FullOutput {
            context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(960.0, 720.0),
                    )),
                    events,
                    ..Default::default()
                },
                |root| {
                    egui::CentralPanel::default()
                        .show_inside(root, |ui| draw_draft(ui, document, shot));
                },
            )
        }
        fn position(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
            match shape {
                egui::Shape::Text(text) if text.galley.text() == label => {
                    Some(text.pos + text.galley.size() * 0.5)
                }
                egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| position(shape, label)),
                _ => None,
            }
        }

        let mut document = SceneDocument::new();
        document.nodes.push(NodeDocument::new("actor"));
        let mut player = AnimationPlayerDocument::default();
        for action in ["Walk", "Placement"] {
            player
                .actions
                .insert(action.into(), AnimationActionDocument::new(action, vec![]));
        }
        document.animation.players.insert("actor".into(), player);
        document.animation.sequences.insert(
            "main".into(),
            myth_scene_io::AnimationSequenceDocument {
                name: "Main sequence".into(),
                duration: 5.0,
                looping: false,
                tracks: vec![],
            },
        );
        let mut shot = Shot {
            actions: vec![ActionSelection {
                player: "actor".into(),
                action: "Walk".into(),
            }],
            ..Default::default()
        };
        let context = egui::Context::default();
        for label in ["Add action", "actor", "Placement"] {
            frame(&context, &document, &mut shot, vec![]);
            let output = frame(&context, &document, &mut shot, vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| position(&shape.shape, label))
                .unwrap_or_else(|| panic!("visible menu entry: {label}"));
            for pressed in [true, false] {
                frame(
                    &context,
                    &document,
                    &mut shot,
                    vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                );
            }
        }
        assert_eq!(
            shot.actions,
            vec![
                ActionSelection {
                    player: "actor".into(),
                    action: "Walk".into()
                },
                ActionSelection {
                    player: "actor".into(),
                    action: "Placement".into()
                },
            ]
        );
        for label in ["Clip actions / static", "Main sequence"] {
            frame(&context, &document, &mut shot, vec![]);
            let output = frame(&context, &document, &mut shot, vec![]);
            let pos = output
                .shapes
                .iter()
                .find_map(|shape| position(&shape.shape, label))
                .unwrap_or_else(|| panic!("visible sequence choice: {label}"));
            for pressed in [true, false] {
                frame(
                    &context,
                    &document,
                    &mut shot,
                    vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                );
            }
        }
        assert_eq!(shot.sequence.as_deref(), Some("main"));
        assert!(shot.actions.is_empty());
        shot.validate().unwrap();
    }
}
