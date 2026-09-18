//! Scene assistant UI. Drawing never performs network or scene operations.

use super::{
    AgentConfig, AgentRunBudget, AvailableModel, ConversationMessage, ConversationRole,
    ServicePreset, SessionApiKey,
};

#[derive(Clone, Debug, Default)]
#[allow(clippy::struct_excessive_bools)] // Discovery, running, image permission and Undo are independent UI flags.
pub struct AgentUiState {
    pub config: AgentConfig,
    pub session_key: SessionApiKey,
    pub models: Vec<AvailableModel>,
    pub models_loading: bool,
    pub models_status: String,
    pub model_search: String,
    pub models_revision: u64,
    /// Set only by a user credential edit, never by opening the editor.
    pub models_auto_refresh_at: Option<f64>,
    pub saved_connections: Vec<AgentConfig>,
    pub connection_status: String,
    pub connection_busy: bool,
    pub prompt: String,
    pub messages: Vec<ConversationMessage>,
    pub events: Vec<String>,
    pub status: String,
    pub running: bool,
    /// Applying an accepted candidate may copy dependencies before installation.
    /// Keep its controls stable until that background operation finishes.
    pub applying_proposal: bool,
    /// A completed run reached one of its configured limits.
    pub budget_stop: Option<String>,
    /// Original user request for an explicit continuation from current context.
    pub continuation_task: Option<String>,
    pub proposal: Option<ProposalUi>,
    pub animation_inspection: Option<AnimationInspectionUi>,
    pub can_undo: bool,
}

#[derive(Clone, Debug, Default)]
pub struct AnimationInspectionUi {
    pub time_seconds: f32,
    pub action_labels: Vec<String>,
    pub loading: bool,
}

#[derive(Clone, Debug)]
pub struct ProposalUi {
    pub label: String,
    pub summary: String,
    pub ready: bool,
    pub objects: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub enum AgentCommand {
    Send,
    Continue,
    Cancel,
    Apply,
    Discard,
    Undo,
    Clear,
    Inspect(String),
    RestoreAnimationView,
    RefreshModels,
    CancelModels,
    SelectConnection(AgentConfig),
    SaveConnection,
    RestoreKey,
    ForgetKey,
}

impl AgentUiState {
    /// Invalidate model discovery after changing service, credentials or project.
    /// The selected ID stays editable even when a service cannot list models.
    pub fn reset_models(&mut self) {
        self.models_revision = self.models_revision.wrapping_add(1);
        self.models.clear();
        self.models_loading = false;
        self.models_status.clear();
        self.model_search.clear();
        self.models_auto_refresh_at = None;
    }

    #[must_use]
    pub fn model_blocker(&self) -> Option<&'static str> {
        let model = self.selected_model()?;
        if model.tools == Some(false) {
            Some("This model does not support tool calling. Choose another model.")
        } else if self.config.allow_images && model.vision == Some(false) {
            Some(
                "This model does not accept images. Disable viewport images or choose a vision model.",
            )
        } else {
            None
        }
    }

    fn selected_model(&self) -> Option<&AvailableModel> {
        self.models
            .iter()
            .find(|model| model.id == self.config.model.trim())
    }

    pub fn event(&mut self, text: impl Into<String>) {
        if self.events.len() >= 100 {
            self.events.remove(0);
        }
        self.events.push(text.into().chars().take(2000).collect());
    }

    pub fn message(&mut self, role: ConversationRole, text: String) {
        if self.messages.len() >= 32 {
            self.messages.remove(0);
        }
        self.messages.push(ConversationMessage { role, text });
    }
}

pub fn draw(ui: &mut egui::Ui, state: &mut AgentUiState) -> Vec<AgentCommand> {
    // Keep setup, review and send controls reachable when the dock is short.
    egui::ScrollArea::vertical()
        .id_salt("assistant_panel")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if state.applying_proposal {
                ui.horizontal_wrapped(|ui| {
                    ui.spinner();
                    ui.strong("Applying proposal…");
                    ui.label("Preparing project assets. Review and conversation controls will be available when this finishes.");
                });
            }
            ui.add_enabled_ui(!state.applying_proposal, |ui| draw_contents(ui, state)).inner
        })
        .inner
}

fn draw_contents(ui: &mut egui::Ui, state: &mut AgentUiState) -> Vec<AgentCommand> {
    let mut commands = Vec::new();
    ui.horizontal_wrapped(|ui| {
        ui.strong("Scene assistant");
        if state.running {
            ui.spinner();
        }
        if !state.status.is_empty() {
            ui.label(&state.status);
        }
        if state.running && ui.button("Stop").clicked() {
            commands.push(AgentCommand::Cancel);
        }
        if !state.running && ui.small_button("New conversation").clicked() {
            commands.push(AgentCommand::Clear);
        }
        if ui
            .add_enabled(
                state.can_undo && !state.running,
                egui::Button::new("Undo last applied proposal"),
            )
            .clicked()
        {
            commands.push(AgentCommand::Undo);
        }
    });
    let mut key_lost_focus = false;
    egui::CollapsingHeader::new("Model connection")
        .default_open(state.config.model.is_empty())
        .open(state.running.then_some(false))
        .show(ui, |ui| {
            ui.add_enabled_ui(!state.running && !state.connection_busy, |ui| {
                key_lost_focus = connection_controls(ui, state, &mut commands);
            });
            ui.weak("Save connection remembers this service and model on this computer. On Windows, its key is stored in Credential Manager. Model lookup sends no scene data.");
        });
    poll_model_refresh(ui, state, key_lost_focus, &mut commands);
    run_limits_controls(ui, state, &mut commands);
    if let Some(reason) = &state.budget_stop {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.colored_label(egui::Color32::YELLOW, reason);
            if ui
                .add_enabled(can_continue(state), egui::Button::new("Continue task"))
                .on_hover_text("Start a new run with fresh limits, the current scene or candidate, the conversation and the original task. The assistant reinspects current state; this does not resume the previous hidden tool transcript.")
                .clicked()
            {
                commands.push(AgentCommand::Continue);
            }
            ui.weak("The current candidate remains available for review. Adjust Run limits before continuing if needed.");
        });
    }
    if let Some(inspection) = &state.animation_inspection {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Animation inspection");
                ui.label(format!("Time: {:.3} s", inspection.time_seconds));
                if inspection.loading {
                    ui.spinner();
                    ui.label("Sampling…");
                }
                // Restoration can cancel a pending sample or an assistant run.
                // The app owns both cancellation and authored-pose restoration.
                if ui.button("Restore authored pose").clicked() {
                    commands.push(AgentCommand::RestoreAnimationView);
                }
            });
            ui.horizontal_wrapped(|ui| {
                for label in inspection.action_labels.iter().take(4) {
                    ui.label(crate::ui::display_name::compact_name(label, 28))
                        .on_hover_text(label);
                }
                if inspection.action_labels.len() > 4 {
                    ui.weak(format!("+{} more", inspection.action_labels.len() - 4));
                }
            });
            ui.weak("Read-only animation sample. SceneLogic is not executed.");
        });
    }
    if let Some(proposal) = &state.proposal {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.strong(&proposal.label);
                ui.colored_label(
                    egui::Color32::from_rgb(238, 195, 106),
                    if proposal.ready {
                        "Candidate visible — not applied"
                    } else {
                        "Loading candidate…"
                    },
                );
                if ui
                    .add_enabled(
                        proposal.ready && !state.running,
                        egui::Button::new("Apply proposal"),
                    )
                    .clicked()
                {
                    commands.push(AgentCommand::Apply);
                }
                if ui.button("Discard proposal").clicked() {
                    commands.push(AgentCommand::Discard);
                }
            });
            egui::CollapsingHeader::new("Changes").show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("assistant_changes")
                    .max_height(120.0)
                    .show(ui, |ui| {
                        ui.label(&proposal.summary);
                        ui.horizontal_wrapped(|ui| {
                            for (id, name) in &proposal.objects {
                                ui.push_id(id, |ui| {
                                    if ui
                                        .small_button(crate::ui::display_name::compact_name(
                                            name, 28,
                                        ))
                                        .on_hover_text(name)
                                        .clicked()
                                    {
                                        commands.push(AgentCommand::Inspect(id.clone()));
                                    }
                                });
                            }
                        });
                    });
            });
        });
    }
    ui.horizontal(|ui| {
        let prompt = ui.add_enabled(
            !state.running,
            egui::TextEdit::multiline(&mut state.prompt)
                .desired_rows(2)
                .desired_width((ui.available_width() - 85.0).max(100.0))
                .hint_text("Describe what to build or adjust using the current scene and assets…"),
        );
        let send = ui
            .add_enabled(can_send(state), egui::Button::new("Send"))
            .clicked()
            || (can_send(state)
                && prompt.has_focus()
                && ui.input_mut(|input| {
                    input.consume_key(egui::Modifiers::COMMAND, egui::Key::Enter)
                }));
        if send {
            commands.push(AgentCommand::Send);
        }
    });
    if let Some(reason) = state.model_blocker() {
        ui.colored_label(egui::Color32::YELLOW, reason);
    }
    egui::ScrollArea::vertical()
        .id_salt("agent_conversation")
        .max_height(280.0)
        .stick_to_bottom(true)
        .show(ui, |ui| {
            for message in &state.messages {
                ui.strong(match message.role {
                    ConversationRole::User => "You",
                    ConversationRole::Assistant => "Assistant",
                });
                ui.label(&message.text);
                ui.separator();
            }
            egui::CollapsingHeader::new("Tool activity").show(ui, |ui| {
                for event in &state.events {
                    ui.label(event);
                }
            });
        });
    commands
}

fn can_send(state: &AgentUiState) -> bool {
    !state.applying_proposal
        && !state.running
        && !state.connection_busy
        && !state.prompt.trim().is_empty()
        && state.config.validate_for_run().is_ok()
        && state.model_blocker().is_none()
}

fn can_continue(state: &AgentUiState) -> bool {
    !state.applying_proposal
        && !state.running
        && !state.connection_busy
        && state.continuation_task.is_some()
        && state.config.validate_for_run().is_ok()
        && state.model_blocker().is_none()
}

fn run_limits_controls(
    ui: &mut egui::Ui,
    state: &mut AgentUiState,
    commands: &mut Vec<AgentCommand>,
) {
    let budget = &state.config.run_budget;
    ui.horizontal_wrapped(|ui| {
        ui.weak(format!(
            "Run limits: {} rounds · {} tools · {} min",
            budget.max_rounds, budget.max_tool_calls, budget.max_minutes
        ));
    });
    egui::CollapsingHeader::new("Run limits")
        .default_open(false)
        .show(ui, |ui| {
            ui.add_enabled_ui(!state.running && !state.connection_busy, |ui| {
                egui::Grid::new("assistant_run_limits")
                    .num_columns(2)
                    .show(ui, |ui| {
                        ui.label("Model rounds");
                        ui.add(
                            egui::DragValue::new(&mut state.config.run_budget.max_rounds)
                                .range(1..=AgentRunBudget::MAX_ROUNDS)
                                .speed(1),
                        )
                        .on_hover_text("Maximum model requests in one run (1–256). A round is not a reasoning-token limit.");
                        ui.end_row();
                        ui.label("Tool calls");
                        ui.add(
                            egui::DragValue::new(&mut state.config.run_budget.max_tool_calls)
                                .range(1..=AgentRunBudget::MAX_TOOL_CALLS)
                                .speed(1),
                        )
                        .on_hover_text("Maximum total tool calls in one run (1–4096).");
                        ui.end_row();
                        ui.label("Minutes");
                        ui.add(
                            egui::DragValue::new(&mut state.config.run_budget.max_minutes)
                                .range(1..=AgentRunBudget::MAX_MINUTES)
                                .speed(1),
                        )
                        .on_hover_text("Maximum elapsed run time in minutes (1–240).");
                        ui.end_row();
                    });
                if ui
                    .add_enabled(
                        state.config.validate().is_ok(),
                        egui::Button::new("Save run limits"),
                    )
                    .on_hover_text("Save these limits with this connection on this computer. This also saves the current service, model and API key using Save connection.")
                    .clicked()
                {
                    commands.push(AgentCommand::SaveConnection);
                }
            });
            ui.weak("Changes apply to the next Send or Continue. Limits are saved per connection; Save run limits also saves the current connection settings.");
            ui.weak("Rounds count model requests, not thinking tokens. Individual request and tool timeouts still apply.");
            if !state.connection_status.is_empty() {
                ui.label(&state.connection_status);
            }
        });
}

fn connection_controls(
    ui: &mut egui::Ui,
    state: &mut AgentUiState,
    commands: &mut Vec<AgentCommand>,
) -> bool {
    let mut key_lost_focus = false;
    if !state.saved_connections.is_empty() {
        ui.horizontal(|ui| {
            ui.label("Saved connections");
            egui::ComboBox::from_id_salt("assistant_saved_connections")
                .selected_text("Choose a saved service…")
                .width(420.0)
                .show_ui(ui, |ui| {
                    for config in &state.saved_connections {
                        let label = format!("{} · {}", config.base_url, config.model);
                        if ui.selectable_label(false, &label).clicked() {
                            commands.push(AgentCommand::SelectConnection(config.clone()));
                            ui.close();
                        }
                    }
                });
        });
    }
    egui::Grid::new("agent_model_configuration")
        .num_columns(2)
        .show(ui, |ui| {
            ui.label("Service");
            let previous = ServicePreset::detect(&state.config.base_url);
            let mut preset = previous;
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_id_salt("assistant_service")
                    .selected_text(preset.label())
                    .width(260.0)
                    .show_ui(ui, |ui| {
                        for option in ServicePreset::ALL {
                            ui.selectable_value(&mut preset, option, option.label());
                        }
                    });
                if preset != previous {
                    let mut config = state.config.clone();
                    preset.apply(&mut config);
                    if let Some(saved) = state.saved_connections.iter().find(|saved| {
                        super::credential_store::normalize_endpoint(&saved.base_url).ok()
                            == super::credential_store::normalize_endpoint(&config.base_url).ok()
                            && !config.base_url.is_empty()
                    }) {
                        config.clone_from(saved);
                    }
                    state.config = config.clone();
                    state.session_key.clear();
                    state.reset_models();
                    state.connection_status.clear();
                    commands.push(AgentCommand::SelectConnection(config));
                }
                if preset != ServicePreset::Custom {
                    ui.add(egui::Label::new(&state.config.base_url).truncate())
                        .on_hover_text("Choose Custom to enter another service URL.");
                }
            });
            ui.end_row();

            if preset == ServicePreset::Custom {
                ui.label("Base URL");
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut state.config.base_url)
                            .desired_width(420.0)
                            .hint_text("https://your-service.example/v1"),
                    )
                    .changed()
                {
                    state.config.allow_images = false;
                    state.session_key.clear();
                    state.reset_models();
                    state.connection_status.clear();
                }
                ui.end_row();
            }

            ui.label("API key");
            let (key, cleared) = ui
                .horizontal(|ui| {
                    let key =
                        session_key_editor(ui, &mut state.session_key, &state.config.base_url);
                    (key, ui.small_button("Clear").clicked())
                })
                .inner;
            key_lost_focus = key.lost_focus();
            if cleared {
                state.session_key.clear();
                state.reset_models();
            } else if key.changed() {
                state.reset_models();
                if state
                    .session_key
                    .resolve_for(&state.config.base_url)
                    .is_some()
                {
                    state.models_auto_refresh_at = Some(ui.input(|input| input.time) + 0.6);
                }
            }
            ui.end_row();

            ui.label("Available models");
            model_picker(ui, state);
            ui.end_row();
        });

    ui.horizontal_wrapped(|ui| {
        if state.models_loading {
            ui.spinner();
            ui.label("Loading models…");
            if ui.button("Cancel model query").clicked() {
                state.models_auto_refresh_at = None;
                commands.push(AgentCommand::CancelModels);
            }
        } else if ui
            .add_enabled(
                state.config.validate_connection().is_ok(),
                egui::Button::new("Refresh models"),
            )
            .clicked()
        {
            state.models_auto_refresh_at = None;
            commands.push(AgentCommand::RefreshModels);
        }
        if !state.models_status.is_empty() {
            ui.label(&state.models_status);
        }
    });
    model_capabilities(ui, state);
    ui.horizontal_wrapped(|ui| {
        let valid = state.config.validate().is_ok();
        if ui
            .add_enabled(valid, egui::Button::new("Save connection"))
            .clicked()
        {
            commands.push(AgentCommand::SaveConnection);
        }
        let supported = super::credential_store::is_supported();
        let valid_endpoint = state.config.validate_connection().is_ok();
        if ui
            .add_enabled(
                valid_endpoint && supported,
                egui::Button::new("Restore saved key"),
            )
            .clicked()
        {
            commands.push(AgentCommand::RestoreKey);
        }
        if ui
            .add_enabled(
                valid_endpoint && supported,
                egui::Button::new("Forget saved key"),
            )
            .clicked()
        {
            commands.push(AgentCommand::ForgetKey);
        }
        if state.connection_busy {
            ui.spinner();
        }
    });
    if !super::credential_store::is_supported() {
        ui.weak("Persistent keys are currently supported on Windows. Connection settings still save locally; use a session key or environment variable here.");
    }
    if !state.connection_status.is_empty() {
        ui.label(&state.connection_status);
    }
    if state.models.is_empty() {
        ui.weak("If model discovery is unavailable, use Advanced connection to enter a model ID.");
    }
    ui.collapsing("Advanced connection", |ui| {
        egui::Grid::new("assistant_advanced_connection").num_columns(2).show(ui, |ui| {
            ui.label("Key environment variable");
            if ui.add(egui::TextEdit::singleline(&mut state.config.api_key_env)
                .hint_text("Fallback variable name; optional")
                .desired_width(420.0))
                .on_hover_text("Enter the environment variable NAME. Used only when the session key is empty. Click Refresh models after changing it.")
                .changed() {
                state.reset_models();
            }
            ui.end_row();
            ui.label("Manual model ID");
            ui.add(egui::TextEdit::singleline(&mut state.config.model)
                .desired_width(420.0).hint_text("Use this if listing is unavailable or your model is missing"));
            ui.end_row();
        });
    });
    ui.checkbox(
        &mut state.config.allow_images,
        "Allow this connection to send viewport images (requires a vision model)",
    )
    .on_hover_text(
        "Saved with Save connection and restored for this service when the editor reopens.",
    );
    key_lost_focus
}

fn model_picker(ui: &mut egui::Ui, state: &mut AgentUiState) {
    let label = if state.config.model.trim().is_empty() {
        "Choose a model"
    } else {
        state.config.model.trim()
    };
    egui::ComboBox::from_id_salt("assistant_available_models")
        .selected_text(crate::ui::display_name::compact_name(label, 44))
        .width(420.0)
        .truncate()
        .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
        .show_ui(ui, |ui| {
            ui.add(
                egui::TextEdit::singleline(&mut state.model_search)
                    .hint_text("Search model name or ID")
                    .desired_width(400.0),
            );
            let search = state.model_search.trim().to_lowercase();
            let mut matches = 0;
            egui::ScrollArea::vertical()
                .max_height(220.0)
                .show(ui, |ui| {
                    for model in &state.models {
                        if !model.id.to_lowercase().contains(&search)
                            && !model.name.to_lowercase().contains(&search)
                        {
                            continue;
                        }
                        matches += 1;
                        let full = if model.name.is_empty() || model.name == model.id {
                            model.id.clone()
                        } else {
                            format!("{} · {}", model.name, model.id)
                        };
                        let response = ui
                            .add_enabled(
                                model.tools != Some(false),
                                egui::Button::selectable(
                                    state.config.model == model.id,
                                    crate::ui::display_name::compact_name(&full, 64),
                                )
                                .truncate(),
                            )
                            .on_hover_text(format!("{full}\n{}", capability_summary(model)));
                        if response.clicked() {
                            state.config.model.clone_from(&model.id);
                            ui.close();
                        }
                    }
                });
            if matches == 0 {
                ui.weak(if state.models.is_empty() {
                    "Refresh models, or enter a model ID manually."
                } else {
                    "No matching models."
                });
            }
            if state.models.iter().any(|model| model.tools == Some(false)) {
                ui.weak("Models without tool calling are disabled.");
            }
        });
}

fn capability_summary(model: &AvailableModel) -> String {
    let capability = |value| match value {
        Some(true) => "supported",
        Some(false) => "not supported",
        None => "unknown",
    };
    let context = model
        .context_length
        .map_or_else(String::new, |length| format!(" · Context: {length} tokens"));
    format!(
        "Tool calling: {} · Vision: {}{context}",
        capability(model.tools),
        capability(model.vision)
    )
}

fn model_capabilities(ui: &mut egui::Ui, state: &AgentUiState) {
    if let Some(model) = state.selected_model() {
        ui.small(capability_summary(model));
        if model.tools.is_none() || (state.config.allow_images && model.vision.is_none()) {
            ui.weak("The service did not report all required capabilities. Confirm tool calling and, when enabled, image support with your provider.");
        }
    } else if !state.config.model.trim().is_empty() {
        if state.models.is_empty() {
            ui.weak("Capabilities unknown for this model ID. Confirm tool calling and optional image support with your provider.");
        } else {
            ui.colored_label(egui::Color32::YELLOW, "This model ID was not returned by the service. Choose an available model, or verify the manual ID in Advanced connection. Its capabilities are unknown.");
        }
    }
}

fn poll_model_refresh(
    ui: &egui::Ui,
    state: &mut AgentUiState,
    key_lost_focus: bool,
    commands: &mut Vec<AgentCommand>,
) {
    if state.applying_proposal {
        return;
    }
    let Some(deadline) = state.models_auto_refresh_at else {
        return;
    };
    if state.running || state.models_loading || state.connection_busy {
        state.models_auto_refresh_at = None;
        return;
    }
    let now = ui.input(|input| input.time);
    // A pointer press may be on Clear; let the button's release cancel the
    // scheduled query before treating a mouse focus change as completed input.
    let focus_finished = key_lost_focus && !ui.input(|input| input.pointer.any_down());
    if focus_finished || now >= deadline {
        state.models_auto_refresh_at = None;
        if state.config.validate_connection().is_ok() {
            commands.push(AgentCommand::RefreshModels);
        }
    } else {
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_secs_f64(deadline - now));
    }
}

fn session_key_editor(
    ui: &mut egui::Ui,
    key: &mut SessionApiKey,
    base_url: &str,
) -> egui::Response {
    let id = ui.make_persistent_id("assistant_session_api_key");
    // Egui's password flag masks drawing/copying, but its normal text undoer
    // retains plaintext. Do not let Clear or a service switch revive a key.
    if let Some(mut state) = egui::text_edit::TextEditState::load(ui.ctx(), id) {
        state.clear_undoer();
        state.store(ui.ctx(), id);
    }
    let mut output = egui::TextEdit::singleline(key.edit_for(base_url))
        .id(id)
        .password(true)
        .desired_width(350.0)
        .hint_text("Paste key, then Save connection to remember it")
        .show(ui);
    output.state.clear_undoer();
    output.state.store(ui.ctx(), id);
    output.response.response
}

#[cfg(test)]
mod tests {
    use super::{
        AgentCommand, AgentConfig, AgentUiState, AnimationInspectionUi, AvailableModel, ProposalUi,
        ServicePreset, SessionApiKey, can_send, draw, session_key_editor,
    };

    const SERVICE: &str = "https://model-service.test/v1";
    const OTHER_SERVICE: &str = "https://other-service.test/v1";
    const TEST_KEY: &str = "fake-session-key-for-ui-test";

    #[derive(Default)]
    struct KeyEditorHarness {
        context: egui::Context,
        key: SessionApiKey,
        id: Option<egui::Id>,
        time: f64,
    }

    impl KeyEditorHarness {
        fn frame(&mut self, service: &str, events: Vec<egui::Event>) -> egui::FullOutput {
            // Advance beyond TextEdit's normal undo stabilization interval so
            // these checks would expose retained password history.
            self.time += 2.0;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(600.0, 160.0),
                    )),
                    time: Some(self.time),
                    events,
                    focused: true,
                    ..Default::default()
                },
                |ui| {
                    self.id = Some(session_key_editor(ui, &mut self.key, service).id);
                },
            );
            assert!(
                output
                    .shapes
                    .iter()
                    .all(|shape| !contains_text(&shape.shape, TEST_KEY)),
                "the password must not appear in the rendered text"
            );
            assert!(
                !format!("{:?}", output.platform_output.events).contains(TEST_KEY),
                "accessibility events must not expose the password"
            );
            output
        }

        fn focus(&mut self, service: &str) {
            self.frame(service, Vec::new());
            let id = self.id.unwrap();
            self.context.memory_mut(|memory| memory.request_focus(id));
            self.frame(service, Vec::new());
            assert!(self.context.memory(|memory| memory.has_focus(id)));
        }

        fn shortcut(&mut self, service: &str, key: egui::Key) -> egui::FullOutput {
            self.frame(
                service,
                [true, false]
                    .into_iter()
                    .map(|pressed| egui::Event::Key {
                        key,
                        physical_key: Some(key),
                        pressed,
                        repeat: false,
                        modifiers: egui::Modifiers {
                            ctrl: true,
                            command: true,
                            ..egui::Modifiers::NONE
                        },
                    })
                    .collect(),
            )
        }

        fn paste(&mut self) -> egui::FullOutput {
            let output = self.frame(SERVICE, vec![egui::Event::Paste(TEST_KEY.into())]);
            assert_eq!(self.key.resolve_for(SERVICE).as_deref(), Some(TEST_KEY));
            output
        }
    }

    fn contains_text(shape: &egui::Shape, text: &str) -> bool {
        match shape {
            egui::Shape::Text(value) => value.galley.text().contains(text),
            egui::Shape::Vec(shapes) => shapes.iter().any(|shape| contains_text(shape, text)),
            _ => false,
        }
    }

    #[test]
    fn session_password_accepts_paste_masks_drawing_and_blocks_copy() {
        let mut harness = KeyEditorHarness::default();
        harness.focus(SERVICE);
        harness.paste();
        // Egui retains the hint-text galley for the first input frame when an
        // empty TextEdit receives text. Verify the mask on its next paint;
        // frame() still checks both frames for plaintext exposure.
        let output = harness.frame(SERVICE, Vec::new());
        let mask: String = std::iter::repeat_n(
            egui::epaint::text::PASSWORD_REPLACEMENT_CHAR,
            TEST_KEY.chars().count(),
        )
        .collect();
        assert!(
            output
                .shapes
                .iter()
                .any(|shape| contains_text(&shape.shape, &mask))
        );

        harness.shortcut(SERVICE, egui::Key::A);
        let editor = egui::text_edit::TextEditState::load(&harness.context, harness.id.unwrap())
            .expect("the actual password widget stores its selection");
        assert_eq!(
            editor.cursor.char_range().unwrap().as_sorted_char_range(),
            0..TEST_KEY.chars().count(),
            "Copy must be tested with the whole password actually selected"
        );
        let copied = harness.frame(SERVICE, vec![egui::Event::Copy]);
        assert!(
            copied
                .platform_output
                .commands
                .iter()
                .all(|command| { !matches!(command, egui::OutputCommand::CopyText(_)) })
        );
        assert_eq!(harness.key.resolve_for(SERVICE).as_deref(), Some(TEST_KEY));
    }

    #[test]
    fn cleared_session_password_cannot_be_restored_by_keyboard_undo() {
        let mut harness = KeyEditorHarness::default();
        harness.focus(SERVICE);
        harness.paste();
        for _ in 0..3 {
            harness.frame(SERVICE, Vec::new());
        }
        // This is the same production operation used by the Clear button.
        harness.key.clear();
        assert!(harness.key.resolve_for(SERVICE).is_none());
        for _ in 0..3 {
            harness.shortcut(SERVICE, egui::Key::Z);
            assert!(harness.key.resolve_for(SERVICE).is_none());
        }
    }

    #[test]
    fn switching_model_service_cannot_restore_previous_password_by_keyboard_undo() {
        let mut harness = KeyEditorHarness::default();
        harness.focus(SERVICE);
        harness.paste();
        for _ in 0..3 {
            harness.frame(SERVICE, Vec::new());
        }
        for service in [OTHER_SERVICE, SERVICE, OTHER_SERVICE] {
            // Ctrl+Z arrives in the very first frame after the URL changes.
            harness.shortcut(service, egui::Key::Z);
            assert!(harness.key.resolve_for(SERVICE).is_none());
            assert!(harness.key.resolve_for(OTHER_SERVICE).is_none());
            harness.frame(service, Vec::new());
            harness.shortcut(service, egui::Key::Z);
            assert!(harness.key.resolve_for(service).is_none());
        }
    }

    struct ConnectionHarness {
        context: egui::Context,
        state: AgentUiState,
        time: f64,
        shapes: Vec<egui::epaint::ClippedShape>,
    }

    impl Default for ConnectionHarness {
        fn default() -> Self {
            Self {
                context: egui::Context::default(),
                state: AgentUiState {
                    config: AgentConfig {
                        base_url: SERVICE.into(),
                        model: String::new(),
                        api_key_env: String::new(),
                        ..AgentConfig::default()
                    },
                    ..AgentUiState::default()
                },
                time: 0.0,
                shapes: Vec::new(),
            }
        }
    }

    impl ConnectionHarness {
        fn frame(&mut self, elapsed: f64, events: Vec<egui::Event>) -> Vec<AgentCommand> {
            let modifiers = events
                .iter()
                .find_map(|event| {
                    if let egui::Event::Key { modifiers, .. } = event {
                        Some(*modifiers)
                    } else {
                        None
                    }
                })
                .unwrap_or(egui::Modifiers::NONE);
            self.frame_with_modifiers(elapsed, events, modifiers)
        }

        fn frame_with_modifiers(
            &mut self,
            elapsed: f64,
            events: Vec<egui::Event>,
            modifiers: egui::Modifiers,
        ) -> Vec<AgentCommand> {
            self.time += elapsed;
            let before = self.state.clone();
            let mut result = None;
            let output = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(1000.0, 1200.0),
                    )),
                    time: Some(self.time),
                    modifiers,
                    events,
                    focused: true,
                    ..Default::default()
                },
                |ui| {
                    let mut state = before.clone();
                    let commands = draw(ui, &mut state);
                    if result.is_none() {
                        result = Some((state, commands));
                    }
                },
            );
            let (state, commands) = result.unwrap();
            self.state = state;
            self.shapes = output.shapes;
            commands
        }

        fn settle(&mut self) {
            for _ in 0..3 {
                assert!(self.frame(0.01, Vec::new()).is_empty());
            }
        }

        fn click(&mut self, label: &str) -> Vec<AgentCommand> {
            fn point(shape: &egui::Shape, label: &str) -> Option<egui::Pos2> {
                match shape {
                    egui::Shape::Text(text) if text.galley.text() == label => {
                        Some(text.pos + text.galley.size() * 0.5)
                    }
                    egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| point(shape, label)),
                    _ => None,
                }
            }
            let pos = self
                .shapes
                .iter()
                .find_map(|shape| {
                    point(&shape.shape, label).filter(|point| shape.clip_rect.contains(*point))
                })
                .unwrap_or_else(|| panic!("visible connection widget: {label}"));
            let mut commands = Vec::new();
            for pressed in [true, false] {
                commands.extend(self.frame(
                    0.01,
                    vec![
                        egui::Event::PointerMoved(pos),
                        egui::Event::PointerButton {
                            pos,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                ));
            }
            commands.extend(self.frame(0.01, Vec::new()));
            commands
        }

        fn enter(&mut self) -> Vec<AgentCommand> {
            self.frame(
                0.01,
                vec![egui::Event::Key {
                    key: egui::Key::Enter,
                    physical_key: Some(egui::Key::Enter),
                    pressed: true,
                    repeat: false,
                    modifiers: egui::Modifiers {
                        ctrl: true,
                        command: true,
                        ..egui::Modifiers::NONE
                    },
                }],
            )
        }
    }

    fn available_model(
        id: &str,
        name: &str,
        tools: Option<bool>,
        vision: Option<bool>,
    ) -> AvailableModel {
        AvailableModel {
            id: id.into(),
            name: name.into(),
            tools,
            vision,
            context_length: Some(32_768),
        }
    }

    #[test]
    fn applying_proposal_keeps_review_read_only_until_background_completion() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.state.prompt = "Continue building the scene".into();
        harness.state.continuation_task = Some("Build a scene".into());
        harness.state.budget_stop = Some("Previous run reached its limit".into());
        harness.state.can_undo = true;
        harness.state.proposal = Some(ProposalUi {
            label: "Imported scene assets".into(),
            summary: "Add a model from a local library".into(),
            ready: true,
            objects: Vec::new(),
        });
        harness.state.applying_proposal = true;
        harness.state.models_auto_refresh_at = Some(0.0);
        let proposal = format!("{:?}", harness.state.proposal);
        harness.settle();
        assert!(
            harness
                .shapes
                .iter()
                .any(|shape| contains_text(&shape.shape, "Applying proposal…"))
        );
        assert!(!can_send(&harness.state));
        assert!(!super::can_continue(&harness.state));
        for label in [
            "Apply proposal",
            "Discard proposal",
            "New conversation",
            "Send",
            "Continue task",
            "Undo last applied proposal",
        ] {
            assert!(
                harness.click(label).is_empty(),
                "{label} must stay disabled during application"
            );
        }
        assert!(harness.enter().is_empty());
        assert_eq!(format!("{:?}", harness.state.proposal), proposal);
        assert_eq!(harness.state.prompt, "Continue building the scene");
        harness.state.applying_proposal = false;
        harness.state.models_auto_refresh_at = None;
        harness.settle();
        assert!(matches!(
            harness.click("Discard proposal").as_slice(),
            [AgentCommand::Discard]
        ));
        assert!(matches!(
            harness.click("Apply proposal").as_slice(),
            [AgentCommand::Apply]
        ));
    }

    #[test]
    fn animation_inspection_restores_during_loading_or_running_without_changing_proposal() {
        let proposal_state = |state: &AgentUiState| {
            state.proposal.as_ref().map(|proposal| {
                (
                    proposal.label.clone(),
                    proposal.summary.clone(),
                    proposal.ready,
                    proposal.objects.clone(),
                )
            })
        };
        for (loading, running) in [(false, false), (true, false), (false, true), (true, true)] {
            let mut harness = ConnectionHarness::default();
            harness.state.config.model = "test-model".into();
            harness.state.prompt = "Continue reviewing the animation".into();
            harness.state.running = running;
            harness.state.proposal = Some(ProposalUi {
                label: "Camera animation proposal".into(),
                summary: "Retain the proposed camera track changes".into(),
                ready: true,
                objects: vec![("camera-id".into(), "Camera".into())],
            });
            let proposal_before = proposal_state(&harness.state);
            let labels: Vec<_> = (0..6)
                .map(|index| {
                    format!("Action {index}: imported camera animation with a long source name")
                })
                .collect();
            harness.state.animation_inspection = Some(AnimationInspectionUi {
                time_seconds: 1.25,
                action_labels: labels.clone(),
                loading,
            });
            harness.settle();
            for (index, label) in labels.iter().enumerate() {
                let compact = crate::ui::display_name::compact_name(label, 28);
                assert_eq!(
                    harness
                        .shapes
                        .iter()
                        .any(|shape| contains_text(&shape.shape, &compact)),
                    index < 4,
                );
            }
            assert!(matches!(
                harness.click("Restore authored pose").as_slice(),
                [AgentCommand::RestoreAnimationView]
            ));
            assert_eq!(proposal_state(&harness.state), proposal_before);
            // The status block emits an intent; it neither discards the proposal
            // nor clears inspection before the application handles restoration.
            assert!(harness.state.animation_inspection.is_some());
            assert!(matches!(
                harness.click("Discard proposal").as_slice(),
                [AgentCommand::Discard]
            ));
            if !running {
                assert!(matches!(
                    harness.click("Apply proposal").as_slice(),
                    [AgentCommand::Apply]
                ));
                assert!(matches!(
                    harness.click("Send").as_slice(),
                    [AgentCommand::Send]
                ));
            }
            assert_eq!(proposal_state(&harness.state), proposal_before);
        }
    }

    #[test]
    fn provider_selection_queries_explicitly_but_opening_connection_does_not() {
        let mut harness = ConnectionHarness::default();
        harness.state.models.push(available_model(
            "previous-model",
            "Previous",
            Some(true),
            None,
        ));
        *harness.state.session_key.edit_for(SERVICE) = TEST_KEY.into();
        harness.settle();
        assert!(harness.frame(10.0, Vec::new()).is_empty());
        assert!(harness.click(ServicePreset::Custom.label()).is_empty());
        let commands = harness.click(ServicePreset::OpenRouter.label());
        assert!(matches!(
            commands.as_slice(),
            [AgentCommand::SelectConnection(_)]
        ));
        let mut expected = AgentConfig::default();
        ServicePreset::OpenRouter.apply(&mut expected);
        assert_eq!(harness.state.config, expected);
        assert!(harness.state.models.is_empty());
        assert!(harness.state.models_revision > 0);
        assert!(harness.state.session_key.resolve_for(SERVICE).is_none());
        assert!(
            harness
                .state
                .session_key
                .resolve_for(&expected.base_url)
                .is_none()
        );
        assert!(harness.frame(10.0, Vec::new()).is_empty());
    }

    #[test]
    fn pasted_credentials_query_once_after_debounce_and_clear_cancels_pending_query() {
        let mut harness = ConnectionHarness::default();
        harness.settle();
        assert!(
            harness
                .click("Paste key, then Save connection to remember it")
                .is_empty()
        );
        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste(TEST_KEY.into())])
                .is_empty()
        );
        assert_eq!(
            harness.state.session_key.resolve_for(SERVICE).as_deref(),
            Some(TEST_KEY)
        );
        assert!(harness.frame(0.3, Vec::new()).is_empty());
        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste("-suffix".into())])
                .is_empty()
        );
        assert!(harness.frame(0.3, Vec::new()).is_empty());
        assert!(matches!(
            harness.frame(0.31, Vec::new()).as_slice(),
            [AgentCommand::RefreshModels]
        ));
        assert!(harness.frame(10.0, Vec::new()).is_empty());

        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste("-changed".into())])
                .is_empty()
        );
        assert!(harness.click("Clear").is_empty());
        assert!(harness.frame(10.0, Vec::new()).is_empty());
        assert!(harness.state.models_auto_refresh_at.is_none());
        assert!(harness.state.session_key.resolve_for(SERVICE).is_none());
    }

    #[test]
    fn model_picker_filters_by_name_and_disables_models_without_tools() {
        let mut harness = ConnectionHarness::default();
        harness.state.models = vec![
            available_model("chat-only", "Chat", Some(false), Some(false)),
            available_model("studio-tools", "Studio", Some(true), Some(true)),
            available_model("unknown-model", "Other", None, None),
        ];
        harness.settle();
        assert!(harness.click("Choose a model").is_empty());
        assert!(harness.click("Chat · chat-only").is_empty());
        assert!(harness.state.config.model.is_empty());
        assert!(egui::Popup::is_any_open(&harness.context));
        assert!(harness.click("Search model name or ID").is_empty());
        assert!(egui::Popup::is_any_open(&harness.context));
        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste("sTuDiO".into())])
                .is_empty()
        );
        assert_eq!(harness.state.model_search, "sTuDiO");
        harness.settle();
        assert!(
            harness
                .shapes
                .iter()
                .all(|shape| !contains_text(&shape.shape, "Chat · chat-only"))
        );
        assert!(harness.click("Studio · studio-tools").is_empty());
        assert_eq!(harness.state.config.model, "studio-tools");
        assert!(harness.state.model_blocker().is_none());
    }

    #[test]
    fn manual_model_id_remains_usable_when_discovery_is_unavailable() {
        let mut harness = ConnectionHarness::default();
        harness.state.models_status = "This service does not provide a model list.".into();
        harness.state.prompt = "Build a box".into();
        harness.settle();
        assert!(harness.click("Advanced connection").is_empty());
        // The second field is clipped while CollapsingHeader reveals its body.
        // Wait for the real animation before locating and clicking the field.
        let animation_time = f64::from(harness.context.global_style().animation_time);
        assert!(harness.frame(animation_time + 0.01, Vec::new()).is_empty());
        assert!(
            harness
                .click("Use this if listing is unavailable or your model is missing")
                .is_empty()
        );
        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste("private-tools-model".into())])
                .is_empty()
        );
        harness.settle();
        assert_eq!(harness.state.config.model, "private-tools-model");
        assert!(can_send(&harness.state));
        assert!(
            harness
                .shapes
                .iter()
                .any(|shape| contains_text(&shape.shape, "Capabilities unknown"))
        );
        assert!(matches!(
            harness.click("Send").as_slice(),
            [AgentCommand::Send]
        ));
    }

    #[test]
    fn invalid_manual_model_id_does_not_disable_model_discovery() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "invalid\nmodel".into();
        harness.state.prompt = "Build a box".into();
        harness.settle();
        assert!(harness.click("Model connection").is_empty());
        assert!(!can_send(&harness.state));
        assert!(matches!(
            harness.click("Refresh models").as_slice(),
            [AgentCommand::RefreshModels]
        ));
    }

    #[test]
    fn send_click_and_shortcut_both_reject_known_missing_model_capabilities() {
        for (tools, vision, images, allowed) in [
            (Some(false), Some(true), false, false),
            (Some(true), Some(false), true, false),
            (Some(true), Some(false), false, true),
            (None, None, true, true),
        ] {
            let mut harness = ConnectionHarness::default();
            harness.state.config.model = "test-model".into();
            harness
                .state
                .models
                .push(available_model("test-model", "Test", tools, vision));
            harness.state.prompt = "Build a box".into();
            harness.state.config.allow_images = images;
            harness.settle();
            let commands = harness.click("Send");
            assert_eq!(matches!(commands.as_slice(), [AgentCommand::Send]), allowed);
            assert!(harness.click("Build a box").is_empty());
            let commands = harness.enter();
            assert_eq!(matches!(commands.as_slice(), [AgentCommand::Send]), allowed);
        }
    }

    #[test]
    fn saving_a_connection_is_explicit_and_does_not_put_the_key_in_commands() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        *harness.state.session_key.edit_for(SERVICE) = TEST_KEY.into();
        harness.settle();
        assert!(harness.frame(10.0, Vec::new()).is_empty());
        assert!(harness.click("Model connection").is_empty());
        let animation_time = f64::from(harness.context.global_style().animation_time);
        assert!(harness.frame(animation_time + 0.01, Vec::new()).is_empty());
        let commands = harness.click("Save connection");
        assert!(matches!(
            commands.as_slice(),
            [AgentCommand::SaveConnection]
        ));
        assert!(!format!("{commands:?} {:?}", harness.state).contains(TEST_KEY));
        assert!(harness.click("Clear").is_empty());
        assert!(harness.state.session_key.resolve_for(SERVICE).is_none());
        assert!(harness.frame(10.0, Vec::new()).is_empty());
    }

    #[test]
    fn viewport_image_checkbox_edits_the_configuration_saved_by_the_connection() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.settle();
        assert!(harness.click("Model connection").is_empty());
        assert!(harness.frame(1.0, Vec::new()).is_empty());
        assert!(!harness.state.config.allow_images);
        for allowed in [true, false] {
            assert!(
                harness
                    .click(
                        "Allow this connection to send viewport images (requires a vision model)"
                    )
                    .is_empty()
            );
            assert_eq!(harness.state.config.allow_images, allowed);
            assert!(matches!(
                harness.click("Save connection").as_slice(),
                [AgentCommand::SaveConnection]
            ));
        }
    }

    #[test]
    fn run_limits_edit_configuration_and_save_only_on_explicit_click() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.settle();
        assert!(harness.shapes.iter().any(|shape| contains_text(
            &shape.shape,
            "Run limits: 40 rounds · 256 tools · 30 min"
        )));
        assert!(harness.click("Run limits").is_empty());
        assert!(harness.frame(1.0, Vec::new()).is_empty());
        assert!(harness.click("40").is_empty());
        assert!(
            harness
                .frame(0.01, vec![egui::Event::Paste("64".into())])
                .is_empty()
        );
        assert!(
            harness
                .frame(
                    0.01,
                    vec![egui::Event::Key {
                        key: egui::Key::Enter,
                        physical_key: Some(egui::Key::Enter),
                        pressed: true,
                        repeat: false,
                        modifiers: egui::Modifiers::NONE,
                    }],
                )
                .is_empty()
        );
        assert_eq!(harness.state.config.run_budget.max_rounds, 64);
        assert!(harness.frame(1.0, Vec::new()).is_empty());
        assert!(matches!(
            harness.click("Save run limits").as_slice(),
            [AgentCommand::SaveConnection]
        ));
    }

    #[test]
    fn run_limits_edit_and_save_are_disabled_during_running_or_connection_work() {
        for (running, connection_busy) in [(true, false), (false, true)] {
            let mut harness = ConnectionHarness::default();
            harness.state.config.model = "test-model".into();
            harness.settle();
            assert!(harness.click("Run limits").is_empty());
            assert!(harness.frame(1.0, Vec::new()).is_empty());
            harness.state.running = running;
            harness.state.connection_busy = connection_busy;
            harness.settle();
            let before = harness.state.config.run_budget;
            assert!(harness.click("40").is_empty());
            assert!(
                harness
                    .frame(0.01, vec![egui::Event::Paste("64".into())])
                    .is_empty()
            );
            assert_eq!(harness.state.config.run_budget, before);
            assert!(harness.click("Save run limits").is_empty());
        }
    }

    #[test]
    fn continue_requires_retained_task_valid_connection_and_model_capabilities() {
        let proposal_state = |state: &AgentUiState| {
            state.proposal.as_ref().map(|proposal| {
                (
                    proposal.label.clone(),
                    proposal.summary.clone(),
                    proposal.ready,
                    proposal.objects.clone(),
                )
            })
        };
        for case in 0..8 {
            let mut harness = ConnectionHarness::default();
            harness.state.config.model = "test-model".into();
            harness.state.budget_stop = Some("Model round limit reached (40).".into());
            harness.state.continuation_task = Some("Build an office scene".into());
            harness.state.proposal = Some(ProposalUi {
                label: "Office candidate".into(),
                summary: "The current candidate stays available".into(),
                ready: true,
                objects: Vec::new(),
            });
            match case {
                0 => {}
                1 => harness.state.running = true,
                2 => harness.state.connection_busy = true,
                3 => harness.state.continuation_task = None,
                4 => harness.state.config.model.clear(),
                5 => harness.state.models.push(available_model(
                    "test-model",
                    "Test",
                    Some(false),
                    Some(true),
                )),
                6 => {
                    harness.state.config.allow_images = true;
                    harness.state.models.push(available_model(
                        "test-model",
                        "Test",
                        Some(true),
                        Some(false),
                    ));
                }
                7 => harness.state.config.run_budget.max_rounds = 0,
                _ => unreachable!(),
            }
            let task_before = harness.state.continuation_task.clone();
            let proposal_before = proposal_state(&harness.state);
            harness.settle();
            let commands = harness.click("Continue task");
            assert_eq!(
                matches!(commands.as_slice(), [AgentCommand::Continue]),
                case == 0,
                "continuation availability for case {case}"
            );
            assert_eq!(harness.state.continuation_task, task_before);
            assert_eq!(proposal_state(&harness.state), proposal_before);
            assert!(harness.state.prompt.is_empty());
        }
    }

    #[test]
    fn saved_service_selection_restores_model_without_reusing_current_key() {
        let mut harness = ConnectionHarness::default();
        let mut saved = AgentConfig::default();
        ServicePreset::OpenRouter.apply(&mut saved);
        saved.model = "saved/model".into();
        saved.allow_images = true;
        harness.state.saved_connections.push(saved.clone());
        *harness.state.session_key.edit_for(SERVICE) = TEST_KEY.into();
        harness.settle();
        assert!(harness.click(ServicePreset::Custom.label()).is_empty());
        let commands = harness.click(ServicePreset::OpenRouter.label());
        assert!(
            matches!(commands.as_slice(), [AgentCommand::SelectConnection(config)] if config == &saved)
        );
        assert_eq!(harness.state.config, saved);
        assert!(harness.state.session_key.resolve_for(SERVICE).is_none());
        assert!(
            harness
                .state
                .session_key
                .resolve_for(&saved.base_url)
                .is_none()
        );
    }

    #[test]
    fn pending_local_connection_blocks_save_and_send() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.state.prompt = "Build a box".into();
        harness.settle();
        assert!(harness.click("Model connection").is_empty());
        harness.state.connection_busy = true;
        harness.settle();
        assert!(!can_send(&harness.state));
        assert!(harness.click("Save connection").is_empty());
        assert!(harness.click("Send").is_empty());
    }

    #[test]
    fn focused_prompt_sends_when_control_is_released_before_the_frame_ends() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.state.prompt = "Build a box".into();
        harness.settle();
        assert!(harness.click("Build a box").is_empty());
        assert!(harness.context.memory(|memory| memory.focused().is_some()));

        // The native adapter queues the chord with its own modifier snapshot,
        // then reports Control already released in the frame's final state.
        let events = [true, false]
            .into_iter()
            .map(|pressed| egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: Some(egui::Key::Enter),
                pressed,
                repeat: false,
                modifiers: egui::Modifiers {
                    ctrl: true,
                    command: true,
                    ..egui::Modifiers::NONE
                },
            })
            .collect();
        let commands = harness.frame_with_modifiers(0.01, events, egui::Modifiers::NONE);
        assert!(matches!(commands.as_slice(), [AgentCommand::Send]));
        assert_eq!(harness.state.prompt, "Build a box");
        assert!(harness.frame(0.01, Vec::new()).is_empty());
    }

    #[test]
    fn focused_prompt_keeps_plain_enter_when_control_is_pressed_later_in_the_frame() {
        let mut harness = ConnectionHarness::default();
        harness.state.config.model = "test-model".into();
        harness.state.prompt = "Build a box".into();
        harness.settle();
        assert!(harness.click("Build a box").is_empty());
        assert!(harness.context.memory(|memory| memory.focused().is_some()));

        // Enter preceded Control, so the event must remain a normal newline
        // even though Control is held by the time the editor renders.
        let events = [true, false]
            .into_iter()
            .map(|pressed| egui::Event::Key {
                key: egui::Key::Enter,
                physical_key: Some(egui::Key::Enter),
                pressed,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            })
            .collect();
        let commands = harness.frame_with_modifiers(
            0.01,
            events,
            egui::Modifiers {
                ctrl: true,
                command: true,
                ..egui::Modifiers::NONE
            },
        );
        assert!(commands.is_empty());
        assert_eq!(harness.state.prompt.matches('\n').count(), 1);
        assert_eq!(harness.state.prompt.replace('\n', ""), "Build a box");
        assert!(harness.frame(0.01, Vec::new()).is_empty());
    }
}
