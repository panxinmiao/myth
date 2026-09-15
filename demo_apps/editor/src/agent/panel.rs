//! Scene assistant UI. Drawing never performs network or scene operations.

use super::{AgentConfig, ConversationMessage, ConversationRole};

#[derive(Clone, Debug, Default)]
pub struct AgentUiState {
    pub config: AgentConfig,
    pub prompt: String,
    pub messages: Vec<ConversationMessage>,
    pub events: Vec<String>,
    pub status: String,
    pub running: bool,
    pub allow_images: bool,
    pub proposal: Option<ProposalUi>,
    pub can_undo: bool,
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
    Cancel,
    Apply,
    Discard,
    Undo,
    Clear,
    Inspect(String),
}

impl AgentUiState {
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
        .show(ui, |ui| draw_contents(ui, state))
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
    egui::CollapsingHeader::new("Model connection").default_open(state.config.model.is_empty()).open(state.running.then_some(false)).show(ui, |ui| {
        ui.add_enabled_ui(!state.running, |ui| {
            egui::Grid::new("agent_model_configuration").num_columns(2).show(ui, |ui| {
                ui.label("Base URL");
                ui.add(egui::TextEdit::singleline(&mut state.config.base_url).desired_width(420.0)); ui.end_row();
                ui.label("Model");
                ui.add(egui::TextEdit::singleline(&mut state.config.model).hint_text("Model ID from your provider").desired_width(420.0)); ui.end_row();
                ui.label("API key environment variable");
                ui.add(egui::TextEdit::singleline(&mut state.config.api_key_env).hint_text("Leave empty for a local service without authentication").desired_width(420.0)); ui.end_row();
            });
            ui.checkbox(&mut state.allow_images, "Allow this conversation to send viewport images (requires a vision model)");
        });
        ui.weak("Send shares your prompt and requested scene / asset metadata with this endpoint. Keys stay in environment variables; connection settings are local editor preferences.");
    });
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
            .add_enabled(
                !state.running && !state.prompt.trim().is_empty(),
                egui::Button::new("Send"),
            )
            .clicked()
            || (!state.running
                && prompt.has_focus()
                && ui
                    .input(|input| input.modifiers.command && input.key_pressed(egui::Key::Enter)));
        if send {
            commands.push(AgentCommand::Send);
        }
    });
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
