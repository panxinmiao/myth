//! Scene assistant UI. Drawing never performs network or scene operations.

use super::{AgentConfig, ConversationMessage, ConversationRole, SessionApiKey};

#[derive(Clone, Debug, Default)]
pub struct AgentUiState {
    pub config: AgentConfig,
    pub session_key: SessionApiKey,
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
                ui.label("API key (this session)");
                ui.horizontal(|ui| {
                    session_key_editor(ui, &mut state.session_key, &state.config.base_url);
                    if ui.small_button("Clear").clicked() { state.session_key.clear(); }
                }); ui.end_row();
                ui.label("Key environment variable");
                ui.add(egui::TextEdit::singleline(&mut state.config.api_key_env).hint_text("Fallback when the session key is empty; optional for no authentication").desired_width(420.0))
                    .on_hover_text("Enter the environment variable NAME, not the API key. Ignored when a session key is provided."); ui.end_row();
            });
            ui.checkbox(&mut state.allow_images, "Allow this conversation to send viewport images (requires a vision model)");
        });
        ui.weak("Session keys stay in memory and clear when changing service or project. Send shares your prompt and requested scene / asset metadata with this endpoint.");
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
        .hint_text("Paste API key; not saved")
        .show(ui);
    output.state.clear_undoer();
    output.state.store(ui.ctx(), id);
    output.response.response
}

#[cfg(test)]
mod tests {
    use super::{SessionApiKey, session_key_editor};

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
}
