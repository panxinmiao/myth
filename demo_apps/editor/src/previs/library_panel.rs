//! Searchable, shared greybox catalog. Instances become ordinary editable nodes.

use super::proxies::{ProxyCategory, ProxyKind};

#[derive(Clone, Debug, Default)]
pub struct LibraryUiState {
    pub open: bool,
    search: String,
    category: Option<ProxyCategory>,
    selected: Option<ProxyKind>,
    #[cfg(test)]
    add_rect: Option<egui::Rect>,
    #[cfg(test)]
    window_rect: Option<egui::Rect>,
}

/// Keep browsing available during playback or a pending scene edit, while
/// placement uses the same guarded transaction as other authoring commands.
pub fn draw(ctx: &egui::Context, state: &mut LibraryUiState, editable: bool) -> Option<ProxyKind> {
    if !state.open {
        return None;
    }
    let mut open = state.open;
    let mut add = None;
    let maximum = ctx.content_rect().size() * 0.85;
    let shown = egui::Window::new("Greybox library")
        .id(egui::Id::new("greybox_library_window"))
        .open(&mut open)
        .resizable(true)
        .default_size(egui::vec2(680.0, 540.0))
        .default_pos(ctx.content_rect().center() - egui::vec2(680.0, 540.0).min(maximum) * 0.5)
        .constrain_to(ctx.content_rect().shrink(4.0))
        .max_size(maximum)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                // Measure the trailing action before filling the remainder;
                // a fixed width allowance can overflow with editor styling
                // and make Window grow again on every idle frame.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Clear").clicked() {
                        state.search.clear();
                    }
                    ui.add(
                        egui::TextEdit::singleline(&mut state.search)
                            .hint_text("Search names, descriptions or tags")
                            .desired_width(f32::INFINITY),
                    );
                });
            });
            ui.horizontal_wrapped(|ui| {
                ui.selectable_value(&mut state.category, None, "All");
                for category in ProxyCategory::ALL {
                    ui.selectable_value(&mut state.category, Some(category), category.label());
                }
            });
            let visible: Vec<_> = ProxyKind::ALL
                .into_iter()
                .filter(|kind| {
                    state.category.is_none_or(|category| kind.category() == category)
                        && kind.matches_search(&state.search)
                })
                .collect();
            if state.selected.is_none_or(|kind| !visible.contains(&kind)) {
                state.selected = visible.first().copied();
            }
            ui.weak(format!("{} assets · W × H × D in meters", visible.len()));
            ui.separator();
            // Reserve the selected asset's actual footer before sizing results.
            // A guessed footer height creates a frame-to-frame growth loop when
            // wrapped text or the disabled-authoring hint needs more space.
            ui.with_layout(egui::Layout::bottom_up(egui::Align::Min), |ui| {
                if let Some(kind) = state.selected {
                    if !editable {
                        ui.weak("Finish the current edit or return to Edit mode to place an asset.");
                    }
                    // Keep these as separate rows: a wrapping horizontal child
                    // grows downward even inside a bottom-up parent.
                    ui.weak("Ground origin · +Y up · editable parts");
                    let response = ui
                        .add_enabled(editable, egui::Button::new("Add to scene"))
                        .on_hover_text(
                            "Place at the scene origin and select the new group. One Undo removes the whole instance.",
                        );
                    #[cfg(test)]
                    {
                        state.add_rect = Some(response.rect);
                    }
                    if response.clicked() {
                        add = Some(kind);
                    }
                    ui.weak(kind.tags().join(" · "));
                    ui.label(kind.description());
                    let [width, height, depth] = kind.dimensions();
                    ui.label(format!("{width:.2} × {height:.2} × {depth:.2} m"));
                    ui.strong(kind.label());
                }
                ui.separator();
                let grid_height = ui.available_height().min(330.0);
                ui.allocate_ui_with_layout(
                    egui::vec2(ui.available_width(), grid_height),
                    egui::Layout::top_down(egui::Align::Min),
                    |ui| {
                        egui::ScrollArea::vertical()
                            .id_salt("greybox_library_results")
                            .max_height(grid_height)
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if visible.is_empty() {
                                    ui.weak("No matching assets. Try another category or search term.");
                                }
                                let columns = if ui.available_width() >= 420.0 { 2 } else { 1 };
                                let width = (ui.available_width()
                                    - ui.spacing().item_spacing.x * (columns - 1) as f32)
                                    / columns as f32;
                                // These are equal-width cards, not content-sized table
                                // columns. Grid remembers previous column widths, which
                                // pushes a shrinking Window back toward its old width.
                                for row in visible.chunks(columns) {
                                    ui.horizontal(|ui| {
                                        for &kind in row {
                                            let [x, y, z] = kind.dimensions();
                                            let text = format!("{}\n{x:.2} × {y:.2} × {z:.2} m", kind.label());
                                            let response = ui.add_sized(
                                                [width, 52.0],
                                                egui::Button::selectable(state.selected == Some(kind), text)
                                                    .wrap(),
                                            );
                                            if response.on_hover_text(kind.description()).clicked() {
                                                state.selected = Some(kind);
                                            }
                                        }
                                    });
                                }
                            });
                    },
                );
            });
        });
    #[cfg(test)]
    {
        state.window_rect = shown.map(|shown| shown.response.rect);
    }
    #[cfg(not(test))]
    let _ = shown;
    state.open = open;
    add
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Harness {
        context: egui::Context,
        state: LibraryUiState,
        screen: egui::Rect,
        editable: bool,
    }

    impl Harness {
        fn new(width: f32, height: f32, populated: bool, editable: bool) -> Self {
            let context = egui::Context::default();
            crate::ui::configure_style(&context);
            Self {
                context,
                state: LibraryUiState {
                    open: true,
                    search: if populated { "" } else { "no matching asset" }.into(),
                    ..LibraryUiState::default()
                },
                screen: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, height)),
                editable,
            }
        }

        fn frame(&mut self, events: Vec<egui::Event>) -> Option<ProxyKind> {
            // Preserve the original placement harness's first-pass result:
            // an egui layout retry must not turn one input into two actions.
            let before = self.state.clone();
            let mut first = None;
            let _ = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(self.screen),
                    events,
                    ..Default::default()
                },
                |_| {
                    let mut next = before.clone();
                    let result = draw(&self.context, &mut next, self.editable);
                    if first.is_none() {
                        first = Some((next, result));
                    }
                },
            );
            let (next, result) = first.expect("library UI pass");
            self.state = next;
            result
        }

        fn settle(&mut self) {
            for _ in 0..3 {
                assert!(self.frame(Vec::new()).is_none());
            }
        }

        fn assert_stable(&mut self, description: &str) {
            let before = self.state.window_rect.expect("library window");
            for frame in 0..120 {
                assert!(self.frame(Vec::new()).is_none());
                let after = self.state.window_rect.expect("library window");
                assert!(
                    (after.size() - before.size()).abs().max_elem() <= 1.0,
                    "{description}, idle frame {frame}: {before:?} -> {after:?}"
                );
            }
        }

        fn resize_width(&mut self, delta: f32) {
            let from = self
                .state
                .window_rect
                .expect("library window")
                .right_center();
            let to = from + egui::vec2(delta, 0.0);
            let button = |pos, pressed| egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: egui::Modifiers::NONE,
            };
            for events in [
                vec![egui::Event::PointerMoved(from)],
                vec![button(from, true)],
                vec![egui::Event::PointerMoved(to)],
                vec![button(to, false)],
            ] {
                assert!(self.frame(events).is_none());
            }
            self.settle();
        }
    }

    #[test]
    fn narrow_catalog_places_filtered_asset_only_when_authoring_is_enabled() {
        for (width, height) in [(480.0, 720.0), (1440.0, 900.0)] {
            for populated in [false, true] {
                for editable in [true, false] {
                    let mut harness = Harness::new(width, height, populated, editable);
                    harness.settle();
                    let before = harness.state.window_rect.expect("library window");
                    harness.assert_stable(&format!(
                        "screen {width}, populated {populated}, editable {editable}"
                    ));
                    harness.resize_width(-80.0);
                    let smaller = harness.state.window_rect.expect("library window");
                    assert!(
                        smaller.width() < before.width() - 50.0,
                        "window must shrink after dragging its edge: {before:?} -> {smaller:?}"
                    );
                    harness.assert_stable("after shrinking");
                    harness.resize_width(50.0);
                    let larger = harness.state.window_rect.expect("library window");
                    assert!(
                        larger.width() > smaller.width() + 30.0,
                        "window must grow after dragging its edge: {smaller:?} -> {larger:?}"
                    );
                    harness.assert_stable("after growing");

                    // Continue the same window journey through filtering and
                    // the original enabled/disabled authoring transaction.
                    harness.state.search = "doorway".into();
                    harness.state.category = Some(ProxyCategory::Architecture);
                    harness.settle();
                    assert_eq!(harness.state.selected, Some(ProxyKind::Doorway));
                    let window = harness.state.window_rect.expect("library window");
                    assert!(window.width() < harness.screen.width());
                    assert!(window.height() < harness.screen.height());
                    let button = harness.state.add_rect.expect("placement button");
                    assert!(harness.screen.contains_rect(button));
                    let position = button.center();
                    let mut created = Vec::new();
                    for pressed in [true, false] {
                        created.extend(harness.frame(vec![
                            egui::Event::PointerMoved(position),
                            egui::Event::PointerButton {
                                pos: position,
                                button: egui::PointerButton::Primary,
                                pressed,
                                modifiers: egui::Modifiers::NONE,
                            },
                        ]));
                    }
                    let expected: Vec<_> =
                        editable.then_some(ProxyKind::Doorway).into_iter().collect();
                    assert_eq!(created, expected);
                }
            }
        }
    }
}
