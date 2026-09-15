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
                ui.add(
                    egui::TextEdit::singleline(&mut state.search)
                        .hint_text("Search names, descriptions or tags")
                        .desired_width((ui.available_width() - 55.0).max(100.0)),
                );
                if ui.small_button("Clear").clicked() {
                    state.search.clear();
                }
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
            let grid_height = (ui.available_height() - 145.0).clamp(100.0, 330.0);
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
                    egui::Grid::new("greybox_library_cards")
                        .num_columns(columns)
                        .spacing(egui::vec2(8.0, 6.0))
                        .show(ui, |ui| {
                            for (index, kind) in visible.iter().copied().enumerate() {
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
                                if (index + 1) % columns == 0 {
                                    ui.end_row();
                                }
                            }
                        });
                });
            ui.separator();
            if let Some(kind) = state.selected {
                ui.strong(kind.label());
                let [width, height, depth] = kind.dimensions();
                ui.label(format!("{width:.2} × {height:.2} × {depth:.2} m"));
                ui.label(kind.description());
                ui.weak(kind.tags().join(" · "));
                ui.horizontal_wrapped(|ui| {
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
                    ui.weak("Ground origin · +Y up · editable parts");
                });
                if !editable {
                    ui.weak("Finish the current edit or return to Edit mode to place an asset.");
                }
            }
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

    #[test]
    fn narrow_catalog_places_filtered_asset_only_when_authoring_is_enabled() {
        for editable in [true, false] {
            let ctx = egui::Context::default();
            let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(480.0, 720.0));
            let mut state = LibraryUiState {
                open: true,
                search: "doorway".into(),
                category: Some(ProxyCategory::Architecture),
                ..LibraryUiState::default()
            };
            let frame = |state: &mut LibraryUiState, events| {
                let before = state.clone();
                let mut first = None;
                let _ = ctx.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        events,
                        ..Default::default()
                    },
                    |_| {
                        let mut next = before.clone();
                        let result = draw(&ctx, &mut next, editable);
                        if first.is_none() {
                            first = Some((next, result));
                        }
                    },
                );
                let (next, result) = first.unwrap();
                *state = next;
                result
            };
            for _ in 0..3 {
                assert!(frame(&mut state, Vec::new()).is_none());
            }
            assert_eq!(state.selected, Some(ProxyKind::Doorway));
            let window = state.window_rect.expect("library window");
            assert!(window.width() < screen.width());
            assert!(window.height() < screen.height());
            let button = state.add_rect.expect("placement button");
            assert!(screen.contains_rect(button));
            let position = button.center();
            let mut created = Vec::new();
            for pressed in [true, false] {
                created.extend(frame(
                    &mut state,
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
            let expected: Vec<_> = editable.then_some(ProxyKind::Doorway).into_iter().collect();
            assert_eq!(created, expected);
        }
    }
}
