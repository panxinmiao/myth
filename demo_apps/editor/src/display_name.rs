//! Display-only names: preserve authored values and identify widgets by full IDs.

use std::hash::Hash;

use egui::{InnerResponse, Response, Ui};

pub const DEFAULT_NAME_CHARS: usize = 32;

/// Keep both ends of a name without slicing through a Unicode scalar value.
#[must_use]
pub fn compact_name(full: &str, max_chars: usize) -> String {
    let count = full.chars().count();
    if count <= max_chars {
        return full.into();
    }
    if max_chars == 0 {
        return String::new();
    }
    let head = max_chars / 2;
    let tail = max_chars - head - 1;
    full.chars()
        .take(head)
        .chain(std::iter::once('…'))
        .chain(full.chars().skip(count - tail))
        .collect()
}

#[must_use]
pub fn short_name(full: &str) -> String {
    compact_name(full, DEFAULT_NAME_CHARS)
}

/// The full label is also the tooltip; identical names and IDs need no duplicate.
#[must_use]
pub fn node_name(name: Option<&str>, id: &str) -> String {
    name.filter(|name| !name.is_empty() && *name != id)
        .map_or_else(|| id.into(), |name| format!("{name} [{id}]"))
}

pub fn label(ui: &mut Ui, full: &str) -> Response {
    ui.add(egui::Label::new(short_name(full)).truncate())
        .on_hover_text(full)
}

pub fn small_button(ui: &mut Ui, stable_id: impl Hash, full: &str) -> Response {
    let id = ui.make_persistent_id(stable_id);
    ui.scope_builder(egui::UiBuilder::new().id(id), |ui| {
        ui.add(egui::Button::new(short_name(full)).small().truncate())
    })
    .inner
    .on_hover_text(full)
}

pub fn selectable_value<T: PartialEq>(
    ui: &mut Ui,
    current: &mut T,
    value: T,
    stable_id: impl Hash,
    full: &str,
) -> Response {
    let id = ui.make_persistent_id(stable_id);
    let mut response = ui
        .scope_builder(egui::UiBuilder::new().id(id), |ui| {
            ui.add(egui::Button::selectable(*current == value, short_name(full)).truncate())
        })
        .inner
        .on_hover_text(full);
    if response.clicked() && *current != value {
        *current = value;
        response.mark_changed();
    }
    response
}

pub fn combo_box<R>(
    ui: &mut Ui,
    stable_id: impl Hash,
    full: &str,
    contents: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<Option<R>> {
    let mut result = egui::ComboBox::from_id_salt(stable_id)
        .selected_text(short_name(full))
        .width(ui.available_width().min(260.0))
        .truncate()
        .show_ui(ui, contents);
    result.response = result.response.on_hover_text(full);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_names_preserve_unicode_ends_and_requested_limit() {
        let full = "动画混合_日本語_🦀_abcdefghijklmnop_最后骨骼";
        let compact = compact_name(full, 14);
        assert_eq!(compact.chars().count(), 14);
        assert!(compact.starts_with("动画混合_日本"));
        assert!(compact.ends_with("p_最后骨骼"));
        assert_eq!(compact_name("🦀动画", 0), "");
        assert_eq!(compact_name("🦀动画", 1), "…");
        assert_eq!(compact_name("🦀动画", 2), "🦀…");
        assert_eq!(compact_name("🦀动画", 3), "🦀动画");
        assert_eq!(full, "动画混合_日本語_🦀_abcdefghijklmnop_最后骨骼");
    }

    #[test]
    fn node_label_does_not_repeat_identical_name_and_id() {
        assert_eq!(node_name(Some("Bone"), "Bone"), "Bone");
        assert_eq!(node_name(Some(""), "Bone"), "Bone");
        assert_eq!(node_name(None, "Bone"), "Bone");
        assert_eq!(node_name(Some("骨骼"), "Bone"), "骨骼 [Bone]");
    }

    #[test]
    fn colliding_compact_labels_select_distinct_original_values_in_real_ui() {
        let first = "shared_prefix_that_is_long_FIRST_shared_suffix_that_is_long";
        let second = "shared_prefix_that_is_long_SECOND_shared_suffix_that_is_long";
        assert_eq!(short_name(first), short_name(second));
        let ctx = egui::Context::default();
        let mut selected = first.to_owned();
        let frame = |selected: &mut String, events, reverse| {
            let mut rows = Vec::new();
            let _ = ctx.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(180.0, 200.0),
                    )),
                    events,
                    ..Default::default()
                },
                |root| {
                    egui::CentralPanel::default().show_inside(root, |ui| {
                        let names = if reverse {
                            [second, first]
                        } else {
                            [first, second]
                        };
                        for full in names {
                            let response = selectable_value(ui, selected, full.into(), full, full);
                            rows.push((response.id, response.rect));
                        }
                    });
                },
            );
            rows
        };
        let rows = frame(&mut selected, Vec::new(), false);
        assert_ne!(rows[0].0, rows[1].0);
        assert!(rows.iter().all(|(_, rect)| rect.width() <= 164.0));
        let reversed = frame(&mut selected, Vec::new(), true);
        assert_eq!(reversed[0].0, rows[1].0);
        assert_eq!(reversed[1].0, rows[0].0);
        frame(&mut selected, Vec::new(), false);
        for index in [1, 0] {
            let position = rows[index].1.center();
            for pressed in [true, false] {
                frame(
                    &mut selected,
                    vec![
                        egui::Event::PointerMoved(position),
                        egui::Event::PointerButton {
                            pos: position,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        },
                    ],
                    false,
                );
            }
            assert_eq!(selected, [first, second][index]);
        }
    }
}
