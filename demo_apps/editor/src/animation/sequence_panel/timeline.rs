//! Compact section rows. The canvas scrolls in both directions, while track
//! labels remain readable at the left edge of the visible timeline.

use super::SequenceUiState;
use crate::ui::display_name;

const GUTTER: f32 = 150.0;
const ROW: f32 = 29.0;
const RULER: f32 = 25.0;

fn focus_id(ui: &egui::Ui) -> egui::Id {
    ui.id().with("sequence_canvas")
}

pub(super) fn draw(
    ui: &mut egui::Ui,
    state: &mut SequenceUiState,
    editable: bool,
    can_seek: bool,
    focus_requested: bool,
) -> Option<f32> {
    let mut sought = None;
    let mut remove = false;
    let focus_id = focus_id(ui);
    let draft = state.draft.as_mut()?;
    let scale = state.pixels_per_second;
    let duration = draft.sequence.duration.max(0.0);
    let width = (GUTTER + duration * scale + 12.0).max(ui.available_width());
    let height = (RULER + ROW * draft.sequence.tracks.len() as f32).max(65.0);
    egui::ScrollArea::both()
        .id_salt(("sequence_timeline", &draft.id))
        .auto_shrink([false, false])
        .show_viewport(ui, |ui, _viewport| {
            let (canvas, _) = ui.allocate_exact_size(egui::vec2(width, height), egui::Sense::hover());
            // A stable canvas owns keyboard focus, even after its selected
            // section is removed. Repeated Delete must not reach scene nodes.
            let focus = ui.interact(canvas, focus_id, egui::Sense::click_and_drag());
            if focus.clicked() || focus.secondary_clicked() {
                focus.request_focus();
                state.section = None;
            }
            let visible = canvas.intersect(ui.clip_rect());
            let origin = canvas.left() + GUTTER;
            let timeline_left = visible.left() + GUTTER.min(visible.width() * 0.45);
            let timeline_clip = egui::Rect::from_min_max(egui::pos2(timeline_left, visible.top()), visible.max);
            let painter = ui.painter().with_clip_rect(timeline_clip);
            painter.rect_filled(canvas, 2.0, egui::Color32::from_gray(24));
            let step = ruler_step(scale);
            let first_tick = (((timeline_left - origin) / scale) / step).floor().max(0.0) as u32;
            let last_tick = ((((visible.right() - origin) / scale) / step).ceil().max(0.0) as u32).min(first_tick.saturating_add(100));
            for index in first_tick..=last_tick {
                let time = index as f32 * step;
                if time > duration { break; }
                let x = origin + time * scale;
                painter.line_segment([egui::pos2(x, canvas.top()), egui::pos2(x, canvas.bottom())], egui::Stroke::new(1.0_f32, egui::Color32::from_gray(43)));
                painter.text(egui::pos2(x + 3.0, canvas.top() + 4.0), egui::Align2::LEFT_TOP,
                    format!("{time:.1}s"), egui::FontId::proportional(11.0), egui::Color32::GRAY);
            }
            let ruler = egui::Rect::from_min_max(egui::pos2(timeline_left, canvas.top()), egui::pos2(visible.right(), canvas.top() + RULER)).intersect(visible);
            if can_seek && ruler.is_positive() {
                let response = ui.interact(ruler, ui.id().with("sequence_ruler"), egui::Sense::click_and_drag());
                if (response.clicked() || response.dragged()) && let Some(pointer) = response.interact_pointer_pos() {
                    focus.request_focus();
                    state.time = ((pointer.x - origin) / scale).clamp(0.0, duration);
                    sought = Some(state.time);
                }
            }
            for (index, track) in draft.sequence.tracks.iter_mut().enumerate() {
                let top = canvas.top() + RULER + index as f32 * ROW;
                if top + ROW < visible.top() || top > visible.bottom() { continue; }
                let row = egui::Rect::from_min_max(egui::pos2(canvas.left(), top), egui::pos2(canvas.right(), top + ROW));
                painter.line_segment([row.left_bottom(), row.right_bottom()], egui::Stroke::new(1.0_f32, egui::Color32::from_gray(47)));
                for section in &mut track.sections {
                    let rect = egui::Rect::from_min_max(egui::pos2(origin + section.start * scale, top + 3.0), egui::pos2(origin + section.end * scale, top + ROW - 3.0));
                    let hit = rect.intersect(timeline_clip);
                    if !hit.is_positive() { continue; }
                    let response = ui.interact(hit, ui.id().with((&track.id, &section.id)), egui::Sense::click_and_drag())
                        .on_hover_text(format!("{}\n{:.2}–{:.2} s · {:.2}×{}\nDrag to move; select to edit source range and fades.", section.action,
                            section.start, section.end, section.speed, if section.looping { " · loop" } else { "" }));
                    if response.clicked() || response.secondary_clicked() || response.drag_started() {
                        focus.request_focus();
                        state.track = Some(track.id.clone());
                        state.section = Some(section.id.clone());
                    }
                    response.context_menu(|ui| {
                        if ui.add_enabled(editable, egui::Button::new("Delete section")).clicked() {
                            remove = true;
                            focus.request_focus();
                            ui.close();
                        }
                    });
                    if editable && response.dragged() {
                        let delta = ui.input(|input| input.pointer.delta().x) / scale;
                        let length = (section.end - section.start).max(0.001);
                        section.start = (section.start + delta).clamp(0.0, (duration - length).max(0.0));
                        section.end = section.start + length;
                    }
                    let selected = state.section.as_ref() == Some(&section.id) && state.track.as_ref() == Some(&track.id);
                    let color = if selected { egui::Color32::from_rgb(75, 133, 171) } else { egui::Color32::from_rgb(56, 89, 116) };
                    painter.rect_filled(rect, 3.0, color);
                    painter.rect_stroke(rect, 3.0, egui::Stroke::new(1.0_f32, if selected { egui::Color32::LIGHT_BLUE } else { egui::Color32::from_gray(125) }), egui::StrokeKind::Inside);
                    let fade_in = (section.fade_in * scale).min(rect.width());
                    let fade_out = (section.fade_out * scale).min(rect.width());
                    if fade_in > 0.0 { painter.line_segment([rect.left_bottom(), egui::pos2(rect.left() + fade_in, rect.top())], egui::Stroke::new(1.0_f32, egui::Color32::WHITE)); }
                    if fade_out > 0.0 { painter.line_segment([egui::pos2(rect.right() - fade_out, rect.top()), rect.right_bottom()], egui::Stroke::new(1.0_f32, egui::Color32::WHITE)); }
                    if rect.width() > 25.0 {
                        painter.with_clip_rect(hit.shrink(2.0)).text(rect.left_center() + egui::vec2(5.0, 0.0), egui::Align2::LEFT_CENTER,
                            display_name::compact_name(&section.action, 32), egui::FontId::proportional(12.0), egui::Color32::WHITE);
                    }
                }
                // Pin track labels after drawing bars, so horizontal scrolling
                // never covers them with section geometry or hit regions.
                let label_rect = egui::Rect::from_min_max(egui::pos2(visible.left(), top), egui::pos2(timeline_left, top + ROW)).intersect(visible);
                if label_rect.is_positive() {
                    let selected = state.track.as_ref() == Some(&track.id);
                    ui.painter().rect_filled(label_rect, 0.0, egui::Color32::from_gray(if selected { 51 } else { 31 }));
                    ui.painter().with_clip_rect(label_rect.shrink(3.0)).text(label_rect.left_center() + egui::vec2(6.0, 0.0), egui::Align2::LEFT_CENTER,
                        display_name::compact_name(&track.name, 22), egui::FontId::proportional(12.0), egui::Color32::LIGHT_GRAY);
                    if ui.interact(label_rect, ui.id().with(("track", &track.id)), egui::Sense::click()).on_hover_text(format!("{}\nPlayer: {}", track.name, track.player)).clicked() {
                        focus.request_focus();
                        state.track = Some(track.id.clone());
                        state.section = None;
                    }
                }
            }
            let cursor = origin + state.time.clamp(0.0, duration) * scale;
            painter.line_segment([egui::pos2(cursor, canvas.top()), egui::pos2(cursor, canvas.bottom())], egui::Stroke::new(1.5_f32, egui::Color32::GOLD));
            if draft.sequence.tracks.is_empty() { ui.painter().text(canvas.left_top() + egui::vec2(8.0, 35.0), egui::Align2::LEFT_TOP,
                "Choose an object, add a track, then add an animation section.", egui::FontId::proportional(12.0), egui::Color32::GRAY); }
            if focus_requested || remove { focus.request_focus(); }
            if focus.has_focus() && !ui.ctx().text_edit_focused() {
                let delete = ui.input_mut(|input| {
                    input.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                        | input.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
                });
                remove |= editable && delete;
            }
        });
    if remove {
        state.delete_selected_section();
    }
    sought
}

fn ruler_step(scale: f32) -> f32 {
    let desired = 70.0 / scale;
    let power = 10.0_f32.powf(desired.log10().floor());
    [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|multiple| multiple * power)
        .find(|step| *step >= desired)
        .unwrap_or(10.0 * power)
}
