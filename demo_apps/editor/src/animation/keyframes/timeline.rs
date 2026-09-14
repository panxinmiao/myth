//! A virtualized keyframe timeline. Pointer gestures preview only their time
//! offset; releasing a drag produces one atomic document edit.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use egui::{
    Align2, Color32, FontId, Key, Modifiers, PointerButton, Pos2, Rect, Sense, Stroke, Ui, Vec2,
};
use myth_scene_io::{AnimationClipDocument, SceneDocument};

use crate::animation::authoring as animation_authoring;
use crate::ui::display_name;
use crate::animation::keyframes::operations as operations;
use crate::animation::keyframes::operations::KeyClipboard;
use crate::animation::keyframes::operations::KeyRef;

const LABEL_WIDTH: f32 = 200.0;
const SCROLLBAR_HEIGHT: f32 = 16.0;
const MIN_ZOOM: f32 = 0.001;
const RULER_HEIGHT: f32 = 23.0;
const ROW_HEIGHT: f32 = 25.0;
const KEY_RADIUS: f32 = 4.5;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TimelineSnap {
    Off,
    Seconds,
    #[default]
    Frames,
}

#[derive(Clone, Debug)]
enum Gesture {
    Keys {
        origin: Pos2,
        pivot: KeyRef,
        delta: f32,
        minimum: f32,
    },
    Box {
        origin: Pos2,
        current: Pos2,
        initial: Arc<Vec<KeyRef>>,
        additive: bool,
    },
    Pan {
        origin: Pos2,
        start: f32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowFilter {
    search: String,
    only_selected: bool,
    group_by_target: bool,
    selected_target: Option<String>,
    collapsed_targets: BTreeSet<String>,
}

#[derive(Clone, Debug)]
enum VisibleRow {
    Track(usize),
    Group {
        target: String,
        name: String,
        count: usize,
    },
}

#[derive(Clone, Debug)]
pub struct KeyframeTimelineState {
    pub snap: TimelineSnap,
    pub seconds_step: f32,
    pub frames_per_second: f32,
    pub view_start: f32,
    pub pixels_per_second: f32,
    pub label_width: f32,
    pub search: String,
    pub only_selected: bool,
    pub group_by_target: bool,
    selected_target: Option<String>,
    collapsed_targets: BTreeSet<String>,
    rows: Arc<Vec<VisibleRow>>,
    row_filter: Option<RowFilter>,
    scrollbar: Rect,
    scrollbar_thumb: Rect,
    scrollbar_drag: Option<(f32, f32)>,
    label_drag: Option<(f32, f32)>,
    selection: Arc<Vec<KeyRef>>,
    selected_track: Option<usize>,
    inspector_selection: Option<(Option<usize>, Option<usize>)>,
    clipboard: Option<Arc<KeyClipboard>>,
    source: Option<(u64, String, String, String)>,
    anchor: Option<KeyRef>,
    gesture: Option<Gesture>,
    first_track: usize,
    error: Option<String>,
    // Geometry is small, and useful to other editor UI tests without copying
    // animation payloads or depending on font-specific text positions.
    canvas: Rect,
    visible_rows: usize,
}

impl Default for KeyframeTimelineState {
    fn default() -> Self {
        Self {
            snap: TimelineSnap::Frames,
            seconds_step: 0.1,
            frames_per_second: 30.0,
            view_start: 0.0,
            pixels_per_second: 100.0,
            label_width: LABEL_WIDTH,
            search: String::new(),
            only_selected: false,
            group_by_target: false,
            selected_target: None,
            collapsed_targets: BTreeSet::new(),
            rows: Arc::default(),
            row_filter: None,
            scrollbar: Rect::NOTHING,
            scrollbar_thumb: Rect::NOTHING,
            scrollbar_drag: None,
            label_drag: None,
            selection: Arc::default(),
            selected_track: None,
            inspector_selection: None,
            clipboard: None,
            source: None,
            anchor: None,
            gesture: None,
            first_track: 0,
            error: None,
            canvas: Rect::NOTHING,
            visible_rows: 0,
        }
    }
}

impl KeyframeTimelineState {
    #[must_use]
    pub fn selection(&self) -> &[KeyRef] {
        &self.selection
    }

    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    #[must_use]
    pub fn canvas_rect(&self) -> Rect {
        self.canvas
    }

    /// Supply the current scene selection without changing track selection.
    pub fn set_selected_target(&mut self, target: Option<&str>) {
        if self.selected_target.as_deref() != target {
            self.selected_target = target.map(str::to_owned);
            if self.only_selected {
                self.first_track = 0;
            }
        }
    }

    /// Call when the Inspector selection changes, not every frame: this preserves
    /// the timeline's additive selection while synchronizing explicit Inspector changes.
    pub fn set_inspector_selection(&mut self, track: Option<usize>, key: Option<usize>) {
        self.inspector_selection = Some((track, key));
    }

    #[must_use]
    pub fn scrollbar_rect(&self) -> Rect {
        self.scrollbar
    }

    #[must_use]
    pub fn scrollbar_thumb_rect(&self) -> Rect {
        self.scrollbar_thumb
    }

    /// The position of a visible source key, before a pending drag is applied.
    #[must_use]
    pub fn key_position(&self, key: KeyRef) -> Option<Pos2> {
        self.track_row(key.track)
            .map(|row| Pos2::new(self.time_x(key.time), self.row_y(row)))
            .filter(|point| self.data_rect().contains(*point))
    }

    #[must_use]
    pub fn track_label_position(&self, track: usize) -> Option<Pos2> {
        self.track_row(track)
            .map(|row| Pos2::new(self.canvas.left() + self.label_width * 0.5, self.row_y(row)))
    }

    #[must_use]
    pub fn ruler_position(&self, time: f32) -> Option<Pos2> {
        let point = Pos2::new(self.time_x(time), self.canvas.top() + RULER_HEIGHT * 0.5);
        (point.x >= self.data_rect().left() && self.canvas.contains(point)).then_some(point)
    }

    fn track_row(&self, track: usize) -> Option<usize> {
        self.visible_row_range()
            .find(|row| matches!(self.rows[*row], VisibleRow::Track(index) if index == track))
    }

    fn visible_row_range(&self) -> std::ops::Range<usize> {
        self.first_track..(self.first_track + self.visible_rows).min(self.rows.len())
    }

    fn data_rect(&self) -> Rect {
        Rect::from_min_max(
            self.canvas.min + Vec2::new(self.label_width, RULER_HEIGHT),
            self.canvas.max,
        )
    }

    fn time_x(&self, time: f32) -> f32 {
        self.canvas.left() + self.label_width + (time - self.view_start) * self.pixels_per_second
    }

    fn pointer_time(&self, point: Pos2) -> f32 {
        self.view_start + (point.x - self.canvas.left() - self.label_width) / self.pixels_per_second
    }

    fn row_y(&self, row: usize) -> f32 {
        self.canvas.top()
            + RULER_HEIGHT
            + (row - self.first_track) as f32 * ROW_HEIGHT
            + ROW_HEIGHT * 0.5
    }

    fn snapped(&self, time: f32) -> f32 {
        // Compute grid coordinates before converting back to storage precision.
        // Multiplying by a rounded f32 reciprocal (for example 1/30) would
        // turn exact 1.5s or 5s frame boundaries into 1.5000001 / 5.0000005.
        let time = f64::from(time);
        match self.snap {
            TimelineSnap::Off => time as f32,
            TimelineSnap::Seconds => {
                let step = f64::from(self.seconds_step.clamp(0.001, 60.0));
                ((time / step).round() * step) as f32
            }
            TimelineSnap::Frames => {
                let rate = f64::from(self.frames_per_second.clamp(1.0, 240.0));
                ((time * rate).round() / rate) as f32
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct TimelineInput<'a> {
    pub document: &'a SceneDocument,
    pub player: &'a str,
    pub action: &'a str,
    /// Changes whenever the authored document is replaced, including Undo.
    pub revision: u64,
    pub time: f32,
    /// Mutations require a paused, ready editor and an exclusive clip.
    pub editable: bool,
    /// Playback may still seek (and pause); asynchronous tasks may not.
    pub seekable: bool,
}

#[derive(Debug)]
pub enum TimelineCommand {
    /// Indices address the original clip, including when tracks are filtered.
    Select {
        track: usize,
        key: Option<usize>,
    },
    Seek(f32),
    Apply {
        label: String,
        document: Box<SceneDocument>,
    },
}

#[derive(Clone, Copy, Default)]
struct RequestedEdits {
    copy: bool,
    paste: bool,
    delete: bool,
    move_delta: Option<f32>,
}

pub fn draw(
    ui: &mut Ui,
    state: &mut KeyframeTimelineState,
    input: TimelineInput<'_>,
) -> Vec<TimelineCommand> {
    draw_impl(ui, state, input, false)
}

/// Navigation and selection without key mutation controls.
pub fn draw_preview(
    ui: &mut Ui,
    state: &mut KeyframeTimelineState,
    mut input: TimelineInput<'_>,
) -> Vec<TimelineCommand> {
    input.editable = false;
    draw_impl(ui, state, input, true)
}

fn draw_impl(
    ui: &mut Ui,
    state: &mut KeyframeTimelineState,
    input: TimelineInput<'_>,
    preview: bool,
) -> Vec<TimelineCommand> {
    let mut commands = Vec::new();
    let Some(action) = input
        .document
        .animation
        .players
        .get(input.player)
        .and_then(|player| player.actions.get(input.action))
    else {
        return commands;
    };
    let Some(clip) = input.document.animation.clips.get(&action.clip) else {
        return commands;
    };
    let source = (
        input.revision,
        input.player.to_owned(),
        input.action.to_owned(),
        action.clip.clone(),
    );
    if state.source.as_ref() != Some(&source) {
        let changed_clip = state
            .source
            .as_ref()
            .is_none_or(|old| old.1 != source.1 || old.2 != source.2 || old.3 != source.3);
        state.selection = Arc::default();
        state.selected_track = None;
        state.anchor = None;
        state.gesture = None;
        state.error = None;
        if changed_clip {
            state.first_track = 0;
            state.view_start = 0.0;
        }
        state.source = Some(source);
        state.row_filter = None;
        state.scrollbar_drag = None;
        state.label_drag = None;
    }
    if let Some((track, key)) = state.inspector_selection.take() {
        state.selected_track = track.filter(|track| *track < clip.tracks.len());
        state.anchor = track.zip(key).and_then(|(track, key)| {
            clip.tracks.get(track)?.times.get(key).map(|time| KeyRef {
                track,
                key,
                time: *time,
            })
        });
        state.selection = Arc::new(state.anchor.into_iter().collect());
    }
    let exclusive = animation_authoring::clip_references(input.document, &action.clip).len() == 1;
    let editable = input.editable && exclusive;
    let mut requested = RequestedEdits::default();
    toolbar(
        ui,
        state,
        clip,
        editable,
        input.time,
        preview,
        &mut requested,
    );
    rebuild_rows(state, clip, &action.targets, input.document);

    let footer = if !exclusive && !preview { 22.0 } else { 0.0 }
        + if state.error.is_some() { 22.0 } else { 0.0 };
    // Fill the height allocated by the parent; do not cap long track lists at five rows.
    let available = ui.available_height();
    let height = if available.is_finite() {
        (available - SCROLLBAR_HEIGHT - ui.spacing().item_spacing.y - footer)
            .max(RULER_HEIGHT + ROW_HEIGHT)
    } else {
        RULER_HEIGHT + ROW_HEIGHT * 8.0
    };
    let width = ui.available_width().max(140.0);
    state.label_width = state.label_width.clamp(80.0, (width - 60.0).max(80.0));
    let (rect, response) =
        ui.allocate_exact_size(Vec2::new(width, height), Sense::click_and_drag());
    state.canvas = rect;
    state.visible_rows = ((height - RULER_HEIGHT) / ROW_HEIGHT).floor() as usize;
    state.first_track = state
        .first_track
        .min(state.rows.len().saturating_sub(state.visible_rows));
    resize_label_column(ui, state, &response);
    let hovered = response.hovered();
    let pointer = ui.input(|i| i.pointer.interact_pos());
    if hovered {
        let (scroll, modifiers) = ui.input(|i| (i.smooth_scroll_delta, i.modifiers));
        if modifiers.ctrl || modifiers.command {
            if scroll.y != 0.0 {
                let anchor = pointer.map_or(input.time, |point| state.pointer_time(point));
                zoom(state, (scroll.y * 0.005).exp(), anchor);
                ui.input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
            }
        } else if modifiers.shift || scroll.x != 0.0 {
            state.view_start =
                (state.view_start - (scroll.x + scroll.y) / state.pixels_per_second).max(0.0);
            ui.input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
        } else if scroll.y.abs() > 0.1 {
            let maximum = state.rows.len().saturating_sub(state.visible_rows);
            state.first_track = if scroll.y > 0.0 {
                state.first_track.saturating_sub(1)
            } else {
                (state.first_track + 1).min(maximum)
            };
            ui.input_mut(|i| i.smooth_scroll_delta = Vec2::ZERO);
        }
    }
    if let Some(point) = pointer {
        let (primary_pressed, middle_pressed, primary_down, middle_down, released, modifiers) = ui
            .input(|i| {
                (
                    i.pointer.button_pressed(PointerButton::Primary),
                    i.pointer.button_pressed(PointerButton::Middle),
                    i.pointer.button_down(PointerButton::Primary),
                    i.pointer.button_down(PointerButton::Middle),
                    i.pointer.button_released(PointerButton::Primary),
                    i.modifiers,
                )
            });
        if hovered && state.label_drag.is_none() && (primary_pressed || middle_pressed) {
            response.request_focus();
            if middle_pressed {
                state.gesture = Some(Gesture::Pan {
                    origin: point,
                    start: state.view_start,
                });
            } else if point.y < rect.top() + RULER_HEIGHT && point.x >= state.data_rect().left() {
                if input.seekable {
                    commands.push(TimelineCommand::Seek(
                        state.snapped(state.pointer_time(point)).max(0.0),
                    ));
                }
                state.gesture = None;
            } else if state.data_rect().contains(point) {
                if let Some(key) = hit_key(state, clip, point) {
                    select_key(state, clip, key, modifiers);
                    commands.push(TimelineCommand::Select {
                        track: key.track,
                        key: Some(key.key),
                    });
                    if input.seekable {
                        commands.push(TimelineCommand::Seek(key.time));
                    }
                    if editable && is_selected(&state.selection, key) {
                        let minimum = state
                            .selection
                            .iter()
                            .map(|key| key.time)
                            .fold(f32::INFINITY, f32::min);
                        state.gesture = Some(Gesture::Keys {
                            origin: point,
                            pivot: key,
                            delta: 0.0,
                            minimum,
                        });
                    }
                } else {
                    state.gesture = Some(Gesture::Box {
                        origin: point,
                        current: point,
                        initial: Arc::clone(&state.selection),
                        additive: modifiers.shift || modifiers.ctrl || modifiers.command,
                    });
                }
            } else if point.y >= state.data_rect().top() && point.x < state.data_rect().left() {
                let row =
                    state.first_track + ((point.y - state.data_rect().top()) / ROW_HEIGHT) as usize;
                if let Some(visible) = state.rows.get(row).cloned() {
                    match visible {
                        VisibleRow::Track(track) => {
                            state.selected_track = Some(track);
                            commands.push(TimelineCommand::Select { track, key: None });
                        }
                        VisibleRow::Group { target, .. } => {
                            if !state.collapsed_targets.remove(&target) {
                                state.collapsed_targets.insert(target);
                            }
                        }
                    }
                }
                state.gesture = None;
            }
        }
        if let Some(gesture) = state.gesture.clone() {
            match gesture {
                Gesture::Keys {
                    origin,
                    pivot,
                    minimum,
                    ..
                } if primary_down || released => {
                    if editable {
                        let delta = if point.distance(origin) < 3.0 {
                            0.0
                        } else {
                            (state.snapped(
                                pivot.time + (point.x - origin.x) / state.pixels_per_second,
                            ) - pivot.time)
                                .max(-minimum)
                        };
                        state.gesture = Some(Gesture::Keys {
                            origin,
                            pivot,
                            delta,
                            minimum,
                        });
                        if released {
                            if delta != 0.0 {
                                requested.move_delta = Some(delta);
                            }
                            state.gesture = None;
                        }
                    } else {
                        state.gesture = None;
                    }
                }
                Gesture::Box {
                    origin,
                    initial,
                    additive,
                    ..
                } if primary_down || released => {
                    state.gesture = Some(Gesture::Box {
                        origin,
                        current: point,
                        initial: Arc::clone(&initial),
                        additive,
                    });
                    if released {
                        let mut selection = if additive {
                            initial.as_ref().clone()
                        } else {
                            Vec::new()
                        };
                        if origin.distance(point) >= 3.0 {
                            select_rect(
                                state,
                                clip,
                                Rect::from_two_pos(origin, point),
                                &mut selection,
                            );
                        } else if input.seekable {
                            commands.push(TimelineCommand::Seek(
                                state.snapped(state.pointer_time(point)).max(0.0),
                            ));
                        }
                        state.selection = Arc::new(selection);
                        state.gesture = None;
                    }
                }
                Gesture::Pan { origin, start } if middle_down => {
                    state.view_start =
                        (start - (point.x - origin.x) / state.pixels_per_second).max(0.0);
                }
                _ => state.gesture = None,
            }
        }
    } else if !ui.input(|i| i.pointer.any_down()) {
        state.gesture = None;
    }
    if response.has_focus() && !ui.ctx().text_edit_focused() {
        keyboard(ui, &mut requested);
        if ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Escape)) {
            state.gesture = None;
        }
    }
    horizontal_scrollbar(ui, state, clip.duration.max(input.time));
    paint(ui, state, clip, &action.targets, input.document, input.time);
    for row in state.visible_row_range() {
        let VisibleRow::Track(track) = state.rows[row] else {
            continue;
        };
        let target = &action.targets[track];
        let source = &clip.tracks[track];
        let label_rect = Rect::from_center_size(
            Pos2::new(rect.left() + state.label_width * 0.5, state.row_y(row)),
            Vec2::new(state.label_width - 6.0, ROW_HEIGHT),
        );
        let name = input
            .document
            .nodes
            .iter()
            .find(|node| node.id == *target)
            .and_then(|node| node.name.as_deref())
            .unwrap_or(target);
        ui.interact(
            label_rect,
            response.id.with(("track-label", track)),
            Sense::hover(),
        )
        .on_hover_text(format!(
            "{name}\n{target}\n{:?} · {:?}\n{}",
            source.property,
            source.interpolation,
            source.source_path.join("/")
        ));
    }
    if let Some(point) = pointer.filter(|_| hovered)
        && let Some(key) = hit_key(state, clip, point)
    {
        let track = &clip.tracks[key.track];
        response.clone().on_hover_text(format!("{} · {:?}\nKey {} · {:.6} s · {:?}\nCtrl: toggle · Shift: range · drag: move selection", action.targets[key.track], track.property, key.key + 1, key.time, track.interpolation));
    }
    execute(state, &input, editable, requested, &mut commands);
    if let Some(error) = &state.error {
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    if !exclusive && !preview {
        ui.weak("Shared clip: select, copy and preview; Make unique before editing keys.");
    }
    commands
}

fn toolbar(
    ui: &mut Ui,
    state: &mut KeyframeTimelineState,
    clip: &AnimationClipDocument,
    editable: bool,
    time: f32,
    preview: bool,
    requested: &mut RequestedEdits,
) {
    if !preview {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Keys");
            requested.copy = ui
                .add_enabled(!state.selection.is_empty(), egui::Button::new("Copy"))
                .on_hover_text("Copy selected keys (Ctrl+C while the timeline has focus)")
                .clicked();
            requested.paste = ui
                .add_enabled(
                    editable
                        && state
                            .clipboard
                            .as_ref()
                            .is_some_and(|value| !value.is_empty()),
                    egui::Button::new("Paste"),
                )
                .on_hover_text("Paste at the playhead. Existing keys are never overwritten. Ctrl+V")
                .clicked();
            requested.delete = ui
                .add_enabled(
                    editable && !state.selection.is_empty(),
                    egui::Button::new("Delete keys"),
                )
                .on_hover_text(
                    "Delete selection (Delete). Each track must retain at least one key.",
                )
                .clicked();
            ui.separator();
            egui::ComboBox::from_id_salt("timeline-snap")
                .selected_text(match state.snap {
                    TimelineSnap::Off => "Snap off",
                    TimelineSnap::Seconds => "Seconds",
                    TimelineSnap::Frames => "Frames",
                })
                .width(85.0)
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut state.snap, TimelineSnap::Off, "Snap off");
                    ui.selectable_value(&mut state.snap, TimelineSnap::Seconds, "Seconds");
                    ui.selectable_value(&mut state.snap, TimelineSnap::Frames, "Frames");
                });
            match state.snap {
                TimelineSnap::Off => {}
                TimelineSnap::Seconds => {
                    ui.add(
                        egui::DragValue::new(&mut state.seconds_step)
                            .range(0.001..=60.0)
                            .speed(0.01)
                            .suffix(" s"),
                    );
                }
                TimelineSnap::Frames => {
                    ui.add(
                        egui::DragValue::new(&mut state.frames_per_second)
                            .range(1.0..=240.0)
                            .speed(1.0)
                            .suffix(" fps"),
                    );
                }
            }
            ui.weak(format!("{} selected", state.selection.len()))
                .on_hover_text(
                    "Click: select · Ctrl: toggle · Shift: range · drag empty space: box select",
                );
        });
    }
    ui.horizontal_wrapped(|ui| {
        let width = (ui.available_width() - state.label_width - 12.0).max(40.0);
        if ui
            .small_button("−")
            .on_hover_text("Zoom out; Ctrl + wheel also zooms")
            .clicked()
        {
            zoom(state, 0.8, state.view_start);
        }
        if ui.small_button("+").on_hover_text("Zoom in").clicked() {
            zoom(state, 1.25, state.view_start);
        }
        if ui
            .small_button("Fit clip")
            .on_hover_text("Show the entire clip, including its first and last keys")
            .clicked()
        {
            state.view_start = 0.0;
            state.pixels_per_second = (width / clip.duration.max(0.1)).clamp(MIN_ZOOM, 2000.0);
        }
        if ui
            .small_button("Playhead")
            .on_hover_text("Bring the current time into view without seeking or pausing")
            .clicked()
        {
            state.view_start = (time - width / state.pixels_per_second * 0.5).max(0.0);
        }
        ui.separator();
        ui.add(
            egui::TextEdit::singleline(&mut state.search)
                .desired_width(125.0)
                .hint_text("Find tracks…"),
        );
        ui.checkbox(&mut state.only_selected, "Selected object")
            .on_hover_text("Only show tracks targeting the selected scene object");
        ui.checkbox(&mut state.group_by_target, "Group by object");
    });
}

fn rebuild_rows(
    state: &mut KeyframeTimelineState,
    clip: &AnimationClipDocument,
    targets: &[String],
    document: &SceneDocument,
) {
    let filter = RowFilter {
        search: state.search.to_lowercase(),
        only_selected: state.only_selected,
        group_by_target: state.group_by_target,
        selected_target: state.selected_target.clone(),
        collapsed_targets: state.collapsed_targets.clone(),
    };
    if state.row_filter.as_ref() == Some(&filter) {
        return;
    }
    if state.row_filter.is_some() {
        state.first_track = 0;
    }
    let mut rows = Vec::new();
    let names: BTreeMap<_, _> = document
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node.name.as_deref().unwrap_or(&node.id)))
        .collect();
    let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (track, source) in clip.tracks.iter().enumerate() {
        let target = targets.get(track).map_or("?", String::as_str);
        if filter.only_selected && filter.selected_target.as_deref() != Some(target) {
            continue;
        }
        let name = names.get(target).copied().unwrap_or(target);
        if !filter.search.is_empty()
            && !format!(
                "{name} {target} {:?} {}",
                source.property,
                source.source_path.join("/")
            )
            .to_lowercase()
            .contains(&filter.search)
        {
            continue;
        }
        if filter.group_by_target {
            groups.entry(target).or_default().push(track);
        } else {
            rows.push(VisibleRow::Track(track));
        }
    }
    for (target, tracks) in groups {
        rows.push(VisibleRow::Group {
            target: target.to_owned(),
            name: names.get(target).copied().unwrap_or(target).to_owned(),
            count: tracks.len(),
        });
        if !state.collapsed_targets.contains(target) {
            rows.extend(tracks.into_iter().map(VisibleRow::Track));
        }
    }
    state.rows = Arc::new(rows);
    state.row_filter = Some(filter);
}

fn resize_label_column(ui: &Ui, state: &mut KeyframeTimelineState, response: &egui::Response) {
    let divider = Rect::from_min_max(
        Pos2::new(state.data_rect().left() - 3.0, state.canvas.top()),
        Pos2::new(state.data_rect().left() + 3.0, state.canvas.bottom()),
    );
    let pointer = ui.input(|input| input.pointer.interact_pos());
    let hovered = pointer.is_some_and(|point| divider.contains(point)) && response.hovered();
    if hovered || state.label_drag.is_some() {
        ui.ctx().set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
    }
    if let Some(point) = pointer {
        if hovered && ui.input(|input| input.pointer.primary_pressed()) {
            state.label_drag = Some((point.x, state.label_width));
            state.gesture = None;
        }
        if let Some((origin, width)) = state.label_drag
            && ui.input(|input| input.pointer.primary_down() || input.pointer.primary_released())
        {
            state.label_width =
                (width + point.x - origin).clamp(80.0, (state.canvas.width() - 60.0).max(80.0));
        }
    }
    if !ui.input(|input| input.pointer.primary_down()) {
        state.label_drag = None;
    }
}

fn horizontal_scrollbar(ui: &mut Ui, state: &mut KeyframeTimelineState, duration: f32) {
    let (area, _) = ui.allocate_exact_size(
        Vec2::new(state.canvas.width(), SCROLLBAR_HEIGHT),
        Sense::hover(),
    );
    let bar = Rect::from_min_max(Pos2::new(state.data_rect().left(), area.top()), area.max)
        .shrink2(Vec2::new(0.0, 2.0));
    state.scrollbar = bar;
    let span = state.data_rect().width() / state.pixels_per_second;
    // A little trailing space keeps the final key away from the viewport edge.
    let total = duration.max(span) + span * 0.1;
    let maximum = (total - span).max(0.0);
    state.view_start = state.view_start.clamp(0.0, maximum);
    let thumb_width = (bar.width() * span / total).clamp(24.0_f32.min(bar.width()), bar.width());
    let travel = (bar.width() - thumb_width).max(0.0);
    let thumb_at = |start: f32| {
        Rect::from_min_size(
            Pos2::new(
                bar.left()
                    + if maximum > 0.0 {
                        start / maximum * travel
                    } else {
                        0.0
                    },
                bar.top(),
            ),
            Vec2::new(thumb_width, bar.height()),
        )
    };
    let response = ui.interact(
        bar,
        ui.id().with("timeline-horizontal-scrollbar"),
        Sense::click_and_drag(),
    );
    if let Some(point) = ui.input(|input| input.pointer.interact_pos()) {
        if response.hovered() && ui.input(|input| input.pointer.primary_pressed()) {
            if !thumb_at(state.view_start).contains(point) && travel > 0.0 {
                state.view_start = ((point.x - bar.left() - thumb_width * 0.5) / travel * maximum)
                    .clamp(0.0, maximum);
            }
            state.scrollbar_drag = Some((point.x, state.view_start));
            state.gesture = None;
        }
        if let Some((origin, start)) = state.scrollbar_drag
            && ui.input(|input| input.pointer.primary_down() || input.pointer.primary_released())
            && travel > 0.0
        {
            state.view_start = (start + (point.x - origin) / travel * maximum).clamp(0.0, maximum);
        }
    }
    if !ui.input(|input| input.pointer.primary_down()) {
        state.scrollbar_drag = None;
    }
    state.scrollbar_thumb = thumb_at(state.view_start);
    let painter = ui.painter();
    painter.rect_filled(bar, 3.0, ui.visuals().extreme_bg_color);
    let color = if state.scrollbar_drag.is_some() {
        ui.visuals().widgets.active.bg_fill
    } else if response.hovered() {
        ui.visuals().widgets.hovered.bg_fill
    } else {
        ui.visuals().widgets.inactive.bg_fill
    };
    painter.rect_filled(state.scrollbar_thumb, 3.0, color);
    response.on_hover_text(
        "Drag to scroll time · Shift + wheel or middle-drag also pans · Ctrl + wheel zooms",
    );
}

fn zoom(state: &mut KeyframeTimelineState, factor: f32, anchor: f32) {
    let previous = state.pixels_per_second;
    state.pixels_per_second = (previous * factor).clamp(MIN_ZOOM, 2000.0);
    state.view_start =
        (anchor - (anchor - state.view_start) * previous / state.pixels_per_second).max(0.0);
}

fn hit_key(
    state: &KeyframeTimelineState,
    clip: &AnimationClipDocument,
    point: Pos2,
) -> Option<KeyRef> {
    if !state.data_rect().contains(point) {
        return None;
    }
    let row = state.first_track + ((point.y - state.data_rect().top()) / ROW_HEIGHT) as usize;
    let VisibleRow::Track(track) = *state.rows.get(row)? else {
        return None;
    };
    let source = clip.tracks.get(track)?;
    let time = state.pointer_time(point);
    let index = source.times.partition_point(|candidate| *candidate < time);
    [
        index.checked_sub(1),
        (index < source.times.len()).then_some(index),
    ]
    .into_iter()
    .flatten()
    .map(|key| KeyRef {
        track,
        key,
        time: source.times[key],
    })
    .filter(|key| (state.time_x(key.time) - point.x).abs() <= KEY_RADIUS + 3.0)
    .min_by(|a, b| (a.time - time).abs().total_cmp(&(b.time - time).abs()))
}

fn select_key(
    state: &mut KeyframeTimelineState,
    clip: &AnimationClipDocument,
    key: KeyRef,
    modifiers: Modifiers,
) {
    let selection = Arc::make_mut(&mut state.selection);
    if modifiers.ctrl || modifiers.command {
        if let Some(index) = selection.iter().position(|value| *value == key) {
            selection.remove(index);
        } else {
            selection.push(key);
        }
    } else if modifiers.shift {
        if let Some(anchor) = state.anchor.filter(|anchor| anchor.track == key.track) {
            for index in anchor.key.min(key.key)..=anchor.key.max(key.key) {
                let value = KeyRef {
                    track: key.track,
                    key: index,
                    time: clip.tracks[key.track].times[index],
                };
                selection.push(value);
            }
        } else {
            selection.push(key);
        }
    } else if !is_selected(selection, key) {
        selection.clear();
        selection.push(key);
    }
    selection.sort_unstable_by_key(|key| (key.track, key.key));
    selection.dedup_by_key(|key| (key.track, key.key));
    state.anchor = Some(key);
    state.selected_track = Some(key.track);
    state.error = None;
}

fn select_rect(
    state: &KeyframeTimelineState,
    clip: &AnimationClipDocument,
    rect: Rect,
    selection: &mut Vec<KeyRef>,
) {
    let start_time = state.pointer_time(rect.min);
    let end_time = state.pointer_time(rect.max);
    for row in state.visible_row_range() {
        let VisibleRow::Track(track) = state.rows[row] else {
            continue;
        };
        if state.row_y(row) < rect.top() || state.row_y(row) > rect.bottom() {
            continue;
        }
        let source = &clip.tracks[track];
        let first = source.times.partition_point(|time| *time < start_time);
        let end = source.times.partition_point(|time| *time <= end_time);
        for key in first..end {
            let value = KeyRef {
                track,
                key,
                time: source.times[key],
            };
            selection.push(value);
        }
    }
    selection.sort_unstable_by_key(|key| (key.track, key.key));
    selection.dedup_by_key(|key| (key.track, key.key));
}

fn is_selected(selection: &[KeyRef], key: KeyRef) -> bool {
    selection
        .binary_search_by_key(&(key.track, key.key), |value| (value.track, value.key))
        .is_ok()
}

fn keyboard(ui: &mut Ui, requested: &mut RequestedEdits) {
    ui.input_mut(|input| {
        requested.copy |= input.consume_key(Modifiers::COMMAND, Key::C);
        requested.paste |= input.consume_key(Modifiers::COMMAND, Key::V);
        requested.delete |= input.consume_key(Modifiers::NONE, Key::Delete)
            || input.consume_key(Modifiers::NONE, Key::Backspace);
        input.events.retain(|event| match event {
            egui::Event::Copy => {
                requested.copy = true;
                false
            }
            egui::Event::Paste(_) => {
                requested.paste = true;
                false
            }
            _ => true,
        });
    });
}

fn execute(
    state: &mut KeyframeTimelineState,
    input: &TimelineInput<'_>,
    editable: bool,
    requested: RequestedEdits,
    commands: &mut Vec<TimelineCommand>,
) {
    if requested.copy && !state.selection.is_empty() {
        match operations::copy_keys(input.document, input.player, input.action, &state.selection) {
            Ok(clipboard) => {
                state.clipboard = Some(Arc::new(clipboard));
                state.error = None;
            }
            Err(error) => state.error = Some(error.to_string()),
        }
    }
    if !editable {
        return;
    }
    let result = if let Some(delta) = requested.move_delta {
        Some((
            "Move keyframes",
            operations::move_keys(
                input.document,
                input.player,
                input.action,
                &state.selection,
                delta,
            ),
        ))
    } else if requested.delete && !state.selection.is_empty() {
        Some((
            "Delete keyframes",
            operations::delete_keys(input.document, input.player, input.action, &state.selection),
        ))
    } else if requested.paste {
        state.clipboard.as_ref().map(|clipboard| {
            (
                "Paste keyframes",
                operations::paste_keys(
                    input.document,
                    input.player,
                    input.action,
                    clipboard,
                    state.snapped(input.time).max(0.0),
                ),
            )
        })
    } else {
        None
    };
    if let Some((label, result)) = result {
        match result {
            Ok(document) => {
                state.selection = Arc::default();
                state.anchor = None;
                state.gesture = None;
                state.error = None;
                commands.push(TimelineCommand::Apply {
                    label: label.into(),
                    document: Box::new(document),
                });
            }
            Err(error) => state.error = Some(error.to_string()),
        }
    }
}

fn paint(
    ui: &Ui,
    state: &KeyframeTimelineState,
    clip: &AnimationClipDocument,
    targets: &[String],
    document: &SceneDocument,
    time: f32,
) {
    let painter = ui.painter_at(state.canvas);
    let muted = ui.visuals().weak_text_color();
    painter.rect_filled(state.canvas, 2.0, ui.visuals().extreme_bg_color);
    let ruler = Rect::from_min_max(
        state.canvas.min,
        Pos2::new(state.canvas.right(), state.data_rect().top()),
    );
    painter.rect_filled(ruler, 0.0, ui.visuals().faint_bg_color);
    painter.text(
        state.canvas.min + Vec2::new(6.0, 5.0),
        Align2::LEFT_TOP,
        format!(
            "Tracks {}–{} / {}",
            state.first_track + usize::from(!state.rows.is_empty()),
            (state.first_track + state.visible_rows).min(state.rows.len()),
            state.rows.len()
        ),
        FontId::proportional(11.0),
        muted,
    );
    let end = state.view_start + state.data_rect().width() / state.pixels_per_second;
    let approximate = 80.0 / state.pixels_per_second;
    let magnitude = 10.0_f32.powf(approximate.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .into_iter()
        .map(|value| value * magnitude)
        .find(|value| *value >= approximate)
        .unwrap_or(1.0);
    let first = (state.view_start / step).ceil();
    let count = ((end - state.view_start) / step).ceil() as usize + 2;
    for tick in 0..count.min(100) {
        let value = (first + tick as f32) * step;
        let x = state.time_x(value);
        if x > state.canvas.right() {
            break;
        }
        painter.line_segment(
            [
                Pos2::new(x, state.canvas.top()),
                Pos2::new(x, state.canvas.bottom()),
            ],
            Stroke::new(0.5_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
        );
        let label = if state.snap == TimelineSnap::Frames {
            format!("{:.0}f", value * state.frames_per_second)
        } else {
            format!("{value:.2}s")
        };
        painter.text(
            Pos2::new(x + 3.0, state.canvas.top() + 4.0),
            Align2::LEFT_TOP,
            label,
            FontId::proportional(10.0),
            muted,
        );
    }
    let keys = painter.with_clip_rect(state.data_rect());
    if state.rows.is_empty() {
        keys.text(
            state.data_rect().min + Vec2::new(8.0, 8.0),
            Align2::LEFT_TOP,
            if clip.tracks.is_empty() {
                "This clip has no tracks."
            } else {
                "No tracks match the current filter."
            },
            FontId::proportional(11.0),
            muted,
        );
    }
    let labels = painter.with_clip_rect(Rect::from_min_max(
        state.canvas.min,
        Pos2::new(state.data_rect().left() - 4.0, state.canvas.bottom()),
    ));
    for row in state.visible_row_range() {
        let y = state.row_y(row);
        let track = match &state.rows[row] {
            VisibleRow::Track(track) => *track,
            VisibleRow::Group {
                target,
                name,
                count,
            } => {
                let marker = if state.collapsed_targets.contains(target) {
                    "▶"
                } else {
                    "▼"
                };
                labels.text(
                    Pos2::new(state.canvas.left() + 6.0, y),
                    Align2::LEFT_CENTER,
                    format!(
                        "{marker} {} ({count})",
                        display_name::compact_name(
                            name,
                            ((state.label_width - 55.0) / 6.0).max(3.0) as usize
                        )
                    ),
                    FontId::proportional(11.0),
                    ui.visuals().text_color(),
                );
                continue;
            }
        };
        let source = &clip.tracks[track];
        let target = targets.get(track).map_or("?", String::as_str);
        let node_name = document
            .nodes
            .iter()
            .find(|node| node.id == target)
            .and_then(|node| node.name.as_deref())
            .unwrap_or(target);
        if state.selected_track == Some(track) {
            painter.rect_filled(
                Rect::from_min_max(
                    Pos2::new(state.canvas.left(), y - ROW_HEIGHT * 0.5),
                    Pos2::new(state.canvas.right(), y + ROW_HEIGHT * 0.5),
                ),
                0.0,
                ui.visuals().selection.bg_fill.gamma_multiply(0.18),
            );
        }
        let name = if state.group_by_target {
            format!("    {:?}", source.property)
        } else {
            format!(
                "{:?} · {}",
                source.property,
                display_name::compact_name(
                    node_name,
                    ((state.label_width - 85.0) / 6.0).max(3.0) as usize
                )
            )
        };
        labels.text(
            Pos2::new(state.canvas.left() + 6.0, y),
            Align2::LEFT_CENTER,
            name,
            FontId::proportional(11.0),
            muted,
        );
        painter.line_segment(
            [
                Pos2::new(state.data_rect().left(), y),
                Pos2::new(state.canvas.right(), y),
            ],
            Stroke::new(0.5_f32, Color32::from_gray(45)),
        );
        let first = source
            .times
            .partition_point(|time| *time < state.view_start);
        let end_index = source.times.partition_point(|time| *time <= end);
        // Source data is borrowed. Dense imported tracks draw at most one
        // marker per three pixels, skipping dense spans by binary search;
        // hit testing and selection remain exact for every source key.
        let mut key = first;
        while key < end_index {
            let time = source.times[key];
            diamond(
                &keys,
                Pos2::new(state.time_x(time), y),
                Color32::from_gray(160),
            );
            key += 1 + source.times[key + 1..end_index]
                .partition_point(|next| *next < time + 3.0 / state.pixels_per_second);
        }
    }
    paint_selection(&keys, state, 0.0, ui.visuals().selection.bg_fill);
    if let Some(Gesture::Keys { delta, .. }) = state.gesture {
        paint_selection(&keys, state, delta, Color32::from_rgb(245, 185, 70));
    }
    if let Some(Gesture::Box {
        origin, current, ..
    }) = state.gesture
    {
        let rect = Rect::from_two_pos(origin, current).intersect(state.data_rect());
        keys.rect_filled(rect, 0.0, Color32::from_rgba_unmultiplied(80, 150, 240, 35));
        keys.rect_stroke(
            rect,
            0.0,
            Stroke::new(1.0_f32, ui.visuals().selection.bg_fill),
            egui::StrokeKind::Inside,
        );
    }
    painter.line_segment(
        [
            Pos2::new(state.data_rect().left(), state.canvas.top()),
            Pos2::new(state.data_rect().left(), state.canvas.bottom()),
        ],
        Stroke::new(1.0_f32, ui.visuals().widgets.noninteractive.bg_stroke.color),
    );
    let x = state.time_x(time);
    if x >= state.data_rect().left() && x <= state.canvas.right() {
        painter.line_segment(
            [
                Pos2::new(x, state.canvas.top()),
                Pos2::new(x, state.canvas.bottom()),
            ],
            Stroke::new(1.5_f32, Color32::from_rgb(240, 110, 75)),
        );
    }
}

fn paint_selection(
    painter: &egui::Painter,
    state: &KeyframeTimelineState,
    delta: f32,
    color: Color32,
) {
    let end_time = state.view_start + state.data_rect().width() / state.pixels_per_second;
    for row in state.visible_row_range() {
        let VisibleRow::Track(track) = state.rows[row] else {
            continue;
        };
        let first = state.selection.partition_point(|key| {
            key.track < track || (key.track == track && key.time + delta < state.view_start)
        });
        let end = state.selection.partition_point(|key| {
            key.track < track || (key.track == track && key.time + delta <= end_time)
        });
        let mut index = first;
        while index < end {
            let key = state.selection[index];
            diamond(
                painter,
                Pos2::new(state.time_x(key.time + delta), state.row_y(row)),
                color,
            );
            index += 1 + state.selection[index + 1..end]
                .partition_point(|next| next.time < key.time + 3.0 / state.pixels_per_second);
        }
    }
}

fn diamond(painter: &egui::Painter, center: Pos2, color: Color32) {
    painter.add(egui::Shape::convex_polygon(
        vec![
            center - Vec2::new(0.0, KEY_RADIUS),
            center + Vec2::new(KEY_RADIUS, 0.0),
            center + Vec2::new(0.0, KEY_RADIUS),
            center - Vec2::new(KEY_RADIUS, 0.0),
        ],
        color,
        Stroke::new(0.5_f32, Color32::BLACK),
    ));
}
