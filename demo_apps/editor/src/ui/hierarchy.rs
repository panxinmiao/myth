//! Scene hierarchy navigation, explicit group scopes, and editing locks.

use super::state::{UiAction, UiInput, UiState};
use super::widgets::{MUTED, panel_heading};
use crate::scene::node_policy::PolicyIndex;
use crate::ui::display_name;
use egui::{RichText, Ui};
use myth_scene_io::NodeDocument;
use std::collections::BTreeMap;

const QUICK_BUTTON_WIDTH: f32 = 24.0;
const QUICK_BUTTON_GAP: f32 = 3.0;

struct HierarchyView<'a> {
    input: &'a UiInput<'a>,
    policy: &'a PolicyIndex,
    scope: Option<&'a str>,
    reveal_scope: bool,
    editable: bool,
}

pub(super) fn hierarchy_panel(
    ui: &mut Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    panel_heading(ui, "HIERARCHY");
    let Ok(policy) = PolicyIndex::new(input.document) else {
        ui.weak("Hierarchy policies could not be read.");
        return;
    };
    if let Some(scope) = state.group_scope.as_deref() {
        ui.horizontal_wrapped(|ui| {
            ui.weak("Scene");
            for id in policy.group_path(Some(scope)) {
                ui.weak("›");
                let name = input
                    .document
                    .nodes
                    .iter()
                    .find(|node| node.id == id)
                    .and_then(|node| node.name.as_deref())
                    .unwrap_or(&id);
                if id == scope {
                    ui.label(display_name::short_name(name)).on_hover_text(name);
                } else if ui
                    .small_button(display_name::short_name(name))
                    .on_hover_text(name)
                    .clicked()
                {
                    actions.push(UiAction::EnterGroup(id));
                }
            }
        });
        if ui
            .small_button("Exit group")
            .on_hover_text("Return to the enclosing group (Escape)")
            .clicked()
        {
            actions.push(UiAction::ExitGroup);
        }
    }
    ui.add(
        egui::TextEdit::singleline(&mut state.hierarchy_search)
            .hint_text("Search nodes...")
            .desired_width(f32::INFINITY),
    );
    ui.add_space(3.0);
    if ui
        .selectable_label(input.selection.is_none(), "Scene settings")
        .clicked()
    {
        actions.push(UiAction::Select(None));
    }
    ui.separator();
    let reveal_scope = state.hierarchy_revealed_scope != state.group_scope;
    state
        .hierarchy_revealed_scope
        .clone_from(&state.group_scope);
    let view = HierarchyView {
        input,
        policy: &policy,
        scope: state.group_scope.as_deref(),
        reveal_scope,
        editable: !input.busy && !input.playing && state.pending_panels().is_empty(),
    };
    egui::ScrollArea::both()
        .id_salt("hierarchy_scroll")
        .show(ui, |ui| {
            let query = state.hierarchy_search.trim().to_lowercase();
            if query.is_empty() {
                let lookup: BTreeMap<_, _> = input
                    .document
                    .nodes
                    .iter()
                    .map(|node| (node.id.as_str(), node))
                    .collect();
                for root in &input.document.roots {
                    draw_tree(ui, root, &lookup, &view, actions, 0);
                }
            } else {
                let mut count = 0;
                for node in &input.document.nodes {
                    let name = node.name.as_deref().unwrap_or("Unnamed");
                    if name.to_lowercase().contains(&query)
                        || node.id.to_lowercase().contains(&query)
                    {
                        node_row(ui, node, &view, actions);
                        count += 1;
                    }
                }
                if count == 0 {
                    ui.weak("No matching nodes");
                }
            }
            if input.document.nodes.is_empty() {
                ui.weak("Use Add or import a model to start.");
            }
        });
}

fn draw_tree(
    ui: &mut Ui,
    id: &str,
    lookup: &BTreeMap<&str, &NodeDocument>,
    view: &HierarchyView<'_>,
    actions: &mut Vec<UiAction>,
    depth: usize,
) {
    let Some(node) = lookup.get(id).copied() else {
        return;
    };
    if depth > 128 {
        ui.weak("Deep hierarchy: use search to select descendants.");
        return;
    }
    if node.children.is_empty() {
        ui.horizontal(|ui| {
            ui.add_space(ui.spacing().indent);
            node_row(ui, node, view, actions);
        });
    } else {
        let id = ui.make_persistent_id(("node", &node.id));
        let default_open = depth < 2 && !view.policy.flags(&node.id).select_as_unit;
        let mut collapse = egui::collapsing_header::CollapsingState::load_with_default_open(
            ui.ctx(),
            id,
            default_open,
        );
        if view.reveal_scope
            && view
                .scope
                .is_some_and(|scope| view.policy.is_descendant_or_self(scope, &node.id))
        {
            collapse.set_open(true);
        }
        collapse
            .show_header(ui, |ui| {
                node_row(ui, node, view, actions);
            })
            .body(|ui| {
                for child in &node.children {
                    draw_tree(ui, child, lookup, view, actions, depth + 1);
                }
            });
    }
}

/// Each button owns a separate hit target. Invisible inactive buttons still
/// reserve their trailing columns, so hovering never moves a node label.
fn node_row(
    ui: &mut Ui,
    node: &NodeDocument,
    view: &HierarchyView<'_>,
    actions: &mut Vec<UiAction>,
) -> egui::Rect {
    ui.push_id(&node.id, |ui| {
        let height = ui.spacing().interact_size.y;
        let (row, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(90.0), height),
            egui::Sense::hover(),
        );
        let lock_rect = egui::Rect::from_min_max(
            egui::pos2(row.right() - QUICK_BUTTON_WIDTH, row.top()),
            row.right_bottom(),
        );
        let group_rect =
            lock_rect.translate(egui::vec2(-QUICK_BUTTON_WIDTH - QUICK_BUTTON_GAP, 0.0));
        let name_rect = egui::Rect::from_min_max(
            row.min,
            egui::pos2(group_rect.left() - QUICK_BUTTON_GAP, row.bottom()),
        );
        let name = node
            .name
            .as_deref()
            .filter(|name| !name.is_empty())
            .unwrap_or("Unnamed");
        let text = RichText::new(display_name::short_name(name));
        let text = if node.visible {
            text
        } else {
            text.color(MUTED)
        };
        let response = ui.place(
            name_rect,
            egui::Button::selectable(
                view.input.selection == Some(node.id.as_str()),
                (text, egui::Atom::grow()),
            )
            .truncate(),
        );
        let flags = view.policy.flags(&node.id);
        let enter = response.has_focus()
            && flags.select_as_unit
            && view.scope != Some(node.id.as_str())
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Enter));
        // egui normally surrenders button focus before dispatching Escape.
        let exit = (response.has_focus() || response.lost_focus())
            && view.scope.is_some()
            && ui.input_mut(|input| input.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        if enter {
            actions.push(UiAction::EnterGroup(node.id.clone()));
        } else if response.clicked() {
            response.request_focus();
            actions.push(UiAction::Select(Some(
                view.policy.selection_target(&node.id, view.scope),
            )));
        }
        if exit {
            actions.push(UiAction::ExitGroup);
        }
        if response.double_clicked() {
            actions.push(UiAction::FrameSelected);
        }
        response.context_menu(|ui| {
            node_menu(ui, node, view, actions);
        });
        response.on_hover_text(format!("{name}\n{}\n{}", node_kind(node), node.id));

        let lock_source = view.policy.lock_source(&node.id);
        let hovered = ui.rect_contains_pointer(row);
        if flags.select_as_unit || hovered {
            let label = if flags.select_as_unit {
                "Stop selecting as whole"
            } else {
                "Select as whole"
            };
            let response = quick_button(
                ui,
                group_rect,
                view.editable && lock_source.is_none(),
                flags.select_as_unit,
                "▣",
            )
            .on_hover_text(label)
            .on_disabled_hover_text(label);
            if response.clicked() {
                actions.push(UiAction::SetSelectAsUnit {
                    node: node.id.clone(),
                    enabled: !flags.select_as_unit,
                });
            }
        }
        if lock_source.is_some() || hovered {
            let inherited = lock_source.filter(|source| *source != node.id);
            let tooltip = inherited.map_or_else(
                || {
                    if flags.locked {
                        "Unlock".into()
                    } else {
                        "Lock editing".into()
                    }
                },
                |source| {
                    format!(
                        "Locked by {} — select locking ancestor",
                        node_label(view.input, source)
                    )
                },
            );
            let response = quick_button(
                ui,
                lock_rect,
                inherited.is_some() || view.editable,
                lock_source.is_some(),
                if lock_source.is_some() {
                    "🔒"
                } else {
                    "🔓"
                },
            )
            .on_hover_text(&tooltip)
            .on_disabled_hover_text(&tooltip);
            if response.clicked() {
                if let Some(source) = inherited {
                    actions.push(UiAction::Select(Some(source.into())));
                } else {
                    actions.push(UiAction::SetNodeLocked {
                        node: node.id.clone(),
                        locked: !flags.locked,
                    });
                }
            }
        }
        row
    })
    .inner
}

fn quick_button(
    ui: &mut Ui,
    rect: egui::Rect,
    enabled: bool,
    active: bool,
    icon: &str,
) -> egui::Response {
    let slot = if icon == "▣" { "group" } else { "lock" };
    ui.new_child(
        egui::UiBuilder::new()
            .id_salt(("hierarchy_quick", slot))
            .max_rect(rect)
            .layout(egui::Layout::centered_and_justified(
                egui::Direction::TopDown,
            )),
    )
    .add_enabled(enabled, egui::Button::selectable(active, icon))
}

fn node_menu(
    ui: &mut Ui,
    node: &NodeDocument,
    view: &HierarchyView<'_>,
    actions: &mut Vec<UiAction>,
) {
    let flags = view.policy.flags(&node.id);
    let lock_source = view.policy.lock_source(&node.id);
    let group_label = if flags.select_as_unit {
        "Stop selecting as whole"
    } else {
        "Select as whole"
    };
    if ui
        .add_enabled(
            view.editable && lock_source.is_none(),
            egui::Button::new(group_label),
        )
        .clicked()
    {
        actions.push(UiAction::SetSelectAsUnit {
            node: node.id.clone(),
            enabled: !flags.select_as_unit,
        });
        ui.close();
    }
    if let Some(source) = lock_source.filter(|source| *source != node.id) {
        ui.weak(format!("Locked by {}", node_label(view.input, source)));
        if ui.button("Select locking ancestor").clicked() {
            actions.push(UiAction::Select(Some(source.into())));
            ui.close();
        }
    } else if ui
        .add_enabled(
            view.editable,
            egui::Button::new(if flags.locked {
                "Unlock"
            } else {
                "Lock editing"
            }),
        )
        .clicked()
    {
        actions.push(UiAction::SetNodeLocked {
            node: node.id.clone(),
            locked: !flags.locked,
        });
        ui.close();
    }
    ui.separator();
    if ui
        .add_enabled(
            flags.select_as_unit && view.scope != Some(node.id.as_str()),
            egui::Button::new("Enter group"),
        )
        .clicked()
    {
        actions.push(UiAction::EnterGroup(node.id.clone()));
        ui.close();
    }
    if ui
        .add_enabled(view.scope.is_some(), egui::Button::new("Exit group"))
        .clicked()
    {
        actions.push(UiAction::ExitGroup);
        ui.close();
    }
}

fn node_label<'a>(input: &'a UiInput<'_>, id: &'a str) -> &'a str {
    input
        .document
        .nodes
        .iter()
        .find(|node| node.id == id)
        .and_then(|node| node.name.as_deref())
        .filter(|name| !name.is_empty())
        .unwrap_or(id)
}

pub(super) fn node_kind(node: &NodeDocument) -> &'static str {
    if node.mesh.is_some() {
        "Mesh"
    } else if node.camera.is_some() {
        "Camera"
    } else if node.light.is_some() {
        "Light"
    } else if node.gaussian.is_some() {
        "Gaussian"
    } else {
        "Node"
    }
}

#[cfg(test)]
#[path = "hierarchy_tests.rs"]
mod tests;
