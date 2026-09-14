//! Scene hierarchy navigation and selection.

use std::collections::BTreeMap;
use egui::RichText;
use egui::Ui;
use myth_scene_io::NodeDocument;
use crate::ui::display_name;
use super::state::UiState;
use super::state::UiInput;
use super::state::UiAction;
use super::widgets::panel_heading;
use super::widgets::MUTED;

pub(super) fn hierarchy_panel(
    ui: &mut Ui,
    state: &mut UiState,
    input: &UiInput<'_>,
    actions: &mut Vec<UiAction>,
) {
    panel_heading(ui, "HIERARCHY");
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
                    draw_tree(ui, root, &lookup, input, actions, 0);
                }
            } else {
                let mut count = 0;
                for node in &input.document.nodes {
                    let name = node.name.as_deref().unwrap_or("Unnamed");
                    if name.to_lowercase().contains(&query)
                        || node.id.to_lowercase().contains(&query)
                    {
                        node_row(ui, node, input, actions);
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

pub(super) fn draw_tree(
    ui: &mut Ui,
    id: &str,
    lookup: &BTreeMap<&str, &NodeDocument>,
    input: &UiInput<'_>,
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
            node_row(ui, node, input, actions);
        });
    } else {
        let id = ui.make_persistent_id(("node", &node.id));
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, depth < 2)
            .show_header(ui, |ui| node_row(ui, node, input, actions))
            .body(|ui| {
                for child in &node.children {
                    draw_tree(ui, child, lookup, input, actions, depth + 1);
                }
            });
    }
}

pub(super) fn node_row(ui: &mut Ui, node: &NodeDocument, input: &UiInput<'_>, actions: &mut Vec<UiAction>) {
    ui.push_id(&node.id, |ui| {
        let name = node
            .name
            .as_deref()
            .filter(|name| !name.is_empty())
            .unwrap_or("Unnamed");
        let short = display_name::short_name(name);
        let text = if node.visible {
            RichText::new(&short)
        } else {
            RichText::new(&short).color(MUTED)
        };
        let response = ui.add(
            egui::Button::selectable(input.selection == Some(node.id.as_str()), text).truncate(),
        );
        if response.clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
        }
        if response.double_clicked() {
            actions.push(UiAction::Select(Some(node.id.clone())));
            actions.push(UiAction::FrameSelected);
        }
        response.on_hover_text(format!("{name}\n{}\n{}", node_kind(node), node.id));
    });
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
