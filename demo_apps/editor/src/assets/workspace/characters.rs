//! Read-only browsing of the bundled character and motion catalog. Selection
//! and preview demand never import an actor or mutate an animation binding.

use super::{AssetDrag, AssetSelection, WorkspaceState, asset_card, grid_size};
use crate::assets::characters::{self, CharacterEntry, MotionEntry};

pub(super) fn draw_characters(ui: &mut egui::Ui, state: &mut WorkspaceState) -> bool {
    content_installation_help(ui);
    ui.weak("Drag a character into the viewport, then choose an action in Motions.");
    let items: Vec<_> = characters::catalog()
        .characters
        .iter()
        .filter(|entry| character_matches(entry, &state.search))
        .map(|entry| Card {
            selection: AssetSelection::Character(entry.id.clone()),
            name: &entry.name,
            detail: "Character".into(),
            description: &entry.description,
        })
        .collect();
    draw_cards(ui, state, "builtin_characters", &items)
}

pub(super) fn draw_motions(ui: &mut egui::Ui, state: &mut WorkspaceState) -> bool {
    content_installation_help(ui);
    let catalog = characters::catalog();
    let categories: std::collections::BTreeSet<_> = catalog
        .motions
        .iter()
        .map(|entry| entry.category.as_str())
        .collect();
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt("motion_category")
            .selected_text(state.motion_category.as_deref().unwrap_or("All categories"))
            .width(140.0)
            .truncate()
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.motion_category, None, "All categories");
                for category in categories {
                    ui.selectable_value(
                        &mut state.motion_category,
                        Some(category.to_owned()),
                        category,
                    );
                }
            });
        egui::ComboBox::from_id_salt("motion_movement")
            .selected_text(match state.motion_root_motion {
                None => "All movement modes",
                Some(false) => "In place",
                Some(true) => "Root motion",
            })
            .width(150.0)
            .truncate()
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.motion_root_motion, Some(false), "In place");
                ui.selectable_value(&mut state.motion_root_motion, Some(true), "Root motion");
                ui.selectable_value(&mut state.motion_root_motion, None, "All movement modes");
            });
    });
    ui.weak("Inspect to preview an action. Drag onto the viewport to apply it to the selected character.");
    let items: Vec<_> = catalog
        .motions
        .iter()
        .filter(|entry| {
            state
                .motion_category
                .as_ref()
                .is_none_or(|category| *category == entry.category)
                && state
                    .motion_root_motion
                    .is_none_or(|root_motion| root_motion == entry.root_motion)
                && motion_matches(entry, &state.search)
        })
        .map(|entry| Card {
            selection: AssetSelection::Motion(entry.id.clone()),
            name: &entry.name,
            detail: format!(
                "{} · {:.2} s · {}",
                entry.category,
                entry.duration_seconds,
                if entry.root_motion {
                    "Root motion"
                } else {
                    "In place"
                }
            ),
            description: &entry.description,
        })
        .collect();
    ui.weak(format!("{} motions", items.len()));
    draw_cards(ui, state, "builtin_motions", &items)
}

fn content_installation_help(ui: &mut egui::Ui) {
    ui.collapsing("Character content pack installation", |ui| {
        ui.label("The catalog is included with the editor. Preview and scene creation require the separately installed character and motion GLBs.");
        ui.label("Copy the original content pack from your licensed installation into one of these folders:");
        for directory in characters::content_directories() {
            ui.add(egui::Label::new(directory.display().to_string()).wrap());
        }
        ui.label("Keep the original filenames:");
        for file in &characters::catalog().files {
            ui.label(&file.file);
        }
        ui.weak("After copying the files, select the asset and click Retry preview. To use another folder, set MYTH_EDITOR_CHARACTER_LIBRARY before launching the editor.");
    });
}

fn search_matches(search: &str, fields: impl IntoIterator<Item = impl AsRef<str>>) -> bool {
    let haystack = fields
        .into_iter()
        .map(|field| field.as_ref().to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    search
        .split_whitespace()
        .all(|term| haystack.contains(&term.to_lowercase()))
}

fn character_matches(entry: &CharacterEntry, search: &str) -> bool {
    search_matches(
        search,
        [&entry.id, &entry.name, &entry.description, &entry.profile]
            .into_iter()
            .chain(entry.tags.iter()),
    )
}

fn motion_matches(entry: &MotionEntry, search: &str) -> bool {
    search_matches(
        search,
        [
            &entry.id,
            &entry.name,
            &entry.source_name,
            &entry.description,
            &entry.category,
            &entry.pack,
        ]
        .into_iter()
        .chain(entry.tags.iter()),
    )
}

struct Card<'a> {
    selection: AssetSelection,
    name: &'a str,
    detail: String,
    description: &'a str,
}

fn draw_cards(ui: &mut egui::Ui, state: &mut WorkspaceState, id: &str, items: &[Card<'_>]) -> bool {
    if items.is_empty() {
        ui.weak("No matching assets.");
        return false;
    }
    let mut changed = false;
    let (columns, _, row_height) = grid_size(ui, state.tiles);
    egui::ScrollArea::vertical()
        .id_salt(id)
        .auto_shrink([false, false])
        .show_rows(ui, row_height, items.len().div_ceil(columns), |ui, rows| {
            let width = ((ui.available_width()
                - ui.spacing().item_spacing.x * (columns - 1) as f32)
                / columns as f32)
                .max(1.0);
            for row in rows {
                ui.horizontal(|ui| {
                    for item in items.iter().skip(row * columns).take(columns) {
                        let response = asset_card(
                            ui,
                            width,
                            state.tiles,
                            item.name,
                            &item.detail,
                            state.selected.as_ref() == Some(&item.selection),
                            state.thumbnails.get(&item.selection.key()).copied(),
                        )
                        .on_hover_text(&item.detail)
                        .on_hover_text(item.description);
                        response.dnd_set_drag_payload(AssetDrag(item.selection.clone()));
                        // A motion is auditioned only when selected. Scrolling
                        // the catalog must not load one character per clip.
                        if matches!(item.selection, AssetSelection::Character(_)) {
                            state.visible_assets.push(item.selection.clone());
                        }
                        if response.clicked() && state.selected.as_ref() != Some(&item.selection) {
                            state.selected = Some(item.selection.clone());
                            changed = true;
                        }
                    }
                });
            }
        });
    changed
}
