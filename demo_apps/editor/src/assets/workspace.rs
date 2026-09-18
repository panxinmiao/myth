//! The asset workspace describes provenance without merging asset identities.
//! Files, reusable project entries, scene resources and recipes have different
//! commands even when displayed by the same browser.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::previs::proxies::{ProxyCategory, ProxyKind};
use crate::project::assets::{ProjectAssetKind, ProjectIndex};
use crate::ui::display_name::compact_name;
use egui::{Color32, Sense, Ui};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetSelection {
    Project {
        id: String,
        revision: String,
    },
    Local {
        library: String,
        id: String,
        revision: String,
    },
    Builtin(ProxyKind),
    Character(String),
    Motion(String),
    File(PathBuf),
}

impl AssetSelection {
    #[must_use]
    pub fn key(&self) -> String {
        match self {
            Self::Project { id, revision } => format!("project:{id}:{revision}"),
            Self::Local {
                library,
                id,
                revision,
            } => format!("local:{library}:{id}:{revision}"),
            Self::Builtin(kind) => format!("builtin:{}", kind.id()),
            Self::Character(id) => format!("character:{id}"),
            Self::Motion(id) => format!("motion:{id}"),
            Self::File(path) => format!("file:{}", path.display()),
        }
    }
}

#[derive(Clone, Debug)]
pub struct AssetDrag(pub AssetSelection);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BuiltinPage {
    #[default]
    Greybox,
    Characters,
    Motions,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProjectPage {
    #[default]
    Assets,
    Scenes,
    Files,
    SceneResources,
}

#[derive(Clone, Debug)]
pub struct WorkspaceState {
    pub page: ProjectPage,
    pub selected: Option<AssetSelection>,
    pub tiles: bool,
    pub search: String,
    pub folder: PathBuf,
    pub builtin_category: Option<ProxyCategory>,
    pub builtin_page: BuiltinPage,
    pub motion_category: Option<String>,
    /// None shows both source variants. False is in-place, true is root motion.
    pub motion_root_motion: Option<bool>,
    /// Character chosen for the explicit "Create character with motion" action.
    pub motion_character: Option<String>,
    pub thumbnails: BTreeMap<String, egui::TextureId>,
    pub visible_assets: Vec<AssetSelection>,
    pub preview: PreviewState,
    pub show_support_files: bool,
    pub favorites: BTreeSet<String>,
    pub favorites_only: bool,
}

impl Default for WorkspaceState {
    fn default() -> Self {
        Self {
            page: ProjectPage::Assets,
            selected: None,
            tiles: true,
            search: String::new(),
            folder: PathBuf::new(),
            builtin_category: None,
            builtin_page: BuiltinPage::default(),
            motion_category: None,
            motion_root_motion: Some(false),
            motion_character: None,
            thumbnails: BTreeMap::new(),
            visible_assets: Vec::new(),
            preview: PreviewState::default(),
            show_support_files: false,
            favorites: BTreeSet::new(),
            favorites_only: false,
        }
    }
}

#[derive(Clone, Debug)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Independent preview commands and playback state are controlled separately by the UI"
)]
pub struct PreviewState {
    pub texture: Option<egui::TextureId>,
    pub key: Option<String>,
    pub status: Option<String>,
    pub failed: bool,
    pub requested: bool,
    pub orbit_delta: egui::Vec2,
    pub zoom: f32,
    pub reset: bool,
    pub playing: bool,
    pub restart: bool,
    pub motion_time: f32,
    pub motion_duration: f32,
    pub seek: Option<f32>,
}

impl Default for PreviewState {
    fn default() -> Self {
        Self {
            texture: None,
            key: None,
            status: None,
            failed: false,
            requested: false,
            orbit_delta: egui::Vec2::ZERO,
            zoom: 0.0,
            reset: false,
            playing: true,
            restart: false,
            motion_time: 0.0,
            motion_duration: 0.0,
            seek: None,
        }
    }
}

pub fn asset_card(
    ui: &mut Ui,
    width: f32,
    tiles: bool,
    name: &str,
    detail: &str,
    selected: bool,
    image: Option<egui::TextureId>,
) -> egui::Response {
    let height = if tiles { 112.0 } else { 43.0 };
    let (rect, response) =
        ui.allocate_exact_size(egui::vec2(width, height), Sense::click_and_drag());
    let visuals = ui.style().interact_selectable(&response, selected);
    ui.painter().rect(
        rect,
        5.0,
        visuals.bg_fill,
        visuals.bg_stroke,
        egui::StrokeKind::Inside,
    );
    let mut child = ui.new_child(
        egui::UiBuilder::new()
            .max_rect(rect.shrink(if tiles { 6.0 } else { 4.0 }))
            .layout(egui::Layout::top_down(egui::Align::Min)),
    );
    child.set_clip_rect(rect.intersect(ui.clip_rect()));
    child.spacing_mut().item_spacing.y = 2.0;
    if tiles {
        let image_size = egui::vec2((width - 12.0).max(0.0), 58.0);
        let (icon, _) = child.allocate_exact_size(image_size, Sense::hover());
        child
            .painter()
            .rect_filled(icon, 3.0, Color32::from_gray(29));
        if let Some(image) = image {
            paint_square_image(&child, image, icon);
        } else {
            child.painter().text(
                icon.center(),
                egui::Align2::CENTER_CENTER,
                compact_name(detail, 16),
                egui::FontId::proportional(13.0),
                Color32::from_gray(160),
            );
        }
    }
    child.add(
        egui::Label::new(
            egui::RichText::new(compact_name(name, if tiles { 22 } else { 56 }))
                .color(visuals.text_color()),
        )
        .selectable(false)
        .truncate(),
    );
    child.add(
        egui::Label::new(egui::RichText::new(detail).small().weak())
            .selectable(false)
            .truncate(),
    );
    response.on_hover_text(name)
}

pub fn preview_widget(ui: &mut Ui, state: &mut PreviewState) {
    state.requested = true;
    let size = egui::vec2(
        ui.available_width().max(1.0),
        ui.available_width().clamp(120.0, 300.0),
    );
    let (rect, response) = ui.allocate_exact_size(
        size,
        if state.texture.is_some() {
            Sense::drag()
        } else {
            Sense::hover()
        },
    );
    ui.painter().rect_filled(rect, 4.0, Color32::from_gray(22));
    if let Some(texture) = state.texture {
        paint_square_image(ui, texture, rect);
    } else {
        ui.painter().text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Asset preview",
            egui::FontId::proportional(15.0),
            Color32::GRAY,
        );
    }
    if response.dragged() {
        state.orbit_delta += ui.input(|input| input.pointer.delta());
    }
    if response.hovered() {
        state.zoom += ui.input(|input| input.smooth_scroll_delta.y);
    }
    response
        .on_hover_text("Drag to orbit · scroll to zoom. This preview does not change the scene.");
    let reset_label = if state.failed {
        "Retry preview"
    } else {
        "Reset preview camera"
    };
    if ui.small_button(reset_label).clicked() {
        state.reset = true;
    }
    if let Some(status) = &state.status {
        ui.add(egui::Label::new(status).wrap());
    }
}

/// Isolated previews and cached thumbnails have square source images. Preserve
/// that aspect inside differently shaped cards and Inspector regions.
fn paint_square_image(ui: &Ui, texture: egui::TextureId, available: egui::Rect) {
    let side = available.width().min(available.height()).max(0.0);
    let image = egui::Rect::from_center_size(available.center(), egui::Vec2::splat(side));
    ui.painter().image(
        texture,
        image,
        egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
        Color32::WHITE,
    );
}

pub fn draw_builtin(ui: &mut Ui, state: &mut WorkspaceState) -> bool {
    ui.horizontal_wrapped(|ui| {
        ui.strong("Built-in assets");
        ui.selectable_value(&mut state.builtin_page, BuiltinPage::Greybox, "Greybox");
        ui.selectable_value(
            &mut state.builtin_page,
            BuiltinPage::Characters,
            "Characters",
        );
        ui.selectable_value(&mut state.builtin_page, BuiltinPage::Motions, "Motions");
        ui.selectable_value(&mut state.tiles, true, "Grid");
        ui.selectable_value(&mut state.tiles, false, "List");
    });
    ui.add(
        egui::TextEdit::singleline(&mut state.search)
            .hint_text("Search names, descriptions and tags")
            .desired_width(f32::INFINITY),
    );
    ui.separator();
    let changed = match state.builtin_page {
        BuiltinPage::Greybox => draw_greybox(ui, state),
        BuiltinPage::Characters => characters::draw_characters(ui, state),
        BuiltinPage::Motions => characters::draw_motions(ui, state),
    };
    if changed && matches!(state.selected, Some(AssetSelection::Motion(_))) {
        state.preview.playing = true;
        state.preview.restart = true;
    }
    changed
}

mod characters;

fn draw_greybox(ui: &mut Ui, state: &mut WorkspaceState) -> bool {
    let mut changed = false;
    ui.weak("Drag a greybox part into the viewport to create an instance.");
    if ui.available_width() >= 430.0 {
        ui.horizontal_top(|ui| {
            ui.allocate_ui_with_layout(
                egui::vec2(150.0, ui.available_height()),
                egui::Layout::top_down(egui::Align::Min),
                |ui| {
                    ui.selectable_value(&mut state.builtin_category, None, "All built-in assets");
                    for category in ProxyCategory::ALL {
                        ui.selectable_value(
                            &mut state.builtin_category,
                            Some(category),
                            category.label(),
                        );
                    }
                },
            );
            ui.separator();
            ui.vertical(|ui| {
                changed = draw_builtin_grid(ui, state);
            });
        });
    } else {
        egui::ComboBox::from_id_salt("builtin_asset_category")
            .selected_text(
                state
                    .builtin_category
                    .map_or("All built-in assets", ProxyCategory::label),
            )
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.builtin_category, None, "All built-in assets");
                for category in ProxyCategory::ALL {
                    ui.selectable_value(
                        &mut state.builtin_category,
                        Some(category),
                        category.label(),
                    );
                }
            });
        changed = draw_builtin_grid(ui, state);
    }
    changed
}

fn grid_size(ui: &Ui, tiles: bool) -> (usize, f32, f32) {
    let available = ui.available_width().max(1.0);
    let spacing = ui.spacing().item_spacing.x;
    let columns = if tiles {
        ((available + spacing) / (145.0 + spacing)).floor().max(1.0) as usize
    } else {
        1
    };
    let width = ((available - spacing * (columns - 1) as f32) / columns as f32).max(1.0);
    (columns, width, if tiles { 116.0 } else { 47.0 })
}

fn draw_builtin_grid(ui: &mut Ui, state: &mut WorkspaceState) -> bool {
    let mut changed = false;
    let visible: Vec<_> = ProxyKind::ALL
        .into_iter()
        .filter(|kind| {
            state
                .builtin_category
                .is_none_or(|category| kind.category() == category)
                && kind.matches_search(&state.search)
        })
        .collect();
    if visible.is_empty() {
        ui.weak("No matching assets.");
        return false;
    }
    let (columns, _, row_height) = grid_size(ui, state.tiles);
    egui::ScrollArea::vertical()
        .id_salt("builtin_asset_grid")
        .auto_shrink([false, false])
        .show_rows(
            ui,
            row_height,
            visible.len().div_ceil(columns),
            |ui, rows| {
                let width = ((ui.available_width()
                    - ui.spacing().item_spacing.x * (columns - 1) as f32)
                    / columns as f32)
                    .max(1.0);
                for row in rows {
                    ui.horizontal(|ui| {
                        for &kind in visible.iter().skip(row * columns).take(columns) {
                            let selection = AssetSelection::Builtin(kind);
                            let response = asset_card(
                                ui,
                                width,
                                state.tiles,
                                kind.label(),
                                kind.category().label(),
                                state.selected.as_ref() == Some(&selection),
                                state.thumbnails.get(&selection.key()).copied(),
                            );
                            response.dnd_set_drag_payload(AssetDrag(selection.clone()));
                            state.visible_assets.push(selection.clone());
                            if response.clicked() || response.double_clicked() {
                                state.selected = Some(selection);
                                changed = true;
                            }
                        }
                    });
                }
            },
        );
    changed
}

/// Supporting files remain inspectable, but never appear as duplicate assets
/// in the ordinary source-file view. This does not delete or move any file.
#[must_use]
pub fn is_support_file(path: &Path) -> bool {
    let parts: Vec<_> = path
        .components()
        .map(|part| part.as_os_str().to_string_lossy().to_ascii_lowercase())
        .collect();
    parts
        .windows(2)
        .any(|parts| parts[0] == "assets" && parts[1] == "library")
        || parts.iter().any(|part| part.ends_with(".mythscene.assets"))
}

pub fn draw_files(
    ui: &mut Ui,
    state: &mut WorkspaceState,
    index: Option<&ProjectIndex>,
) -> Option<PathBuf> {
    enum Item<'a> {
        Directory(PathBuf),
        Asset(&'a crate::project::assets::ProjectAsset),
    }

    let mut open_scene = None;
    let Some(index) = index else {
        ui.weak("Open a project or choose a source folder to browse files.");
        return None;
    };
    ui.horizontal_wrapped(|ui| {
        if ui.button("Project root").clicked() {
            state.folder.clear();
        }
        if !state.folder.as_os_str().is_empty() && ui.button("Up").clicked() {
            state.folder.pop();
        }
        ui.checkbox(&mut state.show_support_files, "Supporting files");
        ui.selectable_value(&mut state.tiles, true, "Grid");
        ui.selectable_value(&mut state.tiles, false, "List");
    });
    let breadcrumb = if state.folder.as_os_str().is_empty() {
        "Project root".into()
    } else {
        state.folder.display().to_string()
    };
    ui.add(egui::Label::new(egui::RichText::new(&breadcrumb).weak()).truncate())
        .on_hover_text(&breadcrumb);
    ui.add(
        egui::TextEdit::singleline(&mut state.search)
            .hint_text("Search source files")
            .desired_width(f32::INFINITY),
    );
    let query = state.search.trim().to_lowercase();
    let files: Vec<_> = index
        .assets
        .iter()
        .filter(|asset| state.show_support_files || !is_support_file(&asset.relative_path))
        .filter(|asset| asset.relative_path.starts_with(&state.folder))
        .filter(|asset| {
            query.is_empty()
                || asset
                    .relative_path
                    .to_string_lossy()
                    .to_lowercase()
                    .contains(&query)
        })
        .collect();
    let mut directories = BTreeSet::new();
    if query.is_empty() {
        for file in &files {
            if let Ok(relative) = file.relative_path.strip_prefix(&state.folder)
                && relative.components().count() > 1
                && let Some(first) = relative.components().next()
            {
                directories.insert(state.folder.join(first.as_os_str()));
            }
        }
    }
    let items: Vec<_> = directories
        .into_iter()
        .map(Item::Directory)
        .chain(
            files
                .into_iter()
                .filter(|asset| {
                    !query.is_empty()
                        || asset.relative_path.parent() == Some(state.folder.as_path())
                })
                .map(Item::Asset),
        )
        .collect();
    if items.is_empty() {
        ui.weak("No matching source files.");
        return None;
    }
    let (columns, _, row_height) = grid_size(ui, state.tiles);
    egui::ScrollArea::vertical()
        .id_salt("project_source_files")
        .auto_shrink([false, false])
        .show_rows(ui, row_height, items.len().div_ceil(columns), |ui, rows| {
            let width = ((ui.available_width()
                - ui.spacing().item_spacing.x * (columns - 1) as f32)
                / columns as f32)
                .max(1.0);
            for row in rows {
                ui.horizontal(|ui| {
                    for item in items.iter().skip(row * columns).take(columns) {
                        match item {
                            Item::Directory(directory) => {
                                let name =
                                    directory.file_name().unwrap_or_default().to_string_lossy();
                                if asset_card(ui, width, state.tiles, &name, "Folder", false, None)
                                    .on_hover_text(directory.display().to_string())
                                    .clicked()
                                {
                                    state.folder.clone_from(directory);
                                }
                            }
                            Item::Asset(asset) => {
                                let selection = AssetSelection::File(asset.path.clone());
                                let name =
                                    asset.path.file_name().unwrap_or_default().to_string_lossy();
                                let response = asset_card(
                                    ui,
                                    width,
                                    state.tiles,
                                    &name,
                                    asset.kind.label(),
                                    state.selected.as_ref() == Some(&selection),
                                    state.thumbnails.get(&selection.key()).copied(),
                                )
                                .on_hover_text(asset.relative_path.display().to_string());
                                // Files have no library identity. Import is an explicit
                                // Inspector action, never a side effect of a viewport drop.
                                state.visible_assets.push(selection.clone());
                                if response.clicked() {
                                    state.selected = Some(selection);
                                }
                                if response.double_clicked()
                                    && asset.kind == ProjectAssetKind::Scene
                                {
                                    open_scene = Some(asset.path.clone());
                                }
                            }
                        }
                    }
                });
            }
        });
    open_scene
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_view_groups_managed_payloads_without_hiding_authored_files() {
        assert!(is_support_file(Path::new(
            "assets/library/entries/id/source/chair.glb"
        )));
        assert!(is_support_file(Path::new(
            "scenes/main.mythscene.assets/mesh.bin"
        )));
        assert!(!is_support_file(Path::new("assets/models/chair.glb")));
        assert!(!is_support_file(Path::new("scenes/main.mythscene")));
    }
    #[test]
    fn identity_includes_provenance_and_asset_revision() {
        let a = AssetSelection::Project {
            id: "chair".into(),
            revision: "one".into(),
        };
        let b = AssetSelection::Project {
            id: "chair".into(),
            revision: "two".into(),
        };
        assert_ne!(a.key(), b.key());
        assert_ne!(a.key(), AssetSelection::File("chair".into()).key());
        let local = AssetSelection::Local {
            library: "one".into(),
            id: "chair".into(),
            revision: "one".into(),
        };
        let other = AssetSelection::Local {
            library: "two".into(),
            id: "chair".into(),
            revision: "one".into(),
        };
        assert_ne!(a.key(), local.key());
        assert_ne!(local.key(), other.key());
    }
}
