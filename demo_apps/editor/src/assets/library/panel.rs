//! Project-owned assets shared by scene authors and the Agent. This panel only
//! emits commands; importing, persistence and scene transactions live elsewhere.

use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::Arc;

use myth_scene_io::TextureColorSpace;

use super::{AssetMetadata, LibraryCatalog, LibraryEntry, LibraryKind};
use crate::ui::display_name::compact_name;

#[derive(Clone, Debug, Default)]
pub struct LibraryUiState {
    pub open: bool,
    pub catalog: Option<Arc<LibraryCatalog>>,
    pub root: Option<PathBuf>,
    pub error: Option<String>,
    pub busy: bool,
    pub notice: Option<String>,
    pub references: Option<AssetReferenceView>,
    pub trash: Arc<Vec<super::lifecycle::TrashRecord>>,
    pub trash_open: bool,
    pub trash_confirmation: Option<(String, String)>,
    pub apply_target: Option<String>,
    collection_rename: Option<(String, String)>,
    search: String,
    kind: Option<LibraryKind>,
    collection: Option<String>,
    selected: Option<String>,
    draft: Option<MetadataDraft>,
    scope: Option<PathBuf>,
    cache: Option<SearchCache>,
    #[cfg(test)]
    use_rect: Option<egui::Rect>,
    #[cfg(test)]
    save_rect: Option<egui::Rect>,
    #[cfg(test)]
    trash_review_rect: Option<egui::Rect>,
    #[cfg(test)]
    trash_confirm_rect: Option<egui::Rect>,
    #[cfg(test)]
    window_rect: Option<egui::Rect>,
    #[cfg(test)]
    rendered_rows: usize,
    #[cfg(test)]
    row_rects: Vec<(String, egui::Rect)>,
}

#[derive(Clone, Debug)]
pub struct AssetReferenceView {
    pub id: String,
    pub revision: String,
    pub report: Arc<super::lifecycle::ReferenceReport>,
}

#[derive(Clone, Debug)]
pub enum LibraryCommand {
    Refresh,
    Import {
        kind: LibraryKind,
        color_space: TextureColorSpace,
    },
    ImportPath {
        path: PathBuf,
        kind: LibraryKind,
        color_space: TextureColorSpace,
    },
    References {
        id: String,
        revision: String,
    },
    ReviewTrash {
        id: String,
        revision: String,
    },
    Trash {
        id: String,
        revision: String,
    },
    ShowTrash,
    Restore {
        trash_id: String,
    },
    Reimport {
        id: String,
        revision: String,
    },
    RenameCollection {
        old: String,
        new: String,
    },
    Use {
        id: String,
        revision: String,
    },
    ApplyToSelected {
        id: String,
        revision: String,
        node: String,
    },
    UpdateMetadata {
        id: String,
        revision: String,
        metadata: AssetMetadata,
    },
    SaveMaterial {
        material: String,
    },
}

#[derive(Clone, Debug)]
struct MetadataDraft {
    id: String,
    revision: String,
    original: AssetMetadata,
    name: String,
    collection: String,
    description: String,
    tags: String,
}

impl MetadataDraft {
    fn new(entry: &LibraryEntry) -> Self {
        Self {
            id: entry.id.clone(),
            revision: entry.revision.clone(),
            original: entry.metadata.clone(),
            name: entry.metadata.name.clone(),
            collection: entry.metadata.collection.clone(),
            description: entry.metadata.description.clone(),
            tags: entry.metadata.tags.join(", "),
        }
    }

    fn metadata(&self) -> AssetMetadata {
        AssetMetadata {
            name: self.name.trim().to_owned(),
            collection: self.collection.trim().to_owned(),
            description: self.description.trim().to_owned(),
            tags: parse_tags(&self.tags),
        }
    }

    fn changed(&self) -> bool {
        !same_metadata(&self.metadata(), &self.original)
    }

    fn stale(&self, entry: &LibraryEntry) -> bool {
        self.revision != entry.revision || !same_metadata(&self.original, &entry.metadata)
    }
}

fn parse_tags(value: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    value
        .split([',', '\n'])
        .map(str::trim)
        .filter(|tag| !tag.is_empty() && seen.insert(tag.to_lowercase()))
        .map(str::to_owned)
        .collect()
}

fn same_metadata(left: &AssetMetadata, right: &AssetMetadata) -> bool {
    left.name == right.name
        && left.collection == right.collection
        && left.description == right.description
        && left.tags == right.tags
}

#[derive(Clone, Debug)]
struct SearchRow {
    id: String,
    kind: LibraryKind,
    collection: String,
    text: String,
}

#[derive(Clone, Debug)]
struct SearchCache {
    catalog: Arc<LibraryCatalog>,
    revision: u64,
    collections: Arc<Vec<String>>,
    rows: Arc<Vec<SearchRow>>,
    query: String,
    kind: Option<LibraryKind>,
    collection: Option<String>,
    filtered: Arc<Vec<String>>,
}

impl SearchCache {
    fn new(catalog: Arc<LibraryCatalog>) -> Self {
        let collections = catalog
            .entries
            .values()
            .map(|entry| entry.metadata.collection.clone())
            .filter(|collection| !collection.is_empty())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let rows = catalog
            .entries
            .values()
            .map(|entry| SearchRow {
                id: entry.id.clone(),
                kind: entry.kind,
                collection: entry.metadata.collection.clone(),
                text: format!(
                    "{}\n{}\n{}\n{}\n{}",
                    entry.id,
                    entry.metadata.name,
                    entry.metadata.description,
                    entry.metadata.collection,
                    entry.metadata.tags.join("\n")
                )
                .to_lowercase(),
            })
            .collect();
        Self {
            revision: catalog.revision,
            catalog,
            collections: Arc::new(collections),
            rows: Arc::new(rows),
            query: String::new(),
            kind: None,
            collection: None,
            filtered: Arc::new(Vec::new()),
        }
    }

    fn filter(&mut self, query: String, kind: Option<LibraryKind>, collection: Option<String>) {
        let terms: Vec<_> = query.split_whitespace().collect();
        self.filtered = Arc::new(
            self.rows
                .iter()
                .filter(|row| {
                    kind.is_none_or(|kind| row.kind == kind)
                        && collection
                            .as_ref()
                            .is_none_or(|collection| &row.collection == collection)
                        && terms.iter().all(|term| row.text.contains(term))
                })
                .map(|row| row.id.clone())
                .collect(),
        );
        self.query = query;
        self.kind = kind;
        self.collection = collection;
    }
}

impl LibraryUiState {
    #[must_use]
    pub fn selected_entry(&self) -> Option<&LibraryEntry> {
        self.catalog.as_ref()?.entries.get(self.selected.as_ref()?)
    }

    pub fn has_pending_changes(&self) -> bool {
        self.draft.as_ref().is_some_and(MetadataDraft::changed)
    }

    pub fn select_entry(&mut self, id: &str) -> bool {
        if self.selected.as_deref() != Some(id) && self.has_pending_changes() {
            self.notice = Some(
                "Save or revert the selected asset's metadata before selecting another asset."
                    .into(),
            );
            return false;
        }
        let Some(catalog) = self.catalog.clone() else {
            return false;
        };
        if !catalog.entries.contains_key(id) {
            return false;
        }
        if self.selected.as_deref() != Some(id) {
            self.references = None;
            self.trash_confirmation = None;
        }
        self.selected = Some(id.to_owned());
        self.refresh_draft(&catalog);
        true
    }

    fn refresh_cache(&mut self, catalog: &Arc<LibraryCatalog>) {
        if self.scope != self.root {
            self.scope.clone_from(&self.root);
            self.selected = None;
            self.draft = None;
            self.collection = None;
            self.cache = None;
            self.references = None;
            self.trash_confirmation = None;
            self.collection_rename = None;
            self.trash_open = false;
            self.trash = Arc::default();
        }
        let replace = self.cache.as_ref().is_none_or(|cache| {
            !Arc::ptr_eq(&cache.catalog, catalog) || cache.revision != catalog.revision
        });
        if replace {
            self.cache = Some(SearchCache::new(Arc::clone(catalog)));
        }
        let cache = self.cache.as_mut().expect("created above");
        if self
            .collection
            .as_ref()
            .is_some_and(|collection| !cache.collections.contains(collection))
        {
            self.collection = None;
        }
        let query = self.search.trim().to_lowercase();
        if replace
            || cache.query != query
            || cache.kind != self.kind
            || cache.collection != self.collection
        {
            cache.filter(query, self.kind, self.collection.clone());
        }
        if self
            .selected
            .as_ref()
            .is_none_or(|id| !catalog.entries.contains_key(id))
        {
            self.selected = cache.filtered.first().cloned();
            self.draft = None;
        }
        self.refresh_draft(catalog);
    }

    fn refresh_draft(&mut self, catalog: &LibraryCatalog) {
        let Some(entry) = self
            .selected
            .as_ref()
            .and_then(|id| catalog.entries.get(id))
        else {
            self.draft = None;
            return;
        };
        // A catalog refresh must not silently overwrite unsaved author input.
        if self.draft.as_ref().is_none_or(|draft| {
            draft.id != entry.id
                || same_metadata(&draft.metadata(), &entry.metadata)
                || (!draft.changed() && draft.stale(entry))
        }) {
            self.draft = Some(MetadataDraft::new(entry));
        }
    }
}

/// Docked project asset browser. The Inspector owns details; browsing does not
/// import or instantiate anything. The legacy window remains an API adapter.
pub fn draw_browser(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    workspace: &mut crate::assets::workspace::WorkspaceState,
    editable: bool,
    selected_material: Option<&str>,
) -> Vec<LibraryCommand> {
    let mut commands = Vec::new();
    if state.root.is_none() {
        ui.heading("Project assets");
        ui.label("Create or open a project to collect assets shared by its scenes.");
        return commands;
    }
    let Some(catalog) = state.catalog.clone() else {
        if let Some(error) = &state.error {
            ui.colored_label(egui::Color32::LIGHT_RED, error);
        } else {
            ui.spinner();
            ui.label("Reading project assets…");
        }
        return commands;
    };
    state.refresh_cache(&catalog);
    draw_toolbar(
        ui,
        state,
        editable && !state.busy,
        selected_material,
        &mut commands,
    );
    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut workspace.tiles, true, "Grid");
        ui.selectable_value(&mut workspace.tiles, false, "List");
        ui.checkbox(&mut workspace.favorites_only, "Favorites");
    });
    ui.add(
        egui::TextEdit::singleline(&mut state.search)
            .hint_text("Search project assets, descriptions or tags")
            .desired_width(f32::INFINITY),
    );
    if let Some(error) = &state.error {
        ui.colored_label(egui::Color32::LIGHT_RED, error);
    }
    if let Some(notice) = &state.notice {
        ui.add(egui::Label::new(notice).truncate())
            .on_hover_text(notice);
    }
    if state.trash_open {
        draw_trash(ui, state, editable && !state.busy, &mut commands);
        return commands;
    }
    draw_collection_rename(ui, state, editable && !state.busy, &mut commands);
    ui.separator();
    if ui.available_width() < 430.0 {
        draw_category_filters(ui, state);
        draw_asset_cards(ui, state, workspace, &catalog);
        return commands;
    }
    let navigation_width = (ui.available_width() * 0.3).min(155.0);
    let can_manage_collections = editable && !state.busy && !state.has_pending_changes();
    ui.horizontal_top(|ui| {
        ui.allocate_ui_with_layout(
            egui::vec2(navigation_width, ui.available_height()),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("project_asset_navigation")
                    .show(ui, |ui| {
                        ui.strong("Asset types");
                        ui.selectable_value(&mut state.kind, None, "All assets");
                        for kind in [
                            LibraryKind::Model,
                            LibraryKind::Gaussian,
                            LibraryKind::Material,
                            LibraryKind::Texture,
                            LibraryKind::Environment,
                        ] {
                            ui.selectable_value(&mut state.kind, Some(kind), kind_label(kind));
                        }
                        ui.separator();
                        ui.strong("Collections").on_hover_text(
                            "Logical groups; changing a collection does not move source files.",
                        );
                        ui.selectable_value(&mut state.collection, None, "All collections");
                        if let Some(cache) = &state.cache {
                            for collection in cache.collections.iter() {
                                let response = ui
                                    .add(
                                        egui::Button::selectable(
                                            state.collection.as_ref() == Some(collection),
                                            compact_name(collection, 22),
                                        )
                                        .truncate(),
                                    )
                                    .on_hover_text(collection);
                                if response.clicked() {
                                    state.collection = Some(collection.clone());
                                }
                                response.context_menu(|ui| {
                                    if ui
                                        .add_enabled(
                                            can_manage_collections,
                                            egui::Button::new("Rename collection..."),
                                        )
                                        .clicked()
                                    {
                                        state.collection_rename =
                                            Some((collection.clone(), collection.clone()));
                                        ui.close();
                                    }
                                });
                            }
                        }
                    });
            },
        );
        ui.separator();
        ui.vertical(|ui| {
            draw_asset_cards(ui, state, workspace, &catalog);
        });
    });
    commands
}

fn draw_asset_cards(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    workspace: &mut crate::assets::workspace::WorkspaceState,
    catalog: &Arc<LibraryCatalog>,
) {
    use crate::assets::workspace::{AssetDrag, AssetSelection, asset_card};
    state.refresh_cache(catalog);
    let Some(cache) = &state.cache else {
        return;
    };
    let filtered: Vec<_> = cache
        .filtered
        .iter()
        .filter(|id| !workspace.favorites_only || workspace.favorites.contains(*id))
        .cloned()
        .collect();
    if filtered.is_empty() {
        ui.weak(if catalog.entries.is_empty() {
            "Import files into the project to begin. Importing does not place objects in the scene."
        } else {
            "No matching assets. Change the filters or search."
        });
        return;
    }
    let columns = if workspace.tiles {
        ((ui.available_width() / 145.0) as usize).max(1)
    } else {
        1
    };
    let row_height = if workspace.tiles { 116.0 } else { 47.0 };
    let mut selected = None;
    egui::ScrollArea::vertical().id_salt("project_asset_grid").auto_shrink([false, false])
        .show_rows(ui, row_height, filtered.len().div_ceil(columns), |ui, rows| {
            let width = ((ui.available_width() - ui.spacing().item_spacing.x * (columns - 1) as f32) / columns as f32).max(1.0);
            for row in rows {
                ui.horizontal(|ui| {
                    for id in filtered.iter().skip(row * columns).take(columns) {
                        let Some(entry) = catalog.entries.get(id) else { continue; };
                        let selection = AssetSelection::Project { id: id.clone(), revision: entry.revision.clone() };
                        let key = selection.key();
                        let response = asset_card(ui, width, workspace.tiles, &entry.metadata.name, entry.kind.label(),
                            workspace.selected.as_ref() == Some(&selection), workspace.thumbnails.get(&key).copied());
                        if matches!(entry.kind, LibraryKind::Model | LibraryKind::Gaussian)
                            || (entry.kind == LibraryKind::Material && state.apply_target.is_some()) {
                            response.dnd_set_drag_payload(AssetDrag(selection.clone()));
                        }
                        let response = if entry.kind == LibraryKind::Material {
                            response.on_hover_text("Inspect to add a scene material, or select a scene mesh and drag into the viewport to apply it to that mesh.")
                        } else { response };
                        workspace.visible_assets.push(selection.clone());
                        response.context_menu(|ui| {
                            let favorite = workspace.favorites.contains(id);
                            if ui.button(if favorite { "Remove favorite" } else { "Favorite" }).clicked() {
                                if favorite { workspace.favorites.remove(id); } else { workspace.favorites.insert(id.clone()); }
                                ui.close();
                            }
                            if ui.button("Inspect asset").clicked() { selected = Some((id.clone(), selection.clone())); ui.close(); }
                        });
                        if response.clicked() || response.double_clicked() { selected = Some((id.clone(), selection)); }
                    }
                });
            }
        });
    if let Some((id, selection)) = selected
        && state.select_entry(&id)
    {
        workspace.selected = Some(selection);
    }
}

pub fn draw_inspector(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    editable: bool,
) -> Vec<LibraryCommand> {
    let mut commands = Vec::new();
    if let Some(catalog) = state.catalog.clone() {
        state.refresh_cache(&catalog);
        draw_details(
            ui,
            state,
            &catalog,
            editable && !state.busy,
            ui.available_height().max(100.0),
            &mut commands,
        );
    }
    commands
}

fn kind_label(kind: LibraryKind) -> &'static str {
    match kind {
        LibraryKind::Model => "Models",
        LibraryKind::Gaussian => "3D Gaussian",
        LibraryKind::Texture => "Textures",
        LibraryKind::Environment => "Environments",
        LibraryKind::Material => "Materials",
    }
}

/// Queries remain available during playback or import; every mutation is gated
/// here and is validated again by the application command handler.
pub fn draw(
    ctx: &egui::Context,
    state: &mut LibraryUiState,
    editable: bool,
    selected_material: Option<&str>,
) -> Vec<LibraryCommand> {
    if !state.open {
        return Vec::new();
    }
    let mut commands = Vec::new();
    let mut open = state.open;
    let maximum = ctx.content_rect().size() * 0.92;
    let initial = egui::vec2(880.0, 620.0).min(maximum);
    #[cfg(test)]
    {
        state.use_rect = None;
        state.save_rect = None;
        state.trash_review_rect = None;
        state.trash_confirm_rect = None;
        state.rendered_rows = 0;
        state.row_rects.clear();
    }
    let shown = egui::Window::new("Project library")
        .id(egui::Id::new("project_asset_library_window"))
        .open(&mut open)
        .resizable(true)
        .default_size(initial)
        .default_pos(ctx.content_rect().center() - initial * 0.5)
        .min_size(egui::vec2(280.0, 340.0).min(maximum))
        .max_size(maximum)
        .constrain_to(ctx.content_rect().shrink(4.0))
        .show(ctx, |ui| {
            let Some(root) = state.root.as_ref() else {
                ui.label("Create or open a project to use the project library.");
                ui.weak("Its assets are shared by every scene in that project and available to the Agent.");
                return;
            };
            let root = root.display().to_string();
            ui.add(egui::Label::new(egui::RichText::new(&root).weak()).truncate())
                .on_hover_text(&root);
            let can_mutate = editable && !state.busy && state.catalog.is_some();
            draw_toolbar(ui, state, can_mutate, selected_material, &mut commands);
            if let Some(error) = &state.error {
                ui.add(egui::Label::new(egui::RichText::new(error).color(egui::Color32::LIGHT_RED)).truncate())
                    .on_hover_text(error);
            }
            if let Some(notice) = &state.notice {
                ui.add(egui::Label::new(notice).truncate()).on_hover_text(notice);
            }
            if state.trash_open {
                draw_trash(ui, state, can_mutate, &mut commands);
                return;
            }
            if !editable {
                ui.weak("Return to Edit mode or finish the current operation to use or change assets.");
            }
            let Some(catalog) = state.catalog.clone() else {
                ui.weak(if state.busy { "Reading project library…" } else { "Refresh to read the project library." });
                return;
            };
            state.refresh_cache(&catalog);
            draw_collection_rename(ui, state, can_mutate, &mut commands);
            draw_filters(ui, state);
            state.refresh_cache(&catalog);
            let count = state.cache.as_ref().map_or(0, |cache| cache.filtered.len());
            ui.weak(format!("{count} of {} assets · shared with the Agent", catalog.entries.len()));
            ui.separator();
            let height = ui.available_height().max(140.0);
            if ui.available_width() >= 650.0 {
                ui.columns(2, |columns| {
                    draw_list(&mut columns[0], state, &catalog, height);
                    draw_details(&mut columns[1], state, &catalog, can_mutate, height, &mut commands);
                });
            } else {
                draw_list(ui, state, &catalog, (height * 0.36).clamp(92.0, 180.0));
                ui.separator();
                let detail_height = ui.available_height().max(100.0);
                draw_details(ui, state, &catalog, can_mutate, detail_height, &mut commands);
            }
        });
    #[cfg(test)]
    {
        state.window_rect = shown.map(|shown| shown.response.rect);
    }
    #[cfg(not(test))]
    let _ = shown;
    state.open = open;
    commands
}

fn draw_toolbar(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    can_mutate: bool,
    selected_material: Option<&str>,
    commands: &mut Vec<LibraryCommand>,
) {
    ui.horizontal_wrapped(|ui| {
        ui.add_enabled_ui(can_mutate && !state.has_pending_changes(), |ui| {
            ui.menu_button("Import…", |ui| {
                for (label, kind, color_space) in [
                    ("Model (GLTF / GLB)…", LibraryKind::Model, TextureColorSpace::Srgb),
                    ("3D Gaussian…", LibraryKind::Gaussian, TextureColorSpace::Linear),
                    ("Color texture (sRGB)…", LibraryKind::Texture, TextureColorSpace::Srgb),
                    ("Data texture (linear)…", LibraryKind::Texture, TextureColorSpace::Linear),
                    ("HDR environment…", LibraryKind::Environment, TextureColorSpace::Linear),
                ] {
                    if ui.button(label).clicked() {
                        commands.push(LibraryCommand::Import { kind, color_space });
                        ui.close();
                    }
                }
                ui.separator();
                ui.weak("Data textures: normal, roughness, metallic, masks.");
                ui.weak("Textures are images. Save a scene material to reuse its settings and textures together.");
            });
        });
        if ui.add_enabled(!state.busy, egui::Button::new("Refresh")).clicked() {
            commands.push(LibraryCommand::Refresh);
        }
        if ui.add_enabled(!state.busy, egui::Button::new("Asset trash")).clicked() {
            commands.push(LibraryCommand::ShowTrash);
        }
        if state.collection.is_some() && ui.add_enabled(can_mutate && !state.has_pending_changes(), egui::Button::new("Rename collection...")).clicked() {
            let old = state.collection.clone().expect("selected collection");
            state.collection_rename = Some((old.clone(), old));
        }
        let save = ui.add_enabled(
            can_mutate && !state.has_pending_changes() && selected_material.is_some(),
            egui::Button::new("Save selected material"),
        );
        if save.on_hover_text("Select a scene material or a mesh to save its material and texture dependencies as a reusable project asset.").clicked()
            && let Some(material) = selected_material
        {
            commands.push(LibraryCommand::SaveMaterial { material: material.to_owned() });
        }
        if state.busy {
            ui.spinner();
        }
    });
}

fn draw_collection_rename(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    can_mutate: bool,
    commands: &mut Vec<LibraryCommand>,
) {
    let pending_metadata = state.has_pending_changes();
    let Some((old, new)) = &mut state.collection_rename else {
        return;
    };
    let mut close = false;
    ui.group(|ui| {
        ui.strong("Rename collection");
        ui.add(egui::Label::new(format!("Current: {old}")).truncate())
            .on_hover_text(old.as_str());
        ui.add(egui::TextEdit::singleline(new).desired_width(f32::INFINITY));
        ui.weak("Renames this collection and its subcollections. Files stay in place.");
        ui.horizontal_wrapped(|ui| {
            if ui
                .add_enabled(
                    can_mutate && !pending_metadata && !new.trim().is_empty() && old != new,
                    egui::Button::new("Rename"),
                )
                .clicked()
            {
                commands.push(LibraryCommand::RenameCollection {
                    old: old.clone(),
                    new: new.trim().into(),
                });
                close = true;
            }
            if ui.button("Cancel").clicked() {
                close = true;
            }
        });
    });
    if close {
        state.collection_rename = None;
    }
}

fn draw_trash(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    can_mutate: bool,
    commands: &mut Vec<LibraryCommand>,
) {
    ui.separator();
    ui.horizontal_wrapped(|ui| {
        ui.heading("Asset trash");
        if ui.button("Back to assets").clicked() {
            state.trash_open = false;
        }
    });
    ui.weak("Restore a removed library entry with its original ID and metadata. Payload files stay available for Undo and recovery.");
    if state.trash.is_empty() && !state.busy {
        ui.label("Asset trash is empty.");
    }
    egui::ScrollArea::vertical()
        .id_salt("project_asset_trash")
        .show(ui, |ui| {
            for record in state.trash.iter() {
                ui.group(|ui| {
                    ui.add(
                        egui::Label::new(egui::RichText::new(&record.entry.metadata.name).strong())
                            .truncate(),
                    )
                    .on_hover_text(&record.entry.metadata.name);
                    ui.add(
                        egui::Label::new(format!(
                            "{} · {}",
                            record.entry.kind.label(),
                            record.entry.id
                        ))
                        .truncate(),
                    )
                    .on_hover_text(&record.entry.id);
                    if let Some(root) = &state.root {
                        let path = root.join("assets/library/entries").join(&record.entry.id);
                        ui.add(egui::Label::new(path.display().to_string()).truncate())
                            .on_hover_text(path.display().to_string());
                    }
                    if ui
                        .add_enabled(
                            can_mutate && !state.has_pending_changes(),
                            egui::Button::new("Restore asset"),
                        )
                        .clicked()
                    {
                        commands.push(LibraryCommand::Restore {
                            trash_id: record.trash_id.clone(),
                        });
                    }
                });
            }
        });
}

fn draw_filters(ui: &mut egui::Ui, state: &mut LibraryUiState) {
    ui.horizontal(|ui| {
        // Lay out the trailing button first: its measured width depends on
        // fonts and padding. Guessing it makes the row overflow a little every
        // frame, which egui's resizable Window feeds back into its next width.
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("Clear").clicked() {
                state.search.clear();
            }
            ui.add(
                egui::TextEdit::singleline(&mut state.search)
                    .hint_text("Search name, description or tags")
                    .desired_width(f32::INFINITY),
            );
        });
    });
    draw_category_filters(ui, state);
}

fn draw_category_filters(ui: &mut egui::Ui, state: &mut LibraryUiState) {
    ui.horizontal_wrapped(|ui| {
        egui::ComboBox::from_id_salt("project_library_kind")
            .selected_text(state.kind.map_or("All types", kind_label))
            .width(130.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.kind, None, "All types");
                for kind in [
                    LibraryKind::Model,
                    LibraryKind::Gaussian,
                    LibraryKind::Texture,
                    LibraryKind::Environment,
                    LibraryKind::Material,
                ] {
                    ui.selectable_value(&mut state.kind, Some(kind), kind_label(kind));
                }
            });
        egui::ComboBox::from_id_salt("project_library_collection")
            .selected_text(compact_name(
                state.collection.as_deref().unwrap_or("All collections"),
                22,
            ))
            .width(160.0)
            .show_ui(ui, |ui| {
                ui.selectable_value(&mut state.collection, None, "All collections");
                if let Some(cache) = &state.cache {
                    egui::ScrollArea::vertical()
                        .id_salt("project_library_collection_options")
                        .max_height(220.0)
                        .show_rows(ui, 22.0, cache.collections.len(), |ui, range| {
                            for index in range {
                                let collection = &cache.collections[index];
                                ui.selectable_value(
                                    &mut state.collection,
                                    Some(collection.clone()),
                                    compact_name(collection, 34),
                                )
                                .on_hover_text(collection);
                            }
                        });
                }
            });
    });
}

fn draw_list(ui: &mut egui::Ui, state: &mut LibraryUiState, catalog: &LibraryCatalog, height: f32) {
    let Some(cache) = state.cache.as_ref() else {
        return;
    };
    if cache.filtered.is_empty() {
        ui.weak(if catalog.entries.is_empty() {
            "Import an asset or save a scene material to begin."
        } else {
            "No matching assets. Try another type, collection or search term."
        });
    }
    let mut selected = None;
    egui::ScrollArea::vertical()
        .id_salt("project_library_entries")
        .max_height(height)
        .auto_shrink([false, false])
        .show_rows(ui, 46.0, cache.filtered.len(), |ui, range| {
            for index in range {
                let id = &cache.filtered[index];
                let Some(entry) = catalog.entries.get(id) else {
                    continue;
                };
                #[cfg(test)]
                {
                    state.rendered_rows += 1;
                }
                let (rect, response) = ui.allocate_exact_size(
                    egui::vec2(ui.available_width(), 46.0),
                    egui::Sense::click(),
                );
                #[cfg(test)]
                state.row_rects.push((id.clone(), rect));
                let visuals = ui
                    .style()
                    .interact_selectable(&response, state.selected.as_ref() == Some(id));
                ui.painter().rect(
                    rect,
                    visuals.corner_radius,
                    visuals.bg_fill,
                    visuals.bg_stroke,
                    egui::StrokeKind::Inside,
                );
                // Truncate each line independently. Button::truncate treats a
                // newline as overflow and hides the entire type/dimension line.
                let mut row = ui.new_child(
                    egui::UiBuilder::new()
                        .id_salt(("project_library_row", id))
                        .max_rect(rect.shrink2(egui::vec2(8.0, 5.0)))
                        .layout(egui::Layout::top_down(egui::Align::Min)),
                );
                row.set_clip_rect(rect.intersect(ui.clip_rect()));
                row.spacing_mut().item_spacing.y = 2.0;
                row.add(
                    egui::Label::new(
                        egui::RichText::new(compact_name(&entry.metadata.name, 48))
                            .color(visuals.text_color()),
                    )
                    .selectable(false)
                    .truncate(),
                );
                row.add(
                    egui::Label::new(
                        egui::RichText::new(summary(entry))
                            .small()
                            .color(visuals.text_color().gamma_multiply(0.8)),
                    )
                    .selectable(false)
                    .truncate(),
                );
                let response = response.on_hover_text(format!(
                    "{}\n{}\n{}",
                    entry.metadata.name,
                    summary(entry),
                    entry.metadata.description
                ));
                if response.clicked() {
                    selected = Some(id.clone());
                }
            }
        });
    if let Some(selected) = selected {
        state.select_entry(&selected);
    }
}

fn dimensions(entry: &LibraryEntry) -> Option<String> {
    let [min, max] = entry.facts.bounds?;
    let [x, y, z] = std::array::from_fn(|axis| max[axis] - min[axis]);
    [x, y, z]
        .iter()
        .all(|value| value.is_finite() && *value >= 0.0)
        .then(|| format!("{x:.2} × {y:.2} × {z:.2} m"))
}

fn summary(entry: &LibraryEntry) -> String {
    let mut parts = vec![kind_label(entry.kind).to_owned()];
    if let Some(dimensions) = dimensions(entry) {
        parts.push(dimensions);
    }
    if entry.facts.animations > 0 {
        parts.push(format!("{} animations", entry.facts.animations));
    }
    if entry.kind == LibraryKind::Texture {
        parts.push(
            match entry.color_space {
                TextureColorSpace::Srgb => "Color · sRGB",
                TextureColorSpace::Linear => "Data · linear",
            }
            .to_owned(),
        );
    }
    parts.join(" · ")
}

fn draw_details(
    ui: &mut egui::Ui,
    state: &mut LibraryUiState,
    catalog: &LibraryCatalog,
    can_mutate: bool,
    height: f32,
    commands: &mut Vec<LibraryCommand>,
) {
    let Some(entry) = state
        .selected
        .as_ref()
        .and_then(|id| catalog.entries.get(id))
    else {
        ui.weak("Select an asset to inspect or use it.");
        return;
    };
    egui::ScrollArea::vertical()
        .id_salt("project_library_details")
        .max_height(height)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            if state
                .cache
                .as_ref()
                .is_some_and(|cache| cache.filtered.binary_search(&entry.id).is_err())
            {
                ui.horizontal_wrapped(|ui| {
                    ui.weak("Selection is outside the current filters.");
                    if ui.small_button("Show selected").clicked() {
                        state.search.clear();
                        state.kind = Some(entry.kind);
                        state.collection = None;
                    }
                });
            }
            ui.add(egui::Label::new(egui::RichText::new(&entry.metadata.name).strong()).truncate())
                .on_hover_text(&entry.metadata.name);
            ui.label(summary(entry));
            ui.add(egui::Label::new(format!("ID: {}", compact_name(&entry.id, 30))).truncate())
                .on_hover_text(&entry.id);
            ui.add(
                egui::Label::new(format!("Revision: {}", compact_name(&entry.revision, 20)))
                    .truncate(),
            )
            .on_hover_text(&entry.revision);
            if entry.kind == LibraryKind::Model {
                ui.weak(format!(
                    "{} nodes · {} materials",
                    entry.facts.nodes, entry.facts.materials
                ));
            }
            let use_label = match entry.kind {
                LibraryKind::Model | LibraryKind::Gaussian => "Add to scene",
                LibraryKind::Texture | LibraryKind::Environment | LibraryKind::Material => {
                    "Add to scene assets"
                }
            };
            let response = ui.add_enabled(can_mutate && !state.has_pending_changes(), egui::Button::new(use_label));
            #[cfg(test)]
            {
                state.use_rect = Some(response.rect);
            }
            if response.clicked() {
                commands.push(LibraryCommand::Use {
                    id: entry.id.clone(),
                    revision: entry.revision.clone(),
                });
            }
            if entry.kind == LibraryKind::Material
                && ui.add_enabled(can_mutate && !state.has_pending_changes() && state.apply_target.is_some(),
                    egui::Button::new("Apply to selected mesh")).on_disabled_hover_text("Select a mesh in the scene hierarchy first.").clicked()
                && let Some(node) = &state.apply_target {
                commands.push(LibraryCommand::ApplyToSelected { id: entry.id.clone(), revision: entry.revision.clone(), node: node.clone() });
            }
            match entry.kind {
                LibraryKind::Model | LibraryKind::Gaussian => {
                    ui.weak("Creates an independent instance in the current scene.");
                }
                LibraryKind::Material => {
                    ui.weak("Then apply the material in the selected object's Inspector.");
                }
                LibraryKind::Texture => {
                    ui.weak("Then assign the texture to a material slot in the Inspector.");
                }
                LibraryKind::Environment => {
                    ui.weak("Then choose it in the scene's environment settings.");
                }
            }
            ui.horizontal_wrapped(|ui| {
                if ui.add_enabled(!state.busy, egui::Button::new("Source references")).clicked() {
                    commands.push(LibraryCommand::References { id: entry.id.clone(), revision: entry.revision.clone() });
                }
                if ui.add_enabled(can_mutate && !state.has_pending_changes() && entry.kind != LibraryKind::Material,
                    egui::Button::new("Reimport new version...")).on_hover_text("Keep this asset ID and metadata. Existing references block reimport; earlier payloads stay available.").clicked() {
                    commands.push(LibraryCommand::Reimport { id: entry.id.clone(), revision: entry.revision.clone() });
                }
                let response = ui.add_enabled(can_mutate && !state.has_pending_changes(), egui::Button::new("Move to asset trash..."));
                #[cfg(test)]
                { state.trash_review_rect = Some(response.rect); }
                if response.clicked() {
                    commands.push(LibraryCommand::ReviewTrash { id: entry.id.clone(), revision: entry.revision.clone() });
                }
            });
            if let Some(references) = &state.references
                && references.id == entry.id && references.revision == entry.revision {
                let report = &references.report;
                ui.collapsing(format!("Source dependencies: {}, unchecked: {}", report.usages.len(), report.unknowns.len()), |ui| {
                    ui.weak("Checks file dependencies. Independently copied scene data may no longer reference this source.");
                    if report.is_clear() { ui.weak("No source dependencies found in the current document or checked project scenes."); }
                    for usage in &report.usages {
                        ui.add(egui::Label::new(&usage.location).truncate()).on_hover_text(&usage.location);
                        ui.add(egui::Label::new(format!("Assets: {}", usage.assets.join(", "))).truncate()).on_hover_text(usage.assets.join(", "));
                        ui.add(egui::Label::new(usage.source.display().to_string()).truncate()).on_hover_text(usage.source.display().to_string());
                    }
                    for unknown in &report.unknowns {
                        if let Some(scene) = &unknown.scene {
                            ui.add(egui::Label::new(scene.display().to_string()).truncate()).on_hover_text(scene.display().to_string());
                        }
                        ui.colored_label(egui::Color32::YELLOW, &unknown.detail);
                    }
                });
                if !report.is_clear() { ui.weak("Trash and reimport are blocked while references exist or checks are incomplete."); }
            }
            if state.trash_confirmation.as_ref().is_some_and(|(id, revision)| id == &entry.id && revision == &entry.revision) {
                ui.group(|ui| {
                    ui.strong("Move this asset to trash?");
                    ui.weak("This removes its active library entry. Restore it from Asset trash. Files remain at:");
                    if let Some(root) = &state.root {
                        let path = root.join("assets/library/entries").join(&entry.id);
                        ui.add(egui::Label::new(path.display().to_string()).truncate()).on_hover_text(path.display().to_string());
                    }
                    ui.weak("References are checked again before the change.");
                    ui.horizontal_wrapped(|ui| {
                        let response = ui.add_enabled(can_mutate && !state.has_pending_changes(), egui::Button::new("Confirm move to trash"));
                        #[cfg(test)]
                        { state.trash_confirm_rect = Some(response.rect); }
                        if response.clicked() {
                            commands.push(LibraryCommand::Trash { id: entry.id.clone(), revision: entry.revision.clone() });
                            state.trash_confirmation = None;
                        }
                        if ui.button("Cancel").clicked() { state.trash_confirmation = None; }
                    });
                });
            }
            ui.separator();
            let Some(draft) = state.draft.as_mut() else {
                return;
            };
            let conflict = draft.stale(entry);
            ui.strong("Library metadata");
            ui.weak("Names, collections and tags help you and the Agent find useful assets.");
            ui.add_enabled_ui(can_mutate, |ui| {
                ui.label("Name");
                ui.add(egui::TextEdit::singleline(&mut draft.name).desired_width(f32::INFINITY));
                ui.label("Collection");
                ui.add(
                    egui::TextEdit::singleline(&mut draft.collection)
                        .desired_width(f32::INFINITY)
                        .hint_text("e.g. Architecture / Walls"),
                );
                ui.label("Description");
                ui.add(
                    egui::TextEdit::multiline(&mut draft.description)
                        .desired_width(f32::INFINITY)
                        .desired_rows(3),
                );
                ui.label("Tags (comma separated)");
                ui.add(
                    egui::TextEdit::singleline(&mut draft.tags)
                        .desired_width(f32::INFINITY)
                        .hint_text("interior, wood, furniture"),
                );
            });
            if conflict {
                ui.colored_label(
                    egui::Color32::YELLOW,
                    "This entry changed while you were editing. Reload its metadata before saving.",
                );
            }
            ui.horizontal_wrapped(|ui| {
                let response = ui.add_enabled(
                    can_mutate && draft.changed() && !draft.name.trim().is_empty() && !conflict,
                    egui::Button::new("Save metadata"),
                );
                #[cfg(test)]
                {
                    state.save_rect = Some(response.rect);
                }
                if response.clicked() {
                    commands.push(LibraryCommand::UpdateMetadata {
                        id: draft.id.clone(),
                        revision: draft.revision.clone(),
                        metadata: draft.metadata(),
                    });
                }
                if ui
                    .add_enabled(
                        draft.changed() || conflict,
                        egui::Button::new("Reload metadata"),
                    )
                    .clicked()
                {
                    *draft = MetadataDraft::new(entry);
                }
            });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::library::LibraryFacts;

    fn entry(id: &str, kind: LibraryKind, name: &str) -> LibraryEntry {
        LibraryEntry {
            id: id.into(),
            revision: format!("revision-{id}"),
            kind,
            metadata: AssetMetadata {
                name: name.into(),
                collection: "Furniture / Seating".into(),
                description: "A wooden seat for an interior.".into(),
                tags: vec!["wood".into(), "indoor".into()],
            },
            source: "source/chair.glb".into(),
            color_space: TextureColorSpace::Srgb,
            files: Vec::new(),
            root_asset: None,
            facts: LibraryFacts {
                bounds: Some([[0.0, 0.0, 0.0], [0.5, 1.0, 0.6]]),
                nodes: 4,
                materials: 2,
                animations: 1,
            },
        }
    }

    fn catalog(entries: impl IntoIterator<Item = LibraryEntry>) -> Arc<LibraryCatalog> {
        Arc::new(LibraryCatalog {
            entries: entries
                .into_iter()
                .map(|entry| (entry.id.clone(), entry))
                .collect(),
            ..LibraryCatalog::default()
        })
    }

    fn state(catalog: Arc<LibraryCatalog>) -> LibraryUiState {
        LibraryUiState {
            open: true,
            root: Some(PathBuf::from("project")),
            catalog: Some(catalog),
            ..LibraryUiState::default()
        }
    }

    struct Harness {
        context: egui::Context,
        state: LibraryUiState,
        screen: egui::Rect,
    }

    impl Harness {
        fn new(state: LibraryUiState, width: f32) -> Self {
            let context = egui::Context::default();
            crate::ui::configure_style(&context);
            Self {
                context,
                state,
                screen: egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(width, 900.0)),
            }
        }

        fn frame(&mut self, editable: bool, events: Vec<egui::Event>) -> Vec<LibraryCommand> {
            let before = self.state.clone();
            let mut first = None;
            let _ = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(self.screen),
                    events,
                    ..egui::RawInput::default()
                },
                |_| {
                    let mut next = before.clone();
                    let commands = draw(&self.context, &mut next, editable, Some("scene-material"));
                    if first.is_none() {
                        first = Some((next, commands));
                    }
                },
            );
            let (state, commands) = first.expect("UI layout ran");
            self.state = state;
            commands
        }

        fn settle(&mut self, editable: bool) {
            for _ in 0..3 {
                assert!(self.frame(editable, Vec::new()).is_empty());
            }
        }

        fn click(&mut self, editable: bool, position: egui::Pos2) -> Vec<LibraryCommand> {
            let mut commands = self.frame(editable, vec![egui::Event::PointerMoved(position)]);
            for pressed in [true, false] {
                commands.extend(self.frame(
                    editable,
                    vec![egui::Event::PointerButton {
                        pos: position,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers: egui::Modifiers::NONE,
                    }],
                ));
            }
            commands
        }

        fn resize_width(&mut self, delta: f32) {
            let from = self.state.window_rect.unwrap().right_center();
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
                assert!(self.frame(true, events).is_empty());
            }
            self.settle(true);
        }

        fn assert_stable(&mut self, description: &str) {
            let before = self.state.window_rect.unwrap();
            for frame in 0..120 {
                assert!(self.frame(true, Vec::new()).is_empty());
                let after = self.state.window_rect.unwrap();
                assert!(
                    (after.size() - before.size()).abs().max_elem() <= 1.0,
                    "{description}, idle frame {frame}: {before:?} -> {after:?}"
                );
            }
        }
    }

    #[test]
    fn library_window_stays_still_between_resizes() {
        for width in [480.0, 1440.0] {
            for populated in [false, true] {
                let entries = populated.then(|| entry("chair", LibraryKind::Model, "Chair"));
                let mut harness = Harness::new(state(catalog(entries)), width);
                harness.settle(true);
                let before = harness.state.window_rect.unwrap();
                harness.assert_stable(&format!("screen {width}, populated {populated}"));
                harness.resize_width(-80.0);
                let smaller = harness.state.window_rect.unwrap();
                assert!(
                    smaller.width() < before.width() - 50.0,
                    "window must shrink after dragging its edge: {before:?} -> {smaller:?}"
                );
                harness.assert_stable("after shrinking");
                harness.resize_width(50.0);
                let larger = harness.state.window_rect.unwrap();
                assert!(
                    larger.width() > smaller.width() + 30.0,
                    "window must grow after dragging its edge: {smaller:?} -> {larger:?}"
                );
                harness.assert_stable("after growing");
            }
        }
    }

    #[test]
    fn clicking_either_text_line_selects_the_asset_row() {
        for width in [480.0, 1440.0] {
            let mut harness = Harness::new(
                state(catalog([
                    entry("chair", LibraryKind::Model, "Chair"),
                    entry("wood", LibraryKind::Texture, "Wood color"),
                ])),
                width,
            );
            harness.settle(true);
            assert_eq!(harness.state.selected.as_deref(), Some("chair"));
            for (id, y) in [("wood", 11.0), ("chair", 30.0)] {
                let rect = harness
                    .state
                    .row_rects
                    .iter()
                    .find(|(key, _)| key == id)
                    .unwrap()
                    .1;
                assert!(
                    harness
                        .click(true, rect.min + egui::vec2(16.0, y))
                        .is_empty()
                );
                assert_eq!(harness.state.selected.as_deref(), Some(id));
            }
        }
    }

    #[test]
    fn filtered_placement_uses_stable_revision_and_respects_edit_and_busy_guards() {
        for width in [480.0, 1440.0] {
            for (editable, busy) in [(true, false), (false, false), (true, true)] {
                let catalog = catalog([
                    entry(
                        "chair",
                        LibraryKind::Model,
                        "A very long custom imported chair name",
                    ),
                    entry("texture", LibraryKind::Texture, "Wood texture"),
                ]);
                let before = (*catalog).clone();
                let mut state = state(catalog);
                state.kind = Some(LibraryKind::Model);
                state.search = "WOOD seat".into();
                state.busy = busy;
                let mut harness = Harness::new(state, width);
                harness.settle(editable);
                assert_eq!(
                    harness.state.cache.as_ref().unwrap().filtered.as_ref(),
                    &["chair"]
                );
                let window = harness.state.window_rect.unwrap();
                assert!(harness.screen.contains_rect(window));
                let button = harness.state.use_rect.expect("placement action is visible");
                assert!(harness.screen.contains_rect(button));
                let commands = harness.click(editable, button.center());
                if editable && !busy {
                    assert!(
                        matches!(commands.as_slice(), [LibraryCommand::Use { id, revision }]
                        if id == "chair" && revision == "revision-chair")
                    );
                } else {
                    assert!(commands.is_empty());
                }
                assert_eq!(harness.state.catalog.as_deref(), Some(&before));
            }
        }
    }

    #[test]
    fn virtual_library_and_ui_snapshots_do_not_layout_or_copy_all_ten_thousand_rows() {
        let catalog = catalog(
            (0..10_000)
                .map(|index| entry(&format!("asset-{index:05}"), LibraryKind::Model, "Chair")),
        );
        let mut harness = Harness::new(state(catalog), 1440.0);
        harness.settle(true);
        let cache = harness.state.cache.as_ref().unwrap();
        assert_eq!(cache.filtered.len(), 10_000);
        assert!((1..40).contains(&harness.state.rendered_rows));
        let snapshot = harness.state.clone();
        let snapshot = snapshot.cache.as_ref().unwrap();
        assert!(Arc::ptr_eq(&cache.rows, &snapshot.rows));
        assert!(Arc::ptr_eq(&cache.filtered, &snapshot.filtered));
    }

    #[test]
    fn refresh_preserves_conflicting_draft_and_acknowledges_saved_metadata() {
        let initial = catalog([entry("chair", LibraryKind::Model, "Chair")]);
        let mut state = state(Arc::clone(&initial));
        state.refresh_cache(&initial);
        let draft = state.draft.as_mut().unwrap();
        draft.name = "Custom chair".into();
        draft.tags = "wood, indoor, WOOD, , camera ready".into();
        assert_eq!(draft.metadata().tags, ["wood", "indoor", "camera ready"]);

        let mut remote = (*initial).clone();
        remote.revision += 1;
        let entry = remote.entries.get_mut("chair").unwrap();
        entry.revision = "remote-revision".into();
        entry.metadata.name = "Renamed elsewhere".into();
        let remote = Arc::new(remote);
        state.refresh_cache(&remote);
        let draft = state.draft.as_ref().unwrap();
        assert_eq!(draft.name, "Custom chair");
        assert!(draft.stale(&remote.entries["chair"]));

        let mut saved = (*remote).clone();
        saved.revision += 1;
        let entry = saved.entries.get_mut("chair").unwrap();
        entry.revision = "saved-revision".into();
        entry.metadata = draft.metadata();
        state.refresh_cache(&Arc::new(saved));
        let draft = state.draft.as_ref().unwrap();
        assert!(!draft.changed());
        assert_eq!(draft.revision, "saved-revision");
    }

    #[test]
    fn filters_follow_catalog_refresh_and_project_switch_discards_old_draft() {
        let initial = catalog([
            entry("chair", LibraryKind::Model, "Chair"),
            entry("texture", LibraryKind::Texture, "Wood"),
        ]);
        let mut state = state(Arc::clone(&initial));
        state.refresh_cache(&initial);
        state.collection = Some("Furniture / Seating".into());
        state.search = "INDOOR wood".into();
        state.kind = Some(LibraryKind::Texture);
        state.refresh_cache(&initial);
        assert_eq!(
            state.cache.as_ref().unwrap().filtered.as_ref(),
            &["texture"]
        );

        let mut updated = (*initial).clone();
        updated.revision += 1;
        updated
            .entries
            .get_mut("texture")
            .unwrap()
            .metadata
            .tags
            .clear();
        state.refresh_cache(&Arc::new(updated));
        assert!(state.cache.as_ref().unwrap().filtered.is_empty());

        state.draft.as_mut().unwrap().name = "Unfinished draft".into();
        state.root = Some(PathBuf::from("another-project"));
        state.refresh_cache(&initial);
        assert_eq!(state.collection, None);
        assert_eq!(state.selected.as_deref(), Some("texture"));
        assert_eq!(state.draft.as_ref().unwrap().name, "Wood");
    }

    #[test]
    fn missing_project_has_no_mutation_actions_even_with_a_stale_catalog() {
        let mut state = state(catalog([entry("chair", LibraryKind::Model, "Chair")]));
        state.root = None;
        let mut harness = Harness::new(state, 480.0);
        harness.settle(true);
        assert!(harness.state.use_rect.is_none());
        assert!(harness.state.save_rect.is_none());
    }

    #[test]
    fn metadata_draft_blocks_selection_and_use_but_is_kept_for_apply() {
        let mut harness = Harness::new(
            state(catalog([
                entry("chair", LibraryKind::Model, "Chair"),
                entry("wood", LibraryKind::Texture, "Wood"),
            ])),
            1440.0,
        );
        harness.settle(true);
        harness.state.draft.as_mut().unwrap().name = "Unapplied title".into();
        assert!(!harness.state.select_entry("wood"));
        assert_eq!(harness.state.selected.as_deref(), Some("chair"));
        assert_eq!(
            harness.state.draft.as_ref().unwrap().name,
            "Unapplied title"
        );
        let mut app_state = crate::ui::UiState::default();
        app_state.asset_library = harness.state.clone();
        assert!(app_state.pending_panels().contains(&"Asset metadata"));
        harness.settle(true);
        let button = harness.state.use_rect.unwrap();
        assert!(harness.click(true, button.center()).is_empty());
        assert!(harness.state.has_pending_changes());
        // Refresh and Apply acknowledgment keep the draft until the committed
        // catalog contains exactly the metadata the user submitted.
        let draft = harness.state.draft.as_ref().unwrap().clone();
        let mut acknowledged = (**harness.state.catalog.as_ref().unwrap()).clone();
        acknowledged.revision += 1;
        acknowledged.entries.get_mut("chair").unwrap().metadata = draft.metadata();
        harness.state.refresh_cache(&Arc::new(acknowledged));
        assert!(!harness.state.has_pending_changes());
    }

    #[test]
    fn asset_trash_requires_reference_review_then_explicit_confirmation() {
        let mut harness = Harness::new(
            state(catalog([entry("chair", LibraryKind::Model, "Chair")])),
            1440.0,
        );
        harness.settle(true);
        assert!(harness.state.trash_confirm_rect.is_none());
        let review = harness.state.trash_review_rect.unwrap();
        assert!(matches!(harness.click(true, review.center()).as_slice(),
            [LibraryCommand::ReviewTrash { id, revision }] if id == "chair" && revision == "revision-chair"));
        assert!(harness.state.trash_confirmation.is_none());
        // Simulate the checked, clear report delivered by the background worker.
        harness.state.references = Some(AssetReferenceView {
            id: "chair".into(),
            revision: "revision-chair".into(),
            report: Arc::default(),
        });
        harness.state.trash_confirmation = Some(("chair".into(), "revision-chair".into()));
        harness.settle(true);
        let confirm = harness.state.trash_confirm_rect.unwrap();
        assert!(matches!(harness.click(true, confirm.center()).as_slice(),
            [LibraryCommand::Trash { id, revision }] if id == "chair" && revision == "revision-chair"));
        assert!(harness.state.trash_confirmation.is_none());
    }
}
