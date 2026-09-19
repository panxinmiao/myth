//! Library textures target one applied material slot. Binding is a separate
//! authoring transaction; the picker never discards an Inspector draft.

use std::path::PathBuf;
use std::sync::Arc;

use myth_scene_io::{AssetDocument, MaterialDocument, SceneDocument, TextureColorSpace};

use crate::assets::library::local::LibrarySource;
use crate::assets::library::{LibraryCatalog, LibraryKind};
use crate::authoring::MaterialTextureSlot;
use crate::ui::display_name;

#[derive(Clone, Debug)]
pub enum TexturePickerCommand {
    Refresh,
    Bind {
        material: String,
        slot: MaterialTextureSlot,
        source: LibrarySource,
        id: String,
        revision: String,
        base_revision: u64,
    },
}

#[derive(Clone, Debug)]
struct TextureEntry {
    id: String,
    revision: String,
    name: String,
    collection: String,
    search: String,
    color_space: TextureColorSpace,
}

#[derive(Clone, Debug)]
pub(crate) struct TextureSource {
    pub source: LibrarySource,
    pub name: String,
    root: Option<PathBuf>,
    revision: Option<u64>,
    error: Option<String>,
    entries: Arc<Vec<TextureEntry>>,
}

impl TextureSource {
    pub(crate) fn update(
        previous: Option<Self>,
        source: LibrarySource,
        name: String,
        root: Option<PathBuf>,
        catalog: Result<&LibraryCatalog, String>,
    ) -> Self {
        let mut value = previous.unwrap_or_else(|| Self {
            source,
            name: String::new(),
            root: None,
            revision: None,
            error: None,
            entries: Arc::default(),
        });
        value.name = name;
        match catalog {
            Ok(catalog) => {
                if value.root != root
                    || value.revision != Some(catalog.revision)
                    || value.error.is_some()
                {
                    value.entries = Arc::new(
                        catalog
                            .entries
                            .values()
                            .filter(|entry| entry.kind == LibraryKind::Texture)
                            .map(|entry| TextureEntry {
                                id: entry.id.clone(),
                                revision: entry.revision.clone(),
                                name: entry.metadata.name.clone(),
                                collection: entry.metadata.collection.clone(),
                                search: format!(
                                    "{} {} {} {}",
                                    entry.id,
                                    entry.metadata.name,
                                    entry.metadata.collection,
                                    entry.metadata.tags.join(" ")
                                )
                                .to_lowercase(),
                                color_space: entry.color_space,
                            })
                            .collect(),
                    );
                }
                value.revision = Some(catalog.revision);
                value.error = None;
            }
            Err(error) => {
                value.revision = None;
                value.entries = Arc::default();
                value.error = Some(error);
            }
        }
        value.root = root;
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assets::library::{AssetMetadata, LibraryEntry, LibraryFacts};

    fn entry(id: &str, kind: LibraryKind, color_space: TextureColorSpace) -> LibraryEntry {
        LibraryEntry {
            id: id.into(),
            revision: format!("revision-{id}"),
            kind,
            metadata: AssetMetadata {
                name: format!("Texture {id}"),
                collection: "Surface".into(),
                ..Default::default()
            },
            source: format!("{id}.png"),
            color_space,
            files: Vec::new(),
            root_asset: None,
            facts: LibraryFacts::default(),
            origin: None,
        }
    }

    fn fixture() -> (TexturePickerState, SceneDocument) {
        let mut document = SceneDocument::new();
        document.assets.insert(
            "material".into(),
            AssetDocument::Material(MaterialDocument::physical([1.0; 4], 0.5, 0.0)),
        );
        let entries = [
            entry("linear", LibraryKind::Texture, TextureColorSpace::Linear),
            entry("color", LibraryKind::Texture, TextureColorSpace::Srgb),
            entry("sky", LibraryKind::Environment, TextureColorSpace::Linear),
        ];
        let catalog = LibraryCatalog {
            revision: 1,
            entries: entries
                .into_iter()
                .map(|entry| (entry.id.clone(), entry))
                .collect(),
            ..Default::default()
        };
        let state = TexturePickerState {
            scope: Some("project".into()),
            material: Some("material".into()),
            sources: vec![TextureSource::update(
                None,
                LibrarySource::Project,
                "Project".into(),
                Some("project".into()),
                Ok(&catalog),
            )],
            selected: Some(("linear".into(), "revision-linear".into())),
            ..Default::default()
        };
        (state, document)
    }

    #[test]
    fn selected_texture_keeps_source_revision_and_rejects_stale_or_incompatible_choices() {
        let (mut state, document) = fixture();
        assert_eq!(
            state.sources[0].entries.len(),
            2,
            "environments are not material Texture entries"
        );
        let Some(TexturePickerCommand::Bind {
            id,
            revision,
            source,
            material,
            base_revision,
            ..
        }) = binding_command(&state, &document, "material", 42)
        else {
            panic!("selection must bind")
        };
        assert_eq!(
            (id.as_str(), revision.as_str(), material.as_str()),
            ("linear", "revision-linear", "material")
        );
        assert_eq!(source, LibrarySource::Project);
        assert_eq!(base_revision, 42);
        state.slot = MaterialTextureSlot::NormalMap;
        state.selected = Some(("color".into(), "revision-color".into()));
        assert!(binding_command(&state, &document, "material", 42).is_none());
        state.selected = Some(("linear".into(), "obsolete".into()));
        assert!(binding_command(&state, &document, "material", 42).is_none());
        state.selected = Some(("linear".into(), "revision-linear".into()));
        state.source = LibrarySource::Local("other".into());
        assert!(binding_command(&state, &document, "material", 42).is_none());
    }

    #[test]
    fn relocating_library_rebuilds_rows_even_when_catalog_revision_matches() {
        let (state, _) = fixture();
        let old = state.sources[0].clone();
        let replacement = entry(
            "replacement",
            LibraryKind::Texture,
            TextureColorSpace::Linear,
        );
        let catalog = LibraryCatalog {
            revision: 1,
            entries: [(replacement.id.clone(), replacement)].into(),
            ..Default::default()
        };
        let updated = TextureSource::update(
            Some(old),
            LibrarySource::Project,
            "Moved".into(),
            Some("moved".into()),
            Ok(&catalog),
        );
        assert_eq!(updated.entries.len(), 1);
        assert_eq!(updated.entries[0].id, "replacement");
        let entries = updated.entries.clone();
        let same = TextureSource::update(
            Some(updated),
            LibrarySource::Project,
            "Renamed".into(),
            Some("moved".into()),
            Ok(&catalog),
        );
        assert!(
            Arc::ptr_eq(&entries, &same.entries),
            "idle UI does not clone catalog rows"
        );
    }

    fn text_center(shape: &egui::epaint::Shape, text: &str) -> Option<egui::Pos2> {
        match shape {
            egui::epaint::Shape::Text(value) if value.galley.text() == text => {
                Some(value.pos + value.galley.rect.center().to_vec2())
            }
            egui::epaint::Shape::Vec(shapes) => {
                shapes.iter().find_map(|shape| text_center(shape, text))
            }
            _ => None,
        }
    }

    #[test]
    fn real_ui_binding_requires_applied_draft_and_emits_exact_target_once() {
        let (mut state, document) = fixture();
        let original = document.clone();
        let context = egui::Context::default();
        let mut frame = |pending, events| {
            let mut commands = Vec::new();
            let output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(egui::Rect::from_min_size(
                        egui::Pos2::ZERO,
                        egui::vec2(800.0, 700.0),
                    )),
                    events,
                    ..Default::default()
                },
                |ui| {
                    commands.extend(draw(
                        ui, &mut state, &document, "material", 42, true, pending,
                    ));
                },
            );
            (commands, output)
        };
        for pending in [true, false] {
            let (_, output) = frame(pending, Vec::new());
            let position = output
                .shapes
                .iter()
                .find_map(|shape| text_center(&shape.shape, "Bind texture"))
                .expect("bind button visible");
            assert!(
                frame(pending, vec![egui::Event::PointerMoved(position)])
                    .0
                    .is_empty()
            );
            let mut all = Vec::new();
            for pressed in [true, false] {
                all.extend(
                    frame(
                        pending,
                        vec![egui::Event::PointerButton {
                            pos: position,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        }],
                    )
                    .0,
                );
            }
            if pending {
                assert!(all.is_empty(), "a material draft must never be overwritten");
            } else {
                assert!(
                    matches!(all.as_slice(), [TexturePickerCommand::Bind { material, id, revision, base_revision: 42, .. }]
                    if material == "material" && id == "linear" && revision == "revision-linear")
                );
            }
        }
        assert_eq!(document, original);
    }
}

#[derive(Clone, Debug)]
pub struct TexturePickerState {
    pub(crate) scope: Option<PathBuf>,
    pub(crate) sources: Vec<TextureSource>,
    pub(crate) refresh_after_bind: bool,
    material: Option<String>,
    source: LibrarySource,
    slot: MaterialTextureSlot,
    selected: Option<(String, String)>,
    search: String,
}

impl Default for TexturePickerState {
    fn default() -> Self {
        Self {
            scope: None,
            sources: Vec::new(),
            refresh_after_bind: false,
            material: None,
            source: LibrarySource::Project,
            slot: MaterialTextureSlot::Map,
            selected: None,
            search: String::new(),
        }
    }
}

/// Supported authoring slots, including resolved glTF overrides. A custom
/// codec owns its own binding contract and cannot use this standard picker.
pub(crate) fn material_slots(
    material: &MaterialDocument,
) -> Result<&'static [&'static str], String> {
    match material {
        MaterialDocument::Physical(_) => Ok(&MaterialTextureSlot::NAMES),
        MaterialDocument::Phong(_) => Ok(&["map", "normal_map", "specular_map", "emissive_map"]),
        MaterialDocument::Unlit(_) => Ok(&["map"]),
        MaterialDocument::Gltf {
            overrides: Some(value),
            ..
        } => material_slots(value),
        MaterialDocument::Gltf {
            overrides: None, ..
        } => Err("Reopen the scene to resolve this glTF material before binding textures.".into()),
        MaterialDocument::Custom(_) => {
            Err("Registered custom materials require their own texture binding schema.".into())
        }
    }
}

fn data_slot(slot: MaterialTextureSlot) -> bool {
    !matches!(
        slot,
        MaterialTextureSlot::Map
            | MaterialTextureSlot::EmissiveMap
            | MaterialTextureSlot::SpecularMap
            | MaterialTextureSlot::SheenColorMap
    )
}

fn compatible(entry: &TextureEntry, slot: MaterialTextureSlot) -> bool {
    !data_slot(slot) || entry.color_space == TextureColorSpace::Linear
}

fn binding_command(
    state: &TexturePickerState,
    document: &SceneDocument,
    material: &str,
    base_revision: u64,
) -> Option<TexturePickerCommand> {
    let AssetDocument::Material(value) = document.assets.get(material)? else {
        return None;
    };
    if !material_slots(value).ok()?.contains(&state.slot.name()) || state.scope.is_none() {
        return None;
    }
    let source = state
        .sources
        .iter()
        .find(|source| source.source == state.source)?;
    let (id, revision) = state.selected.as_ref()?;
    let entry = source
        .entries
        .iter()
        .find(|entry| &entry.id == id && &entry.revision == revision)?;
    compatible(entry, state.slot).then(|| TexturePickerCommand::Bind {
        material: material.into(),
        slot: state.slot,
        source: state.source.clone(),
        id: id.clone(),
        revision: revision.clone(),
        base_revision,
    })
}

/// Draw only catalog metadata. The app verifies the exact revision and texture
/// recipe again before loading or changing the scene.
pub fn draw(
    ui: &mut egui::Ui,
    state: &mut TexturePickerState,
    document: &SceneDocument,
    material_id: &str,
    base_revision: u64,
    editable: bool,
    has_pending_changes: bool,
) -> Vec<TexturePickerCommand> {
    let mut commands = Vec::new();
    let Some(AssetDocument::Material(material)) = document.assets.get(material_id) else {
        return commands;
    };
    let slots = match material_slots(material) {
        Ok(slots) => slots,
        Err(reason) => {
            ui.weak(reason);
            return commands;
        }
    };
    if state.material.as_deref() != Some(material_id) {
        state.material = Some(material_id.into());
        state.slot = MaterialTextureSlot::Map;
        state.selected = None;
    }
    if !slots.contains(&state.slot.name()) {
        state.slot = MaterialTextureSlot::Map;
    }
    ui.strong("Bind library texture");
    ui.weak("Binding is a separate Undo step. Apply or Revert the current material draft first.");
    if state.scope.is_none() {
        ui.weak("Open a project to bind project or local library textures.");
    }
    ui.add_enabled_ui(editable && !has_pending_changes && state.scope.is_some(), |ui| {
        egui::ComboBox::from_id_salt("material_library_slot")
            .selected_text(state.slot.name()).show_ui(ui, |ui| {
                for slot in slots {
                    let value = serde_json::from_value(serde_json::Value::String((*slot).into()))
                        .expect("standard slot enum");
                    ui.selectable_value(&mut state.slot, value, *slot);
                }
            });
        let old_source = state.source.clone();
        let label = state.sources.iter().find(|source| source.source == state.source)
            .map_or("Choose library", |source| source.name.as_str());
        egui::ComboBox::from_id_salt("material_texture_source")
            .selected_text(display_name::compact_name(label, 30)).show_ui(ui, |ui| {
                for source in &state.sources {
                    ui.selectable_value(&mut state.source, source.source.clone(),
                        display_name::compact_name(&source.name, 40)).on_hover_text(&source.name);
                }
            });
        if state.source != old_source { state.selected = None; }
        ui.add(egui::TextEdit::singleline(&mut state.search).hint_text("Search library textures"));
        let query = state.search.to_lowercase();
        if let Some(source) = state.sources.iter().find(|source| source.source == state.source) {
            if let Some(error) = &source.error { ui.weak(error); }
            let chosen = state.selected.as_ref().and_then(|(id, revision)| {
                source.entries.iter().find(|entry| &entry.id == id && &entry.revision == revision)
            });
            let label = chosen.map_or("Choose texture", |entry| entry.name.as_str());
            egui::ComboBox::from_id_salt("material_library_texture")
                .selected_text(display_name::compact_name(label, 30))
                .height(220.0).show_ui(ui, |ui| {
                    for entry in source.entries.iter().filter(|entry| query.split_whitespace().all(|term| entry.search.contains(term))) {
                        ui.add_enabled_ui(compatible(entry, state.slot), |ui| {
                            ui.selectable_value(&mut state.selected, Some((entry.id.clone(), entry.revision.clone())),
                                format!("{} · {:?}", display_name::compact_name(&entry.name, 34), entry.color_space))
                                .on_hover_text(format!("{}\n{}\n{}\n{}", entry.name, entry.id, entry.collection, entry.revision));
                        }).response.on_disabled_hover_text("This data slot requires a Linear texture; the shared asset is not reinterpreted.");
                    }
                    if source.entries.is_empty() { ui.weak("No Texture assets in this library."); }
                });
        }
        ui.horizontal_wrapped(|ui| {
            let command = binding_command(state, document, material_id, base_revision);
            if ui.add_enabled(command.is_some(), egui::Button::new("Bind texture")).clicked()
                && let Some(command) = command { commands.push(command); }
            if ui.button("Refresh libraries").clicked() { commands.push(TexturePickerCommand::Refresh); }
        });
        if data_slot(state.slot) { ui.weak("Data maps require Linear encoding. Color maps accept sRGB or Linear."); }
        if matches!(state.source, LibrarySource::Local(_)) {
            ui.weak("Binding copies the pinned local asset into the project library. The reusable copy remains after Undo or a later binding failure.");
        }
    });
    commands
}
