//! Headless layout and interaction checks for the asset workspace. These frames
//! use real egui input but create no GPU device and execute no import commands.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use egui::{Event, Modifiers, PointerButton, Pos2, Rect};
use myth_editor::assets::workspace::{self, AssetSelection, BuiltinPage, WorkspaceState};
use myth_editor::previs::proxies::{ProxyCategory, ProxyKind};
use myth_editor::project::assets::{ProjectAsset, ProjectAssetKind, ProjectIndex};
use myth_editor::project::config::RecentProject;
use myth_editor::project::manager::{self, ProjectManagerState, ProjectTemplate};

#[derive(Clone, Copy)]
enum View {
    Builtin,
    Files,
    Project,
}

struct Harness {
    context: egui::Context,
    state: WorkspaceState,
    library: myth_editor::assets::library::panel::LibraryUiState,
    index: ProjectIndex,
    screen: Rect,
    rect: Rect,
    shapes: Vec<egui::epaint::ClippedShape>,
    frame: u32,
    view: View,
}

impl Harness {
    fn new(width: f32, view: View) -> Self {
        let context = egui::Context::default();
        myth_editor::ui::configure_style(&context);
        let root = std::env::temp_dir().join("myth-ui-source-fixture");
        Self {
            context,
            state: WorkspaceState::default(),
            library: myth_editor::assets::library::panel::LibraryUiState::default(),
            index: ProjectIndex {
                root,
                assets: Vec::new(),
                visited: 0,
                skipped_links: 0,
                truncated: false,
                errors: Vec::new(),
            },
            screen: Rect::from_min_size(Pos2::ZERO, egui::vec2(width, 900.0)),
            rect: Rect::NOTHING,
            shapes: Vec::new(),
            frame: 0,
            view,
        }
    }

    fn add_file(&mut self, relative: &str, kind: ProjectAssetKind) {
        self.index.assets.push(ProjectAsset {
            path: self.index.root.join(relative),
            relative_path: relative.into(),
            kind,
            bytes: 1234,
        });
    }

    fn frame(&mut self, events: Vec<Event>) -> (bool, Option<PathBuf>) {
        let before = self.state.clone();
        let library_before = self.library.clone();
        let mut first = None;
        let rendered = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(self.screen),
                time: Some(f64::from(self.frame) / 60.0),
                focused: true,
                events,
                ..Default::default()
            },
            |_| {
                let mut state = before.clone();
                let mut library = library_before.clone();
                // The production UI resets these requests once per input frame.
                state.visible_assets.clear();
                let mut changed = false;
                let mut open = None;
                let maximum = self.screen.size() * 0.92;
                let shown = egui::Window::new("Asset workspace test")
                    .id(egui::Id::new("asset_workspace_test"))
                    .default_size(egui::vec2(760.0, 560.0).min(maximum))
                    .default_pos(egui::pos2(12.0, 12.0))
                    .min_size(egui::vec2(200.0, 240.0))
                    .max_size(maximum)
                    .constrain_to(self.screen.shrink(4.0))
                    .show(&self.context, |ui| match self.view {
                        View::Builtin => {
                            changed = workspace::draw_builtin(ui, &mut state);
                        }
                        View::Files => {
                            open = workspace::draw_files(ui, &mut state, Some(&self.index));
                        }
                        View::Project => {
                            assert!(
                                myth_editor::assets::library::panel::draw_browser(
                                    ui,
                                    &mut library,
                                    &mut state,
                                    true,
                                    None
                                )
                                .is_empty()
                            );
                        }
                    })
                    .unwrap();
                if first.is_none() {
                    first = Some((state, library, shown.response.rect, changed, open));
                }
            },
        );
        let (state, library, rect, changed, open) = first.unwrap();
        self.state = state;
        self.library = library;
        self.rect = rect;
        self.shapes = rendered.shapes;
        self.frame += 1;
        (changed, open)
    }

    fn warm(&mut self) {
        for _ in 0..4 {
            assert_eq!(self.frame(Vec::new()), (false, None));
        }
    }

    fn assert_stable(&mut self) {
        let before = self.rect;
        for frame in 0..40 {
            assert_eq!(self.frame(Vec::new()), (false, None));
            assert!(
                (self.rect.size() - before.size()).abs().max_elem() <= 1.0,
                "idle frame {frame} changed the window: {before:?} -> {:?}",
                self.rect
            );
            assert!(
                self.screen.expand(1.0).contains_rect(self.rect),
                "window extends outside the screen: {:?}",
                self.rect
            );
        }
    }

    fn text_position(&self, needle: &str) -> Pos2 {
        let positions: Vec<_> = self
            .shapes
            .iter()
            .filter_map(|shape| {
                text_rect(&shape.shape, needle)
                    .filter(|rect| shape.clip_rect.contains(rect.center()))
                    .map(|rect| rect.center())
            })
            .collect();
        assert_eq!(
            positions.len(),
            1,
            "expected one visible '{needle}', got {positions:?}"
        );
        positions[0]
    }

    fn has_text(&self, needle: &str) -> bool {
        self.shapes.iter().any(|shape| {
            text_rect(&shape.shape, needle)
                .is_some_and(|rect| shape.clip_rect.contains(rect.center()))
        })
    }

    fn click(&mut self, text: &str) -> (bool, Option<PathBuf>) {
        let position = self.text_position(text);
        let (first, first_open) =
            self.frame(vec![Event::PointerMoved(position), pointer(position, true)]);
        let (second, second_open) = self.frame(vec![pointer(position, false)]);
        (first || second, first_open.or(second_open))
    }

    fn resize_width(&mut self, delta: f32) {
        let from = self.rect.right_center();
        let to = from + egui::vec2(delta, 0.0);
        for events in [
            vec![Event::PointerMoved(from)],
            vec![pointer(from, true)],
            vec![Event::PointerMoved(to)],
            vec![pointer(to, false)],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        ] {
            self.frame(events);
        }
    }
}

fn pointer(pos: Pos2, pressed: bool) -> Event {
    Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn text_rect(shape: &egui::Shape, needle: &str) -> Option<Rect> {
    match shape {
        egui::Shape::Text(text) if text.galley.text() == needle => {
            Some(Rect::from_min_size(text.pos, text.galley.size()))
        }
        egui::Shape::Vec(shapes) => shapes.iter().find_map(|shape| text_rect(shape, needle)),
        _ => None,
    }
}

#[test]
fn builtin_browser_keeps_narrow_and_wide_windows_stable_before_and_after_resize() {
    for width in [320.0, 480.0, 1440.0] {
        for tiles in [false, true] {
            for populated in [false, true] {
                let mut harness = Harness::new(width, View::Builtin);
                harness.state.tiles = tiles;
                if !populated {
                    harness.state.search = "no-such-built-in-asset".into();
                }
                harness.warm();
                harness.assert_stable();
                let before = harness.rect;
                harness.resize_width(-50.0);
                assert!(
                    harness.rect.width() < before.width() - 25.0,
                    "browser should allow shrinking: {before:?} -> {:?}",
                    harness.rect
                );
                harness.assert_stable();
            }
        }
    }
}

#[test]
fn project_asset_browser_keeps_empty_and_long_catalogs_stable_on_small_screens() {
    use myth_editor::assets::library::{
        AssetMetadata, LibraryCatalog, LibraryEntry, LibraryFacts, LibraryKind,
    };

    for width in [320.0, 480.0, 1440.0] {
        for tiles in [false, true] {
            for populated in [false, true] {
                let mut harness = Harness::new(width, View::Project);
                harness.state.tiles = tiles;
                harness.library.root = Some(harness.index.root.clone());
                let mut catalog = LibraryCatalog::default();
                if populated {
                    for number in 0..40 {
                        let id = format!("asset-{number:03}");
                        catalog.entries.insert(
                            id.clone(),
                            LibraryEntry {
                                id,
                                revision: format!("revision-{number}"),
                                kind: LibraryKind::Model,
                                metadata: AssetMetadata {
                                    name: format!(
                                        "{number} {}",
                                        "An exceptionally long model name ".repeat(12)
                                    ),
                                    collection: format!(
                                        "Collection {number} / {}",
                                        "Long folder label ".repeat(8)
                                    ),
                                    description: "A searchable detailed description".into(),
                                    tags: vec!["long".into()],
                                },
                                source: "source/model.glb".into(),
                                color_space: myth_scene_io::TextureColorSpace::Srgb,
                                files: Vec::new(),
                                root_asset: None,
                                facts: LibraryFacts::default(),
                                origin: None,
                            },
                        );
                    }
                }
                harness.library.catalog = Some(Arc::new(catalog));
                harness.warm();
                harness.assert_stable();
                harness.resize_width(-40.0);
                harness.assert_stable();
                if populated {
                    assert!(!harness.state.visible_assets.is_empty());
                    assert!(
                        harness
                            .state
                            .visible_assets
                            .iter()
                            .all(|selection| matches!(selection, AssetSelection::Project { .. }))
                    );
                }
            }
        }
    }
}

#[test]
fn builtin_search_and_category_select_only_a_recipe_without_creating_scene_content() {
    let mut harness = Harness::new(480.0, View::Builtin);
    harness.state.search = "doorway".into();
    harness.state.builtin_category = Some(ProxyCategory::Architecture);
    harness.warm();
    assert_eq!(
        harness.state.visible_assets,
        [AssetSelection::Builtin(ProxyKind::Doorway)]
    );
    assert_eq!(harness.click("Doorway"), (true, None));
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::Builtin(ProxyKind::Doorway))
    );
    harness.state.builtin_category = Some(ProxyCategory::People);
    harness.warm();
    assert!(harness.state.visible_assets.is_empty());
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::Builtin(ProxyKind::Doorway)),
        "filtering must not silently replace the Inspector selection"
    );
}

#[test]
fn character_and_motion_browsers_stay_bounded_without_loading_motion_thumbnails() {
    for width in [320.0, 480.0, 1440.0] {
        for page in [BuiltinPage::Characters, BuiltinPage::Motions] {
            for tiles in [false, true] {
                let mut harness = Harness::new(width, View::Builtin);
                harness.state.builtin_page = page;
                harness.state.tiles = tiles;
                harness.warm();
                harness.assert_stable();
                harness.resize_width(-40.0);
                harness.assert_stable();
                if page == BuiltinPage::Motions {
                    assert!(
                        harness.state.visible_assets.is_empty(),
                        "scrolling motions must not instantiate characters for thumbnails"
                    );
                } else {
                    assert!(
                        harness
                            .state
                            .visible_assets
                            .iter()
                            .all(|selection| { matches!(selection, AssetSelection::Character(_)) })
                    );
                }
                harness.state.search = "no-such-built-in-asset".into();
                harness.warm();
                harness.assert_stable();
            }
        }
    }
}

#[test]
fn catalog_selection_preserves_identity_filters_variants_and_requests_only_audition() {
    use myth_editor::assets::characters;
    let catalog = characters::catalog();
    let character = catalog.characters.first().expect("character catalog");
    let motion = catalog
        .motions
        .iter()
        .find(|motion| !motion.root_motion && motion.duration_seconds > 1.0)
        .expect("in-place motion");
    let mut harness = Harness::new(700.0, View::Builtin);
    harness.state.builtin_page = BuiltinPage::Characters;
    harness.state.search.clone_from(&character.id);
    harness.warm();
    assert_eq!(
        harness.state.visible_assets,
        [AssetSelection::Character(character.id.clone())]
    );
    let label = myth_editor::ui::display_name::compact_name(&character.name, 22);
    assert_eq!(harness.click(&label), (true, None));
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::Character(character.id.clone()))
    );

    harness.state.builtin_page = BuiltinPage::Motions;
    harness.state.search.clone_from(&motion.id);
    harness.state.motion_category = Some(motion.category.clone());
    harness.state.preview.playing = false;
    harness.warm();
    let label = myth_editor::ui::display_name::compact_name(&motion.name, 22);
    assert_eq!(harness.click(&label), (true, None));
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::Motion(motion.id.clone()))
    );
    assert!(harness.state.preview.playing && harness.state.preview.restart);
    assert!(harness.state.visible_assets.is_empty());
    harness.state.motion_root_motion = Some(true);
    harness.warm();
    assert!(harness.state.visible_assets.is_empty());
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::Motion(motion.id.clone())),
        "filter changes must not replace the audition or scene selection"
    );
}

#[test]
fn source_browser_has_real_grid_and_list_and_hides_managed_payloads_by_default() {
    for tiles in [false, true] {
        let mut harness = Harness::new(480.0, View::Files);
        harness.state.tiles = tiles;
        harness.add_file("chair.glb", ProjectAssetKind::Model);
        harness.add_file(
            "assets/library/entries/id/source/chair.glb",
            ProjectAssetKind::Model,
        );
        harness.add_file(
            "scenes/main.mythscene.assets/part.myth-geometry",
            ProjectAssetKind::NativeGeometry,
        );
        // Searching reveals all matching descendants without folder traversal.
        harness.state.search = "chair".into();
        harness.warm();
        let expected = AssetSelection::File(harness.index.root.join("chair.glb"));
        assert_eq!(
            harness.state.visible_assets,
            std::slice::from_ref(&expected)
        );
        assert_eq!(harness.click("chair.glb"), (false, None));
        assert_eq!(harness.state.selected, Some(expected));
        assert!(
            harness.has_text("Model"),
            "both views include the type as a separate card line"
        );
        harness.state.show_support_files = true;
        harness.warm();
        assert_eq!(harness.state.visible_assets.len(), 2);
        assert!(
            harness
                .state
                .visible_assets
                .iter()
                .all(|selection| matches!(selection, AssetSelection::File(_))),
            "source files must never impersonate registered project assets"
        );
    }
}

#[test]
fn long_source_folders_and_breadcrumbs_cannot_grow_the_browser() {
    for width in [320.0, 480.0, 1440.0] {
        for tiles in [false, true] {
            let mut harness = Harness::new(width, View::Files);
            harness.state.tiles = tiles;
            let folder = "very-long-directory-name-".repeat(14);
            let filename = format!("{}.glb", "long-model-name-".repeat(16));
            harness.add_file(&format!("{folder}/{filename}"), ProjectAssetKind::Model);
            harness.warm();
            harness.assert_stable();
            harness.state.folder = folder.into();
            harness.warm();
            harness.assert_stable();
            assert_eq!(harness.state.visible_assets.len(), 1);
        }
    }
}

#[test]
fn source_scene_double_click_emits_open_while_single_selection_does_not() {
    let mut harness = Harness::new(480.0, View::Files);
    harness.add_file("main.mythscene", ProjectAssetKind::Scene);
    harness.warm();
    assert_eq!(harness.click("main.mythscene"), (false, None));
    let expected = harness.index.root.join("main.mythscene");
    assert_eq!(
        harness.state.selected,
        Some(AssetSelection::File(expected.clone()))
    );
    assert_eq!(harness.click("main.mythscene"), (false, Some(expected)));
}

#[test]
fn project_manager_fits_small_screens_and_long_creation_or_recent_project_names() {
    for width in [480.0, 1440.0] {
        for creation in [false, true] {
            let context = egui::Context::default();
            myth_editor::ui::configure_style(&context);
            let screen = Rect::from_min_size(Pos2::ZERO, egui::vec2(width, 720.0));
            let mut state = ProjectManagerState {
                open: true,
                ..Default::default()
            };
            if creation {
                state.begin_creation(&std::env::temp_dir(), ProjectTemplate::Basic3D);
                let draft = state.draft.as_mut().unwrap();
                draft.name = "Long project display name ".repeat(7);
                draft.directory_name = "long-project-folder-".repeat(9);
                draft.parent = std::env::temp_dir()
                    .join("long-parent-directory".repeat(30))
                    .display()
                    .to_string();
            } else {
                state.recent.push(RecentProject {
                    name: "Long recent project name ".repeat(15),
                    path: std::env::temp_dir().join("long-unavailable-project-path".repeat(25)),
                    last_opened: 1,
                });
            }
            let mut settled = None;
            for frame in 0..44 {
                let before = state.clone();
                let mut first = None;
                let _ = context.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        time: Some(f64::from(frame) / 60.0),
                        ..Default::default()
                    },
                    |_| {
                        let mut candidate = before.clone();
                        assert!(
                            manager::draw_manager(&context, &mut candidate, None, true).is_none()
                        );
                        if first.is_none() {
                            first = Some(candidate);
                        }
                    },
                );
                state = first.unwrap();
                let rect = context
                    .memory(|memory| memory.area_rect(egui::Id::new("project_manager")))
                    .unwrap();
                if frame == 4 {
                    settled = Some(rect);
                }
                if let Some(settled) = settled {
                    assert!(
                        screen.expand(1.0).contains_rect(rect),
                        "manager outside {screen:?}: {rect:?}"
                    );
                    assert!(
                        (rect.size() - settled.size()).abs().max_elem() <= 1.0,
                        "manager grew while idle at frame {frame}: {settled:?} -> {rect:?}"
                    );
                }
            }
        }
    }
    assert!(
        !ProjectManagerState::default().open,
        "project manager is opened explicitly"
    );
    assert!(workspace::is_support_file(Path::new(
        "assets/library/entries/id/versions/revision/source.glb"
    )));
}

#[expect(
    clippy::float_cmp,
    reason = "Displaying a preview without wheel input must preserve the exact zero zoom command."
)]
#[test]
fn square_render_outputs_keep_their_aspect_in_wide_cards_and_inspectors() {
    fn collect(shape: &egui::Shape, texture: egui::TextureId, result: &mut Vec<Rect>) {
        match shape {
            egui::Shape::Mesh(mesh) if mesh.texture_id == texture => {
                result.push(mesh.calc_bounds());
            }
            egui::Shape::Vec(shapes) => {
                for shape in shapes {
                    collect(shape, texture, result);
                }
            }
            _ => (),
        }
    }

    let context = egui::Context::default();
    myth_editor::ui::configure_style(&context);
    let texture = egui::TextureId::User(1234);
    let mut preview = workspace::PreviewState {
        texture: Some(texture),
        ..Default::default()
    };
    let mut last = None;
    for _ in 0..3 {
        last = Some(context.run_ui(
            egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(900.0, 900.0))),
                ..Default::default()
            },
            |root| {
                egui::CentralPanel::default().show_inside(root, |ui| {
                    workspace::asset_card(
                        ui,
                        260.0,
                        true,
                        "Preview model",
                        "Model",
                        true,
                        Some(texture),
                    );
                    ui.allocate_ui(egui::vec2(420.0, 480.0), |ui| {
                        workspace::preview_widget(ui, &mut preview);
                    });
                });
            },
        ));
    }

    let mut images = Vec::new();
    for shape in last.unwrap().shapes {
        collect(&shape.shape, texture, &mut images);
    }
    assert_eq!(
        images.len(),
        2,
        "expected a thumbnail and an Inspector image"
    );
    for image in &images {
        assert!(
            (image.width() - image.height()).abs() < 0.01,
            "square GPU output must not be stretched by its display area: {image:?}"
        );
    }
    assert!(images[0].width() <= 58.0);
    assert!(images[1].width() <= 300.0);
    assert!(preview.requested);
    assert_eq!(preview.orbit_delta, egui::Vec2::ZERO);
    assert_eq!(preview.zoom, 0.0);
}
