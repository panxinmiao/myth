//! UI state and document commands; no filesystem or runtime execution.

use crate::animation::editor::AnimationUiState;
use crate::animation::keyframes::editor::KeyframeUiState;
use crate::animation::pose::PoseSession;
use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewStatus;
use crate::animation::workbench::WorkbenchCommand;
use crate::animation::workbench::WorkbenchState;
use crate::assets::materials::editor::MaterialUiState;
use crate::assets::materials::library::MaterialAssetsUiState;
use crate::behavior::editor::LogicUiState;
use crate::project::panel::ProjectCommand;
use crate::project::panel::ProjectUiState;
use crate::scene::session::AddKind;
use crate::viewport::camera::CameraAspect;
use crate::viewport::camera::CameraView;
use crate::viewport::interaction::TransformMode;
use crate::viewport::interaction::TransformSpace;
use myth_scene_io::NodeId;
use myth_scene_io::SceneDocument;
use std::path::Path;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DockTab {
    #[default]
    Assets,
    Library,
    Project,
    Materials,
    Terrain,
    Animation,
    Previs,
    Log,
    Agent,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InspectorTab {
    #[default]
    Object,
    Asset,
    Material,
    Logic,
    Keyframes,
    Environment,
    Rendering,
}

#[derive(Clone, Debug, Default)]
pub struct UiState {
    pub terrain: crate::terrain::panel::TerrainUiState,
    pub agent: crate::agent::panel::AgentUiState,
    pub previs: crate::previs::panel::PrevisUiState,
    pub mode: TransformMode,
    pub space: TransformSpace,
    pub(super) hierarchy_search: String,
    /// The explicitly entered group; expanding the hierarchy never changes this.
    pub group_scope: Option<String>,
    pub(super) hierarchy_revealed_scope: Option<String>,
    pub content: crate::assets::browser::BrowserState,
    pub asset_library: crate::assets::library::panel::LibraryUiState,
    pub asset_workspace: crate::assets::workspace::WorkspaceState,
    pub project_manager: crate::project::manager::ProjectManagerState,
    pub dock: DockTab,
    pub inspector: InspectorTab,
    pub selected_asset: Option<String>,
    pub camera_view: CameraView,
    pub camera_aspect: CameraAspect,
    pub editor_camera: crate::viewport::settings::EditorCameraSettings,
    pub renderer: crate::project::renderer_preferences::RendererPreferences,
    pub viewport_preferences: crate::viewport::controls::ViewportPreferences,
    pub camera_status: Option<String>,
    pub runtime_cameras: Option<crate::viewport::camera::CameraUiSnapshot>,
    pub camera_monitor: crate::viewport::monitor::MonitorUiState,
    pub camera_path: crate::viewport::camera_path_ui::CameraPathState,
    pub material_preview: Option<String>,
    pub material_preview_aspect: f32,
    pub material_workbench: crate::assets::materials::workbench::MaterialWorkbenchState,
    pub material_textures: crate::assets::materials::texture_picker::TexturePickerState,
    pub animation_authoring: bool,
    pub animation_sequence: bool,
    pub sequence: crate::animation::sequence_panel::SequenceUiState,
    pub animation_maximized: bool,
    pub(super) animation_layout_generation: u64,
    pub workbench: WorkbenchState,
    pub(super) pending_animation_selection: Option<crate::animation::selection::AnimationSelection>,
    pub pose: Option<PoseSession>,
    pub pose_document: Option<std::sync::Arc<SceneDocument>>,
    pub(super) material_assets: MaterialAssetsUiState,
    pub project: ProjectUiState,
    pub runtime: crate::project::runtime::RuntimeUiState,
    pub behavior_code: crate::behavior::code_editor::BehaviorCodeUiState,
    pub(super) animation: AnimationUiState,
    pub(super) material: MaterialUiState,
    pub(super) logic: LogicUiState,
    pub(super) keyframes: KeyframeUiState,
    pub(super) events: Vec<String>,
    pub(super) last_error: Option<String>,
}

impl UiState {
    pub fn set_behavior_catalog(
        &mut self,
        catalog: myth_scene_io::BehaviorCatalog,
    ) -> myth_scene_io::Result<()> {
        self.logic.set_catalog(catalog)
    }
    pub fn reset_behavior_catalog(&mut self) {
        self.logic.reset_catalog();
    }
    pub fn inspect_behavior(&mut self, id: &str) {
        self.logic.select_behavior(id);
        self.inspector = InspectorTab::Logic;
    }
    #[must_use]
    pub fn behavior_catalog(&self) -> &myth_scene_io::BehaviorCatalog {
        self.logic.catalog()
    }
    #[must_use]
    pub fn pending_panels(&self) -> Vec<&'static str> {
        let mut panels = Vec::new();
        if self.terrain.pending {
            panels.push("Terrain");
        }
        if self.asset_library.has_pending_changes() {
            panels.push("Asset metadata");
        }
        if self.material.has_pending_changes() {
            panels.push("Material / Texture");
        }
        if self.animation.has_pending_changes() {
            panels.push("Animation");
        }
        if self.sequence.has_pending_changes() {
            panels.push("Sequence");
        }
        if self.logic.has_pending_changes() {
            panels.push("SceneLogic");
        }
        if self.keyframes.has_pending_changes() {
            panels.push("Keyframes");
        }
        if self.previs.has_pending_changes() {
            panels.push("Previs");
        }
        panels
    }
    pub fn record_event(&mut self, message: impl Into<String>) {
        if self.events.len() == 128 {
            self.events.remove(0);
        }
        self.events.push(message.into());
    }

    pub fn observe_error(&mut self, error: Option<&str>) {
        if self.last_error.as_deref() != error {
            self.last_error = error.map(str::to_owned);
            if let Some(error) = error {
                self.record_event(format!("Error: {error}"));
            }
        }
    }

    pub fn inspect_node(&mut self) {
        self.selected_asset = None;
        self.inspector = InspectorTab::Object;
    }

    pub fn reconcile(&mut self, document: &SceneDocument) {
        if self.group_scope.as_deref().is_some_and(|id| {
            !crate::scene::node_policy::PolicyIndex::new(document)
                .is_ok_and(|policy| policy.flags(id).select_as_unit)
        }) {
            self.group_scope = None;
        }
        self.material.reconcile(document);
        self.animation.reconcile(document);
        self.logic.reconcile(document);
        self.keyframes.reconcile(document);
        self.previs.reconcile(document);
        self.sequence.reconcile(document);
        if self
            .selected_asset
            .as_ref()
            .is_some_and(|id| !document.assets.contains_key(id))
        {
            self.selected_asset = None;
        }
    }
}

#[derive(Clone, Copy)]
// Independent read-only status flags drive different UI controls.
#[allow(clippy::struct_excessive_bools)]
pub struct UiInput<'a> {
    pub document: &'a SceneDocument,
    pub selection: Option<&'a str>,
    pub path: Option<&'a Path>,
    pub dirty: bool,
    pub busy: bool,
    pub playing: bool,
    pub can_undo: bool,
    pub can_redo: bool,
    pub error: Option<&'a str>,
    pub preview: Option<&'a PreviewStatus>,
}

#[derive(Debug)]
pub enum UiAction {
    Terrain(crate::terrain::panel::TerrainCommand),
    Agent(crate::agent::panel::AgentCommand),
    Previs(crate::previs::panel::PrevisAction),
    Content(crate::assets::browser::Command),
    AssetLibrary(crate::assets::library::panel::LibraryCommand),
    Character(crate::assets::characters::CharacterCommand),
    ProjectManager(crate::project::manager::ManagerCommand),
    ImportGaussian(crate::assets::gaussian::import::GaussianImportFormat),
    AddOrbit(String),
    InspectBehavior(String),
    BehaviorCode(crate::behavior::code_editor::BehaviorCodeCommand),
    Runtime(crate::project::runtime::RuntimeCommand),
    NewShowcase(crate::demo_support::scenes::ShowcasePreset),
    ImportLut,
    ImportEnvironment(crate::ui::render_settings::EnvironmentImportTarget),
    ChooseEnvironment(crate::ui::render_settings::EnvironmentImportTarget),
    LocateLibraryAsset(String),
    Workbench(WorkbenchCommand),
    Sequence(crate::animation::sequence_panel::SequenceCommand),
    EditPose {
        node: String,
        transform: myth_scene_io::TransformDocument,
    },
    Project(ProjectCommand),
    New,
    NewEmpty,
    Open,
    Save,
    SaveAs,
    ImportGltf,
    ImportTexture {
        hdr: bool,
        environment: bool,
    },
    Preview(PreviewCommand),
    PreviewMaterial(String),
    MaterialTexture(crate::assets::materials::texture_picker::TexturePickerCommand),
    CloseMaterialPreview,
    AlignCameraToView(String),
    Add(AddKind),
    Select(Option<NodeId>),
    SetSelectAsUnit {
        node: String,
        enabled: bool,
    },
    SetNodeLocked {
        node: String,
        locked: bool,
    },
    EnterGroup(String),
    ExitGroup,
    ReplaceDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    /// A deliberate panel Apply or structural command, never a drag gesture.
    ApplyDocument {
        label: String,
        document: Box<SceneDocument>,
    },
    Delete,
    Duplicate,
    Undo,
    Redo,
    FrameSelected,
    PlayStop,
    ClearError,
}

#[allow(clippy::struct_excessive_bools)]
pub struct UiOutput {
    pub actions: Vec<UiAction>,
    /// Logical points, in the same coordinate system as egui pointer positions.
    pub viewport: egui::Rect,
    pub viewport_hovered: bool,
    /// This response owns hover or an ongoing drag, including outside its rect.
    /// Foreground popups block hover and therefore cannot click through to the scene.
    pub viewport_interacting: bool,
    pub viewport_clicked: bool,
    pub pointer_position: Option<egui::Pos2>,
    /// Helps the caller coalesce a text edit or drag into one undo transaction.
    pub inspector_editing: bool,
}
