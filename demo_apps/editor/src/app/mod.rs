//! Native frontend state shared by lifecycle, editing, project and file operations.

mod agent;
mod agent_connections;
mod asset_library;
mod asset_preview;
mod background;
mod camera_monitor;
mod characters;
mod editing;
mod files;
mod lifecycle;
mod material_textures;
mod previs;
mod project;
mod sequence;
pub mod smoke;
mod terrain;

#[cfg(test)]
mod tests;

use crate::animation::pose::PoseSession;
use crate::animation::preview::PreviewCommand;
use crate::animation::preview::PreviewController;
use crate::assets::reimport;
use crate::project::assets::ProjectIndex;
use crate::project::assets::SceneDependency;
use crate::project::config::ProjectConfig;
use crate::project::source_watch::MetadataSnapshot;
use crate::project::source_watch::SourceChange;
use crate::project::workspace::WorkspaceInstall;
use crate::scene::recovery;
use crate::scene::recovery::RecoverySnapshot;
use crate::scene::session::EditorSession;
use crate::ui::UiState;
use crate::viewport::controller::Viewport;
use myth::prelude::Scene;
use myth::resources::Input;
use myth::scene_io::LoadedScene;
use myth::scene_io::Result as IoResult;
use myth_egui::UiPass;
use myth_project::ProjectSession;
use myth_project::SceneId;
use std::path::PathBuf;
use std::time::Instant;
use tokio::task::JoinHandle;

#[derive(Clone)]
enum Intent {
    NewProject(Option<crate::demo_support::scenes::ShowcaseProject>),
    CreateProject(crate::project::manager::CreateProjectRequest),
    OpenProject(Option<PathBuf>),
    CloseProject,
    ProjectScene(SceneId),
    NewProjectScene,
    NewEmptyProjectScene,
    AddProjectScene,
    New,
    NewEmpty,
    Showcase(crate::demo_support::scenes::ShowcasePreset),
    Open(Option<PathBuf>),
    Restore(Box<RecoverySnapshot>),
    Exit,
}

impl Intent {
    fn leaves_project(&self) -> bool {
        matches!(
            self,
            Self::CreateProject(_) | Self::OpenProject(_) | Self::CloseProject | Self::Exit
        )
    }
    fn replaces_scene(&self) -> bool {
        !matches!(self, Self::CloseProject | Self::NewProject(_))
    }
}

enum TaskResult {
    TerrainLoaded(Box<myth_terrain::edit::TerrainEditSession>),
    TerrainPrepared(Box<crate::terrain::workflow::PreparedTerrain>),
    LocalLibraries(crate::assets::library::local::LocalLibraries),
    LibraryImported {
        root: PathBuf,
        catalog: Box<crate::assets::library::LibraryCatalog>,
        source: crate::assets::library::local::LibrarySource,
        id: String,
        notice: String,
    },
    AgentLibraryApply {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        label: String,
        proposal_id: String,
    },
    LibraryReferences {
        root: PathBuf,
        id: String,
        revision: String,
        report: crate::assets::library::lifecycle::ReferenceReport,
        confirm_trash: bool,
    },
    LibraryTrash {
        root: PathBuf,
        records: Vec<crate::assets::library::lifecycle::TrashRecord>,
    },
    Library {
        root: PathBuf,
        catalog: Box<crate::assets::library::LibraryCatalog>,
        notice: String,
    },
    LibraryUse {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        asset: crate::assets::library::usage::ImportedAsset,
    },
    Workspace {
        install: Box<WorkspaceInstall>,
        saved: bool,
    },
    ProjectSaved {
        project: Box<ProjectSession>,
        removed: Option<SceneId>,
    },
    ProjectClosed,
    ProjectParent(PathBuf),
    Cancelled,
    Exit(Option<String>),
    Notice(String),
    ProjectRoot {
        root: PathBuf,
        config: ProjectConfig,
        warning: Option<String>,
    },
    CleanupReview(Box<recovery::CleanupPlan>),
    CleanupComplete(recovery::CleanupReport),
    ReimportReview {
        plan: Box<reimport::ReimportPlan>,
        loaded: Option<Box<LoadedScene>>,
    },
    Reload(Box<LoadedScene>),
    Install {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        saved: bool,
    },
    Preview {
        loaded: Box<LoadedScene>,
        controller: PreviewController,
    },
    MaterialPreview {
        id: String,
        loaded: Box<LoadedScene>,
    },
    Pose(Box<PoseEditing>),
    AnimationInstall {
        session: Box<EditorSession>,
        loaded: Box<LoadedScene>,
        pose: Option<Box<PoseEditing>>,
    },
}

struct PoseEditing {
    loaded: LoadedScene,
    session: PoseSession,
}

enum DeferredPreview {
    Scene(Option<PreviewCommand>),
    Pose(Box<PoseSession>),
}

struct ProjectScan {
    index: ProjectIndex,
    dependencies: Vec<SceneDependency>,
    recoveries: Vec<RecoverySnapshot>,
    notice: Option<String>,
    imports: Vec<reimport::ImportSummary>,
    source_metadata: MetadataSnapshot,
}

enum Review {
    Cleanup(Box<recovery::CleanupPlan>),
    Reimport {
        plan: Box<reimport::ReimportPlan>,
        loaded: Option<Box<LoadedScene>>,
    },
}

#[derive(Clone, Copy)]
enum UnsavedChoice {
    Save,
    Discard,
    Cancel,
}

#[allow(
    clippy::struct_excessive_bools,
    reason = "Refresh flags, editing and exit are independent states"
)]
pub struct EditorApp {
    terrain: terrain::TerrainWorkspace,
    previs: previs::PrevisWorkspace,
    agent: agent::AgentWorkspace,
    agent_preview: Option<LoadedScene>,
    agent_animation_preview: Option<LoadedScene>,
    render_extension: Box<dyn myth_preview::PreviewRenderExtension>,
    render_error_scene: Scene,
    project_runtime: crate::project::runtime::ProjectRuntime,
    runtime_project: Option<(PathBuf, Option<myth_project::ProjectRustSettings>)>,
    deferred_viewport: Option<(DeferredPreview, u64)>,
    project: Option<ProjectSession>,
    active_project_scene: Option<SceneId>,
    session: EditorSession,
    loaded: LoadedScene,
    preview: Option<LoadedScene>,
    pose: Option<PoseEditing>,
    material_preview: Option<LoadedScene>,
    material_preview_dirty: bool,
    preview_controller: PreviewController,
    pending_preview: Vec<PreviewCommand>,
    raw_preview_input: Input,
    preview_input_router: crate::viewport::input::PreviewInputRouter,
    ui_pass: UiPass,
    ui_state: UiState,
    viewport: Viewport,
    camera_monitor: camera_monitor::CameraMonitorWorkspace,
    asset_library: asset_library::LibraryWorkspace,
    asset_preview: asset_preview::AssetPreviewWorkspace,
    material_workbench_preview: asset_preview::material::MaterialDraftPreview,
    material_workbench_source: Option<(myth_scene_io::SceneDocument, PathBuf)>,
    task: Option<JoinHandle<IoResult<TaskResult>>>,
    project_task: Option<JoinHandle<IoResult<ProjectScan>>>,
    project_needs_refresh: bool,
    recovery_task: Option<JoinHandle<IoResult<Option<RecoverySnapshot>>>>,
    last_recovery_check: Instant,
    last_recovery_fingerprint: Option<String>,
    startup_dir: PathBuf,
    saved_settings: ProjectConfig,
    settings_task: Option<JoinHandle<IoResult<(PathBuf, ProjectConfig)>>>,
    settings_changed_at: Instant,
    next_settings_write: Instant,
    review: Option<Review>,
    source_metadata: Option<MetadataSnapshot>,
    watch_task: Option<JoinHandle<(MetadataSnapshot, Vec<SourceChange>)>>,
    last_watch_check: Instant,
    modal: Option<Intent>,
    after_save: Option<Intent>,
    error: Option<String>,
    inspector_edit: bool,
    exit: bool,
}

fn project_error(error: impl std::fmt::Display) -> myth_scene_io::SceneIoError {
    myth_scene_io::SceneIoError::Invalid(format!("Project: {error}"))
}

/// CPU/GPU viewport smoke check; this path does not need a desktop window.
pub fn smoke_test() -> myth::Result<()> {
    crate::app::smoke::run()
}
