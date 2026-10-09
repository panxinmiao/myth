//! Project catalog transactions around the existing isolated scene workflows.
//!
//! A caller installs a returned candidate only after its scene and catalog have
//! both succeeded. Scene resource URIs retain their own file-directory base.

use std::path::{Path, PathBuf};

use myth_project::{
    ProjectDocument, ProjectRendererSettings, ProjectScene, ProjectSession, SceneId,
};
use myth_scene_io::{LoadedScene, Result, SceneIoError};

use super::layout::StagedProject;
use crate::demo_support::scenes as showcase_scenes;
use crate::demo_support::scenes::ShowcaseProject;
use crate::scene::session::EditorSession;
use crate::scene::workflow;

pub struct WorkspaceInstall {
    pub project: ProjectSession,
    pub active_scene: Option<SceneId>,
    pub session: EditorSession,
    pub loaded: LoadedScene,
}

fn project_error(error: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Project: {error}"))
}

fn require_new_file(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(project_error(format!(
            "{} already exists. Choose a new file for this operation.",
            path.display()
        ))),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn create_candidate(
    path: &Path,
    name: String,
    renderer: ProjectRendererSettings,
) -> Result<(ProjectSession, Option<StagedProject>)> {
    let path = std::path::absolute(path)?;
    let legacy_manifest = !path.is_dir()
        && path.file_name().is_some_and(|name| {
            name.to_string_lossy()
                .to_ascii_lowercase()
                .ends_with(".myth-project.json")
        });
    let mut document = ProjectDocument::new(name);
    document.renderer = renderer;
    if !legacy_manifest {
        return StagedProject::create(&path, document)
            .map(|(project, staging)| (project, Some(staging)))
            .map_err(project_error);
    }
    // Explicit manifest paths remain available to older callers. New editor
    // projects always target a directory and use the standard layout above.
    require_new_file(&path)?;
    let root = path
        .parent()
        .ok_or_else(|| project_error("The project file needs a parent directory."))?;
    std::fs::create_dir_all(root)?;
    ProjectSession::create(path, document)
        .map(|project| (project, None))
        .map_err(project_error)
}

async fn publish_created_project(
    install: WorkspaceInstall,
    staging: Option<StagedProject>,
) -> Result<WorkspaceInstall> {
    let Some(staging) = staging else {
        return Ok(install);
    };
    let active_scene = install.active_scene;
    // Release loaded resources and rebuild file bases from the final directory.
    // Staging and destination have the same parent, so scene-relative source
    // URIs and sidecars retain their meaning without rewriting the saved files.
    drop(install);
    let root = staging.publish().map_err(project_error)?;
    open_project(root.clone(), active_scene).await.map_err(|error| {
        project_error(format!(
            "Project was created in {}, but reopening it failed: {error}. The saved project remains available there.",
            root.display(),
        ))
    })
}

fn target_path(project: &ProjectSession, path: &Path) -> Result<PathBuf> {
    let relative = project.relative_scene_path(path).map_err(project_error)?;
    project
        .resolve_scene_path(&relative, false)
        .map_err(project_error)
}

fn add_entry(project: &mut ProjectSession, name: String, path: &Path) -> Result<SceneId> {
    let relative = project.relative_scene_path(path).map_err(project_error)?;
    let entry = ProjectScene::new(name, relative);
    let id = entry.id;
    let document = project.document_mut();
    document.scenes.push(entry);
    if document.startup_scene.is_none() {
        document.startup_scene = Some(id);
    }
    project.validate_for_save().map_err(project_error)?;
    Ok(id)
}

fn make_scene_directory(project: &ProjectSession, path: &Path) -> Result<()> {
    // Validate again after creating parents: a missing subdirectory must not
    // bypass the core's canonical path/reparse-point checks.
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let _ = target_path(project, path)?;
    Ok(())
}

fn commit_catalog(project: &mut ProjectSession, written_scene: Option<&Path>) -> Result<()> {
    project.save().map_err(|error| {
        if let Some(path) = written_scene {
            project_error(format!(
                "The scene was saved to {}, but its catalog could not be saved: {error}. \
                 The current workspace was kept.",
                path.display()
            ))
        } else {
            project_error(error)
        }
    })
}

fn protect_standalone_destination(project: &ProjectSession, path: &Path) -> Result<()> {
    if path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.trim_end_matches(['.', ' '])
                .to_ascii_lowercase()
                .ends_with(".myth-project.json")
        })
    {
        return Err(project_error(
            "A project manifest cannot be used as a scene destination.",
        ));
    }
    let mut protected = Vec::with_capacity(project.document().scenes.len() + 1);
    protected.push(project.path().to_path_buf());
    for entry in &project.document().scenes {
        protected.push(
            project
                .resolve_scene_path(&entry.path, false)
                .map_err(project_error)?,
        );
    }
    for existing in protected {
        let same = if paths_equal(path, &existing) {
            true
        } else {
            match same_file::is_same_file(path, &existing) {
                Ok(same) => same,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
                Err(error) => return Err(error.into()),
            }
        };
        if same {
            return Err(project_error(format!(
                "{} belongs to the open project's manifest or scene catalog. \
                 Choose a new scene file, or open that catalog scene before editing it.",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Save a scene independently while a project is open. A standalone Save As
/// cannot replace the project manifest or silently assume another scene's ID.
/// New project-local files remain standalone until explicitly added to its catalog.
pub async fn save_standalone_scene(
    mut project: ProjectSession,
    session: EditorSession,
    path: PathBuf,
) -> Result<WorkspaceInstall> {
    let path = std::path::absolute(path)?;
    protect_standalone_destination(&project, &path)?;
    if project.is_dirty() {
        project.validate().map_err(project_error)?;
    }
    let (session, loaded) = workflow::save(session, path.clone()).await?;
    if project.is_dirty() {
        commit_catalog(&mut project, Some(&path))?;
    }
    Ok(WorkspaceInstall {
        project,
        active_scene: None,
        session,
        loaded,
    })
}

/// Create a directory project with a saved starter scene and startup entry.
/// Explicit legacy manifest destinations remain supported for existing callers.
pub async fn create_project(
    path: PathBuf,
    name: String,
    renderer: ProjectRendererSettings,
) -> Result<WorkspaceInstall> {
    Box::pin(create_starter_project(path, name, renderer, false)).await
}

/// Create from a reviewed wizard request, rechecking the destination immediately
/// before entering the same staging transaction used by all project templates.
pub async fn create_from_request(
    request: super::manager::CreateProjectRequest,
    renderer: ProjectRendererSettings,
) -> Result<WorkspaceInstall> {
    use super::manager::ProjectTemplate;
    let path = request.destination().map_err(project_error)?;
    match request.template {
        ProjectTemplate::Empty => {
            Box::pin(create_starter_project(path, request.name, renderer, true)).await
        }
        ProjectTemplate::Basic3D => Box::pin(create_project(path, request.name, renderer)).await,
        ProjectTemplate::Showcase(template) => {
            Box::pin(create_named_showcase_project(
                path,
                request.name,
                showcase_scenes::bundled_asset_root(),
                template,
                renderer,
            ))
            .await
        }
    }
}

async fn create_starter_project(
    path: PathBuf,
    name: String,
    renderer: ProjectRendererSettings,
    empty: bool,
) -> Result<WorkspaceInstall> {
    let (project, staging) = create_candidate(&path, name, renderer)?;
    let scene_path = project.root().join("scenes/main.mythscene");
    let install = create_scene_with_template(project, "Main".into(), scene_path, empty).await.map_err(|error| {
        if staging.is_some() {
            project_error(format!("Project creation did not complete: {error}. No files were published to the selected folder; it can be retried when empty."))
        } else {
            error
        }
    })?;
    Box::pin(publish_created_project(install, staging)).await
}

/// Reopen a project, restoring a valid workspace selection or its startup scene.
/// An empty catalog opens a standalone unsaved starter within the project root.
pub async fn open_project(path: PathBuf, last_scene: Option<SceneId>) -> Result<WorkspaceInstall> {
    let project = ProjectSession::open(path).map_err(project_error)?;
    let scene = last_scene
        .filter(|id| project.document().scene(*id).is_some())
        .or(project.document().startup_scene);
    if let Some(id) = scene {
        return open_scene(project, id).await;
    }
    let session = EditorSession::new(project.root().to_path_buf())?;
    let loaded = workflow::instantiate_document(&session.document, &session.asset_base).await?;
    Ok(WorkspaceInstall {
        project,
        active_scene: None,
        session,
        loaded,
    })
}

/// Load the complete scene/asset context before replacing the active workspace.
pub async fn open_scene(project: ProjectSession, id: SceneId) -> Result<WorkspaceInstall> {
    let path = project.resolve_scene(id).map_err(project_error)?;
    let (session, loaded) = workflow::open(path).await?;
    Ok(WorkspaceInstall {
        project,
        active_scene: Some(id),
        session,
        loaded,
    })
}

/// Find an existing catalog entry by its canonical file, including path aliases.
#[must_use]
pub fn find_scene(project: &ProjectSession, path: &Path) -> Option<SceneId> {
    let path = std::fs::canonicalize(path).ok()?;
    project.document().scenes.iter().find_map(|entry| {
        let entry_path = project.resolve_scene(entry.id).ok()?;
        let entry_path = std::fs::canonicalize(entry_path).ok()?;
        paths_equal(&entry_path, &path).then_some(entry.id)
    })
}

fn paths_equal(left: &Path, right: &Path) -> bool {
    if cfg!(windows) {
        left.to_string_lossy()
            .eq_ignore_ascii_case(&right.to_string_lossy())
    } else {
        left == right
    }
}

/// Create a new saved scene. An existing file is never overwritten by creation.
pub async fn create_scene(
    project: ProjectSession,
    name: String,
    path: PathBuf,
) -> Result<WorkspaceInstall> {
    create_scene_with_template(project, name, path, false).await
}

/// Start authoring without inherited cameras, environment or demo objects.
pub async fn create_empty_scene(
    project: ProjectSession,
    name: String,
    path: PathBuf,
) -> Result<WorkspaceInstall> {
    create_scene_with_template(project, name, path, true).await
}

async fn create_scene_with_template(
    mut project: ProjectSession,
    name: String,
    path: PathBuf,
    empty: bool,
) -> Result<WorkspaceInstall> {
    let path = target_path(&project, &path)?;
    require_new_file(&path)?;
    let id = add_entry(&mut project, name, &path)?;
    make_scene_directory(&project, &path)?;
    let base = path.parent().unwrap().to_path_buf();
    let session = if empty {
        EditorSession::from_document(myth_scene_io::SceneDocument::new(), base, None)?
    } else {
        EditorSession::new(base)?
    };
    let (session, loaded) = workflow::save(session, path.clone()).await?;
    commit_catalog(&mut project, Some(&path))?;
    Ok(WorkspaceInstall {
        project,
        active_scene: Some(id),
        session,
        loaded,
    })
}

/// Register a project-local scene without rewriting it, or explicitly copy an
/// external scene to a new project-local destination using ordinary Scene IO.
pub async fn add_scene(
    mut project: ProjectSession,
    source: PathBuf,
    destination: Option<PathBuf>,
    name: String,
) -> Result<WorkspaceInstall> {
    if let Some(destination) = destination {
        let path = target_path(&project, &destination)?;
        require_new_file(&path)?;
        let id = add_entry(&mut project, name, &path)?;
        let (source_session, _) = workflow::open(source).await?;
        make_scene_directory(&project, &path)?;
        let (session, loaded) = workflow::save(source_session, path.clone()).await?;
        commit_catalog(&mut project, Some(&path))?;
        Ok(WorkspaceInstall {
            project,
            active_scene: Some(id),
            session,
            loaded,
        })
    } else {
        let path = target_path(&project, &source)?;
        let id = add_entry(&mut project, name, &path)?;
        let (session, loaded) = workflow::open(path).await?;
        commit_catalog(&mut project, None)?;
        Ok(WorkspaceInstall {
            project,
            active_scene: Some(id),
            session,
            loaded,
        })
    }
}

/// Duplicate the current authoring state, including unsaved edits, with a fresh
/// persistent catalog ID. Its source scene and external resources stay intact.
pub async fn duplicate_scene(
    mut project: ProjectSession,
    session: EditorSession,
    name: String,
    path: PathBuf,
) -> Result<WorkspaceInstall> {
    let path = target_path(&project, &path)?;
    require_new_file(&path)?;
    let id = add_entry(&mut project, name, &path)?;
    make_scene_directory(&project, &path)?;
    // A duplicate begins its own history. Undo must not bring back the source
    // file identity or edits made before this scene was created.
    let session = EditorSession::from_document(session.document, session.asset_base, None)?;
    let (session, loaded) = workflow::save(session, path.clone()).await?;
    commit_catalog(&mut project, Some(&path))?;
    Ok(WorkspaceInstall {
        project,
        active_scene: Some(id),
        session,
        loaded,
    })
}

/// Save an active catalog scene, retaining its ID when its file location changes.
/// A `None` ID explicitly adds a new entry for a previously unsaved scene.
pub async fn save_scene(
    mut project: ProjectSession,
    active_scene: Option<SceneId>,
    session: EditorSession,
    path: PathBuf,
) -> Result<WorkspaceInstall> {
    let path = target_path(&project, &path)?;
    let id = if let Some(id) = active_scene {
        let previous = project
            .document()
            .scene(id)
            .ok_or_else(|| project_error("The active scene is no longer in the project."))?;
        let previous = project
            .resolve_scene_path(&previous.path, false)
            .map_err(project_error)?;
        if !paths_equal(&previous, &path) {
            require_new_file(&path)?;
        }
        let relative = project.relative_scene_path(&path).map_err(project_error)?;
        project
            .document_mut()
            .scene_mut(id)
            .ok_or_else(|| project_error("The active scene is no longer in the project."))?
            .path = relative;
        project.validate_for_save().map_err(project_error)?;
        id
    } else {
        require_new_file(&path)?;
        let name = path
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("Scene")
            .to_owned();
        add_entry(&mut project, name, &path)?
    };
    make_scene_directory(&project, &path)?;
    let (session, loaded) = workflow::save(session, path.clone()).await?;
    commit_catalog(&mut project, Some(&path))?;
    Ok(WorkspaceInstall {
        project,
        active_scene: Some(id),
        session,
        loaded,
    })
}

/// Remove only the catalog entry. The caller can keep editing an active removed
/// scene independently; neither its scene file nor sidecars are deleted.
pub fn remove_catalog_scene(mut project: ProjectSession, id: SceneId) -> Result<ProjectSession> {
    if project.document().scene(id).is_none() {
        return Err(project_error("The scene is no longer in the project."));
    }
    let document = project.document_mut();
    document.scenes.retain(|scene| scene.id != id);
    if document.startup_scene == Some(id) {
        document.startup_scene = document.scenes.first().map(|scene| scene.id);
    }
    commit_catalog(&mut project, None)?;
    Ok(project)
}

/// Build the three showcase Portrait lighting variants as ordinary project
/// scenes. Source GLB/HDR/LUT files are shared by URI and are never copied.
pub async fn create_portrait_project(
    path: PathBuf,
    asset_root: PathBuf,
    renderer: ProjectRendererSettings,
) -> Result<WorkspaceInstall> {
    Box::pin(create_showcase_project(
        path,
        asset_root,
        ShowcaseProject::Portrait,
        renderer,
    ))
    .await
}

/// Create an editable multi-scene example, including its native preview host.
/// External source assets remain shared; generated assets are saved beside scenes.
pub async fn create_showcase_project(
    path: PathBuf,
    asset_root: PathBuf,
    template: ShowcaseProject,
    renderer: ProjectRendererSettings,
) -> Result<WorkspaceInstall> {
    Box::pin(create_named_showcase_project(
        path,
        template.label().into(),
        asset_root,
        template,
        renderer,
    ))
    .await
}

async fn create_named_showcase_project(
    path: PathBuf,
    name: String,
    asset_root: PathBuf,
    template: ShowcaseProject,
    renderer: ProjectRendererSettings,
) -> Result<WorkspaceInstall> {
    let (mut project, staging) = create_candidate(&path, name, renderer)?;
    require_new_file(&project.root().join("code"))?;
    // Reject all target collisions before writing the first scene.
    let mut planned = Vec::new();
    for &preset in template.presets() {
        let name = preset.label().split_once(" / ").expect("preset label").1;
        let stem = preset.slug().split_once('-').expect("preset slug").1;
        let path = target_path(
            &project,
            &project.root().join(format!("scenes/{stem}.mythscene")),
        )?;
        require_new_file(&path)?;
        let id = add_entry(&mut project, name.into(), &path)?;
        planned.push((id, path, preset));
    }
    let mut first = None;
    for (id, path, preset) in planned {
        let result: Result<_> = async {
            let document = showcase_scenes::build(&asset_root, preset).await?;
            let session = EditorSession::from_document(document, asset_root.clone(), None)?;
            make_scene_directory(&project, &path)?;
            workflow::save(session, path).await
        }
        .await;
        let (session, loaded) = result.map_err(|error| {
            if staging.is_some() {
                project_error(format!(
                    "Demo project creation did not complete: {error}. No project was published. No files were published to the selected folder; it can be retried when empty."
                ))
            } else {
                project_error(format!(
                    "Demo project creation did not complete: {error}. No project catalog was \
                     published. Any completed scene files remain in {}.",
                    project.root().display()
                ))
            }
        })?;
        if first.is_none() {
            first = Some((id, session, loaded));
        }
    }
    let (id, session, loaded) = first.expect("Every demo has scenes");
    let settings = crate::project::runtime::initialize_showcase(
        &project,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    )
    .map_err(|error| {
        if staging.is_some() {
            project_error(format!(
                "Demo preview host creation did not complete: {error}. No project was published. No files were published to the selected folder; it can be retried when empty."
            ))
        } else {
            project_error(format!(
                "Demo preview host creation did not complete: {error}. No project catalog was published. \
                 Completed scenes and any generated code remain in {}.", project.root().display()
            ))
        }
    })?;
    project.document_mut().rust = Some(settings);
    commit_catalog(&mut project, session.path.as_deref()).map_err(|error| {
        if staging.is_some() {
            project_error(format!("Demo project creation did not complete: {error}. No files were published to the selected folder; it can be retried when empty."))
        } else {
            error
        }
    })?;
    let install = WorkspaceInstall {
        project,
        active_scene: Some(id),
        session,
        loaded,
    };
    Box::pin(publish_created_project(install, staging)).await
}
