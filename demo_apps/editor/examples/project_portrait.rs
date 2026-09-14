//! Create and reopen a real three-scene Portrait project without a GPU/window.
//!
//! Run: CARGO_INCREMENTAL=0 cargo run -j 1 -p myth_editor --example project_portrait
//! An optional positional argument selects the project manifest or its directory.
//! Existing manifests are opened and verified; source assets are never copied.

use std::error::Error;
use std::path::{Path, PathBuf};

use myth_editor::project::assets as project_assets;
use myth_editor::project::workspace as project_workspace;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_project::{ProjectRendererSettings, ProjectSession};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let destination = std::env::args_os().nth(1).map_or_else(
        || {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/m6a-portrait-project/portrait.myth-project.json")
        },
        PathBuf::from,
    );
    let destination = if destination
        .file_name()
        .is_some_and(|name| name.to_string_lossy().ends_with(".myth-project.json"))
    {
        destination
    } else {
        destination.join("portrait.myth-project.json")
    };
    let installed = if destination.exists() {
        println!("Opening existing project: {}", destination.display());
        project_workspace::open_project(destination, None).await?
    } else {
        println!("Creating Portrait project: {}", destination.display());
        Box::pin(project_workspace::create_portrait_project(
            destination,
            showcase_scenes::bundled_asset_root(),
            ProjectRendererSettings::default(),
        ))
        .await?
    };
    let manifest = installed.project.path().to_path_buf();
    drop(installed);
    let project = ProjectSession::open(&manifest)?;
    println!(
        "Project {} / {}: {} scenes, startup {:?}, anisotropy {}",
        project.document().name,
        project.document().project_id,
        project.document().scenes.len(),
        project.document().startup_scene,
        project.document().renderer.anisotropy_clamp
    );
    for entry in &project.document().scenes {
        let opened = project_workspace::open_scene(project.clone(), entry.id).await?;
        let document = &opened.session.document;
        let dependencies = project_assets::scene_dependencies(document, &opened.session.asset_base);
        if dependencies
            .iter()
            .any(|dependency| dependency.status != project_assets::DependencyStatus::Available)
        {
            return Err(
                format!("Scene {} has an unresolved resource dependency", entry.name).into(),
            );
        }
        println!(
            "  {} / {}: {} nodes, {} lights, {} animation players, camera {:?}, {} dependencies",
            entry.name,
            entry.id,
            document.nodes.len(),
            document
                .nodes
                .iter()
                .filter(|node| node.light.is_some())
                .count(),
            document.animation.players.len(),
            document.active_camera,
            dependencies.len()
        );
        println!("    {}", opened.session.path.as_ref().unwrap().display());
    }
    println!("Verified saved project: {}", manifest.display());
    Ok(())
}
