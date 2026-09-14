//! Create all built-in projects and reopen their scenes without a GPU/window.
//! Existing project manifests are verified, never regenerated or overwritten.

use std::error::Error;
use std::path::PathBuf;

use myth_editor::demo_support::scenes::ShowcaseProject;
use myth_editor::project::assets as project_assets;
use myth_editor::project::workspace as project_workspace;
use myth_editor::demo_support::scenes as showcase_scenes;
use myth_project::{ProjectRendererSettings, ProjectSession};

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let destination = std::env::args_os().nth(1).map_or_else(
        || PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/showcase-demo-projects"),
        PathBuf::from,
    );
    for template in ShowcaseProject::ALL {
        let manifest = destination
            .join(template.slug())
            .join(format!("{}.myth-project.json", template.slug()));
        let project = if manifest.exists() {
            ProjectSession::open(&manifest)?
        } else {
            let install = Box::pin(project_workspace::create_showcase_project(
                manifest.clone(),
                showcase_scenes::bundled_asset_root(),
                template,
                ProjectRendererSettings {
                    anisotropy_clamp: 4,
                },
            ))
            .await?;
            install.project
        };
        for entry in &project.document().scenes {
            let opened = project_workspace::open_scene(project.clone(), entry.id).await?;
            if project_assets::scene_dependencies(
                &opened.session.document,
                &opened.session.asset_base,
            )
            .iter()
            .any(|dependency| dependency.status != project_assets::DependencyStatus::Available)
            {
                return Err(format!(
                    "{} / {} has unresolved assets",
                    template.label(),
                    entry.name
                )
                .into());
            }
            println!(
                "PASS {} / {}: {} nodes",
                template.label(),
                entry.name,
                opened.session.document.nodes.len()
            );
        }
        println!("Project: {}", manifest.display());
    }
    Ok(())
}
