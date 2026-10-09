//! Create a real project with a project-owned Rust behavior for acceptance.
//! Then open the printed project directory in Myth Editor and choose Build / Play.
use myth_editor::project::runtime as project_runtime;
use myth_editor::scene::session::EditorSession;
use myth_project::{ProjectDocument, ProjectScene, ProjectSession};
use myth_scene_io::{BehaviorDocument, BehaviorOwner, BehaviorPhase};
use std::path::{Path, PathBuf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::env::args_os().nth(1).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/behavior-project"),
        PathBuf::from,
    );
    std::fs::create_dir_all(&root)?;
    let root = std::path::absolute(root)?;
    if myth_project::resolve_project_manifest(&root).is_ok() {
        ProjectSession::open(&root)?;
        println!("Open existing project: {}", root.display());
        return Ok(());
    }
    let mut document = ProjectDocument::new("Rust Behavior Workshop");
    let scene = ProjectScene::new("Native spinner", PathBuf::from("scenes/main.mythscene"));
    document.startup_scene = Some(scene.id);
    document.scenes.push(scene);
    let mut project = myth_editor::project::layout::create(&root, document)?;
    let settings = project_runtime::initialize(
        &project,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    )?;
    project.document_mut().rust = Some(settings);
    let mut session = EditorSession::new(root.join("scenes"))?;
    session.document.behaviors.push(BehaviorDocument {
        id: "workshop-spinner".into(),
        type_id: "project.spinner".into(),
        version: 1,
        owner: BehaviorOwner::Node(session.selected.clone().expect("starter box")),
        enabled: true,
        phase: BehaviorPhase::BeforeAnimation,
        params: serde_json::json!({"speed":1.0}),
        state: None,
        node_refs: std::collections::BTreeMap::default(),
        asset_refs: std::collections::BTreeMap::default(),
    });
    session
        .document
        .save_to_file(root.join("scenes/main.mythscene"))?;
    project.save()?;
    println!("Open project: {}", root.display());
    println!(
        "Edit Rust: {}",
        root.join("code/src/behaviors.rs").display()
    );
    Ok(())
}
