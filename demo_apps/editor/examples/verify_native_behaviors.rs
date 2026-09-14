//! Exercise the real Cargo/catalog/native-code loop in one long-lived editor
//! session, without a desktop window. Generated sources are owned by this probe.
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread::sleep;
use std::time::{Duration, Instant};

use myth_editor::behavior::sources as behavior_sources;
use myth_editor::behavior::sources::NewBehaviorSpec;
use myth_editor::project::runtime as project_runtime;
use myth_editor::project::runtime::ProjectRuntime;
use myth_editor::project::runtime::RuntimeUiState;
use myth_editor::project::runtime::Snapshot;
use myth_editor::scene::session::EditorSession;
use myth_preview::{PROTOCOL_VERSION, PreviewRequest};
use myth_project::{ProjectDocument, ProjectSession};
use myth_scene_io::{BehaviorCatalog, BehaviorOwner, BehaviorOwnerPolicy};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn build(
    runtime: &mut ProjectRuntime,
    project: &ProjectSession,
    ui: &mut RuntimeUiState,
) -> Result<BehaviorCatalog> {
    runtime.build(project, None, ui)?;
    let start = Instant::now();
    loop {
        if let Some(catalog) = runtime.poll(ui) {
            return Ok(catalog);
        }
        if !runtime.active() {
            return Err(format!(
                "{}\n{}",
                ui.status,
                ui.logs.iter().cloned().collect::<Vec<_>>().join("\n")
            )
            .into());
        }
        if start.elapsed() > Duration::from_mins(30) {
            runtime.stop(ui);
            return Err("native build timed out".into());
        }
        sleep(Duration::from_millis(25));
    }
}

fn simulate(
    runtime: &ProjectRuntime,
    project: &ProjectSession,
    snapshot: &Snapshot,
) -> Result<serde_json::Value> {
    let output = Command::new(runtime.executable().ok_or("no built executable")?)
        .current_dir(project.root())
        .arg("--request")
        .arg(&snapshot.request)
        .args(["--simulate", "60"])
        .output()?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned().into());
    }
    Ok(serde_json::from_slice(&output.stdout)?)
}

fn main() -> Result<()> {
    let root = std::env::args_os().nth(1).map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/native-behavior-verification"),
        PathBuf::from,
    );
    if root.exists() {
        return Err("verification directory must be new, to protect existing project code".into());
    }
    std::fs::create_dir_all(&root)?;
    let root = std::path::absolute(root)?;
    let mut project = ProjectSession::create(
        root.join("verification.myth-project.json"),
        ProjectDocument::new("Native behavior verification"),
    )?;
    project.document_mut().rust = Some(project_runtime::initialize(
        &project,
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."),
    )?);
    project.save()?;
    let mut runtime = ProjectRuntime::default();
    let mut ui = RuntimeUiState::default();
    let catalog = build(&mut runtime, &project, &mut ui)?;
    let descriptor = catalog
        .types
        .iter()
        .find(|value| value.type_id == "project.spinner")
        .ok_or("project type missing from catalog")?;
    let mut editor = EditorSession::new(root.clone())?;
    let owner = editor.selected.clone().unwrap();
    let mut document = editor.document.clone();
    document
        .behaviors
        .push(descriptor.create_document(BehaviorOwner::Node(owner.clone()))?);
    editor.apply_document("Add compiled project behavior", document)?;
    let authored = editor.document.clone();
    let revision = editor.revision();
    let request = PreviewRequest {
        protocol_version: PROTOCOL_VERSION,
        scene: root.join("pending.mythscene"),
        asset_base: root.clone(),
        title: "Verification".into(),
        renderer: myth_project::ProjectRendererSettings::default(),
        fallback_camera: None,
    };
    let snapshot = Snapshot::create(&root, &editor.document, request)?;
    let first = simulate(&runtime, &project, &snapshot)?;
    let y1 = first["nodes"][&owner]["rotation"][1]
        .as_f64()
        .ok_or("missing spinner rotation")?;
    assert!(
        (y1 - 0.5_f64.sin()).abs() < 0.0001,
        "first Rust implementation did not run: {first}"
    );
    println!("PASS: real project builds, exports metadata, and executes native behavior.");

    let source = project.root().join("code/src/behaviors.rs");
    let original_source = std::fs::read_to_string(&source)?;
    let changed_source = original_source.replace("self.speed * dt", "self.speed * dt * 2.0");
    assert_ne!(original_source, changed_source);
    std::fs::write(&source, &changed_source)?;
    build(&mut runtime, &project, &mut ui)?;
    let second = simulate(&runtime, &project, &snapshot)?;
    let y2 = second["nodes"][&owner]["rotation"][1].as_f64().unwrap();
    assert!(
        (y2 - 1.0_f64.sin()).abs() < 0.0001,
        "rebuilt implementation did not replace previous behavior: {second}"
    );
    assert_eq!(editor.revision(), revision);
    assert_eq!(editor.document, authored);
    assert!(editor.can_undo());
    println!(
        "PASS: changed Rust code takes effect while the same editor session and undo history survive."
    );

    std::fs::write(
        &source,
        format!("{changed_source}\ncompile_error!(\"acceptance compiler error\");\n"),
    )?;
    assert!(build(&mut runtime, &project, &mut ui).is_err());
    assert!(
        ui.logs
            .iter()
            .any(|line| line.contains("acceptance compiler error"))
    );
    assert_eq!(editor.document, authored);
    std::fs::write(&source, &original_source)?;
    build(&mut runtime, &project, &mut ui)?;
    assert_eq!(editor.document, authored);
    assert!(editor.undo());
    assert!(editor.document.behaviors.is_empty());
    println!(
        "PASS: compiler errors preserve author data; rebuilding recovers and existing undo remains valid."
    );
    for (module, owner) in [
        ("orbit_a", BehaviorOwnerPolicy::Node),
        ("orbit_b", BehaviorOwnerPolicy::Node),
        ("scene_clock", BehaviorOwnerPolicy::Scene),
    ] {
        let spec = NewBehaviorSpec {
            module: module.into(),
            type_id: format!("project.{module}"),
            display_name: module.replace('_', " "),
            owner,
        };
        let created = behavior_sources::create(&project, &spec, &catalog)?;
        assert!(
            created.integration.is_none(),
            "template must integrate automatically"
        );
        assert_eq!(
            behavior_sources::source_for(&project, &spec.type_id, &catalog)?.canonicalize()?,
            created.path.canonicalize()?
        );
    }
    assert_eq!(std::fs::read_to_string(&source)?, original_source);
    let catalog = build(&mut runtime, &project, &mut ui)?;
    let mut document = editor.document.clone();
    for type_id in [
        "project.orbit_a",
        "project.orbit_a",
        "project.orbit_b",
        "project.scene_clock",
    ] {
        let descriptor = catalog
            .types
            .iter()
            .find(|value| value.type_id == type_id)
            .ok_or("created type missing after project build")?;
        let owner = if descriptor.owner == BehaviorOwnerPolicy::Scene {
            BehaviorOwner::Scene
        } else {
            BehaviorOwner::Node(owner.clone())
        };
        let mut instance = descriptor.create_document(owner)?;
        // Two instances of one type retain independent parameters.
        if document.behaviors.len() == 1 {
            instance.params["speed"] = serde_json::json!(2.0);
        }
        document.behaviors.push(instance);
        let path = behavior_sources::source_for(&project, type_id, &catalog)?;
        assert!(path.is_file());
        assert!(catalog.sources.contains_key(type_id));
    }
    let ids = document
        .behaviors
        .iter()
        .map(|value| &value.id)
        .collect::<std::collections::HashSet<_>>();
    assert_eq!(ids.len(), 4);
    editor.apply_document("Add multiple compiled behavior instances", document)?;
    let authored = editor.document.clone();
    let request = PreviewRequest {
        protocol_version: PROTOCOL_VERSION,
        scene: root.join("multiple.mythscene"),
        asset_base: root.clone(),
        title: "Multiple behaviors".into(),
        renderer: myth_project::ProjectRendererSettings::default(),
        fallback_camera: None,
    };
    let multiple = Snapshot::create(&root, &authored, request)?;
    let result = simulate(&runtime, &project, &multiple)?;
    let y = result["nodes"][&owner]["rotation"][1].as_f64().unwrap();
    assert!(
        (y - 2.0_f64.sin()).abs() < 0.0001,
        "all three node instances must run: {result}"
    );
    assert_eq!(editor.document, authored);
    assert!(editor.undo());
    assert!(editor.document.behaviors.is_empty());
    println!(
        "PASS: three new Rust types compile together; repeated node instances use independent parameters alongside a scene behavior, without rewriting existing source."
    );
    println!("Verified project: {}", project.path().display());
    Ok(())
}
