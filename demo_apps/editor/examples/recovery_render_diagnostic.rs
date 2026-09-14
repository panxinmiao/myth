//! Opt-in GPU regression for material facts surviving editor/Play transitions.
//!
//! Use release mode: debug assertions can hide optimized cleanup bugs.
//! `cargo run --release -p myth_editor --example recovery_render_diagnostic --
//! --import <model.glb> --output-dir <directory> --assert-stable`
//!
//! Alternatively use `--scene <scene.myth-scene.json>`. `--node <id-or-name>`
//! selects a transform target; the default is an imported/animation root or the
//! first mesh. Actual import retains loader material epochs that a scene reload
//! can normalize away. The probe warms one renderer, moves/restores the target
//! through the Inspector's patch API, renders an isolated Play instance, then
//! returns to the retained authoring instance. It never writes its input.
//!
//! `--assert-stable` disables startup animation in a temporary Play document and
//! fails on any pixel with summed RGB difference above 12. Use static lighting
//! and background fixtures. Screenshots are written before reporting failure.

use std::{error::Error, ffi::OsString, path::PathBuf};

use myth::{
    RenderableMaterialTrait,
    gizmos::{GizmoMode, GizmoSpace},
    prelude::Engine,
};
use myth_editor::scene::runtime_sync;
use myth_editor::scene::session::EditorSession;
use myth_editor::viewport::controller::Viewport;
use myth_editor::scene::workflow;
use myth_scene_io::{LoadedScene, SceneDocument};

const WIDTH: u32 = 1280;
const HEIGHT: u32 = 720;
const WARMUP_FRAMES: u32 = 12;
const RGB_TOLERANCE: u32 = 12;
type ProbeResult<T> = Result<T, Box<dyn Error>>;

enum Source {
    Import(PathBuf),
    Scene(PathBuf),
}

struct Options {
    source: Source,
    output_dir: PathBuf,
    node: Option<String>,
    assert_stable: bool,
}

fn main() -> ProbeResult<()> {
    let Some(options) = parse_options(std::env::args_os().skip(1))? else {
        return Ok(());
    };
    if cfg!(debug_assertions) {
        eprintln!("Debug build: repeat with --release to cover optimized cleanup paths.");
    }
    let runtime = tokio::runtime::Runtime::new()?;
    let _runtime_guard = runtime.enter();
    let (session, mut author) = match &options.source {
        Source::Import(path) => {
            let starter = EditorSession::new(std::env::current_dir()?)?;
            pollster::block_on(workflow::import(starter, path.clone()))?
        }
        Source::Scene(path) => pollster::block_on(workflow::open(path.clone()))?,
    };
    let target = transform_target(&options, &session)?;
    let original = session.document.clone();
    let mut probe = Probe::new(options.output_dir)?;
    let before = probe.capture("01-author", &original, &mut author)?;

    let mut moved = original.clone();
    let node = moved
        .nodes
        .iter_mut()
        .find(|node| node.id == target)
        .ok_or("Transform target disappeared")?;
    let delta = node.transform.translation[0].abs().max(1.0) * 0.001;
    node.transform.translation[0] += delta;
    // Keep animated local/rest authoring representations paired as the
    // Inspector does; restoring the original document restores both.
    if let Some(rest) = moved.animation.rest_transforms.get_mut(&target) {
        *rest = node.transform.clone();
    }
    println!("Transform target: {target}; temporary X displacement: {delta}");
    runtime_sync::patch(&mut author, &original, &moved)?;
    probe.capture("02-author-moved", &moved, &mut author)?;
    runtime_sync::patch(&mut author, &moved, &original)?;
    let restored = probe.capture("03-author-restored", &original, &mut author)?;

    let mut preview_document = original.clone();
    if options.assert_stable {
        for player in preview_document.animation.players.values_mut() {
            player.enabled = false;
            for action in player.actions.values_mut() {
                action.enabled = false;
            }
        }
        println!(
            "Static assertion mode: startup animation disabled in the temporary Play document."
        );
    }
    let mut preview = pollster::block_on(workflow::instantiate_preview(
        &preview_document,
        &session.asset_base,
    ))?;
    let playing = probe.capture("04-preview", &preview_document, &mut preview)?;
    let returned = probe.capture("05-author-returned", &original, &mut author)?;

    let comparisons = [
        ("transform restored", changed_pixels(&before, &restored)),
        ("author to Preview", changed_pixels(&before, &playing)),
        ("returned author", changed_pixels(&before, &returned)),
    ];
    for (label, changed) in comparisons {
        println!("DIFF {label}: {changed}/{} pixels", WIDTH * HEIGHT);
    }
    // Preserve all captures before returning a failing regression result.
    if session.document != original || author.snapshot()? != original {
        return Err("The probe changed authoring data or failed to restore its runtime".into());
    }
    if options.assert_stable && comparisons.iter().any(|(_, changed)| *changed != 0) {
        return Err("Static rendering changed across an editor/Play transition; inspect captures and material epochs above".into());
    }
    println!("Completed. Source files and authoring document were preserved.");
    Ok(())
}

fn parse_options(args: impl Iterator<Item = OsString>) -> ProbeResult<Option<Options>> {
    let mut args = args;
    let mut source = None;
    let mut output_dir = PathBuf::from("target/material-transition-diagnostic");
    let mut node = None;
    let mut assert_stable = false;
    while let Some(argument) = args.next() {
        match argument.to_str() {
            Some("--help" | "-h") => {
                println!(
                    "Usage: recovery_render_diagnostic (--import MODEL | --scene SCENE) [--output-dir DIRECTORY] [--node ID_OR_NAME] [--assert-stable]\nRun with cargo run --release -p myth_editor --example recovery_render_diagnostic -- ..."
                );
                return Ok(None);
            }
            Some("--import" | "--scene") => {
                if source.is_some() {
                    return Err("Specify exactly one --import or --scene input".into());
                }
                let path = PathBuf::from(args.next().ok_or("Missing input path")?);
                source = Some(if argument == "--import" {
                    Source::Import(path)
                } else {
                    Source::Scene(path)
                });
            }
            Some("--output-dir") => {
                output_dir = PathBuf::from(args.next().ok_or("Missing output directory")?);
            }
            Some("--node") => {
                node = Some(
                    args.next()
                        .ok_or("Missing node ID or exact name")?
                        .into_string()
                        .map_err(|_| "Node selector must be valid Unicode")?,
                );
            }
            Some("--assert-stable") => assert_stable = true,
            _ => return Err(format!("Unknown argument: {}", argument.to_string_lossy()).into()),
        }
    }
    Ok(Some(Options {
        source: source.ok_or("An explicit --import MODEL or --scene SCENE path is required")?,
        output_dir,
        node,
        assert_stable,
    }))
}

fn transform_target(options: &Options, session: &EditorSession) -> ProbeResult<String> {
    if let Some(selector) = &options.node {
        if session
            .document
            .nodes
            .iter()
            .any(|node| node.id == *selector)
        {
            return Ok(selector.clone());
        }
        let mut matches = session
            .document
            .nodes
            .iter()
            .filter(|node| node.name.as_deref() == Some(selector.as_str()));
        let found = matches
            .next()
            .ok_or("Node selector did not match an ID or exact name")?;
        if matches.next().is_some() {
            return Err("Node name is ambiguous; use the full node ID".into());
        }
        return Ok(found.id.clone());
    }
    if matches!(options.source, Source::Import(_))
        && let Some(id) = &session.selected
    {
        return Ok(id.clone());
    }
    session
        .document
        .animation
        .players
        .keys()
        .next()
        .cloned()
        .or_else(|| {
            session
                .document
                .nodes
                .iter()
                .find(|node| node.mesh.is_some())
                .map(|node| node.id.clone())
        })
        .ok_or_else(|| "No animation root or mesh is available; specify --node".into())
}

struct Probe {
    engine: Engine,
    context: egui::Context,
    viewport: Viewport,
    output_dir: PathBuf,
    frame: u32,
}

impl Probe {
    fn new(output_dir: PathBuf) -> ProbeResult<Self> {
        let mut engine = Engine::default();
        pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))?;
        std::fs::create_dir_all(&output_dir)?;
        Ok(Self {
            engine,
            context: egui::Context::default(),
            viewport: Viewport::default(),
            output_dir,
            frame: 0,
        })
    }

    fn capture(
        &mut self,
        label: &str,
        document: &SceneDocument,
        loaded: &mut LoadedScene,
    ) -> ProbeResult<Vec<u8>> {
        let rect =
            egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(WIDTH as f32, HEIGHT as f32));
        for _ in 0..WARMUP_FRAMES {
            loaded.assets.process_loading_events();
            loaded.scene.prepare_render();
            let _ = self.context.run_ui(
                egui::RawInput {
                    screen_rect: Some(rect),
                    time: Some(f64::from(self.frame) / 60.0),
                    ..Default::default()
                },
                |_| {},
            );
            self.viewport.update(
                loaded,
                None,
                document,
                &self.context,
                rect,
                [WIDTH, HEIGHT],
                1.0,
                GizmoMode::Translate,
                GizmoSpace::World,
                false,
            );
            let camera = self
                .viewport
                .render_camera()
                .ok_or("Viewport camera unavailable")?;
            let mut time = self.engine.frame_time();
            time.time = self.frame as f32 / 60.0;
            time.delta_time = 1.0 / 60.0;
            time.frame_count = u64::from(self.frame);
            self.engine
                .renderer
                .begin_frame(&mut loaded.scene, camera, &loaded.assets, time)
                .ok_or("Headless frame unavailable")?
                .render();
            self.engine.renderer.maybe_prune();
            self.frame += 1;
        }
        println!(
            "STAGE {label}: scene={} render_path={:?}",
            loaded.scene.id(),
            self.engine.renderer.render_path()
        );
        let meshes: Vec<_> = document
            .nodes
            .iter()
            .filter(|node| node.mesh.is_some())
            .collect();
        println!(
            "  Authored mesh count: {} (up to 16 reported below)",
            meshes.len()
        );
        for node in meshes.into_iter().take(16) {
            let handle = loaded.node(&node.id).ok_or("Missing node binding")?;
            let runtime_node = loaded.scene.node(handle).ok_or("Missing runtime node")?;
            let mesh = loaded.scene.mesh(handle).ok_or("Missing runtime mesh")?;
            let material = loaded
                .assets
                .materials
                .get(mesh.material)
                .ok_or("Missing runtime material")?;
            println!(
                "  {} ({:?}): node_visible={} mesh_visible={} geometry={:?} material={:?} material_epoch={} world_finite={} bounds={:?}",
                node.id,
                node.name,
                runtime_node.visible,
                mesh.visible,
                mesh.geometry,
                mesh.material,
                material.version(),
                runtime_node.world_matrix().is_finite(),
                loaded.scene.subtree_world_bounds(handle, &loaded.assets)
            );
        }
        let pixels = self.engine.readback_pixels()?;
        let path = self.output_dir.join(format!("{label}.png"));
        image::save_buffer(&path, &pixels, WIDTH, HEIGHT, image::ColorType::Rgba8)?;
        println!("IMAGE {}", std::path::absolute(path)?.display());
        Ok(pixels)
    }
}

fn changed_pixels(before: &[u8], after: &[u8]) -> usize {
    assert_eq!(before.len(), after.len(), "Capture dimensions differ");
    before
        .chunks_exact(4)
        .zip(after.chunks_exact(4))
        .filter(|(a, b)| {
            (0..3).map(|i| u32::from(a[i].abs_diff(b[i]))).sum::<u32>() > RGB_TOLERANCE
        })
        .count()
}
