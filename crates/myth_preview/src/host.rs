use std::cell::RefCell;
use std::ffi::OsString;
use std::io::BufRead;
use std::sync::mpsc::{Receiver, sync_channel};

use myth::prelude::*;
use myth::renderer::graph::core::{GraphBlackboard, HookStage};
use myth::resources::Input;
use myth::scene_io::{LoadedScene, SceneBindings, SceneDocument, SceneRegistries};

use crate::camera::{LetterboxPass, LetterboxRenderer, PreviewCamera};
use crate::protocol::emit;
use crate::{HostCommand, HostEvent, PROTOCOL_VERSION, PreviewRequest, Result};

thread_local! {
    static PREPARED: RefCell<Option<Prepared>> = const { RefCell::new(None) };
}

struct Prepared {
    loaded: LoadedScene,
    request: PreviewRequest,
    controlled: bool,
}

/// CLI: `--describe`, or `--request <file> [--controlled] [--simulate <frames>]`.
/// Describe only exports registered metadata, without constructing scene logic.
pub fn run(registries: SceneRegistries) -> Result<()> {
    run_with_args(registries, std::env::args_os().skip(1))
}

// A project transfers its registry to the host entry point for this run; keep
// ownership consistent with `run` even though loading currently borrows it.
#[allow(clippy::needless_pass_by_value)]
pub fn run_with_args(
    registries: SceneRegistries,
    args: impl IntoIterator<Item = OsString>,
) -> Result<()> {
    let mut args = args.into_iter();
    let mut request_path = None;
    let mut controlled = false;
    let mut frames = None;
    let mut describe = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--describe") => describe = true,
            Some("--request") => {
                request_path = Some(std::path::PathBuf::from(
                    args.next().ok_or("--request needs a path")?,
                ));
            }
            Some("--controlled") => controlled = true,
            Some("--simulate") => {
                let count = args.next().ok_or("--simulate needs a frame count")?;
                let count: u32 = count.to_str().ok_or("invalid frame count")?.parse()?;
                if count > 36_000 {
                    return Err("simulation is limited to 36000 frames".into());
                }
                frames = Some(count);
            }
            _ => return Err(format!("unknown preview argument: {}", arg.to_string_lossy()).into()),
        }
    }
    if describe {
        if request_path.is_some() || controlled || frames.is_some() {
            return Err("--describe must be used alone".into());
        }
        let catalog = registries.behaviors.catalog();
        catalog.validate()?;
        println!("{}", serde_json::to_string(&catalog)?);
        return Ok(());
    }
    let request =
        PreviewRequest::read(&request_path.ok_or("expected --request <file> or --describe")?)?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let _entered = runtime.enter();
    let mut loaded = runtime.block_on(async {
        let document = SceneDocument::read_from_file(&request.scene)?;
        document
            .instantiate_with_registries(&request.asset_base, &registries)
            .await
    })?;
    if loaded.scene.active_camera.is_none() {
        let (camera, transform) = request
            .fallback_camera
            .as_ref()
            .ok_or("scene has no active camera; assign a camera before Play")?;
        let camera = loaded.scene.add_camera(camera.to_runtime()?);
        loaded.scene.edit_node_transform(camera, |value| {
            *value = transform
                .to_runtime()
                .expect("validated fallback transform");
        });
        loaded.scene.active_camera = Some(camera);
    }
    loaded.scene.prepare_render();
    if let Some(frames) = frames {
        let report = simulate(&mut loaded.scene, &loaded.bindings, frames)?;
        println!("{report}");
        return Ok(());
    }
    let title = request.title.clone();
    let settings = RendererSettings {
        anisotropy_clamp: request.renderer.anisotropy_clamp,
        vsync: true,
        ..Default::default()
    };
    PREPARED.with(|slot| {
        *slot.borrow_mut() = Some(Prepared {
            loaded,
            request,
            controlled,
        });
    });
    App::new()
        .with_title(&title)
        .with_inner_size(1280, 720)
        .with_settings(settings)
        .run::<HostApp>()?;
    Ok(())
}

fn simulate(scene: &mut Scene, bindings: &SceneBindings, frames: u32) -> Result<serde_json::Value> {
    let input = Input::default();
    for _ in 0..frames {
        scene.update(&input, 1.0 / 60.0);
    }
    // Behaviors can remove authored nodes. Snapshot surviving bindings before
    // teardown, which may itself mutate the scene, without dereferencing stale handles.
    let nodes: std::collections::BTreeMap<_, _> = bindings.nodes.iter().filter_map(|(id, handle)| {
        let transform = &scene.node(*handle)?.transform;
        Some((id.clone(), serde_json::json!({"translation":transform.position.to_array(), "rotation":transform.rotation.to_array(), "scale":transform.scale.to_array()})))
    }).collect();
    let removed_nodes: Vec<_> = bindings
        .nodes
        .iter()
        .filter_map(|(id, handle)| scene.node(*handle).is_none().then_some(id))
        .collect();
    scene.shutdown_behaviors(&input);
    let diagnostics = scene.drain_behavior_diagnostics();
    if !diagnostics.is_empty() {
        return Err(format!("behavior simulation failed: {diagnostics:?}").into());
    }
    Ok(
        serde_json::json!({"protocol_version":PROTOCOL_VERSION,"frames":frames,"nodes":nodes,"removed_nodes":removed_nodes}),
    )
}

struct HostApp {
    loaded: LoadedScene,
    controls: Option<Receiver<HostCommand>>,
    paused: bool,
    exit: bool,
    camera: PreviewCamera,
    letterbox: LetterboxRenderer,
}

impl AppHandler for HostApp {
    fn init(_engine: &mut Engine, _window: &dyn Window) -> Self {
        let prepared = PREPARED
            .with(|slot| slot.borrow_mut().take())
            .expect("prepared preview scene");
        let controls = prepared.controlled.then(|| {
            let (tx, rx) = sync_channel(32);
            std::thread::spawn(move || {
                for line in std::io::stdin().lock().lines() {
                    let Ok(line) = line else {
                        break;
                    };
                    if line.len() > 4096 {
                        break;
                    }
                    let Ok(command) = serde_json::from_str(&line) else {
                        break;
                    };
                    if tx.send(command).is_err() {
                        return;
                    }
                }
                let _ = tx.send(HostCommand::Stop);
            });
            rx
        });
        emit(&HostEvent::Ready {
            protocol_version: prepared.request.protocol_version,
            pid: std::process::id(),
        });
        Self {
            loaded: prepared.loaded,
            controls,
            paused: false,
            exit: false,
            camera: PreviewCamera::default(),
            letterbox: LetterboxRenderer::default(),
        }
    }

    fn update(&mut self, engine: &mut Engine, _window: &dyn Window, frame: &FrameState) {
        let mut steps = 0;
        if let Some(controls) = &self.controls {
            for command in controls.try_iter().take(32) {
                match command {
                    HostCommand::Stop => self.exit = true,
                    HostCommand::Pause => self.paused = true,
                    HostCommand::Resume => self.paused = false,
                    HostCommand::Step if self.paused => steps += 1,
                    HostCommand::Step => (),
                }
                emit(&HostEvent::State {
                    paused: self.paused,
                });
            }
        }
        if self.exit {
            return;
        }
        self.loaded.assets.process_loading_events();
        if !self.paused {
            self.loaded.scene.update(&engine.input, frame.dt);
        }
        for _ in 0..steps {
            self.loaded.scene.update(&engine.input, 1.0 / 60.0);
        }
        for diagnostic in self.loaded.scene.drain_behavior_diagnostics() {
            emit(&HostEvent::Diagnostic {
                message: format!("{diagnostic:?}"),
            });
        }
    }

    fn render(&mut self, engine: &mut Engine, _window: &dyn Window) {
        if self.exit {
            return;
        }
        let scene = &mut self.loaded.scene;
        let (width, height) = engine.size();
        if width == 0 || height == 0 {
            return;
        }
        scene.prepare_render();
        let camera = match self.camera.snapshot(
            scene,
            [width, height],
            engine.renderer.render_path().supports_post_processing(),
        ) {
            Ok(camera) => camera,
            Err(message) => {
                emit(&HostEvent::Diagnostic { message });
                self.exit = true;
                return;
            }
        };
        let time = engine.frame_time();
        let pipeline = if camera.bars.iter().any(|bar| bar[2] != 0 && bar[3] != 0) {
            let (Some(device), Some(format)) =
                (engine.renderer.device(), engine.renderer.surface_format())
            else {
                return;
            };
            Some(self.letterbox.prepare(device, format))
        } else {
            None
        };
        if let Some(frame) =
            engine
                .renderer
                .begin_frame(scene, camera.camera, &self.loaded.assets, time)
        {
            if let Some(pipeline) = pipeline {
                frame
                    .add_custom_pass(HookStage::AfterPostProcess, move |graph, blackboard| {
                        let surface_out = graph.add_pass("Project camera letterbox", |builder| {
                            let target = builder
                                .mutate_texture(blackboard.surface_out, "Letterboxed preview");
                            (
                                LetterboxPass {
                                    pipeline,
                                    target,
                                    bars: camera.bars,
                                },
                                target,
                            )
                        });
                        GraphBlackboard {
                            surface_out,
                            ..blackboard
                        }
                    })
                    .render();
            } else {
                frame.render();
            }
        }
    }

    fn should_exit(&self) -> bool {
        self.exit
    }
}

impl Drop for HostApp {
    fn drop(&mut self) {
        self.loaded.scene.shutdown_behaviors(&Input::default());
        for diagnostic in self.loaded.scene.drain_behavior_diagnostics() {
            emit(&HostEvent::Diagnostic {
                message: format!("{diagnostic:?}"),
            });
        }
        emit(&HostEvent::Stopped);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::scene::{BehaviorContext, BehaviorMetadata, BehaviorResult, SceneLogic};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    struct SimulationProbe {
        remove: Option<NodeHandle>,
        stops: Arc<AtomicUsize>,
        fail_update: bool,
        fail_stop: bool,
    }

    impl SceneLogic for SimulationProbe {
        fn update_context(&mut self, context: &mut BehaviorContext<'_>) -> BehaviorResult {
            if let Some(node) = self.remove.take() {
                context.scene_mut().remove_node(node);
            }
            if self.fail_update {
                Err("simulation update failure".into())
            } else {
                Ok(())
            }
        }

        fn on_stop(&mut self, _context: &mut BehaviorContext<'_>) -> BehaviorResult {
            self.stops.fetch_add(1, Ordering::SeqCst);
            if self.fail_stop {
                Err("simulation teardown failure".into())
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn headless_simulation_reports_deleted_bindings_and_stops_once() {
        let mut scene = Scene::new();
        let removed = scene.create_node();
        let retained = scene.create_node();
        let mut bindings = SceneBindings::default();
        bindings.nodes.insert("removed".into(), removed);
        bindings.nodes.insert("retained".into(), retained);
        let stops = Arc::new(AtomicUsize::new(0));
        scene
            .add_behavior(
                BehaviorMetadata::new("delete"),
                SimulationProbe {
                    remove: Some(removed),
                    stops: Arc::clone(&stops),
                    fail_update: false,
                    fail_stop: false,
                },
            )
            .unwrap();
        let report = simulate(&mut scene, &bindings, 2).unwrap();
        assert_eq!(report["removed_nodes"], serde_json::json!(["removed"]));
        assert!(report["nodes"].get("removed").is_none());
        assert!(report["nodes"].get("retained").is_some());
        assert_eq!(stops.load(Ordering::SeqCst), 1);
        assert!(
            scene
                .behavior_instances()
                .all(|instance| !instance.is_started())
        );
    }

    #[test]
    fn headless_simulation_shuts_down_survivors_after_update_failure() {
        let mut scene = Scene::new();
        let stops = Arc::new(AtomicUsize::new(0));
        for (id, fail_update) in [("fault", true), ("survivor", false)] {
            scene
                .add_behavior(
                    BehaviorMetadata::new(id),
                    SimulationProbe {
                        remove: None,
                        stops: Arc::clone(&stops),
                        fail_update,
                        fail_stop: false,
                    },
                )
                .unwrap();
        }
        let error = simulate(&mut scene, &SceneBindings::default(), 1).unwrap_err();
        assert!(error.to_string().contains("simulation update failure"));
        assert_eq!(stops.load(Ordering::SeqCst), 2);
        assert!(
            scene
                .behavior_instances()
                .all(|instance| !instance.is_started())
        );
    }

    #[test]
    fn headless_simulation_reports_teardown_errors() {
        let mut scene = Scene::new();
        let stops = Arc::new(AtomicUsize::new(0));
        scene
            .add_behavior(
                BehaviorMetadata::new("stop fault"),
                SimulationProbe {
                    remove: None,
                    stops: Arc::clone(&stops),
                    fail_update: false,
                    fail_stop: true,
                },
            )
            .unwrap();
        let error = simulate(&mut scene, &SceneBindings::default(), 1).unwrap_err();
        assert!(error.to_string().contains("simulation teardown failure"));
        assert_eq!(stops.load(Ordering::SeqCst), 1);
    }
}
