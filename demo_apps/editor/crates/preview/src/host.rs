use std::cell::RefCell;
use std::ffi::OsString;
use std::io::BufRead;
use std::rc::Rc;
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
    render_extension: Box<dyn crate::PreviewRenderExtension>,
    outcome: HostOutcome,
}

/// Share the first fatal runtime diagnostic with the caller of App::run. A
/// normal window close is successful; requesting exit after a failure is not.
#[derive(Clone, Default)]
struct HostOutcome(Rc<RefCell<Option<String>>>);

impl HostOutcome {
    fn fail(&self, message: &str) {
        self.0
            .borrow_mut()
            .get_or_insert_with(|| message.to_owned());
    }

    fn result(&self) -> Result<()> {
        match self.0.borrow().as_ref() {
            Some(message) => Err(message.clone().into()),
            None => Ok(()),
        }
    }
}

/// CLI: `--describe`, or `--request <file> [--controlled] [--simulate <frames>]`.
/// Describe only exports registered metadata, without constructing scene logic.
pub fn run(registries: SceneRegistries) -> Result<()> {
    run_with_args(registries, std::env::args_os().skip(1))
}

/// Run a project with optional GPU passes, composed with the normal preview UI.
pub fn run_with_extension(
    registries: SceneRegistries,
    extension: impl crate::PreviewRenderExtension + 'static,
) -> Result<()> {
    run_with_args_and_extension(registries, std::env::args_os().skip(1), extension)
}

// A project transfers its registry to the host entry point for this run; keep
// ownership consistent with `run` even though loading currently borrows it.
#[allow(clippy::needless_pass_by_value)]
pub fn run_with_args(
    registries: SceneRegistries,
    args: impl IntoIterator<Item = OsString>,
) -> Result<()> {
    run_with_args_and_extension(registries, args, crate::render_extension::NoRenderExtension)
}

#[allow(clippy::needless_pass_by_value)]
pub fn run_with_args_and_extension(
    registries: SceneRegistries,
    args: impl IntoIterator<Item = OsString>,
    render_extension: impl crate::PreviewRenderExtension + 'static,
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
    let outcome = HostOutcome::default();
    PREPARED.with(|slot| {
        *slot.borrow_mut() = Some(Prepared {
            loaded,
            request,
            controlled,
            render_extension: Box::new(render_extension),
            outcome: outcome.clone(),
        });
    });
    App::new()
        .with_title(&title)
        .with_inner_size(1280, 720)
        .with_settings(settings)
        .run::<HostApp>()?;
    outcome.result()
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
    view: myth::renderer::ViewInstance,
    letterbox: LetterboxRenderer,
    render_extension: Box<dyn crate::PreviewRenderExtension>,
    outcome: HostOutcome,
}

impl HostApp {
    fn fail(&mut self, message: String) {
        self.outcome.fail(&message);
        emit(&HostEvent::Diagnostic { message });
        self.exit = true;
    }

    fn prepare_render_extension(&mut self, renderer: &mut myth::Renderer) -> bool {
        self.loaded.scene.prepare_render();
        if let Err(error) =
            self.render_extension
                .prepare(renderer, &self.loaded.scene, &self.loaded.assets)
        {
            self.fail(format!("Project render extension failed: {error}"));
            false
        } else {
            true
        }
    }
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
            view: myth::renderer::ViewInstance::new(),
            letterbox: LetterboxRenderer::default(),
            render_extension: prepared.render_extension,
            outcome: prepared.outcome,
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
        if !self.prepare_render_extension(&mut engine.renderer) {
            return;
        }
        let scene = &mut self.loaded.scene;
        let (width, height) = engine.size();
        if width == 0 || height == 0 {
            return;
        }
        let camera = match PreviewCamera::prepare(
            &engine.renderer,
            &mut self.view,
            scene,
            [width, height],
            engine.renderer.render_path().supports_post_processing(),
        ) {
            Ok(camera) => camera,
            Err(message) => {
                self.fail(message);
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
        let scene_frame = scene.publish_frame();
        if let Some(frame) = engine.renderer.begin_prepared_view(
            &scene_frame,
            &mut self.view,
            camera.camera,
            &self.loaded.assets,
            time,
        ) {
            let frame = self.render_extension.inject(frame);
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
    fn preview_requires_project_registration_and_describe_never_prepares_gpu_work() {
        struct RejectPreparation;
        impl crate::PreviewRenderExtension for RejectPreparation {
            fn prepare(
                &mut self,
                _renderer: &mut myth::Renderer,
                _scene: &Scene,
                _assets: &myth::assets::AssetServer,
            ) -> Result<()> {
                panic!("describe and failed scene loading must not prepare GPU work");
            }
        }
        run_with_args_and_extension(
            SceneRegistries::default(),
            [OsString::from("--describe")],
            RejectPreparation,
        )
        .unwrap();

        // This legacy component used to be silently added by the host. A scene
        // may retain its data, but only the project may supply its implementation.
        let behavior =
            myth::scene_io::BehaviorDocument::new("myth.gpu-light-field", 1, serde_json::json!({}));
        let directory = std::env::temp_dir().join(format!("myth-preview-explicit-{}", behavior.id));
        std::fs::create_dir(&directory).unwrap();
        let mut document = SceneDocument::new();
        document.behaviors.push(behavior);
        let scene = directory.join("scene.mythscene");
        document.save_to_file(&scene).unwrap();
        let request = PreviewRequest {
            protocol_version: PROTOCOL_VERSION,
            scene,
            asset_base: directory.clone(),
            title: "Explicit project behavior".into(),
            renderer: myth_project::ProjectRendererSettings::default(),
            fallback_camera: None,
        };
        let path = directory.join("request.json");
        std::fs::write(&path, serde_json::to_vec(&request).unwrap()).unwrap();
        let result = run_with_args_and_extension(
            SceneRegistries::default(),
            [
                OsString::from("--request"),
                path.into_os_string(),
                OsString::from("--simulate"),
                OsString::from("1"),
            ],
            RejectPreparation,
        );
        assert_eq!(directory.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            directory
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-preview-explicit-")
        );
        std::fs::remove_dir_all(&directory).unwrap();
        let message = result.unwrap_err().to_string();
        assert!(
            message.contains("unregistered behavior type 'myth.gpu-light-field'"),
            "{message}"
        );
    }

    #[test]
    fn render_extension_failure_survives_host_teardown_as_an_error_result() {
        struct FailingExtension(Arc<AtomicUsize>);
        impl crate::PreviewRenderExtension for FailingExtension {
            fn prepare(
                &mut self,
                renderer: &mut myth::Renderer,
                _scene: &Scene,
                _assets: &myth::assets::AssetServer,
            ) -> Result<()> {
                assert!(
                    renderer.device().is_none(),
                    "this test must not initialize a GPU"
                );
                self.0.fetch_add(1, Ordering::SeqCst);
                Err("duplicate GPU field configuration".into())
            }
        }

        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let document = SceneDocument::new();
        let mut loaded = runtime
            .block_on(
                document
                    .instantiate_with_registries(std::env::temp_dir(), &SceneRegistries::default()),
            )
            .unwrap();
        let stops = Arc::new(AtomicUsize::new(0));
        loaded
            .scene
            .add_behavior(
                BehaviorMetadata::new("teardown probe"),
                SimulationProbe {
                    remove: None,
                    stops: Arc::clone(&stops),
                    fail_update: false,
                    fail_stop: true,
                },
            )
            .unwrap();
        loaded.scene.update(&Input::default(), 0.0);
        let outcome = HostOutcome::default();
        let preparations = Arc::new(AtomicUsize::new(0));
        let mut host = HostApp {
            loaded,
            controls: None,
            paused: false,
            exit: false,
            view: myth::renderer::ViewInstance::new(),
            letterbox: LetterboxRenderer::default(),
            render_extension: Box::new(FailingExtension(Arc::clone(&preparations))),
            outcome: outcome.clone(),
        };
        let mut engine = Engine::new(RendererInitConfig::default(), RendererSettings::default());
        assert!(!host.prepare_render_extension(&mut engine.renderer));
        assert!(host.should_exit());
        assert_eq!(preparations.load(Ordering::SeqCst), 1);
        drop(host);
        assert_eq!(stops.load(Ordering::SeqCst), 1);
        let error = outcome.result().unwrap_err().to_string();
        assert!(error.contains("Project render extension failed"));
        assert!(error.contains("duplicate GPU field configuration"));
        assert!(
            !error.contains("simulation teardown failure"),
            "teardown must not replace the original fatal diagnostic"
        );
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
