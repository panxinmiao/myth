//! Exercises the actual lifecycle selection entry and camera/frame identity.
use super::visible_scene;
use crate::{
    scene::{session::EditorSession, workflow},
    viewport::controller::Viewport,
};
use myth::{
    gizmos::{GizmoMode, GizmoSpace},
    renderer::renderer::FrameTime,
    scene_io::{LoadedScene, SceneDocument},
};
use myth_terrain::{
    cook::CookRecipe,
    edit::{TerrainEditSession, TerrainEditSnapshot},
};
use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

struct Fixture {
    directory: PathBuf,
    session: EditorSession,
    authored: LoadedScene,
    preview: Option<LoadedScene>,
    document: SceneDocument,
    viewport: Viewport,
    context: egui::Context,
}
impl Fixture {
    async fn new() -> Self {
        let directory =
            std::env::temp_dir().join(format!("myth-terrain-preview-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&directory).unwrap();
        let mut document = SceneDocument::new();
        document.settings.background = myth::scene_io::BackgroundDocument::Color {
            color: [0.0, 0.0, 0.0, 1.0],
        };
        document.settings.environment.ambient = [1.0; 3];
        let session = EditorSession::from_document(document, directory.clone(), None).unwrap();
        let authored = workflow::instantiate_document(&session.document, &directory)
            .await
            .unwrap();
        let edits = TerrainEditSession::new(
            TerrainEditSnapshot::new(
                myth_terrain::cook::fixture_input(false),
                CookRecipe::default(),
            )
            .unwrap(),
        )
        .unwrap();
        let prepared = crate::terrain::workflow::prepare(
            &session,
            &edits,
            "",
            &directory.join("candidate"),
            None,
        )
        .await
        .unwrap();
        let mut viewport = Viewport::default();
        viewport.frame_bounds(&myth::resources::BoundingBox {
            min: glam::Vec3::new(-32.0, 0.0, 0.0),
            max: glam::Vec3::new(32.0, 5.0, 64.0),
        });
        Self {
            directory,
            session,
            authored,
            preview: Some(prepared.loaded),
            document: prepared.document,
            viewport,
            context: egui::Context::default(),
        }
    }
    fn update(&mut self) -> u32 {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(256.0, 256.0));
        let _ = self.context.run_ui(
            egui::RawInput {
                screen_rect: Some(rect),
                ..Default::default()
            },
            |_| {},
        );
        // The immutable selection feeds egui/camera status in lifecycle.
        let ui_scene = visible_scene(
            None,
            None,
            self.preview.as_ref(),
            None,
            None,
            None,
            &self.authored,
        )
        .scene
        .id();
        let loaded = visible_scene(
            None,
            None,
            self.preview.as_mut(),
            None,
            None,
            None,
            &mut self.authored,
        );
        loaded.assets.process_loading_events();
        self.viewport.update(
            loaded,
            None,
            &self.document,
            &self.context,
            rect,
            [256, 256],
            1.0,
            GizmoMode::Translate,
            GizmoSpace::World,
            false,
        );
        assert_eq!(loaded.scene.id(), ui_scene);
        ui_scene
    }
    fn apply(&mut self) {
        self.session
            .apply_document("Apply terrain candidate", self.document.clone())
            .unwrap();
        // The native Apply path transfers the already prepared runtime instead
        // of constructing another Scene with a different camera identity.
        self.authored = self.preview.take().unwrap();
    }
    fn render(&mut self, renderer: &mut myth::Renderer, frame_count: u64) -> u32 {
        let scene_id = self.update();
        let camera = self.viewport.prepare_render_camera(renderer).unwrap();
        let loaded = visible_scene(
            None,
            None,
            self.preview.as_mut(),
            None,
            None,
            None,
            &mut self.authored,
        );
        loaded.scene.prepare_render();
        let frame = loaded.scene.publish_frame();
        assert_eq!(frame.id().scene_id(), scene_id);
        renderer
            .begin_prepared_view(
                &frame,
                self.viewport.render_view_mut(),
                camera,
                &loaded.assets,
                FrameTime {
                    frame_count,
                    time: Duration::from_secs(frame_count).as_secs_f32() / 60.0,
                    delta_time: 1.0 / 60.0,
                },
            )
            .expect("the prepared viewport camera must accept the selected scene frame")
            .render();
        assert_eq!(
            self.viewport.render_view_mut().committed_scene(),
            Some(scene_id)
        );
        scene_id
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        assert!(
            self.directory
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-terrain-preview-")
        );
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

#[tokio::test]
async fn terrain_preview_uses_one_scene_for_ui_viewport_frame_and_apply() {
    let mut fixture = Fixture::new().await;
    let old_scene = fixture.authored.scene.id();
    let candidate_scene = fixture.update();
    assert_ne!(old_scene, candidate_scene);
    assert!(fixture.session.document.nodes.is_empty());
    let loaded = visible_scene(
        None,
        None,
        fixture.preview.as_mut(),
        None,
        None,
        None,
        &mut fixture.authored,
    );
    loaded.scene.prepare_render();
    let frame = loaded.scene.publish_frame();
    assert_eq!(frame.id().scene_id(), candidate_scene);
    assert!(fixture.viewport.render_view_mut().commit());
    assert_eq!(
        fixture.viewport.render_view_mut().committed_scene(),
        Some(frame.id().scene_id())
    );
    drop(frame);
    fixture.apply();
    assert_eq!(fixture.update(), candidate_scene);
    assert!(fixture.viewport.render_view_mut().commit());
    assert_eq!(
        fixture.viewport.render_view_mut().committed_scene(),
        Some(fixture.authored.scene.id())
    );
}

#[tokio::test]
#[ignore = "requires a headless GPU; run explicitly for terrain preview validation"]
async fn terrain_preview_gpu_renders_the_candidate_before_apply() {
    let mut fixture = Fixture::new().await;
    let candidate_scene = fixture.preview.as_ref().unwrap().scene.id();
    let old_scene = fixture.authored.scene.id();
    let mut renderer = myth::Renderer::new(
        myth::RendererInitConfig::default(),
        myth::RendererSettings::default(),
    );
    renderer
        .init_headless(256, 256, Some(myth::resources::PixelFormat::Rgba8Unorm))
        .await
        .unwrap();
    // Establish a real old-scene raster under the same fixed background,
    // ambient illumination and viewport camera before displaying the candidate.
    let preview = fixture.preview.take();
    assert_eq!(fixture.render(&mut renderer, 0), old_scene);
    let baseline = renderer.readback_pixels().unwrap();
    assert_eq!(baseline.len(), 256 * 256 * 4);
    fixture.preview = preview;
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut frame_count = 1;
    loop {
        assert_eq!(fixture.render(&mut renderer, frame_count), candidate_scene);
        let stats = renderer.terrain_stats();
        assert!(stats.last_error.is_none(), "{stats:?}");
        if stats.active_pages > 0 && stats.is_settled {
            assert_eq!(stats.instances, 1);
            break;
        }
        assert!(
            Instant::now() < deadline,
            "candidate terrain did not become drawable: {stats:?}"
        );
        frame_count += 1;
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    let pixels = renderer.readback_pixels().unwrap();
    let green_pixels = |pixels: &[u8]| {
        pixels
            .chunks_exact(4)
            .filter(|pixel| {
                pixel[1] > 32
                    && u16::from(pixel[1]) > u16::from(pixel[0]) + 8
                    && u16::from(pixel[1]) > u16::from(pixel[2]) + 8
            })
            .count()
    };
    let changed_pixels = pixels
        .chunks_exact(4)
        .zip(baseline.chunks_exact(4))
        .filter(|(new, old)| (0..3).any(|channel| new[channel].abs_diff(old[channel]) > 8))
        .count();
    assert_eq!(
        green_pixels(&baseline),
        0,
        "the old empty scene must not contain terrain-colored pixels"
    );
    assert!(
        green_pixels(&pixels) > 256,
        "candidate must rasterize visible green terrain, not just admit resident pages"
    );
    assert!(
        changed_pixels > 256,
        "preview must visibly differ from the old authored scene"
    );
    if let Some(path) = std::env::var_os("MYTH_TERRAIN_PREVIEW_CAPTURE") {
        let path = PathBuf::from(path);
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            std::fs::create_dir_all(parent).unwrap();
        }
        image::save_buffer(&path, &pixels, 256, 256, image::ColorType::Rgba8).unwrap();
    }
    assert_eq!(fixture.authored.scene.id(), old_scene);
    assert!(
        fixture.session.document.nodes.is_empty(),
        "rendering the candidate must not apply it"
    );
    fixture.apply();
    assert_eq!(
        fixture.render(&mut renderer, frame_count + 1),
        candidate_scene
    );
    assert_eq!(renderer.terrain_stats().instances, 1);
    assert!(green_pixels(&renderer.readback_pixels().unwrap()) > 256);
    assert_eq!(
        fixture.viewport.render_view_mut().committed_scene(),
        Some(candidate_scene)
    );
}
