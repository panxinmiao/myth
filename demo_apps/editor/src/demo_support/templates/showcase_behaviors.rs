//! Demo project entry points. Add your own Rust behavior modules from the editor.
//! Keep the renderer adapter when customizing this file: it supplies Lumen Tides'
//! GPU-generated lights while the preview host retains its camera and controls.

use myth_preview::myth::assets::AssetServer;
use myth_preview::myth::prelude::Scene;
use myth_preview::myth::renderer::Renderer;
use myth_preview::myth::renderer::graph::composer::FrameComposer;
use myth_preview::scene_io::{SceneRegistries, register_standard_behaviors};

pub fn registries() -> myth_preview::scene_io::Result<SceneRegistries> {
    let mut registries = SceneRegistries::default();
    register_standard_behaviors(&mut registries.behaviors)?;
    showcase::editor_support::register(&mut registries)?;
    Ok(registries)
}

#[derive(Default)]
struct ShowcaseRenderer(showcase::editor_support::lumen::LumenRenderer);

impl myth_preview::PreviewRenderExtension for ShowcaseRenderer {
    fn prepare(
        &mut self,
        renderer: &mut Renderer,
        scene: &Scene,
        assets: &AssetServer,
    ) -> myth_preview::Result<()> {
        self.0.prepare(renderer, scene, assets)?;
        Ok(())
    }

    fn inject<'a>(&'a self, frame: FrameComposer<'a>) -> FrameComposer<'a> {
        self.0.inject(frame)
    }
}

pub fn run(registries: SceneRegistries) -> myth_preview::Result<()> {
    myth_preview::run_with_extension(registries, ShowcaseRenderer::default())
}
