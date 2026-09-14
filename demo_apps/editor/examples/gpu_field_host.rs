//! Explicit native host for saved Grid/Volume GPU-field example scenes.
//! This opt-in adapter is project code, not a standard preview-host feature.
//! Build this example, then pass --request <preview-request.json> [--controlled].

use myth::assets::AssetServer;
use myth::prelude::Scene;
use myth::renderer::graph::composer::FrameComposer;
use myth_editor_gpu_lights::GpuLightRenderer;
use myth_preview::scene_io::{SceneRegistries, register_standard_behaviors};
use myth_preview::{PreviewRenderExtension, Result, myth};

#[derive(Default)]
struct ExampleGpuAdapter(GpuLightRenderer);

impl PreviewRenderExtension for ExampleGpuAdapter {
    fn prepare(
        &mut self,
        renderer: &mut myth::Renderer,
        scene: &Scene,
        assets: &AssetServer,
    ) -> Result<()> {
        self.0.prepare(renderer, scene, assets)?;
        Ok(())
    }

    fn inject<'a>(&'a self, frame: FrameComposer<'a>) -> FrameComposer<'a> {
        self.0.inject(frame)
    }
}

fn main() -> Result<()> {
    let mut registries = SceneRegistries::default();
    register_standard_behaviors(&mut registries.behaviors)?;
    myth_editor_gpu_lights::register(&mut registries)?;
    myth_preview::run_with_extension(registries, ExampleGpuAdapter::default())
}
