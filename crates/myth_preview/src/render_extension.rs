//! Optional project-owned GPU work composed with the host's camera and overlays.

use myth::assets::AssetServer;
use myth::prelude::Scene;
use myth::renderer::Renderer;
use myth::renderer::graph::composer::FrameComposer;

/// GPU allocations live with the preview session, never in the scene document.
/// Preparation runs only for rendered frames; catalog export and CPU simulation
/// do not initialize a renderer or call this extension.
pub trait PreviewRenderExtension {
    fn prepare(
        &mut self,
        _renderer: &mut Renderer,
        _scene: &Scene,
        _assets: &AssetServer,
    ) -> crate::Result<()> {
        Ok(())
    }

    /// Add project passes while retaining the host's letterbox and final output.
    fn inject<'a>(&'a self, frame: FrameComposer<'a>) -> FrameComposer<'a> {
        frame
    }
}

pub(crate) struct NoRenderExtension;
impl PreviewRenderExtension for NoRenderExtension {}
