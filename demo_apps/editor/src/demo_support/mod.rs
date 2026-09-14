//! Explicit showcase fixtures and compatibility adapters, separate from editor tools.
//!
//! This bundled executable can still open earlier demonstration scenes. Their
//! codecs and renderer extensions do not become global authoring choices, and
//! ordinary project hosts do not inherit these dependencies.

pub mod scenes;

pub mod gpu_fields;
pub mod showcase_authoring;

use myth::assets::AssetServer;
use myth::prelude::Scene;
use myth::renderer::graph::composer::FrameComposer;
use myth_scene_io::{MaterialDocument, Result, SceneDocument, SceneRegistries};

pub fn register_compatibility(registries: &mut SceneRegistries) -> Result<()> {
    let mut staged = registries.clone();
    showcase::editor_support::register(&mut staged)?;
    myth_editor_gpu_lights::register(&mut staged)?;
    *registries = staged;
    Ok(())
}

pub fn validate_document(document: &SceneDocument) -> Result<()> {
    gpu_fields::validate_field_count(document)
}

#[must_use]
pub fn requires_emitter_geometry(material: &MaterialDocument) -> bool {
    matches!(material, MaterialDocument::Custom(custom)
        if custom.codec == showcase::editor_support::lumen::MATERIAL_CODEC_ID
            || custom.codec == myth_editor_gpu_lights::MATERIAL_CODEC_ID)
}

/// Explicit compatibility extension for previously authored demo scenes. The
/// editor composes it through the same interface available to project hosts.
#[derive(Default)]
pub struct PreviewAdapter {
    legacy_fields: myth_editor_gpu_lights::GpuLightRenderer,
    lumen: showcase::editor_support::lumen::LumenRenderer,
}

impl myth_preview::PreviewRenderExtension for PreviewAdapter {
    fn prepare(
        &mut self,
        renderer: &mut myth::Renderer,
        scene: &Scene,
        assets: &AssetServer,
    ) -> myth_preview::Result<()> {
        // A departing producer must restore its settings before the arriving
        // producer activates. Keep this demo-specific coordination out of hosts.
        if myth_editor_gpu_lights::field_count(scene) > 0 {
            self.lumen.prepare(renderer, scene, assets)?;
            self.legacy_fields.prepare(renderer, scene, assets)?;
        } else {
            self.legacy_fields.prepare(renderer, scene, assets)?;
            self.lumen.prepare(renderer, scene, assets)?;
        }
        Ok(())
    }

    fn inject<'a>(&'a self, frame: FrameComposer<'a>) -> FrameComposer<'a> {
        self.lumen.inject(self.legacy_fields.inject(frame))
    }
}
