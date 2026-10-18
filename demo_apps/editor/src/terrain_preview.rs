//! Bounded desktop terrain preview settings shared by the editor and file probes.
//!
//! Four 2K photographed layers need about 171 MiB for their shared mipmapped
//! arrays. The smaller renderer defaults cannot admit that first allocation or
//! a dense collection of independently streamed plant cells. These are host
//! limits, not scene data; increasing them does not allocate memory up front.

use myth::render::TerrainRenderConfig;
use myth::renderer::Renderer;

/// Desktop authoring profile for four-layer terrain and independent content.
#[must_use]
pub fn desktop_config() -> TerrainRenderConfig {
    let mut config = TerrainRenderConfig::default();
    config.camera_focus.load_radius_m = 180.;
    config.camera_focus.unload_radius_m = 230.;
    config.camera_focus.max_error_pixels = 2.;
    config.runtime.max_pages = 512;
    config.runtime.max_material_pages = 1024;
    config.material_profile.detail_fade_start_m = 80.;
    config.material_profile.detail_fade_end_m = 320.;
    config.material_profile.macro_period_m = [96., 112.];
    config.material_profile.macro_strength = 0.065;
    config.material_profile.max_preparation_bytes = 512 * 1024 * 1024;
    config.material_profile.max_page_texture_bytes = 256 * 1024 * 1024;
    config.max_material_cpu_bytes = 384 * 1024 * 1024;
    config.max_gpu_texture_bytes = 512 * 1024 * 1024;
    config.max_upload_bytes_per_frame = 192 * 1024 * 1024;
    config.content.residency.max_pages = 512;
    config.linear.residency.load_distance_m = 350.;
    config.linear.residency.unload_distance_m = 420.;
    config
}

/// Call before opening or rendering a scene, while no terrain is resident.
pub fn configure(renderer: &mut Renderer) -> Result<(), &'static str> {
    renderer.set_terrain_config(desktop_config())
}
