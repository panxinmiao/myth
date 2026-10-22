//! Optional selection outlines, independent of mesh materials and simulation state.
use myth_core::NodeHandle;

/// A single outline style shared by a union of selected node subtrees.
///
/// Opaque and alpha-tested meshes participate; blended/transmissive surfaces
/// do not. Hidden or removed nodes are ignored. Selection is presentation data:
/// changing it does not invalidate the persistent mesh RenderWorld.
#[derive(Debug, Clone)]
pub struct OutlineSettings {
    /// Disabled by default. Disabled or empty selection schedules no outline work.
    pub enabled: bool,
    /// Roots whose visible mesh descendants form one silhouette.
    pub targets: Vec<NodeHandle>,
    /// Linear LDR RGBA, composited after tone mapping and before FXAA/UI.
    pub color: [f32; 4],
    /// Outline width in physical output pixels, clamped by the renderer to 1..6.
    pub width: f32,
    /// Reverse-Z device-depth tolerance for visibility comparisons.
    pub depth_bias: f32,
}

impl Default for OutlineSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            targets: Vec::new(),
            color: [1.0, 0.35, 0.025, 1.0],
            width: 3.0,
            depth_bias: 0.00001,
        }
    }
}
