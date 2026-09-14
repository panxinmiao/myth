//! Fixed Grid/Volume examples using Myth's GPU local-light injection API.
//!
//! These two code-authored patterns are not a general light-authoring model or
//! a particle system. Applications explicitly register and compose the example.
//! A field consists of a mesh, a registered material and a node-owned behavior.
//! Rendering hosts own the compute resources; scene files contain only parameters
//! and ordinary native geometry. The current composer permits one GPU producer
//! per scene, so hosts must reject combinations with other GPU-light extensions.

mod behavior;
mod material;
mod parameters;
mod renderer;

pub use behavior::{FieldCodec, FieldLogic, field_count, register};
pub use material::{EmitterMaterial, MaterialCodec, emitter_geometry, emitter_material};
pub use parameters::{MAX_LIGHTS, Palette, Parameters, Pattern};
pub use renderer::GpuLightRenderer;

pub const TYPE_ID: &str = "myth.gpu-light-field";
pub const MATERIAL_CODEC_ID: &str = "myth.gpu-light-field.emitter";

fn invalid(message: impl Into<String>) -> myth::scene_io::SceneIoError {
    myth::scene_io::SceneIoError::Invalid(message.into())
}

#[cfg(test)]
mod tests;
