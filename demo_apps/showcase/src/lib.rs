//! Infrastructure shared by the independent showcase scene entry points.

pub mod runtime;

#[path = "../scenes/portrait/rig.rs"]
pub mod portrait;

#[path = "../scenes/myth_orrery/rig.rs"]
pub mod orrery;

#[path = "../scenes/prism_folio/rig.rs"]
pub mod prism;

#[path = "../scenes/lantern_court/rig.rs"]
pub mod lantern;

#[cfg(feature = "3dgs")]
#[path = "../scenes/memory_grove/rig.rs"]
pub mod grove;

#[path = "../scenes/lumen_tides/rig.rs"]
pub mod lumen;

#[path = "../scenes/lumen_tides/gpu_lights.rs"]
pub mod lumen_gpu;

#[cfg(feature = "editor-support")]
pub mod editor_support;
