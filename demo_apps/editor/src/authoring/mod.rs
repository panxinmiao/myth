//! Typed, CPU-only scene authoring for tools and editor integrations.
//!
//! Preparing an edit never changes the active session, writes files or executes
//! behavior code. The application owns project identity, draft/gesture guards,
//! asynchronous loading, the final revision check and installation as one Undo.

mod animation_inspection;
mod behaviors;
mod operations;
mod query;
mod schema;
mod scope;
pub(crate) mod texture_bindings;
mod types;
mod visual_settings;

pub use animation_inspection::{
    AnimationInspection, AnimationInspectionPage, AnimationInspectionRequest, AnimationSelector,
    AnimationTimeRange, InspectedAnimationBinding, InspectedAnimationClip, InspectedAnimationKey,
    InspectedAnimationTrack, InspectedAnimationValue, MAX_ANIMATION_PAGE, MAX_MORPH_COMPONENT_PAGE,
    MorphComponentWindow, animation_inspection_schema, inspect_animation,
};
pub use behaviors::{MAX_BEHAVIOR_BYTES, inspect_behavior};
pub use operations::{prepare, prepare_builtin};
pub use query::query;
pub use schema::{capabilities, edit_request_schema, query_request_schema};
pub use texture_bindings::MaterialTextureSlot;
pub use types::*;
pub use visual_settings::{
    BackgroundParameters, BackgroundSettingsSummary, BackgroundTextureMapping, BloomParameters,
    SceneSettingsSummary, ScreenSpaceSettingsSummary, ToneMappingParameters,
};

#[cfg(test)]
mod behavior_tests;
#[cfg(test)]
mod photography_tests;
#[cfg(test)]
mod previs_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod visual_settings_tests;
