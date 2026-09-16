//! Read-only scene publication retained for the lifetime of a render attempt.

use myth_scene::{Scene, SceneFrame, SceneFrameId, SceneMutationBatch};
use std::ops::Deref;

enum Publication<'a> {
    Owned(SceneFrame<'a>),
    Borrowed {
        scene: &'a Scene,
        mutations: SceneMutationBatch<'a>,
        id: SceneFrameId,
    },
}

/// Immutable scene input visible to render extensions. Scene edits, simulation
/// and behavior execution belong before publication, never inside a view hook.
/// The ordinary `Renderer::begin_frame` convenience API owns its publication;
/// multi-view callers lend the same published frame to every render attempt.
pub struct SceneInput<'a>(Publication<'a>);

impl<'a> SceneInput<'a> {
    pub(crate) fn owned(frame: SceneFrame<'a>) -> Self {
        Self(Publication::Owned(frame))
    }

    pub(crate) fn borrowed(frame: &'a SceneFrame<'_>) -> Self {
        Self(Publication::Borrowed {
            scene: frame.scene(),
            mutations: frame.mutations(),
            id: frame.id(),
        })
    }

    #[must_use]
    pub fn frame_id(&self) -> SceneFrameId {
        match &self.0 {
            Publication::Owned(frame) => frame.id(),
            Publication::Borrowed { id, .. } => *id,
        }
    }

    pub(crate) fn mutations(&self) -> SceneMutationBatch<'_> {
        match &self.0 {
            Publication::Owned(frame) => frame.mutations(),
            Publication::Borrowed { mutations, .. } => *mutations,
        }
    }
}

impl Deref for SceneInput<'_> {
    type Target = Scene;
    fn deref(&self) -> &Scene {
        match &self.0 {
            Publication::Owned(frame) => frame.scene(),
            Publication::Borrowed { scene, .. } => scene,
        }
    }
}
