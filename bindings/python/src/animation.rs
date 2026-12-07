//! Animation bindings -- mixer, clips, actions.

use myth_engine::animation::AnimationMixer;
use pyo3::prelude::*;

use crate::scene::NodeRef;

/// Animation mixer attached to a node.
///
/// Use `scene.play_animation(node, "clip_name")` for simple playback,
/// or use AnimationMixer for advanced control.
#[pyclass(name = "AnimationMixer")]
pub struct PyAnimationMixer {
    node: NodeRef,
}

impl PyAnimationMixer {
    pub(crate) fn from_node(node: NodeRef) -> Self {
        Self { node }
    }

    fn with_mixer<R>(&self, f: impl FnOnce(&mut AnimationMixer) -> R) -> PyResult<R> {
        self.node.with_scene(|scene| {
            scene
                .animation_mixers
                .get_mut(self.node.handle)
                .map(f)
                .ok_or_else(|| NodeRef::unavailable("AnimationMixer"))
        })?
    }
}

#[pymethods]
impl PyAnimationMixer {
    /// List all animation clip names available on this mixer.
    fn list_animations(&self) -> PyResult<Vec<String>> {
        self.with_mixer(|mixer| mixer.list_animations())
    }

    /// Play an animation by name.
    fn play(&self, name: &str) -> PyResult<()> {
        self.with_mixer(|mixer| {
            mixer.play(name);
        })
    }

    /// Stop an animation by name.
    fn stop(&self, name: &str) -> PyResult<()> {
        self.with_mixer(|mixer| {
            mixer.stop(name);
        })
    }

    /// Stop all animations.
    fn stop_all(&self) -> PyResult<()> {
        self.with_mixer(|mixer| mixer.stop_all())
    }

    fn __repr__(&self) -> String {
        format!("AnimationMixer(node={:?})", self.node.handle)
    }
}
