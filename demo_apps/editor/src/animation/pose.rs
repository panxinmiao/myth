//! Isolated animation authoring poses. No operation runs scene logic or changes
//! the authored document, animation bindings, or rest transforms.

use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{Quat, Vec3};
use myth::prelude::NodeHandle;
use myth_scene_io::{LoadedScene, SceneDocument, TransformDocument};

/// A timeline cursor for one action in a dedicated authoring runtime.
///
/// The first sample remembers that runtime's authored pose. Reuse this session
/// when selecting another action in the same runtime. A newly instantiated
/// scene refreshes the baseline automatically. A new session must start with an
/// authored runtime, such as `workflow::instantiate_document` returns.
#[derive(Clone, Debug)]
pub struct PoseSession {
    pub player: String,
    pub action: String,
    /// Requested authoring time, which may exceed the clip duration so a newly
    /// recorded key can extend the clip. Sampling holds the last pose there.
    pub time: f32,
    pub playing: bool,
    // UI status clones the session every frame. The immutable initial pose is
    // shared cheaply; it is replaced rather than edited on a runtime change.
    baseline: Option<Arc<PoseBaseline>>,
}

#[derive(Clone, Debug)]
pub(super) struct PoseBaseline {
    scene_id: u32,
    transforms: BTreeMap<NodeHandle, TransformDocument>,
    morph_weights: BTreeMap<NodeHandle, Vec<f32>>,
}

impl PoseSession {
    #[must_use]
    pub fn new(player: impl Into<String>, action: impl Into<String>, time: f32) -> Self {
        Self {
            player: player.into(),
            action: action.into(),
            time,
            playing: false,
            baseline: None,
        }
    }

    /// Evaluate exactly the selected cursor without advancing any simulation.
    /// Other players and actions are stopped in this isolated runtime. Startup
    /// weights, speeds, disabled flags, and loop policy never suppress a sample.
    pub fn sample(&mut self, loaded: &mut LoadedScene) -> Result<(), String> {
        validate_time(self.time, "Pose time")?;
        let (player, duration) = self.target(loaded)?;
        if self
            .baseline
            .as_ref()
            .is_none_or(|baseline| baseline.scene_id != loaded.scene.id())
        {
            self.baseline = Some(Arc::new(PoseBaseline::capture(loaded)?));
        }
        let baseline = self.baseline.as_ref().expect("captured authoring baseline");
        if baseline
            .transforms
            .keys()
            .any(|&handle| loaded.scene.node(handle).is_none())
        {
            return Err("The pose scene structure changed; rebuild its authoring runtime".into());
        }

        sample_poses(
            loaded,
            baseline,
            &[(player, &self.action, self.time.min(duration))],
        );
        Ok(())
    }

    /// Advance the authoring transport at one second per second, looping within
    /// the clip. Paused calls preserve any unrecorded Inspector/Gizmo edits.
    pub fn advance(&mut self, loaded: &mut LoadedScene, dt: f32) -> Result<(), String> {
        validate_time(dt, "Pose delta")?;
        validate_time(self.time, "Pose time")?;
        if !self.playing || dt == 0.0 {
            return Ok(());
        }
        let (_, duration) = self.target(loaded)?;
        if duration <= 0.0 {
            self.playing = false;
            return self.sample(loaded);
        }
        let previous = self.time;
        // f64 avoids overflow from two otherwise valid, finite f32 inputs.
        self.time = ((f64::from(self.time) + f64::from(dt)) % f64::from(duration)) as f32;
        if let Err(error) = self.sample(loaded) {
            self.time = previous;
            return Err(error);
        }
        Ok(())
    }

    fn target(&self, loaded: &LoadedScene) -> Result<(NodeHandle, f32), String> {
        let handle = *loaded
            .bindings
            .nodes
            .get(&self.player)
            .filter(|&&handle| loaded.scene.node(handle).is_some())
            .ok_or("The pose player no longer exists")?;
        let mixer = loaded
            .scene
            .animation_mixers
            .get(handle)
            .ok_or("The selected pose node has no animation player")?;
        let action = mixer
            .get_action(&self.action)
            .ok_or("The pose action no longer exists")?;
        let duration = action.clip().duration;
        validate_time(duration, "Clip duration")?;
        Ok((handle, duration))
    }
}

impl PoseBaseline {
    pub(super) fn belongs_to(&self, loaded: &LoadedScene) -> bool {
        self.scene_id == loaded.scene.id()
    }

    pub(super) fn validate_structure(&self, loaded: &LoadedScene) -> Result<(), String> {
        if self.transforms.len() != loaded.bindings.nodes.len()
            || loaded.bindings.nodes.values().any(|handle| {
                !self.transforms.contains_key(handle) || loaded.scene.node(*handle).is_none()
            })
        {
            return Err("The pose scene structure changed; rebuild its inspection runtime".into());
        }
        Ok(())
    }

    pub(super) fn capture(loaded: &LoadedScene) -> Result<Self, String> {
        let mut transforms = BTreeMap::new();
        let mut morph_weights = BTreeMap::new();
        for &handle in loaded.bindings.nodes.values() {
            let node = loaded
                .scene
                .node(handle)
                .ok_or("The pose node binding no longer exists")?;
            transforms.insert(
                handle,
                TransformDocument::from_runtime(&node.transform)
                    .map_err(|error| error.to_string())?,
            );
            if let Some(weights) = loaded.scene.morph_weights(handle) {
                if weights.iter().any(|weight| !weight.is_finite()) {
                    return Err("The authored Morph pose contains non-finite weights".into());
                }
                morph_weights.insert(handle, weights.to_vec());
            }
        }
        Ok(Self {
            scene_id: loaded.scene.id(),
            transforms,
            morph_weights,
        })
    }

    pub(super) fn restore(&self, loaded: &mut LoadedScene) {
        for (&handle, transform) in &self.transforms {
            write_transform(loaded, handle, transform);
        }
        for (&handle, weights) in &self.morph_weights {
            loaded.scene.set_morph_weights(handle, weights.clone());
        }
    }
}

/// The caller validates every action and target before entering this mutation.
/// All selected actions share one restoration pass. Disjoint target properties
/// can belong to one or several players and contribute to the same observed pose.
pub(super) fn sample_poses(
    loaded: &mut LoadedScene,
    baseline: &PoseBaseline,
    actions: &[(NodeHandle, &str, f32)],
) {
    // Clip audition intentionally ignores the scene sequence.
    let _ = loaded.scene.set_active_sequence(None);
    // Clear each mixer's restoration history before restoring the baseline.
    // Otherwise an old action could restore its rest TRS over authored
    // defaults on a subsequent sample. Morph requires explicit restoration:
    // the mixer currently tracks lost influences only for TRS properties.
    let mut mixers = std::mem::take(&mut loaded.scene.animation_mixers);
    for (_, mixer) in &mut mixers {
        let names = mixer.list_animations();
        for name in names {
            mixer.stop(&name);
        }
        mixer.enabled = true;
        mixer.time_scale = 1.0;
        mixer.update(0.0, &mut loaded.scene);
        let _ = mixer.drain_events();
        mixer.enabled = false;
    }
    baseline.restore(loaded);
    let mut selected_players = BTreeMap::<NodeHandle, f32>::new();
    for &(player, action, time) in actions {
        let mixer = mixers.get_mut(player).expect("validated animation player");
        mixer.enabled = true;
        selected_players
            .entry(player)
            .and_modify(|cursor| *cursor = cursor.max(time))
            .or_insert(time);
        mixer
            .action(action)
            .expect("validated animation action")
            .play()
            .set_time_scale(1.0)
            .set_weight(1.0)
            .set_time(time)
            .pause();
    }
    for (player, time) in selected_players {
        let mixer = mixers.get_mut(player).expect("configured animation player");
        mixer.time = time;
        // Configure all actions first, then evaluate each player once. Pausing
        // before update also keeps an exact Loop endpoint from wrapping to zero.
        mixer.update(0.0, &mut loaded.scene);
        let _ = mixer.drain_events();
    }
    loaded.scene.animation_mixers = mixers;
    loaded.scene.prepare_render();
}

fn validate_time(time: f32, label: &str) -> Result<(), String> {
    if time.is_finite() && time >= 0.0 {
        Ok(())
    } else {
        Err(format!("{label} must be finite and non-negative"))
    }
}

/// Build an ephemeral display/recording document from runtime local poses.
/// Rest transforms, startup actions, clips, assets, and other authoring data are
/// retained verbatim. This clone must not replace the authored scene wholesale.
#[must_use]
pub fn pose_document(document: &SceneDocument, loaded: &LoadedScene) -> SceneDocument {
    let mut posed = document.clone();
    update_pose_document(&mut posed, loaded);
    posed
}

/// Refresh a cached display document without copying clips or resource data.
/// Recreate the cache from the authoring document whenever authored data changes;
/// this function updates only runtime local TRS and Morph values.
pub fn update_pose_document(document: &mut SceneDocument, loaded: &LoadedScene) {
    for node in &mut document.nodes {
        let Some(&handle) = loaded.bindings.nodes.get(&node.id) else {
            continue;
        };
        let Some(runtime) = loaded.scene.node(handle) else {
            continue;
        };
        node.transform = TransformDocument {
            translation: runtime.transform.position.to_array(),
            rotation: runtime.transform.rotation.to_array(),
            scale: runtime.transform.scale.to_array(),
        };
        if let Some(weights) = loaded.scene.morph_weights(handle) {
            if let Some(current) = document.animation.morph_weights.get_mut(&node.id) {
                current.clear();
                current.extend_from_slice(weights);
            } else {
                document
                    .animation
                    .morph_weights
                    .insert(node.id.clone(), weights.to_vec());
            }
        }
    }
}

/// Apply a local pose to the dedicated authoring runtime, preserving its rest
/// pose and source bindings. Validation failures leave the runtime untouched.
pub fn set_transform(
    loaded: &mut LoadedScene,
    node: &str,
    pose: &TransformDocument,
) -> Result<(), String> {
    pose.validate().map_err(|error| error.to_string())?;
    let handle = *loaded
        .bindings
        .nodes
        .get(node)
        .filter(|&&handle| loaded.scene.node(handle).is_some())
        .ok_or("The pose node no longer exists")?;
    write_transform(loaded, handle, pose);
    loaded.scene.prepare_render();
    Ok(())
}

fn write_transform(loaded: &mut LoadedScene, handle: NodeHandle, pose: &TransformDocument) {
    loaded.scene.edit_node_transform(handle, |transform| {
        transform.position = Vec3::from_array(pose.translation);
        transform.rotation = Quat::from_array(pose.rotation);
        transform.scale = Vec3::from_array(pose.scale);
    });
}
