//! Versioned Shot metadata. Cameras, lenses and animation curves remain owned
//! by the scene; Shots retain references and output timing, never copies of them.

use std::collections::BTreeSet;

use myth_scene_io::SceneDocument;
use serde::{Deserialize, Serialize};

use crate::animation::inspection::ActionSelection;

pub const METADATA_KEY: &str = "myth.editor.previs.v1";
pub const SCHEMA_VERSION: u32 = 1;
pub const MAX_SHOTS: usize = 64;
pub const MAX_FRAMES: u32 = 36_000;
pub const MAX_ABSOLUTE_FRAME: u32 = 1_000_000;
pub const MAX_METADATA_BYTES: usize = 256 * 1024;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shot {
    pub id: String,
    pub name: String,
    pub camera: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sequence: Option<String>,
    pub actions: Vec<ActionSelection>,
    pub start_frame: u32,
    /// Exclusive: the default 0..120 range emits frames 0 through 119.
    pub end_frame: u32,
    pub fps: u32,
    pub width: u32,
    pub height: u32,
}

impl Default for Shot {
    fn default() -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            name: "Shot".into(),
            camera: String::new(),
            sequence: None,
            actions: Vec::new(),
            start_frame: 0,
            end_frame: 120,
            fps: 24,
            width: 1280,
            height: 720,
        }
    }
}

impl Shot {
    /// Structural validation is independent of whether referenced content still
    /// exists. Broken references may be saved and repaired without losing Shots.
    pub fn validate(&self) -> Result<(), String> {
        text(&self.id, 128, false, "Shot ID")?;
        text(&self.name, 256, false, "Shot name")?;
        text(&self.camera, 1024, true, "Camera reference")?;
        if let Some(sequence) = &self.sequence {
            text(sequence, 1024, false, "Sequence reference")?;
            if !self.actions.is_empty() {
                return Err("A Shot uses either one sequence or explicit clip actions; clear the actions before choosing a sequence.".into());
            }
        }
        if !(1..=120).contains(&self.fps) {
            return Err("Shot FPS must be between 1 and 120.".into());
        }
        let frames = self.end_frame.saturating_sub(self.start_frame);
        if !(1..=MAX_FRAMES).contains(&frames) {
            return Err("Shot end frame must be after its start; the range may contain at most 36000 frames.".into());
        }
        if self.end_frame > MAX_ABSOLUTE_FRAME {
            return Err("Shot end frame must not exceed 1000000, to retain distinct animation sample times.".into());
        }
        if !(64..=4096).contains(&self.width)
            || !(64..=4096).contains(&self.height)
            || u64::from(self.width) * u64::from(self.height) > 4096 * 2160
        {
            return Err(
                "Shot dimensions must be 64..4096 pixels with at most 4096 × 2160 total pixels."
                    .into(),
            );
        }
        if self.actions.len() > crate::animation::inspection::MAX_INSPECTION_ACTIONS {
            return Err("A Shot may reference at most 16 animation actions.".into());
        }
        for action in &self.actions {
            text(&action.player, 1024, false, "Animation player reference")?;
            text(&action.action, 1024, false, "Animation action reference")?;
        }
        Ok(())
    }

    #[must_use]
    pub fn frame_count(&self) -> u32 {
        self.end_frame.saturating_sub(self.start_frame)
    }

    #[must_use]
    pub fn duration_seconds(&self) -> f32 {
        self.frame_count() as f32 / self.fps.max(1) as f32
    }

    pub fn time_seconds(&self, frame: u32) -> Result<f32, String> {
        self.validate()?;
        if !(self.start_frame..self.end_frame).contains(&frame) {
            return Err(
                "Preview frame is outside the Shot's inclusive start / exclusive end range.".into(),
            );
        }
        Ok(frame as f32 / self.fps as f32)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PrevisDocument {
    pub version: u32,
    pub shots: Vec<Shot>,
}

impl Default for PrevisDocument {
    fn default() -> Self {
        Self {
            version: SCHEMA_VERSION,
            shots: Vec::new(),
        }
    }
}

impl PrevisDocument {
    pub fn validate(&self) -> Result<(), String> {
        if self.version != SCHEMA_VERSION {
            return Err("Unsupported Previs metadata version. Existing Shot data was kept.".into());
        }
        if self.shots.len() > MAX_SHOTS {
            return Err("A scene may contain at most 64 Shots.".into());
        }
        let mut ids = BTreeSet::new();
        for shot in &self.shots {
            shot.validate()?;
            if !ids.insert(&shot.id) {
                return Err("Previs Shot IDs must be unique.".into());
            }
        }
        if serde_json::to_vec(self)
            .map_err(|_| "Could not encode Previs metadata.")?
            .len()
            > MAX_METADATA_BYTES
        {
            return Err("Previs metadata exceeds the 256 KiB limit.".into());
        }
        Ok(())
    }
}

fn text(value: &str, max: usize, allow_empty: bool, label: &str) -> Result<(), String> {
    if (!allow_empty && value.trim().is_empty())
        || value.len() > max
        || value.chars().any(char::is_control)
    {
        return Err(format!(
            "{label} must fit within {max} bytes and contain no control characters."
        ));
    }
    Ok(())
}

pub fn read(document: &SceneDocument) -> Result<PrevisDocument, String> {
    let Some(value) = document.editor_metadata.get(METADATA_KEY) else {
        return Ok(PrevisDocument::default());
    };
    if value.get("version").and_then(serde_json::Value::as_u64) != Some(u64::from(SCHEMA_VERSION)) {
        return Err(
            "Unsupported or missing Previs metadata version. Existing Shot data was kept.".into(),
        );
    }
    if serde_json::to_vec(value)
        .map_err(|_| "Could not inspect Previs metadata.")?
        .len()
        > MAX_METADATA_BYTES
    {
        return Err("Previs metadata exceeds the 256 KiB limit.".into());
    }
    let result: PrevisDocument = serde_json::from_value(value.clone())
        .map_err(|_| "Invalid Previs metadata structure. Repair it before editing Shots; existing data was kept.")?;
    result.validate()?;
    Ok(result)
}

/// Return a candidate for EditorSession::apply_document. Never install or save
/// this directly from UI, and never replace unknown metadata with default data.
pub fn write(document: &SceneDocument, previs: &PrevisDocument) -> Result<SceneDocument, String> {
    read(document)?;
    previs.validate()?;
    let mut candidate = document.clone();
    if previs.shots.is_empty() {
        candidate.editor_metadata.remove(METADATA_KEY);
    } else {
        candidate.editor_metadata.insert(
            METADATA_KEY.into(),
            serde_json::to_value(previs).map_err(|_| "Could not encode Previs metadata.")?,
        );
    }
    candidate.validate().map_err(|error| error.to_string())?;
    Ok(candidate)
}

/// Resolve references against the current scene immediately before preview or
/// export. Deletion/reimport can invalidate a reference while preserving its Shot.
pub fn validate_references(document: &SceneDocument, shot: &Shot) -> Result<(), String> {
    shot.validate()?;
    if !document
        .nodes
        .iter()
        .any(|node| node.id == shot.camera && node.camera.is_some())
    {
        return Err("Choose an existing scene camera for this Shot.".into());
    }
    if let Some(id) = &shot.sequence {
        return document
            .animation
            .sequences
            .get(id)
            .ok_or_else(|| {
                "The Shot's sequence is missing. Select another sequence or choose clip actions."
                    .to_owned()
            })?
            .validate(&document.animation)
            .map_err(|error| error.to_string());
    }
    let mut selected_actions = BTreeSet::new();
    let mut properties = BTreeSet::new();
    for selection in &shot.actions {
        if !selected_actions.insert((&selection.player, &selection.action)) {
            return Err("Choose each animation action only once.".into());
        }
        let action = document
            .animation
            .players
            .get(&selection.player)
            .and_then(|player| player.actions.get(&selection.action))
            .ok_or(
                "A referenced animation action is missing. Reselect it or remove the reference.",
            )?;
        let clip = document
            .animation
            .clips
            .get(&action.clip)
            .ok_or("A referenced animation clip is missing.")?;
        if action.targets.len() != clip.tracks.len() {
            return Err("Animation targets do not match the referenced clip.".into());
        }
        for (target, track) in action.targets.iter().zip(&clip.tracks) {
            if !document.nodes.iter().any(|node| node.id == *target) {
                return Err("A referenced animation target is missing.".into());
            }
            if !properties.insert((target, track.property)) {
                return Err("Selected actions overlap on the same node and animation property. Choose non-overlapping actions.".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::session::{AddKind, EditorSession};

    #[test]
    fn shot_metadata_uses_scene_roundtrip_and_the_existing_undo_transaction() {
        let mut session = EditorSession::new(std::path::PathBuf::from(".")).unwrap();
        let camera = session.document.active_camera.clone().unwrap();
        session
            .document
            .editor_metadata
            .insert("other-tool".into(), serde_json::json!({"keep":true}));
        let before = session.document.clone();
        let previs = PrevisDocument {
            shots: vec![Shot {
                camera,
                ..Shot::default()
            }],
            ..PrevisDocument::default()
        };
        let candidate = write(&session.document, &previs).unwrap();
        assert_eq!(candidate.nodes, before.nodes);
        assert_eq!(candidate.animation, before.animation);
        assert_eq!(
            candidate.editor_metadata["other-tool"],
            before.editor_metadata["other-tool"]
        );
        session.apply_document("Create Shot", candidate).unwrap();
        let serialized = serde_json::to_string(&session.document).unwrap();
        let reopened = SceneDocument::from_json(&serialized).unwrap();
        assert_eq!(read(&reopened).unwrap(), previs);
        assert_eq!(session.undo_label(), Some("Create Shot"));
        assert!(session.undo());
        assert_eq!(session.document, before);
        assert!(session.redo());
        assert_eq!(read(&session.document).unwrap(), previs);
    }

    #[test]
    fn default_five_second_shot_contains_exactly_120_distinct_frame_times() {
        let shot = Shot::default();
        shot.validate().unwrap();
        assert_eq!(shot.frame_count(), 120);
        assert_eq!(shot.duration_seconds().to_bits(), 5.0_f32.to_bits());
        let frames: Vec<_> = (shot.start_frame..shot.end_frame)
            .map(|frame| shot.time_seconds(frame).unwrap())
            .collect();
        assert_eq!(frames.len(), 120);
        assert_eq!(frames[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(frames[119].to_bits(), (119.0_f32 / 24.0).to_bits());
        assert!(frames.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(shot.time_seconds(120).is_err());
    }

    #[test]
    fn broken_references_can_be_saved_then_repaired_but_cannot_be_sampled() {
        let mut session =
            EditorSession::from_document(SceneDocument::new(), ".".into(), None).unwrap();
        let mut shot = Shot {
            camera: "removed-camera".into(),
            ..Shot::default()
        };
        let previs = PrevisDocument {
            shots: vec![shot.clone()],
            ..PrevisDocument::default()
        };
        let document = write(&session.document, &previs).unwrap();
        assert_eq!(read(&document).unwrap(), previs);
        assert!(validate_references(&document, &shot).is_err());
        shot.camera = session.add(AddKind::Camera).unwrap();
        validate_references(&session.document, &shot).unwrap();
        shot.actions.push(ActionSelection {
            player: shot.camera.clone(),
            action: "missing-action".into(),
        });
        shot.validate().unwrap();
        assert!(validate_references(&session.document, &shot).is_err());
    }

    #[test]
    fn shot_sequence_reference_is_optional_exclusive_and_validated_before_render() {
        let mut session = EditorSession::new(".".into()).unwrap();
        let mut shot = Shot {
            camera: session.document.active_camera.clone().unwrap(),
            ..Default::default()
        };
        let legacy = serde_json::to_value(&shot).unwrap();
        assert!(legacy.get("sequence").is_none());
        assert_eq!(serde_json::from_value::<Shot>(legacy).unwrap(), shot);
        session.document.animation.sequences.insert(
            "main".into(),
            myth_scene_io::AnimationSequenceDocument {
                name: "Main sequence".into(),
                duration: 5.0,
                looping: false,
                tracks: vec![],
            },
        );
        shot.sequence = Some("main".into());
        validate_references(&session.document, &shot).unwrap();
        let saved = write(
            &session.document,
            &PrevisDocument {
                shots: vec![shot.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(read(&saved).unwrap().shots[0].sequence, shot.sequence);
        shot.actions.push(ActionSelection {
            player: "actor".into(),
            action: "Walk".into(),
        });
        assert!(shot.validate().unwrap_err().contains("either one sequence"));
        shot.actions.clear();
        shot.sequence = Some("missing".into());
        assert!(
            validate_references(&session.document, &shot)
                .unwrap_err()
                .contains("missing")
        );
    }

    #[test]
    fn shot_accepts_disjoint_actions_on_one_player_but_rejects_duplicates_and_overlap() {
        use myth_scene_io::{
            AnimationActionDocument, AnimationClipDocument, AnimationInterpolation,
            AnimationPlayerDocument, AnimationProperty, AnimationTrackDocument, AnimationValues,
            NodeDocument,
        };
        let session = EditorSession::new(".".into()).unwrap();
        let mut document = session.document;
        let camera = document.active_camera.clone().unwrap();
        let mut actor = NodeDocument::new("actor");
        actor.children.push("joint".into());
        document.nodes.extend([actor, NodeDocument::new("joint")]);
        document.roots.push("actor".into());
        for node in document
            .nodes
            .iter()
            .filter(|node| matches!(node.id.as_str(), "actor" | "joint"))
        {
            document
                .animation
                .rest_transforms
                .insert(node.id.clone(), node.transform.clone());
        }
        let mut player = AnimationPlayerDocument::default();
        for (name, target) in [
            ("Placement", "actor"),
            ("Walk", "joint"),
            ("Alternative", "joint"),
        ] {
            document.animation.clips.insert(
                name.into(),
                AnimationClipDocument {
                    name: name.into(),
                    duration: 1.0,
                    tracks: vec![AnimationTrackDocument {
                        property: AnimationProperty::Translation,
                        source_path: vec![target.into()],
                        interpolation: AnimationInterpolation::Linear,
                        times: vec![0.0, 1.0],
                        values: AnimationValues::Vector3(vec![[0.0; 3], [1.0; 3]]),
                    }],
                    events: vec![],
                },
            );
            player.actions.insert(
                name.into(),
                AnimationActionDocument::new(name, vec![target.into()]),
            );
        }
        document.animation.players.insert("actor".into(), player);
        document.validate().unwrap();
        let selection = |action: &str| ActionSelection {
            player: "actor".into(),
            action: action.into(),
        };
        let mut shot = Shot {
            camera,
            actions: vec![selection("Placement"), selection("Walk")],
            ..Default::default()
        };
        validate_references(&document, &shot).unwrap();
        let saved = write(
            &document,
            &PrevisDocument {
                shots: vec![shot.clone()],
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(read(&saved).unwrap().shots[0].actions, shot.actions);
        shot.actions.push(selection("Alternative"));
        assert!(
            validate_references(&document, &shot)
                .unwrap_err()
                .contains("overlap")
        );
        shot.actions = vec![selection("Walk"); 2];
        assert!(
            validate_references(&document, &shot)
                .unwrap_err()
                .contains("only once")
        );
        shot.actions = vec![selection("Walk"); 17];
        assert!(
            validate_references(&document, &shot)
                .unwrap_err()
                .contains("16")
        );
    }

    #[test]
    fn unsupported_or_malformed_metadata_cannot_be_overwritten_with_defaults() {
        for value in [
            serde_json::json!({"version":2,"shots":[]}),
            serde_json::json!({"version":1,"shots":"broken"}),
        ] {
            let mut document = SceneDocument::new();
            document.editor_metadata.insert(METADATA_KEY.into(), value);
            let before = document.clone();
            assert!(read(&document).is_err());
            assert!(write(&document, &PrevisDocument::default()).is_err());
            assert_eq!(document, before);
        }
    }

    #[test]
    fn shot_limits_reject_invalid_ranges_dimensions_and_duplicate_identities() {
        for shot in [
            Shot {
                fps: 0,
                ..Shot::default()
            },
            Shot {
                start_frame: 120,
                end_frame: 120,
                ..Shot::default()
            },
            Shot {
                end_frame: MAX_FRAMES + 1,
                ..Shot::default()
            },
            Shot {
                start_frame: MAX_ABSOLUTE_FRAME,
                end_frame: MAX_ABSOLUTE_FRAME + 1,
                ..Shot::default()
            },
            Shot {
                width: 4096,
                height: 4096,
                ..Shot::default()
            },
        ] {
            assert!(shot.validate().is_err());
        }
        let shot = Shot::default();
        assert!(
            PrevisDocument {
                shots: vec![shot.clone(), shot],
                ..PrevisDocument::default()
            }
            .validate()
            .is_err()
        );
    }
}
