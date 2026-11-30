#![cfg(not(target_arch = "wasm32"))]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use myth_animation::PlaybackPolicy;
use myth_resources::Input;
use myth_scene_io::*;

struct Directory(PathBuf);
impl Directory {
    fn new() -> Self {
        let path =
            std::env::temp_dir().join(format!("myth-animation-files-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Directory {
    fn drop(&mut self) {
        assert_eq!(self.0.parent(), Some(std::env::temp_dir().as_path()));
        assert!(
            self.0
                .file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with("myth-animation-files-")
        );
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scene() -> SceneDocument {
    let mut document = SceneDocument::new();
    document.nodes.push(NodeDocument::new("root"));
    document.roots.push("root".into());
    document
        .animation
        .rest_transforms
        .insert("root".into(), TransformDocument::default());
    document.animation.clips.insert(
        "move".into(),
        AnimationClipDocument {
            name: "Move".into(),
            duration: 1.0,
            tracks: vec![AnimationTrackDocument {
                property: AnimationProperty::Translation,
                source_path: vec!["original source name".into()],
                interpolation: AnimationInterpolation::Linear,
                times: vec![-0.0, 1.0],
                values: AnimationValues::Vector3(vec![[0.0; 3], [0.0, 4.0, 0.0]]),
            }],
            events: vec![AnimationEventDocument {
                time: 0.25,
                name: "quarter".into(),
            }],
        },
    );
    let action = AnimationActionDocument::new("move", vec!["root".into()]);
    let mut alias = action.clone();
    alias.enabled = false;
    document.animation.players.insert(
        "root".into(),
        AnimationPlayerDocument {
            actions: BTreeMap::from([("Move".into(), action), ("Alias".into(), alias)]),
            ..Default::default()
        },
    );
    document
}

#[test]
fn version_five_native_scene_upgrades_behavior_identity_without_rewriting_samples() {
    let directory = Directory::new();
    let path = directory.0.join("legacy.mythscene");
    let mut document = scene();
    document.behaviors.push(BehaviorDocument::new(
        "project.unavailable",
        1,
        serde_json::json!({"keep": true}),
    ));
    document.save_to_file(&path).unwrap();
    let stored = SceneFileDocument::read_from_file(&path).unwrap();
    let sources = stored.animation_sources();
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    value["version"] = 5.into();
    for key in ["id", "owner", "enabled", "phase"] {
        value["behaviors"][0].as_object_mut().unwrap().remove(key);
    }
    let upgraded = SceneFileDocument::from_json(&value.to_string()).unwrap();
    assert_eq!(upgraded.animation_sources(), sources);
    let hydrated = upgraded.hydrate(&directory.0).unwrap();
    assert_eq!(hydrated.version, SCENE_VERSION);
    assert_eq!(hydrated.animation, document.animation);
    assert_eq!(hydrated.behaviors[0].id, "legacy/behavior/0");
    assert_eq!(hydrated.behaviors[0].params, document.behaviors[0].params);
}

#[test]
fn version_six_native_scene_preserves_samples_and_explicit_behavior_identity() {
    let directory = Directory::new();
    let path = directory.0.join("version-six.mythscene");
    let mut document = scene();
    let mut behavior =
        BehaviorDocument::new("project.unavailable", 3, serde_json::json!({"keep": true}));
    behavior.id = "authored/animation-controller".into();
    behavior.owner = BehaviorOwner::Node("root".into());
    behavior.enabled = false;
    behavior.phase = BehaviorPhase::AfterAnimation;
    behavior.state = Some(serde_json::json!({"elapsed": 0.25}));
    behavior.node_refs.insert("target".into(), "root".into());
    document.behaviors.push(behavior);
    document.save_to_file(&path).unwrap();
    let stored = SceneFileDocument::read_from_file(&path).unwrap();
    let sources = stored.animation_sources();
    assert_eq!(sources.len(), 1);
    let mut value: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    value["version"] = 6.into();
    let upgraded = SceneFileDocument::from_json(&value.to_string()).unwrap();
    assert_eq!(upgraded.animation_sources(), sources);
    let hydrated = upgraded.hydrate(&directory.0).unwrap();
    assert_eq!(hydrated.version, SCENE_VERSION);
    assert_eq!(hydrated.animation, document.animation);
    assert_eq!(hydrated.behaviors, document.behaviors);
}

fn add_sample_variants(document: &mut SceneDocument) {
    let mut tracks = Vec::new();
    for interpolation in [
        AnimationInterpolation::Linear,
        AnimationInterpolation::Step,
        AnimationInterpolation::CubicSpline,
    ] {
        let rows = if interpolation == AnimationInterpolation::CubicSpline {
            6
        } else {
            2
        };
        for (property, values) in [
            (
                AnimationProperty::Translation,
                AnimationValues::Vector3(vec![[0.1, -0.0, -0.3]; rows]),
            ),
            (
                AnimationProperty::Scale,
                AnimationValues::Vector3(vec![[1.0, 1.2, 1.0]; rows]),
            ),
            (
                AnimationProperty::Rotation,
                AnimationValues::Quaternion(
                    (0..rows)
                        .map(|index| {
                            if rows == 6 && index % 3 != 1 {
                                [0.2, -0.1, -0.0, 0.0]
                            } else {
                                [0.0, 0.0, 0.0, 1.0]
                            }
                        })
                        .collect(),
                ),
            ),
            (
                AnimationProperty::Weights,
                AnimationValues::MorphWeights(vec![vec![0.1, -0.0, 0.75]; rows]),
            ),
        ] {
            tracks.push(AnimationTrackDocument {
                property,
                source_path: vec!["source".into()],
                interpolation,
                times: vec![-0.0, 1.0],
                values,
            });
        }
    }
    document.animation.clips.insert(
        "all-kinds".into(),
        AnimationClipDocument {
            name: "All samples".into(),
            duration: 1.0,
            tracks,
            events: Vec::new(),
        },
    );
    document.validate().unwrap();
}

fn sample_bits(document: &SceneDocument) -> Vec<u32> {
    let mut result = Vec::new();
    for clip in document.animation.clips.values() {
        for track in &clip.tracks {
            result.extend(track.times.iter().map(|value| value.to_bits()));
            match &track.values {
                AnimationValues::Vector3(values) => {
                    result.extend(values.iter().flatten().map(|value| value.to_bits()));
                }
                AnimationValues::Quaternion(values) => {
                    result.extend(values.iter().flatten().map(|value| value.to_bits()));
                }
                AnimationValues::MorphWeights(values) => {
                    result.extend(values.iter().flatten().map(|value| value.to_bits()));
                }
            }
        }
    }
    result
}

#[test]
fn native_files_preserve_all_samples_and_leave_descriptions_readable() {
    let directory = Directory::new();
    let path = directory.0.join("scene.myth-scene.json");
    let mut document = scene();
    add_sample_variants(&mut document);
    let duplicate = document.animation.clips["all-kinds"].clone();
    document
        .animation
        .clips
        .insert("separate-id-same-samples".into(), duplicate);
    document.save_to_file(&path).unwrap();
    let json = std::fs::read_to_string(&path).unwrap();
    assert!(!json.contains("\"times\""));
    assert!(!json.contains("\"values\""));
    assert!(json.contains("original source name"));
    assert!(json.contains("quarter"));
    let wire = SceneFileDocument::from_json(&json).unwrap();
    let sources = wire.animation_sources();
    assert_eq!(sources.len(), 3);
    assert_eq!(sources["all-kinds"], sources["separate-id-same-samples"]);
    assert_eq!(
        std::fs::read_dir(directory.0.join("scene.myth-scene.json.assets"))
            .unwrap()
            .count(),
        2
    );
    let restored = wire.hydrate(&directory.0).unwrap();
    assert_eq!(restored, document);
    assert_eq!(sample_bits(&restored), sample_bits(&document));
    document.save_to_file(&path).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), json);
    assert_eq!(SceneDocument::read_from_file(&path).unwrap(), document);
}

#[tokio::test]
async fn loaded_save_defaults_to_native_and_save_as_is_independently_loadable() {
    let directory = Directory::new();
    let document = scene();
    let mut loaded = document.instantiate(&directory.0).await.unwrap();
    let original = directory.0.join("original.json");
    loaded.save_to_file(&original).unwrap();
    assert_eq!(
        SceneFileDocument::read_from_file(&original)
            .unwrap()
            .animation_sources()
            .len(),
        1
    );
    let target = directory.0.join("relocated");
    std::fs::create_dir(&target).unwrap();
    let destination = target.join("saved.json");
    loaded.save_to_file(&destination).unwrap();
    let old_sources = SceneFileDocument::read_from_file(&original)
        .unwrap()
        .animation_sources();
    for source in old_sources.values() {
        std::fs::remove_file(directory.0.join(&source.uri)).unwrap();
    }
    let mut reopened = SceneDocument::load_from_file(&destination).await.unwrap();
    assert_eq!(reopened.snapshot().unwrap().animation, document.animation);
    let root = reopened.node("root").unwrap();
    reopened.scene.update(&Input::default(), 0.5);
    assert!((reopened.scene.node(root).unwrap().transform.position.y - 2.0).abs() < 0.0001);
    assert_eq!(
        reopened.scene.animation_mixers[root].events()[0].name,
        "quarter"
    );
    assert_eq!(
        reopened.snapshot().unwrap().animation.players,
        document.animation.players
    );
}

#[tokio::test]
async fn loaded_save_preserves_action_settings_without_playback_progress() {
    let directory = Directory::new();
    let mut document = scene();
    document
        .animation
        .players
        .get_mut("root")
        .unwrap()
        .actions
        .get_mut("Move")
        .unwrap()
        .start_time = 1.0;
    let mut loaded = document.instantiate(&directory.0).await.unwrap();
    let root = loaded.node("root").unwrap();
    let mixer = loaded.scene.animation_mixers.get_mut(root).unwrap();
    mixer
        .action("Move")
        .unwrap()
        .set_time(0.5)
        .set_playback_policy(PlaybackPolicy::FrameCrossings)
        .set_loop_limit(Some(2))
        .set_event_layer(7);
    mixer
        .action("Alias")
        .unwrap()
        .set_playback_policy(PlaybackPolicy::FrameCrossings)
        .set_loop_limit(Some(0))
        .set_event_layer(9);
    let input = Input::default();
    loaded.scene.update(&input, 0.875);
    let mixer = &loaded.scene.animation_mixers[root];
    assert_eq!(mixer.get_action("Move").unwrap().completed_crossings(), 1);
    assert_eq!(mixer.events().len(), 1);

    let path = directory.0.join("playback.mythscene");
    loaded.save_to_file(&path).unwrap();
    let mut reopened = SceneDocument::load_from_file(&path).await.unwrap();
    let root = reopened.node("root").unwrap();
    let mixer = &reopened.scene.animation_mixers[root];
    let action = mixer.get_action("Move").unwrap();
    assert_eq!(action.playback_policy(), PlaybackPolicy::FrameCrossings);
    assert_eq!(action.loop_limit(), Some(2));
    assert_eq!(action.event_layer, 7);
    assert_eq!(action.completed_crossings(), 0);
    assert!((action.time - 1.0).abs() < f32::EPSILON);
    assert!(mixer.events().is_empty());
    let alias = mixer.get_action("Alias").unwrap();
    assert_eq!(alias.playback_policy(), PlaybackPolicy::FrameCrossings);
    assert_eq!(alias.loop_limit(), Some(0));
    assert_eq!(alias.event_layer, 9);
    assert!(!alias.enabled && alias.is_finished());

    reopened.scene.update(&input, 0.125);
    let mixer = &reopened.scene.animation_mixers[root];
    let action = mixer.get_action("Move").unwrap();
    assert_eq!(action.completed_crossings(), 1);
    assert!(!action.is_finished());
    reopened.scene.update(&input, 0.25);
    let events = reopened.scene.animation_mixers[root].events();
    assert_eq!(events.len(), 1);
    assert_eq!(events[0].name, "quarter");
    assert_eq!(events[0].context.layer, 7);
    reopened.scene.update(&input, 0.625);
    let action = reopened.scene.animation_mixers[root]
        .get_action("Move")
        .unwrap();
    assert_eq!(action.completed_crossings(), 2);
    assert!(action.is_finished());
}

#[test]
fn inline_export_and_legacy_files_remain_supported_without_sidecar_io() {
    let directory = Directory::new();
    let document = scene();
    let path = directory.0.join("inline.json");
    document
        .save_to_file_with_options(
            &path,
            &SceneSaveOptions {
                animation_storage: AnimationStorage::Inline,
            },
        )
        .unwrap();
    let json = std::fs::read_to_string(&path).unwrap();
    assert!(
        SceneFileDocument::from_json(&json)
            .unwrap()
            .animation_sources()
            .is_empty()
    );
    assert_eq!(SceneDocument::from_json(&json).unwrap(), document);
    assert_eq!(std::fs::read_dir(&directory.0).unwrap().count(), 1);
    for version in [2, 3, 4] {
        let legacy = json.replace(
            &format!("\"version\": {SCENE_VERSION}"),
            &format!("\"version\": {version}"),
        );
        assert_eq!(
            SceneFileDocument::from_json(&legacy)
                .unwrap()
                .hydrate(Path::new("unused-base"))
                .unwrap(),
            document
        );
    }
    let mut legacy = serde_json::to_value(SceneDocument::new()).unwrap();
    legacy["version"] = 1.into();
    for field in ["animation", "behaviors", "world_markers"] {
        legacy.as_object_mut().unwrap().remove(field);
    }
    assert_eq!(
        SceneFileDocument::from_json(&legacy.to_string())
            .unwrap()
            .hydrate(Path::new("unused-base"))
            .unwrap(),
        SceneDocument::new()
    );
    assert_eq!(
        SceneDocument::from_json(&document.to_json().unwrap()).unwrap(),
        document
    );
}

#[test]
fn version_four_native_animation_descriptions_upgrade_without_losing_sidecars() {
    let directory = Directory::new();
    let document = scene();
    let path = directory.0.join("native-v4.json");
    document.save_to_file(&path).unwrap();
    let current = SceneFileDocument::read_from_file(&path).unwrap();
    let sources = current.animation_sources();
    assert!(!sources.is_empty());
    let mut legacy: serde_json::Value = serde_json::from_str(&current.to_json().unwrap()).unwrap();
    legacy["version"] = 4.into();
    let migrated = SceneFileDocument::from_json(&legacy.to_string()).unwrap();
    assert_eq!(migrated.animation_sources(), sources);
    assert_eq!(migrated.hydrate(&directory.0).unwrap(), document);
}

#[tokio::test]
async fn destination_content_conflict_preserves_old_scene_and_runtime_bindings() {
    let directory = Directory::new();
    let document = scene();
    let prepared = directory.0.join("prepared.json");
    document.save_to_file(&prepared).unwrap();
    let source = SceneFileDocument::read_from_file(&prepared)
        .unwrap()
        .animation_sources()
        .remove("move")
        .unwrap();
    let destination = directory.0.join("existing.json");
    SceneDocument::new().save_to_file(&destination).unwrap();
    let old_json = std::fs::read(&destination).unwrap();
    let target = directory.0.join("existing.json.assets");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(
        target.join(format!("{}.myth-animation", source.sha256)),
        b"corrupt existing content",
    )
    .unwrap();
    let mut loaded = document.instantiate(&directory.0).await.unwrap();
    let before = loaded.snapshot().unwrap();
    let bindings_before = loaded.bindings.animation.clone();
    assert!(loaded.save_to_file(&destination).is_err());
    assert_eq!(std::fs::read(&destination).unwrap(), old_json);
    assert_eq!(
        SceneDocument::read_from_file(&destination).unwrap(),
        SceneDocument::new()
    );
    assert_eq!(loaded.bindings.animation, bindings_before);
    assert_eq!(loaded.snapshot().unwrap(), before);
}

#[test]
fn corruption_missing_files_and_descriptor_disagreement_are_rejected() {
    let directory = Directory::new();
    let path = directory.0.join("scene.json");
    scene().save_to_file(&path).unwrap();
    let json = std::fs::read_to_string(&path).unwrap();
    let wire = SceneFileDocument::from_json(&json).unwrap();
    let source = wire.animation_sources().remove("move").unwrap();
    let file = directory.0.join(&source.uri);
    let original = std::fs::read(&file).unwrap();
    for bytes in [&original[..original.len() - 1], b"bad file"] {
        std::fs::write(&file, bytes).unwrap();
        assert!(wire.hydrate(&directory.0).is_err());
    }
    std::fs::write(&file, &original).unwrap();
    let mut changed: serde_json::Value = serde_json::from_str(&json).unwrap();
    changed["animation"]["clips"]["move"]["tracks"][0]["property"] = "rotation".into();
    assert!(
        SceneFileDocument::from_json(&changed.to_string())
            .unwrap()
            .hydrate(&directory.0)
            .is_err()
    );
    let mut changed: serde_json::Value = serde_json::from_str(&json).unwrap();
    changed["animation"]["clips"]["move"]["samples"]["byte_length"] =
        (512_u64 * 1024 * 1024 + 1).into();
    assert!(SceneFileDocument::from_json(&changed.to_string()).is_err());
    let mut changed: serde_json::Value = serde_json::from_str(&json).unwrap();
    changed["animation"]["clips"]["move"]["samples"]["byte_length"] =
        (512_u64 * 1024 * 1024).into();
    let repeated = changed["animation"]["clips"]["move"].clone();
    changed["animation"]["clips"]["second"] = repeated.clone();
    changed["animation"]["clips"]["third"] = repeated;
    let error = SceneFileDocument::from_json(&changed.to_string()).unwrap_err();
    assert!(error.to_string().contains("1 GiB"));
    std::fs::remove_file(&file).unwrap();
    assert!(SceneDocument::read_from_file(&path).is_err());
    assert!(SceneFileDocument::read_from_file(&path).is_ok());
}

#[test]
#[allow(
    clippy::cast_precision_loss,
    reason = "fixture indices are below 2^24 and exactly representable"
)]
fn native_animation_saves_a_scene_whose_inline_json_exceeds_64_mib() {
    let directory = Directory::new();
    let mut document = scene();
    let clip = document.animation.clips.get_mut("move").unwrap();
    clip.duration = 700_000.0;
    clip.tracks[0].times = (0_u32..700_000).map(|index| index as f32).collect();
    clip.tracks[0].values =
        AnimationValues::Vector3(vec![[0.123_456_79, -0.123_456_79, 0.333_333_34]; 700_000]);
    let inline = directory.0.join("inline-too-large.json");
    let error = document
        .save_to_file_with_options(
            &inline,
            &SceneSaveOptions {
                animation_storage: AnimationStorage::Inline,
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("64 MiB"));
    assert!(!inline.exists());
    let path = directory.0.join("large-native.json");
    document.save_to_file(&path).unwrap();
    assert!(std::fs::metadata(&path).unwrap().len() < 32 * 1024);
    let restored = SceneDocument::read_from_file(&path).unwrap();
    assert_eq!(sample_bits(&restored), sample_bits(&document));
    assert_eq!(restored.animation, document.animation);
}
