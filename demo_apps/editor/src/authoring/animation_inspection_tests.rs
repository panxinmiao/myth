//! Exact comparisons ensure inspection preserves stored values and derivatives.
#![allow(clippy::float_cmp)]

use myth_scene_io::{
    AnimationClipDocument, AnimationTrackDocument, NodeDocument, TransformDocument,
};

use super::*;

fn document() -> SceneDocument {
    let mut document = SceneDocument::new();
    for id in [
        "player-a", "player-b", "joint-a", "joint-b", "morph-a", "morph-b",
    ] {
        let mut node = NodeDocument::new(id);
        node.name = Some("Repeated imported node name".into());
        document.nodes.push(node);
        document.roots.push(id.into());
    }
    for id in ["joint-a", "joint-b"] {
        document
            .animation
            .rest_transforms
            .insert(id.into(), TransformDocument::default());
    }
    for id in ["morph-a", "morph-b"] {
        document
            .animation
            .morph_weights
            .insert(id.into(), vec![0.0; 40]);
    }
    let weights = |offset: f32| {
        (0u16..40)
            .map(|component| offset + f32::from(component))
            .collect()
    };
    document.animation.clips.insert(
        "shared".into(),
        AnimationClipDocument {
            name: "Imported clip label (not an action name)".into(),
            duration: 2.0,
            tracks: vec![
                AnimationTrackDocument {
                    property: AnimationProperty::Translation,
                    source_path: vec!["Armature".into(), "Repeated imported node name".into()],
                    interpolation: AnimationInterpolation::Linear,
                    times: vec![0.0, 1.0, 1.0 + f32::EPSILON, 2.0],
                    values: AnimationValues::Vector3(vec![
                        [0.0; 3],
                        [1.0, 2.0, 3.0],
                        [4.0, 5.0, 6.0],
                        [7.0, 8.0, 9.0],
                    ]),
                },
                AnimationTrackDocument {
                    property: AnimationProperty::Rotation,
                    source_path: vec!["Armature".into(), "Repeated imported node name".into()],
                    interpolation: AnimationInterpolation::CubicSpline,
                    times: vec![0.0, 2.0],
                    values: AnimationValues::Quaternion(vec![
                        [0.0; 4],
                        [0.0, 0.0, 0.0, 1.0],
                        [0.0, 0.25, 0.0, 0.0],
                        [0.0, -0.5, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0; 4],
                    ]),
                },
                AnimationTrackDocument {
                    property: AnimationProperty::Weights,
                    source_path: vec!["Face".into()],
                    interpolation: AnimationInterpolation::CubicSpline,
                    times: vec![0.0, 2.0],
                    values: AnimationValues::MorphWeights(vec![
                        weights(-50.0),
                        weights(0.25),
                        weights(-10.0),
                        weights(-30.0),
                        weights(0.75),
                        weights(5.0),
                    ]),
                },
            ],
            events: Vec::new(),
        },
    );
    document.animation.clips.insert(
        "unbound".into(),
        AnimationClipDocument {
            name: "No actions".into(),
            duration: 0.0,
            tracks: Vec::new(),
            events: Vec::new(),
        },
    );
    for (player_id, joint, morph) in [
        ("player-a", "joint-a", "morph-a"),
        ("player-b", "joint-b", "morph-b"),
    ] {
        let mut player = AnimationPlayerDocument::default();
        let mut action =
            AnimationActionDocument::new("shared", vec![joint.into(), joint.into(), morph.into()]);
        if player_id == "player-a" {
            player.enabled = false;
            player.time_scale = 0.0;
            action.enabled = false;
            action.paused = true;
            action.weight = 0.0;
        } else {
            action.loop_mode = AnimationLoopMode::Once;
            action.time_scale = -0.5;
            action.start_time = 2.0;
        }
        player.actions.insert("Runtime action 名称".into(), action);
        document.animation.players.insert(player_id.into(), player);
    }
    document.validate().unwrap();
    document
}

fn request(value: Value) -> AnimationInspectionRequest {
    serde_json::from_value(value).unwrap()
}

fn selector(player: &str) -> Value {
    json!({"player":player,"action":"Runtime action 名称"})
}

fn inspect(document: &SceneDocument, args: Value) -> AnimationInspection {
    inspect_animation(document, &request(args)).unwrap()
}

#[test]
fn binding_pages_keep_exact_action_identity_and_authored_startup_policy() {
    let document = document();
    let original = document.clone();
    let first = inspect(
        &document,
        json!({"view":"bindings","clip_id":"shared","limit":1}),
    );
    assert_eq!(first.clip.binding_count, 2);
    assert_eq!(first.clip.key_count, 8);
    assert!(first.binding.is_none());
    let AnimationInspectionPage::Bindings {
        bindings,
        next_offset,
        total,
        ..
    } = first.page
    else {
        panic!("bindings page");
    };
    assert_eq!(total, 2);
    assert_eq!(next_offset, Some(1));
    assert_eq!(bindings[0].selector.player, "player-a");
    assert_eq!(bindings[0].selector.action, "Runtime action 名称");
    assert!(!bindings[0].player_enabled);
    assert!(!bindings[0].action_enabled);
    assert!(bindings[0].action_paused);
    assert_eq!(bindings[0].player_time_scale, 0.0);
    assert_eq!(bindings[0].weight, 0.0);
    let second = inspect(
        &document,
        json!({"view":"bindings","clip_id":"shared","offset":1,"limit":1}),
    );
    let AnimationInspectionPage::Bindings {
        bindings,
        next_offset,
        ..
    } = second.page
    else {
        panic!("bindings page");
    };
    assert_eq!(bindings[0].selector.player, "player-b");
    assert_eq!(bindings[0].action_time_scale, -0.5);
    assert_eq!(bindings[0].loop_mode, AnimationLoopMode::Once);
    assert_eq!(bindings[0].start_time, 2.0);
    assert!(next_offset.is_none());
    assert_eq!(document, original);
}

#[test]
fn shared_clip_requires_explicit_binding_and_rebinding_uses_current_target_ids() {
    let mut document = document();
    let unbound = inspect(
        &document,
        json!({"view":"tracks","clip_id":"shared","limit":1}),
    );
    let AnimationInspectionPage::Tracks { tracks, .. } = unbound.page else {
        panic!("tracks page");
    };
    assert!(tracks[0].target_node.is_none());
    assert_eq!(
        tracks[0].source_path_tail.last().unwrap(),
        "Repeated imported node name"
    );
    for (player, expected) in [("player-a", "joint-a"), ("player-b", "joint-b")] {
        let response = inspect(
            &document,
            json!({"view":"tracks","clip_id":"shared","selector":selector(player),"limit":1}),
        );
        assert_eq!(response.binding.unwrap().selector.player, player);
        let AnimationInspectionPage::Tracks {
            tracks,
            next_offset,
            ..
        } = response.page
        else {
            panic!("tracks page");
        };
        assert_eq!(tracks[0].target_node.as_deref(), Some(expected));
        assert_eq!(next_offset, Some(1));
    }
    document.nodes.push(NodeDocument::new("joint-rebound"));
    document.roots.push("joint-rebound".into());
    document
        .animation
        .rest_transforms
        .insert("joint-rebound".into(), TransformDocument::default());
    document
        .animation
        .players
        .get_mut("player-a")
        .unwrap()
        .actions
        .get_mut("Runtime action 名称")
        .unwrap()
        .targets[0] = "joint-rebound".into();
    document.validate().unwrap();
    let original = document.clone();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":0,"selector":selector("player-a"),"limit":1}),
    );
    let AnimationInspectionPage::Keys { track, .. } = response.page else {
        panic!("keys page");
    };
    assert_eq!(track.target_node.as_deref(), Some("joint-rebound"));
    assert_eq!(document, original);
}

#[test]
fn inclusive_time_range_preserves_nearby_keys_and_absolute_pagination_indices() {
    let document = document();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":0,
        "time_range":{"start":1.0,"end":1.0 + f32::EPSILON},"limit":1}),
    );
    let AnimationInspectionPage::Keys {
        keys,
        range_start_key,
        range_end_key_exclusive,
        next_start_key,
        components,
        ..
    } = response.page
    else {
        panic!("keys page");
    };
    assert_eq!((range_start_key, range_end_key_exclusive), (1, 3));
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].index, 1);
    assert_eq!(keys[0].time, 1.0);
    assert_eq!(next_start_key, Some(2));
    assert!(components.is_none());
    assert!(keys[0].in_tangent.is_none());
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":0,"start_key":2,
        "time_range":{"start":1.0,"end":1.0 + f32::EPSILON},"limit":1}),
    );
    let AnimationInspectionPage::Keys {
        keys,
        next_start_key,
        ..
    } = response.page
    else {
        panic!("keys page");
    };
    assert_eq!(keys[0].index, 2);
    assert_eq!(keys[0].time, 1.0 + f32::EPSILON);
    assert_eq!(
        keys[0].value,
        InspectedAnimationValue::Vector3([4.0, 5.0, 6.0])
    );
    assert!(next_start_key.is_none());
    for value in [
        json!({"view":"keys","clip_id":"shared","track_index":0,"start_key":4}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"time_range":{"start":3,"end":8}}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"start_key":3,"time_range":{"start":0,"end":0.5}}),
    ] {
        let response = inspect(&document, value);
        let AnimationInspectionPage::Keys {
            keys,
            next_start_key,
            ..
        } = response.page
        else {
            panic!("keys page");
        };
        assert!(keys.is_empty());
        assert!(next_start_key.is_none());
    }
}

#[test]
fn cubic_rotation_keys_preserve_derivatives_and_do_not_count_tangents_as_frames() {
    let document = document();
    let original = document.clone();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":1,"selector":selector("player-a")}),
    );
    let AnimationInspectionPage::Keys { keys, track, .. } = response.page else {
        panic!("keys page");
    };
    assert_eq!(keys.len(), 2);
    assert_eq!(track.key_count, 2);
    assert_eq!(track.interpolation, AnimationInterpolation::CubicSpline);
    assert_eq!(
        keys[0].in_tangent,
        Some(InspectedAnimationValue::Quaternion([0.0; 4]))
    );
    assert_eq!(
        keys[0].value,
        InspectedAnimationValue::Quaternion([0.0, 0.0, 0.0, 1.0])
    );
    assert_eq!(
        keys[0].out_tangent,
        Some(InspectedAnimationValue::Quaternion([0.0, 0.25, 0.0, 0.0]))
    );
    assert_eq!(
        keys[1].in_tangent,
        Some(InspectedAnimationValue::Quaternion([0.0, -0.5, 0.0, 0.0]))
    );
    assert_eq!(
        keys[1].value,
        InspectedAnimationValue::Quaternion([0.0, 1.0, 0.0, 0.0])
    );
    assert_eq!(document, original);
}

#[test]
fn morph_pages_slice_value_and_both_tangents_without_clamping_or_dumping_all_components() {
    let document = document();
    let original = document.clone();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":2,"selector":selector("player-a"),
        "start_key":0,"limit":1,"component_offset":10,"component_limit":16}),
    );
    let AnimationInspectionPage::Keys {
        keys,
        track,
        components,
        next_start_key,
        ..
    } = response.page
    else {
        panic!("keys page");
    };
    assert_eq!(next_start_key, Some(1));
    assert_eq!(track.target_node.as_deref(), Some("morph-a"));
    assert_eq!(track.morph_binding_compatible, Some(true));
    assert_eq!(track.target_morph_component_count, Some(40));
    assert_eq!(
        components,
        Some(MorphComponentWindow {
            offset: 10,
            count: 16,
            total: 40,
            next_offset: Some(26)
        })
    );
    let expected = |offset: f32| {
        InspectedAnimationValue::Weights(
            (10u16..26).map(|index| offset + f32::from(index)).collect(),
        )
    };
    assert_eq!(keys[0].value, expected(0.25));
    assert_eq!(keys[0].in_tangent, Some(expected(-50.0)));
    assert_eq!(keys[0].out_tangent, Some(expected(-10.0)));
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":2,
        "start_key":1,"limit":1,"component_offset":39,"component_limit":16}),
    );
    let AnimationInspectionPage::Keys {
        keys,
        components,
        next_start_key,
        ..
    } = response.page
    else {
        panic!("keys page");
    };
    assert_eq!(
        components,
        Some(MorphComponentWindow {
            offset: 39,
            count: 1,
            total: 40,
            next_offset: None
        })
    );
    assert_eq!(keys[0].value, InspectedAnimationValue::Weights(vec![39.75]));
    assert!(next_start_key.is_none());
    assert_eq!(document, original);
}

#[test]
fn step_and_linear_morph_pages_return_stored_values_without_fabricating_tangents() {
    let mut document = document();
    let clip = document.animation.clips.get_mut("shared").unwrap();
    clip.tracks[0].interpolation = AnimationInterpolation::Step;
    let morph = &mut clip.tracks[2];
    let AnimationValues::MorphWeights(values) = &morph.values else {
        panic!("Morph track");
    };
    morph.values = AnimationValues::MorphWeights(vec![values[1].clone(), values[4].clone()]);
    morph.interpolation = AnimationInterpolation::Linear;
    document.validate().unwrap();
    let original = document.clone();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":0,"start_key":1,"limit":1}),
    );
    let AnimationInspectionPage::Keys { track, keys, .. } = response.page else {
        panic!("keys page");
    };
    assert_eq!(track.interpolation, AnimationInterpolation::Step);
    assert_eq!(
        keys[0].value,
        InspectedAnimationValue::Vector3([1.0, 2.0, 3.0])
    );
    assert!(keys[0].in_tangent.is_none() && keys[0].out_tangent.is_none());
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":2,
        "selector":selector("player-b"),"limit":1,"component_offset":16,"component_limit":4}),
    );
    let AnimationInspectionPage::Keys { track, keys, .. } = response.page else {
        panic!("keys page");
    };
    assert_eq!(track.target_node.as_deref(), Some("morph-b"));
    assert_eq!(
        keys[0].value,
        InspectedAnimationValue::Weights(vec![16.25, 17.25, 18.25, 19.25])
    );
    assert!(keys[0].in_tangent.is_none() && keys[0].out_tangent.is_none());
    assert_eq!(document, original);
}

#[test]
fn invalid_indices_selectors_and_ranges_fail_without_mutating_document() {
    let document = document();
    let original = document.clone();
    for args in [
        json!({"view":"bindings","clip_id":"missing"}),
        json!({"view":"bindings","clip_id":"shared","offset":3}),
        json!({"view":"tracks","clip_id":"shared","offset":4}),
        json!({"view":"tracks","clip_id":"shared","limit":0}),
        json!({"view":"tracks","clip_id":"shared","limit":33}),
        json!({"view":"tracks","clip_id":"unbound","selector":selector("player-a")}),
        json!({"view":"tracks","clip_id":"shared","selector":selector("missing")}),
        json!({"view":"tracks","clip_id":"shared","selector":{"player":"player-a","action":"Imported clip label (not an action name)"}}),
        json!({"view":"keys","clip_id":"shared","track_index":3}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"start_key":5}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"time_range":{"start":2,"end":1}}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"time_range":{"start":-1,"end":1}}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"component_offset":1}),
        json!({"view":"keys","clip_id":"shared","track_index":2,"component_offset":40}),
        json!({"view":"keys","clip_id":"shared","track_index":2,"component_limit":0}),
        json!({"view":"keys","clip_id":"shared","track_index":2,"component_limit":17}),
    ] {
        assert!(
            inspect_animation(&document, &request(args.clone())).is_err(),
            "accepted invalid request {args}"
        );
        assert_eq!(document, original);
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let request = AnimationInspectionRequest::Keys {
            clip_id: "shared".into(),
            track_index: 0,
            selector: None,
            start_key: 0,
            limit: 1,
            time_range: Some(AnimationTimeRange {
                start: 0.0,
                end: value,
            }),
            component_offset: 0,
            component_limit: 16,
        };
        assert!(inspect_animation(&document, &request).is_err());
    }
    for args in [
        json!({"view":"bindings","clip_id":"unbound"}),
        json!({"view":"tracks","clip_id":"unbound"}),
        json!({"view":"bindings","clip_id":"shared","offset":2}),
        json!({"view":"tracks","clip_id":"shared","offset":3}),
    ] {
        assert!(inspect_animation(&document, &request(args)).is_ok());
    }
}

#[test]
fn large_curve_pages_and_source_hints_are_bounded_without_rewriting_data() {
    let mut document = document();
    let clip = document.animation.clips.get_mut("shared").unwrap();
    clip.name = "长名称".repeat(1000);
    clip.duration = 60_000.0;
    let track = &mut clip.tracks[0];
    track.source_path = vec!["超长来源路径".repeat(1000); 20];
    track.times = (0u16..60_000).map(f32::from).collect();
    track.values = AnimationValues::Vector3(vec![[1.0, 2.0, 3.0]; 60_000]);
    document.validate().unwrap();
    let response = inspect(
        &document,
        json!({"view":"keys","clip_id":"shared","track_index":0,
        "time_range":{"start":59999,"end":60000},"limit":1}),
    );
    assert!(response.clip.name_truncated);
    assert_eq!(response.clip.name.chars().count(), MAX_DISPLAY_CHARS);
    assert!(serde_json::to_vec(&response).unwrap().len() < 12 * 1024);
    let AnimationInspectionPage::Keys { track, keys, .. } = response.page else {
        panic!("keys page");
    };
    assert_eq!(keys.len(), 1);
    assert_eq!(keys[0].index, 59_999);
    assert_eq!(track.source_path_segments, 20);
    assert_eq!(track.source_path_tail.len(), MAX_PATH_SEGMENTS);
    assert!(track.source_path_truncated);
    assert!(
        track
            .source_path_tail
            .iter()
            .all(|part| part.chars().count() <= MAX_PATH_SEGMENT_CHARS)
    );
    assert_eq!(
        document.animation.clips["shared"].tracks[0].times.len(),
        60_000
    );
}

#[test]
fn oversized_identity_pages_fail_explicitly_and_can_be_retried_with_smaller_limit() {
    let mut document = SceneDocument::new();
    document.animation.clips.insert(
        "empty".into(),
        AnimationClipDocument {
            name: "Empty".into(),
            duration: 0.0,
            tracks: Vec::new(),
            events: Vec::new(),
        },
    );
    for index in 0..32 {
        let id = format!("{}{index:02}", "p".repeat(1020));
        document.nodes.push(NodeDocument::new(&id));
        document.roots.push(id.clone());
        let mut player = AnimationPlayerDocument::default();
        player.actions.insert(
            "a".repeat(1024),
            AnimationActionDocument::new("empty", Vec::new()),
        );
        document.animation.players.insert(id, player);
    }
    document.validate().unwrap();
    let error = inspect_animation(
        &document,
        &request(json!({"view":"bindings","clip_id":"empty","limit":32})),
    )
    .unwrap_err();
    assert!(error.to_string().contains("64 KiB"));
    let response = inspect(
        &document,
        json!({"view":"bindings","clip_id":"empty","limit":8}),
    );
    assert!(serde_json::to_vec(&response).unwrap().len() <= MAX_INSPECTION_BYTES);
    let AnimationInspectionPage::Bindings {
        bindings,
        next_offset,
        ..
    } = response.page
    else {
        panic!("bindings page");
    };
    assert_eq!(bindings[0].selector.action.len(), 1024);
    assert_eq!(bindings[0].selector.player.len(), 1022);
    assert_eq!(next_offset, Some(8));
}

#[test]
fn wire_defaults_strict_fields_and_schema_match_the_three_views() {
    for view in ["bindings", "tracks"] {
        assert!(
            serde_json::from_value::<AnimationInspectionRequest>(
                json!({"view":view,"clip_id":"shared"})
            )
            .is_ok()
        );
    }
    let keys = request(json!({"view":"keys","clip_id":"shared","track_index":0}));
    assert!(matches!(
        keys,
        AnimationInspectionRequest::Keys {
            limit: 16,
            component_limit: 16,
            start_key: 0,
            selector: None,
            time_range: None,
            ..
        }
    ));
    for value in [
        json!({"view":"bindings","clip_id":"shared","source_path":[]}),
        json!({"view":"keys","clip_id":"shared"}),
        json!({"view":"keys","clip_id":"shared","track_index":-1}),
        json!({"view":"tracks","clip_id":"shared","selector":{"player":"player-a"}}),
        json!({"view":"tracks","clip_id":"shared","selector":{"player":"player-a","action":"Runtime action 名称","clip":"shared"}}),
        json!({"view":"keys","clip_id":"shared","track_index":0,"time_range":{"start":0,"end":1,"step":0.1}}),
    ] {
        assert!(serde_json::from_value::<AnimationInspectionRequest>(value).is_err());
    }
    let schema = animation_inspection_schema();
    let variants = schema["anyOf"].as_array().unwrap();
    assert_eq!(variants.len(), 3);
    for variant in variants {
        assert_eq!(variant["type"], "object");
        assert_eq!(variant["additionalProperties"], false);
        assert_eq!(variant["properties"]["view"]["type"], "string");
        assert_eq!(
            variant["properties"]["limit"]["maximum"],
            MAX_ANIMATION_PAGE
        );
    }
    assert_eq!(
        variants[2]["properties"]["component_limit"]["maximum"],
        MAX_MORPH_COMPONENT_PAGE
    );
    assert!(!schema.to_string().contains("18446744073709551615"));
}
