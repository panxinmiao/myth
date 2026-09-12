#![allow(clippy::float_cmp)]

use std::any::Any;
use std::collections::BTreeMap;

use glam::Vec3;
use myth_assets::AssetServer;
use myth_resources::Input;
use myth_scene::background::BackgroundMode;
use myth_scene::{DayNightCycle, Light, Scene};
use myth_scene_io::*;
use serde_json::json;

fn registries() -> SceneRegistries {
    let mut registries = SceneRegistries::default();
    registries
        .behaviors
        .register("myth.day-night-cycle", 1, DayNightCycleCodec)
        .unwrap();
    registries
}

fn live_scene() -> (Scene, AssetServer, SceneBindings) {
    let mut scene = Scene::new();
    scene.background.set_mode(BackgroundMode::procedural());
    let sun = scene.add_light(Light::new_directional(Vec3::new(1.0, 0.9, 0.8), 0.0));
    let moon = scene.add_light(Light::new_directional(Vec3::new(0.6, 0.7, 1.0), 0.0));
    let mut cycle = DayNightCycle::new(23.5, 42.0)
        .with_sun(sun)
        .with_moon(moon)
        .with_day_count(8.25)
        .with_time_speed(2.0);
    cycle.sun_distance = 83.0;
    cycle.moon_distance = 67.0;
    cycle.sun_day_intensity = 4.5;
    cycle.moon_night_intensity = 0.35;
    scene.add_logic(cycle);
    let bindings = SceneBindings {
        nodes: BTreeMap::from([("sun-node".into(), sun), ("moon-node".into(), moon)]),
        registries: registries(),
        ..Default::default()
    };
    (scene, AssetServer::new(), bindings)
}

fn document() -> SceneDocument {
    let (scene, assets, mut bindings) = live_scene();
    capture_scene(&scene, &assets, &mut bindings).unwrap()
}

fn cycle(scene: &Scene) -> &DayNightCycle {
    let logic: &dyn Any = scene.logic_instances().next().unwrap();
    logic.downcast_ref::<DayNightCycle>().unwrap()
}

#[tokio::test]
async fn fresh_load_retains_current_sky_lights_and_continues_the_same_clock() {
    let (mut scene, assets, mut bindings) = live_scene();
    scene.update(&Input::default(), 0.75);
    let saved = capture_scene(&scene, &assets, &mut bindings).unwrap();
    let original_state = DayNightCycleState::from_runtime(cycle(&scene)).unwrap();
    assert_eq!(original_state.time_of_day, 1.0);
    assert_eq!(saved.behaviors[0].node_refs["sun"], "sun-node");
    assert_eq!(saved.behaviors[0].node_refs["moon"], "moon-node");

    // Preserve an uninterrupted control trajectory, then discard the original
    // runtime before reconstructing through JSON into fresh scene/asset storage.
    scene.update(&Input::default(), 0.375);
    let continued = capture_scene(&scene, &assets, &mut bindings).unwrap();
    drop(scene);
    drop(assets);
    drop(bindings);
    let decoded = SceneDocument::from_json(&saved.to_json().unwrap()).unwrap();
    assert!(matches!(
        decoded.instantiate(".").await,
        Err(SceneIoError::Unsupported(_))
    ));
    let mut loaded = decoded
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    assert_eq!(loaded.snapshot().unwrap(), saved);
    assert_eq!(
        DayNightCycleState::from_runtime(cycle(&loaded.scene)).unwrap(),
        original_state
    );
    assert_eq!(
        cycle(&loaded.scene).sun_light_handle,
        loaded.node("sun-node")
    );
    assert_eq!(
        cycle(&loaded.scene).moon_light_handle,
        loaded.node("moon-node")
    );
    loaded.scene.update(&Input::default(), 0.375);
    let actual = loaded.snapshot().unwrap();
    assert_eq!(actual, continued);
    // Whole-document equality includes procedural sky directions/star rotation,
    // light transforms/intensities/celestial flags/shadows, and every codec field.
    assert_ne!(actual.settings, saved.settings);
    assert_ne!(actual.behaviors[0].state, saved.behaviors[0].state);
}

#[tokio::test]
async fn optional_lights_paused_clock_and_reverse_time_preserve_actual_state() {
    let mut scene = Scene::new();
    let mut logic = DayNightCycle::new(0.25, -72.0).with_time_speed(-2.0);
    logic.day_count = 0.0;
    scene.add_logic(logic);
    let assets = AssetServer::new();
    let mut bindings = SceneBindings {
        registries: registries(),
        ..Default::default()
    };
    scene.update(&Input::default(), 0.5);
    assert!(cycle(&scene).day_count < 0.0);
    let mut saved = capture_scene(&scene, &assets, &mut bindings).unwrap();
    assert!(saved.behaviors[0].node_refs.is_empty());
    saved.behaviors[0].params["auto_tick"] = json!(false);
    let mut loaded = saved
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    let before = loaded.snapshot().unwrap();
    loaded.scene.update(&Input::default(), 4.0);
    assert_eq!(loaded.snapshot().unwrap(), before);
    assert_eq!(cycle(&loaded.scene).time_speed, -2.0);
    assert!(cycle(&loaded.scene).day_count < 0.0);
}

#[tokio::test]
async fn missing_and_wrong_light_references_fail_restore_and_capture() {
    let valid = document();
    let mut missing = valid.clone();
    missing.behaviors[0]
        .node_refs
        .insert("sun".into(), "missing".into());
    assert!(
        missing
            .validate()
            .unwrap_err()
            .to_string()
            .contains("missing node")
    );
    for kind in [None, Some(LightKindDocument::Point { range: 10.0 })] {
        let mut wrong = valid.clone();
        let node = wrong
            .nodes
            .iter_mut()
            .find(|node| node.id == "sun-node")
            .unwrap();
        if let Some(kind) = kind {
            node.light.as_mut().unwrap().kind = kind;
        } else {
            node.light = None;
        }
        assert!(
            wrong
                .instantiate_with_registries(".", &registries())
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("directional light")
        );
    }
    let mut loaded = valid
        .instantiate_with_registries(".", &registries())
        .await
        .unwrap();
    loaded.scene.set_light(
        loaded.node("sun-node").unwrap(),
        Light::new_point(Vec3::ONE, 1.0, 10.0),
    );
    assert!(
        loaded
            .snapshot()
            .unwrap_err()
            .to_string()
            .contains("directional light")
    );
    let mut unknown_ref = valid;
    unknown_ref.behaviors[0]
        .node_refs
        .insert("unrecognized".into(), "sun-node".into());
    assert!(
        registries()
            .behaviors
            .validate(&unknown_ref.behaviors)
            .is_err()
    );
}

#[test]
fn invalid_schema_boundaries_and_live_nonfinite_values_are_rejected() {
    let valid = document();
    for (field, value) in [
        ("latitude", json!(91.0)),
        ("sun_distance", json!(0.0)),
        ("moon_distance", json!(-1.0)),
        ("sun_day_intensity", json!(-1.0)),
        ("moon_night_intensity", json!(-1.0)),
        ("time_speed", serde_json::Value::Null),
        ("unexpected", json!(true)),
    ] {
        let mut wrong = valid.behaviors.clone();
        wrong[0].params[field] = value;
        assert!(registries().behaviors.validate(&wrong).is_err(), "{field}");
    }
    for time in [-1.0, 24.0] {
        let mut wrong = valid.behaviors.clone();
        wrong[0].state.as_mut().unwrap()["time_of_day"] = json!(time);
        assert!(registries().behaviors.validate(&wrong).is_err());
    }
    let mut no_state = valid.behaviors.clone();
    no_state[0].state = None;
    assert!(registries().behaviors.validate(&no_state).is_err());
    let invalid_cycles = [
        DayNightCycle {
            latitude: f32::NAN,
            ..DayNightCycle::new(12.0, 0.0)
        },
        DayNightCycle {
            time_speed: f32::INFINITY,
            ..DayNightCycle::new(12.0, 0.0)
        },
        DayNightCycle {
            time_of_day: f32::NAN,
            ..DayNightCycle::new(12.0, 0.0)
        },
        DayNightCycle {
            day_count: f32::NEG_INFINITY,
            ..DayNightCycle::new(12.0, 0.0)
        },
    ];
    for logic in invalid_cycles {
        let mut scene = Scene::new();
        scene.add_logic(logic);
        let mut bindings = SceneBindings {
            registries: registries(),
            ..Default::default()
        };
        assert!(capture_scene(&scene, &AssetServer::new(), &mut bindings).is_err());
    }
}
