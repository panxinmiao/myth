//! Opt-in GPU acceptance artifacts; no model calls or project creation.

use super::*;
use crate::animation::inspection::AnimationInspection;
use crate::previs::{
    document::{self, PrevisDocument, Shot},
    render::ShotRenderer,
};
use sha2::{Digest, Sha256};

#[tokio::test]
#[ignore = "requires a GPU and the separately installed licensed character content pack"]
async fn installed_sequence_gpu_walk_to_desk_matches_inspection_and_exports_stills() {
    // Explicitly boxed async boundaries keep Windows test threads' stack use
    // bounded while loading the skinned character and creating the GPU device.
    Box::pin(render_walk_to_desk()).await;
}

async fn render_walk_to_desk() {
    let directory =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/sequence-walk-to-desk");
    std::fs::create_dir_all(&directory).unwrap();
    let empty =
        EditorSession::from_document(SceneDocument::new(), directory.clone(), None).unwrap();
    let alias = |name: &str| json!({"type":"alias", "alias":name});
    let trs = |translation: [f32; 3], scale: [f32; 3]| json!({"translation":translation, "rotation":[0,0,0,1], "scale":scale});
    let static_scene = crate::authoring::prepare_builtin(
        &empty,
        serde_json::from_value(json!({
            "base_revision":empty.revision(), "label":"Stage walk-to-desk acceptance",
            "operations":[
                {"op":"set_background", "background":{"mode":"color", "color":[0.055,0.075,0.105,1]}},
                {"op":"set_environment_lighting", "ambient":[0.14,0.16,0.20], "intensity":1, "rotation_radians":0},
                {"op":"set_tone_mapping", "parameters":{"mode":"aces_filmic", "exposure":1, "gamma":1, "contrast":1, "saturation":1}},
                {"op":"create_node", "alias":"floor", "kind":"plane", "name":"Office floor"},
                {"op":"set_transform", "node":alias("floor"), "local":{
                    "translation":[0,-0.005,0],
                    "rotation":glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2).to_array(),
                    "scale":[8,8,1]}},
                {"op":"create_material", "alias":"floor_finish", "name":"Slate floor", "parameters":{"type":"physical", "color":[0.19,0.23,0.29,1], "roughness":0.9, "metalness":0}},
                {"op":"assign_material", "node":alias("floor"), "material":alias("floor_finish")},
                {"op":"create_proxy", "alias":"desk", "kind":"desk", "name":"Office desk", "position":[0,0,1.1]},
                {"op":"create_proxy", "alias":"monitor", "kind":"monitor", "name":"Desk monitor", "position":[0,0.75,1.2]},
                {"op":"create_node", "alias":"key", "kind":"point_light", "name":"Warm key"},
                {"op":"set_transform", "node":alias("key"), "local":trs([2.0,4.0,-2.0],[1.0;3])},
                {"op":"set_light", "node":alias("key"), "parameters":{"color":[1,0.93,0.84], "intensity":12, "kind":{"kind":"point", "range":20}, "cast_shadows":true}},
                {"op":"create_node", "alias":"fill", "kind":"point_light", "name":"Cool fill"},
                {"op":"set_transform", "node":alias("fill"), "local":trs([-3.0,3.0,0.5],[1.0;3])},
                {"op":"set_light", "node":alias("fill"), "parameters":{"color":[0.75,0.84,1], "intensity":4, "kind":{"kind":"point", "range":18}, "cast_shadows":false}},
                {"op":"create_node", "alias":"camera", "kind":"camera", "name":"Walk to desk"},
                {"op":"set_camera", "node":alias("camera"), "parameters":{"projection":"perspective", "fov_radians":0.66, "aspect":1.777_777_8, "near":0.1, "far":100, "ortho_size":10}},
                {"op":"set_camera_aa", "node":alias("camera"), "anti_aliasing":{"mode":"fxaa", "quality":"high"}},
                {"op":"set_transform", "node":alias("camera"), "local":trs([5.0,3.3,-6.4],[1.0;3])},
                {"op":"camera_look_at", "node":alias("camera"), "target_world":[0,0.8,-0.5], "up_world":[0,1,0]},
                {"op":"set_active_camera", "node":alias("camera")}
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let camera_id = static_scene.created_ids["camera"].clone();
    let desk_id = static_scene.created_ids["desk"].clone();
    let static_session =
        EditorSession::from_document(static_scene.document, directory.clone(), None).unwrap();
    let (mut actor_session, _, character) = Box::pin(usage::add_character(
        static_session,
        "mannequin_f",
        Some("ual1/in_place/walk"),
    ))
    .await
    .unwrap();
    actor_session
        .document
        .nodes
        .iter_mut()
        .find(|node| node.id == character.root_id)
        .unwrap()
        .transform
        .translation = [0.0, 0.0, -2.7];
    let source =
        EditorSession::from_document(actor_session.document, directory.clone(), None).unwrap();
    let original = source.document.clone();
    let walk = walk_request(&source, &character.root_id, [0.0, 0.0, 0.15]);
    let (candidate, _) = Box::pin(prepare_candidate(
        source.clone(),
        source.clone(),
        walk,
        seed(&source),
    ))
    .await
    .unwrap();
    assert_eq!(source.document, original);
    let performance = &candidate.document.animation.sequences["performance"];
    let motion_track = performance
        .tracks
        .iter()
        .find(|track| track.name == "Motion")
        .unwrap();
    let arrival = motion_track.sections[0].end;
    let motion_action = &candidate.document.animation.players[&character.root_id].actions
        [&motion_track.sections[0].action];
    let joints: std::collections::BTreeSet<_> = motion_action.targets.iter().cloned().collect();
    assert_eq!(joints.len(), 65);
    let shot = Shot {
        id: "walk-to-desk".into(),
        name: "Approach the desk and stop".into(),
        camera: camera_id,
        sequence: Some("performance".into()),
        actions: Vec::new(),
        start_frame: 0,
        end_frame: (performance.duration * 24.0).ceil() as u32 + 1,
        fps: 24,
        width: 960,
        height: 540,
    };
    let document = document::write(
        &candidate.document,
        &PrevisDocument {
            shots: vec![shot.clone()],
            ..Default::default()
        },
    )
    .unwrap();
    document::validate_references(&document, &shot).unwrap();
    let scene_path = directory.join("walk-to-desk.mythscene");
    document.save_to_file(&scene_path).unwrap();
    let reopened = SceneDocument::read_from_file(&scene_path).unwrap();
    assert_eq!(reopened, document);
    let mut renderer = Box::pin(ShotRenderer::new(&reopened, &directory, &shot))
        .await
        .unwrap();
    let mut inspected = Box::pin(workflow::instantiate_document(&reopened, &directory))
        .await
        .unwrap();
    let mut sampler = AnimationInspection::default();
    let mut captures = Vec::new();
    // Rendering order intentionally differs from scene time. Both paths must
    // yield the same root and skin-local TRS regardless of previous sampling.
    for (name, frame) in [
        ("after", ((arrival + 0.4) * 24.0).ceil() as u32),
        ("mid", (arrival * 0.5 * 24.0).round() as u32),
        ("start", 0),
    ] {
        let pixels = renderer.frame(frame, || false).unwrap();
        let time = shot.time_seconds(frame).unwrap();
        sampler
            .sample_sequence(&mut inspected, "performance", time)
            .unwrap();
        compare_joint_pose(&renderer.loaded, &inspected, &character.root_id);
        for joint in &joints {
            compare_joint_pose(&renderer.loaded, &inspected, joint);
        }
        let root_pose = pose(&renderer.loaded, &character.root_id);
        if name == "after" {
            assert!(
                glam::Vec3::from_array(root_pose.translation)
                    .abs_diff_eq(glam::Vec3::new(0.0, 0.0, 0.15), 0.0002)
            );
        }
        let (darkest, brightest) =
            pixels
                .chunks_exact(4)
                .fold((u16::MAX, 0_u16), |(low, high), pixel| {
                    let sum = u16::from(pixel[0]) + u16::from(pixel[1]) + u16::from(pixel[2]);
                    (low.min(sum), high.max(sum))
                });
        assert!(
            brightest - darkest > 64,
            "rendered still must contain scene contrast"
        );
        let filename = format!("{name}-{frame:03}.png");
        image::save_buffer(
            directory.join(&filename),
            &pixels,
            shot.width,
            shot.height,
            image::ColorType::Rgba8,
        )
        .unwrap();
        captures.push(json!({
            "phase":name, "frame":frame, "seconds":time, "png":filename,
            "root":root_pose, "compared_joint_count":joints.len(),
            "rgba_sha256":format!("{:x}",Sha256::digest(&pixels))
        }));
    }
    assert_ne!(captures[0]["rgba_sha256"], captures[1]["rgba_sha256"]);
    assert_ne!(captures[1]["rgba_sha256"], captures[2]["rgba_sha256"]);
    std::fs::write(
        directory.join("acceptance.json"),
        serde_json::to_vec_pretty(&json!({
            "scene":"walk-to-desk.mythscene", "shot":shot,
            "character":character.root_id, "desk":desk_id,
            "sequence":"performance", "arrival_seconds":arrival,
            "source_walk":"ual1/in_place/walk", "source_idle":"ual1/in_place/idle",
            "shot_and_inspection_poses_match":true,
            "save_reopen_document_equal":true, "samples":captures,
            "model_service_calls":0,
            "scope":"Deterministic straight-line placement and skeletal Walk-to-Idle; no navigation or foot IK."
        }))
        .unwrap(),
    )
    .unwrap();
    println!(
        "Sequence walk-to-desk GPU artifacts: {}",
        directory.display()
    );
}
