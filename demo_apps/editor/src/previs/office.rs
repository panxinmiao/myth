//! Reproducible office blocking study built through the public authoring API.
//! The figure has root motion only; this is not a skeletal walking performance.

use std::{collections::BTreeMap, path::PathBuf};

use myth_scene_io::SceneDocument;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use super::{
    document::{self, Shot},
    export::{ExportControl, export_shot},
    render::ShotRenderer,
};
use crate::{
    authoring,
    scene::{session::EditorSession, workflow},
};

const PERSON_START: [f32; 3] = [-3.0, 0.0, -2.9];
const PERSON_CORNER: [f32; 3] = [-1.2, 0.0, 0.15];
const PERSON_END: [f32; 3] = [0.65, 0.0, 0.15];
const CAMERA_START: [f32; 3] = [6.0, 4.0, 8.0];
const CAMERA_END: [f32; 3] = [4.32, 3.132, 5.564];

pub struct OfficeStudy {
    pub session: EditorSession,
    pub shot: Shot,
    /// Public operation aliases resolved to scene IDs, including both clips.
    pub ids: BTreeMap<String, String>,
}

fn alias(name: &str) -> Value {
    json!({"type":"alias", "alias":name})
}

fn trs(position: [f32; 3], scale: [f32; 3]) -> Value {
    json!({"translation":position, "rotation":[0,0,0,1], "scale":scale})
}

/// Build one complete, undoable candidate using the same typed operations as
/// the Agent. No model calls, external assets, engine access or filesystem writes.
pub fn build_office_study(base: PathBuf) -> Result<OfficeStudy, String> {
    let mut session = EditorSession::from_document(SceneDocument::new(), base, None)
        .map_err(|error| error.to_string())?;
    let tone_mapping = json!({"op":"set_tone_mapping", "parameters":{"mode":"aces_filmic", "exposure":1, "gamma":1, "contrast":1, "saturation":1}});
    let camera_aa = json!({"op":"set_camera_aa", "node":alias("camera"), "anti_aliasing":{"mode":"fxaa","quality":"high"}});
    let request = serde_json::from_value(json!({
        "base_revision":session.revision(), "label":"Build office blocking study",
        "operations":[
            {"op":"set_background", "background":{"mode":"color", "color":[0.055,0.075,0.105,1]}},
            {"op":"set_environment_lighting", "ambient":[0.16,0.18,0.22], "intensity":1, "rotation_radians":0},
            tone_mapping,
            {"op":"create_node", "alias":"floor", "kind":"box", "name":"Office floor"},
            {"op":"set_transform", "node":alias("floor"), "local":trs([0.0,-0.06,0.0],[9.0,0.12,7.0])},
            {"op":"create_material", "alias":"floor_finish", "name":"Slate floor", "parameters":{"type":"physical", "color":[0.22,0.25,0.29,1], "roughness":0.9, "metalness":0}},
            {"op":"assign_material", "node":alias("floor"), "material":alias("floor_finish")},
            {"op":"create_proxy", "alias":"back_wall", "kind":"wall", "name":"Back wall", "position":[0.75,0,-3.2]},
            {"op":"set_transform", "node":alias("back_wall"), "local":trs([0.75,0.0,-3.2],[2.166_666_7,1.0,1.0])},
            {"op":"create_proxy", "alias":"left_wall", "kind":"wall", "name":"Left wall", "position":[-4,0,0]},
            {"op":"set_transform", "node":alias("left_wall"), "local":{"translation":[-4,0,0], "rotation":[0,0.707_106_77,0,0.707_106_77], "scale":[2.133_333_4,1,1]}},
            {"op":"create_proxy", "alias":"doorway", "kind":"doorway", "name":"Office entrance", "position":[-3,0,-3.2]},
            {"op":"create_proxy", "alias":"desk", "kind":"desk", "name":"Work desk", "position":[0.65,0,-0.8]},
            {"op":"create_proxy", "alias":"chair", "kind":"office_chair", "name":"Work chair", "position":[0.65,0,0.75]},
            {"op":"create_proxy", "alias":"monitor", "kind":"monitor", "name":"Desk monitor", "position":[0.75,0.75,-0.9]},
            {"op":"create_proxy", "alias":"book", "kind":"book", "name":"Desk reference book", "position":[0.1,0.75,-0.8]},
            {"op":"create_proxy", "alias":"shelf", "kind":"shelf", "name":"Office shelf", "position":[3.2,0,-2.65]},
            {"op":"create_proxy", "alias":"whiteboard", "kind":"whiteboard", "name":"Planning board", "position":[0.7,0,-2.7]},
            {"op":"create_proxy", "alias":"filing_cabinet", "kind":"filing_cabinet", "name":"Office files", "position":[-1.7,0,-2.75]},
            {"op":"create_proxy", "alias":"person", "kind":"person", "name":"Visitor", "position":PERSON_START},
            {"op":"create_node", "alias":"key", "kind":"point_light", "name":"Office key light"},
            {"op":"set_transform", "node":alias("key"), "local":trs([1.0,5.0,2.0],[1.0;3])},
            {"op":"set_light", "node":alias("key"), "parameters":{"color":[1,0.93,0.84], "intensity":12, "kind":{"kind":"point", "range":25}, "cast_shadows":true}},
            {"op":"create_node", "alias":"fill", "kind":"point_light", "name":"Office fill light"},
            {"op":"set_transform", "node":alias("fill"), "local":trs([-2.8,3.0,-0.5],[1.0;3])},
            {"op":"set_light", "node":alias("fill"), "parameters":{"color":[0.75,0.84,1], "intensity":3, "kind":{"kind":"point", "range":15}, "cast_shadows":false}},
            {"op":"create_node", "alias":"camera", "kind":"camera", "name":"Office shot camera"},
            {"op":"set_camera", "node":alias("camera"), "parameters":{"projection":"perspective", "fov_radians":0.82, "aspect":1.777_777_8, "near":0.1, "far":100, "ortho_size":10}},
            camera_aa,
            {"op":"set_transform", "node":alias("camera"), "local":trs(CAMERA_START,[1.0;3])},
            {"op":"camera_look_at", "node":alias("camera"), "target_world":[0,0.9,-0.7], "up_world":[0,1,0]},
            {"op":"set_active_camera", "node":alias("camera")},
            {"op":"create_trs_clip", "alias":"person_motion", "node":alias("person"), "name":"Visitor approaches desk", "channels":["translation"]},
            {"op":"upsert_trs_key", "clip":alias("person_motion"), "time":2.5, "key":{"type":"translation", "value":PERSON_CORNER}},
            {"op":"upsert_trs_key", "clip":alias("person_motion"), "time":5, "key":{"type":"translation", "value":PERSON_END}},
            {"op":"upsert_trs_key", "clip":alias("person_motion"), "time":8, "key":{"type":"translation", "value":PERSON_END}},
            {"op":"create_trs_clip", "alias":"camera_motion", "node":alias("camera"), "name":"Camera push after arrival", "channels":["translation"]},
            {"op":"upsert_trs_key", "clip":alias("camera_motion"), "time":6, "key":{"type":"translation", "value":CAMERA_START}},
            {"op":"upsert_trs_key", "clip":alias("camera_motion"), "time":8, "key":{"type":"translation", "value":CAMERA_END}},
            {"op":"create_shot", "alias":"shot", "parameters":{
                "name":"Office — arrival and camera push", "camera":alias("camera"),
                "actions":[{"player":alias("person"), "action":"Transform"}, {"player":alias("camera"), "action":"Camera motion"}],
                "start_frame":0, "end_frame":192, "fps":24, "width":640, "height":360
            }}
        ]
    }))
    .map_err(|error| error.to_string())?;
    let prepared =
        authoring::prepare_builtin(&session, request).map_err(|error| error.to_string())?;
    let shot = document::read(&prepared.document)?
        .shots
        .into_iter()
        .next()
        .ok_or("Office fixture did not create its shot.")?;
    let ids = prepared.created_ids;
    session
        .apply_document(&prepared.label, prepared.document)
        .map_err(|error| error.to_string())?;
    Ok(OfficeStudy { session, shot, ids })
}

/// Opt-in real GPU/FFmpeg acceptance, under a fresh owned output directory.
pub fn run() -> Result<(), String> {
    let parent = std::env::current_dir()
        .map_err(|error| error.to_string())?
        .join("target/office-smoke");
    std::fs::create_dir_all(&parent).map_err(|error| error.to_string())?;
    let base = parent.join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir(&base).map_err(|error| error.to_string())?;
    pollster::block_on(run_in(base))
}

async fn run_in(base: PathBuf) -> Result<(), String> {
    let OfficeStudy { session, shot, ids } = build_office_study(base.clone())?;
    let original = session.document.clone();
    let revision = session.revision();
    let first = export_shot(
        &session.document,
        &base,
        &shot,
        &base.join("before-save"),
        &ExportControl::default(),
    )
    .await?;
    if session.document != original || session.revision() != revision {
        return Err("Office export mutated authoring state.".into());
    }
    if first.frames != 192 || first.frame_rgba_sha256.len() != 192 {
        return Err("Office shot did not export exactly 192 frames.".into());
    }
    if first.frame_rgba_sha256[0] == first.frame_rgba_sha256[120]
        || first.frame_rgba_sha256[144] == first.frame_rgba_sha256[191]
    {
        return Err(
            "Office export did not show both person motion and the late camera push.".into(),
        );
    }
    let path = base.join("office.mythscene");
    let (saved, loaded) = workflow::save(session, path.clone())
        .await
        .map_err(|error| error.to_string())?;
    drop(loaded);
    if saved.is_dirty() {
        return Err("Saved office fixture is dirty.".into());
    }
    let (reopened, loaded) = workflow::open(path)
        .await
        .map_err(|error| error.to_string())?;
    drop(loaded);
    let restored = document::read(&reopened.document)?
        .shots
        .into_iter()
        .find(|value| value.id == shot.id)
        .ok_or("Saved office shot is missing.")?;
    if restored != shot || reopened.document.animation != saved.document.animation {
        return Err("Office shot or animation changed across save/reopen.".into());
    }
    let second = export_shot(
        &reopened.document,
        &base,
        &restored,
        &base.join("after-reopen"),
        &ExportControl::default(),
    )
    .await?;
    if first.frame_rgba_sha256 != second.frame_rgba_sha256 {
        return Err("Office save/reopen changed rendered frames on this GPU.".into());
    }
    let mut renderer = ExportControl::default()
        .renderer(&reopened.document, &base, &shot)
        .await?;
    let mut pose_report = Vec::new();
    // Include random-access/reverse sampling, independent of preceding frames.
    for frame in [0, 60, 120, 144, 191, 144, 60, 0] {
        let pixels = renderer.frame(frame, || false)?;
        if format!("{:x}", Sha256::digest(&pixels)) != first.frame_rgba_sha256[frame as usize] {
            return Err(format!(
                "Office still/movie sampling differs at frame {frame}."
            ));
        }
        let person = node_position(&renderer, &ids["person"])?;
        let camera = node_position(&renderer, &ids["camera"])?;
        let time = frame as f32 / 24.0;
        let expected_person = if time <= 2.5 {
            interpolate(PERSON_START, PERSON_CORNER, time / 2.5)
        } else {
            interpolate(PERSON_CORNER, PERSON_END, ((time - 2.5) / 2.5).min(1.0))
        };
        let expected_camera = interpolate(CAMERA_START, CAMERA_END, ((time - 6.0) / 2.0).max(0.0));
        check_position(frame, "person", person, expected_person)?;
        check_position(frame, "camera", camera, expected_camera)?;
        pose_report
            .push(json!({"frame":frame, "seconds":time, "person_root":person, "camera":camera}));
        image::save_buffer(
            base.join(format!("frame-{frame:03}.png")),
            &pixels,
            shot.width,
            shot.height,
            image::ColorType::Rgba8,
        )
        .map_err(|error| error.to_string())?;
    }
    let report = json!({
        "study":"Office arrival and late camera push", "frames":192, "fps":24,
        "figure_motion":"Root translation only; no skeletal walking animation",
        "save_reopen_frame_hashes_equal":true,
        "camera_hold_seconds":[0,6], "camera_push_seconds":[6,8],
        "person_arrives_seconds":5, "poses":pose_report, "ids":ids
    });
    std::fs::write(
        base.join("acceptance.json"),
        serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    println!(
        "Office acceptance passed: 192 frames x 2, exact root/camera poses, reverse sampling and save/reopen. {}",
        base.display()
    );
    Ok(())
}

fn node_position(renderer: &ShotRenderer, id: &str) -> Result<[f32; 3], String> {
    let handle = renderer.loaded.node(id).ok_or("Office node is missing.")?;
    renderer
        .loaded
        .scene
        .node(handle)
        .map(|node| node.transform.position.to_array())
        .ok_or_else(|| "Office node is missing.".into())
}

fn interpolate(start: [f32; 3], end: [f32; 3], fraction: f32) -> [f32; 3] {
    std::array::from_fn(|axis| start[axis] + (end[axis] - start[axis]) * fraction)
}

fn check_position(
    frame: u32,
    name: &str,
    actual: [f32; 3],
    expected: [f32; 3],
) -> Result<(), String> {
    if actual
        .iter()
        .zip(expected)
        .any(|(actual, expected)| (actual - expected).abs() > 1.0e-4)
    {
        return Err(format!(
            "Office {name} pose at frame {frame} was {actual:?}, expected {expected:?}."
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn office_batch_creates_independent_motion_and_one_undo() {
        let mut study = build_office_study(".".into()).unwrap();
        let document = study.session.document.clone();
        document::validate_references(&document, &study.shot).unwrap();
        assert_eq!(study.shot.end_frame, 192);
        assert_eq!(study.shot.actions.len(), 2);
        assert_eq!(study.shot.camera, study.ids["camera"]);
        let person = &document.animation.clips[&study.ids["person_motion"]];
        let camera = &document.animation.clips[&study.ids["camera_motion"]];
        assert_eq!(person.tracks.len(), 1);
        assert_eq!(camera.tracks.len(), 1);
        assert_eq!(
            person.tracks[0]
                .times
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0.0_f32, 2.5, 5.0, 8.0].map(f32::to_bits)
        );
        assert_eq!(
            camera.tracks[0]
                .times
                .iter()
                .copied()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
            [0.0_f32, 6.0, 8.0].map(f32::to_bits)
        );
        assert!(study.session.undo());
        assert!(study.session.document.nodes.is_empty());
        assert!(!study.session.can_undo());
        assert!(study.session.redo());
        assert_eq!(study.session.document, document);
    }

    #[tokio::test]
    async fn scoped_camera_edit_and_desk_followup_preserve_the_rest_of_the_office() {
        use crate::animation::inspection::{AnimationInspection, read_nodes};

        let mut study = build_office_study(".".into()).unwrap();
        let original = study.session.document.clone();
        let camera = study.ids["camera"].clone();
        let camera_clip = study.ids["camera_motion"].clone();
        let person = study.ids["person"].clone();
        let person_clip = study.ids["person_motion"].clone();
        let desk = study.ids["desk"].clone();
        let id = |id: &str| json!({"type":"id", "id":id});
        let camera_end = [4.0_f32, 3.0, 5.2];
        let camera_request = json!({
            "base_revision":study.session.revision(), "label":"Only change the camera push",
            "scope":{"node_ids":[camera], "clip_ids":[camera_clip]},
            "operations":[{"op":"upsert_trs_key", "clip":id(&camera_clip), "time":8,
                "key":{"type":"translation", "value":camera_end}}]
        });
        // A stray furniture edit must reject the entire camera-only proposal.
        let mut outside_scope = camera_request.clone();
        outside_scope["operations"]
            .as_array_mut()
            .unwrap()
            .push(json!({"op":"rename_node", "node":id(&desk), "name":"Unrequested desk edit"}));
        assert!(
            authoring::prepare_builtin(
                &study.session,
                serde_json::from_value(outside_scope).unwrap()
            )
            .is_err()
        );
        assert_eq!(study.session.document, original);
        let prepared = authoring::prepare_builtin(
            &study.session,
            serde_json::from_value(camera_request).unwrap(),
        )
        .unwrap();
        assert_eq!(study.session.document, original);
        let mut camera_only = original.clone();
        camera_only.animation.clips.insert(
            camera_clip.clone(),
            prepared.document.animation.clips[&camera_clip].clone(),
        );
        // Full-document comparison protects every person/furniture node, the
        // other clip, assets, scene settings, bindings and Shot metadata.
        assert_eq!(prepared.document, camera_only);
        assert_ne!(camera_only, original);
        study
            .session
            .apply_document(&prepared.label, prepared.document)
            .unwrap();
        assert_eq!(
            study.session.undo_label(),
            Some("Only change the camera push")
        );
        assert!(study.session.undo());
        assert_eq!(study.session.document, original);
        assert!(study.session.redo());
        assert_eq!(study.session.document, camera_only);

        // A human moves the desk, then the Agent inspects its current transform
        // and applies the resulting delta to both arrival and hold keys.
        let old_desk = study
            .session
            .document
            .nodes
            .iter()
            .find(|node| node.id == desk)
            .unwrap()
            .transform
            .clone();
        let mut new_desk = old_desk.clone();
        new_desk.translation[0] += 1.2;
        new_desk.translation[2] += 0.4;
        let manual = authoring::prepare_builtin(
            &study.session,
            serde_json::from_value(json!({
                "base_revision":study.session.revision(), "label":"Move desk",
                "scope":{"node_ids":[desk], "clip_ids":[]},
                "operations":[{"op":"set_transform", "node":id(&desk), "local":new_desk}]
            }))
            .unwrap(),
        )
        .unwrap();
        study
            .session
            .apply_document(&manual.label, manual.document)
            .unwrap();
        let after_manual = study.session.document.clone();
        let current_desk = after_manual
            .nodes
            .iter()
            .find(|node| node.id == desk)
            .unwrap();
        let desk_delta: [f32; 3] = std::array::from_fn(|axis| {
            current_desk.transform.translation[axis] - old_desk.translation[axis]
        });
        let track = &after_manual.animation.clips[&person_clip].tracks[0];
        let myth_scene_io::AnimationValues::Vector3(positions) = &track.values else {
            panic!("Person root motion must contain translation values");
        };
        let old_endpoint = *positions.last().unwrap();
        let new_endpoint: [f32; 3] =
            std::array::from_fn(|axis| old_endpoint[axis] + desk_delta[axis]);
        let prepared = authoring::prepare_builtin(
            &study.session,
            serde_json::from_value(json!({
                "base_revision":study.session.revision(), "label":"Keep visitor beside moved desk",
                "scope":{"node_ids":[person], "clip_ids":[person_clip]},
                "operations":[
                    {"op":"upsert_trs_key", "clip":id(&person_clip), "time":5,
                        "key":{"type":"translation", "value":new_endpoint}},
                    {"op":"upsert_trs_key", "clip":id(&person_clip), "time":8,
                        "key":{"type":"translation", "value":new_endpoint}}
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(study.session.document, after_manual);
        let mut person_only = after_manual.clone();
        person_only.animation.clips.insert(
            person_clip.clone(),
            prepared.document.animation.clips[&person_clip].clone(),
        );
        assert_eq!(prepared.document, person_only);
        assert_ne!(person_only, after_manual);
        study
            .session
            .apply_document(&prepared.label, prepared.document)
            .unwrap();
        assert_eq!(
            study.session.undo_label(),
            Some("Keep visitor beside moved desk")
        );
        assert!(study.session.undo());
        assert_eq!(study.session.document, after_manual);
        assert!(study.session.redo());
        assert_eq!(study.session.document, person_only);

        // CPU runtime sampling exercises actual action binding and interpolation
        // through the held section; no Engine, renderer or GPU is initialized.
        let mut loaded = workflow::instantiate_document(&study.session.document, ".".as_ref())
            .await
            .unwrap();
        let mut sampler = AnimationInspection::default();
        for time in [5.0_f32, 6.0, 191.0 / 24.0, 8.0, 0.0, 5.0] {
            sampler
                .sample(&mut loaded, &study.shot.actions, time)
                .unwrap();
            let poses =
                read_nodes(&loaded, &[person.clone(), camera.clone(), desk.clone()]).unwrap();
            let expected_person = if time < 5.0 {
                PERSON_START
            } else {
                new_endpoint
            };
            let expected_camera = interpolate(
                CAMERA_START,
                camera_end,
                ((time - 6.0) / 2.0).clamp(0.0, 1.0),
            );
            for (pose, expected) in
                poses
                    .iter()
                    .zip([expected_person, expected_camera, new_desk.translation])
            {
                assert!(
                    pose.local
                        .translation
                        .iter()
                        .zip(expected)
                        .all(|(value, expected)| (value - expected).abs() < 1.0e-4),
                    "Unexpected pose at {time}s: {}",
                    pose.id
                );
            }
        }
        assert_eq!(study.session.document, person_only);
    }
}
