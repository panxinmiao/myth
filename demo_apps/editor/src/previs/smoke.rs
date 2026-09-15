//! Opt-in real GPU/FFmpeg acceptance: 5 seconds, save/reopen, repeat export.

use super::{
    document::{self, PrevisDocument, Shot},
    export::{ExportControl, export_shot},
};
use crate::{
    animation::inspection::ActionSelection,
    authoring,
    scene::{session::EditorSession, workflow},
};
use myth_scene_io::SceneDocument;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    sync::Arc,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

fn fixture(base: PathBuf) -> Result<(EditorSession, Shot), String> {
    let mut session = EditorSession::from_document(SceneDocument::new(), base, None)
        .map_err(|error| error.to_string())?;
    let alias = |value: &str| json!({"type":"alias","alias":value});
    let trs = |position: [f32; 3], scale: [f32; 3]| json!({"translation":position,"rotation":[0,0,0,1],"scale":scale});
    let request = serde_json::from_value(json!({
        "base_revision":session.revision(),"label":"Five second product shot",
        "operations":[
            {"op":"create_node","alias":"platform","kind":"box","name":"Display platform"},
            {"op":"set_transform","node":alias("platform"),"local":trs([0.0,0.0,0.0],[4.0,0.2,4.0])},
            {"op":"create_node","alias":"product","kind":"sphere","name":"Product"},
            {"op":"set_transform","node":alias("product"),"local":trs([0.0,0.85,0.0],[1.0;3])},
            {"op":"create_material","alias":"finish","name":"Copper finish","parameters":{"type":"physical","color":[0.72,0.32,0.12,1],"roughness":0.24,"metalness":0.8}},
            {"op":"assign_material","node":alias("product"),"material":alias("finish")},
            {"op":"create_node","alias":"key","kind":"point_light","name":"Key light"},
            {"op":"set_transform","node":alias("key"),"local":trs([2.0,4.0,3.0],[1.0;3])},
            {"op":"set_light","node":alias("key"),"parameters":{"color":[1,0.92,0.82],"intensity":100,"kind":{"kind":"point","range":20},"cast_shadows":true}},
            {"op":"create_node","alias":"camera","kind":"camera","name":"Product camera"},
            {"op":"set_camera","node":alias("camera"),"parameters":{"projection":"perspective","fov_radians":0.75,"aspect":1.777_777_8,"near":0.1,"far":100,"ortho_size":10}},
            {"op":"set_transform","node":alias("camera"),"local":trs([0.0,0.85,6.0],[1.0;3])},
            {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0.85,0],"up_world":[0,1,0]},
            {"op":"set_active_camera","node":alias("camera")},
            {"op":"create_trs_clip","alias":"move","node":alias("camera"),"name":"Five second product shot","channels":["translation","rotation"]},
            {"op":"set_transform","node":alias("camera"),"local":trs([3.0,0.85,6.0],[1.0;3])},
            {"op":"camera_look_at","node":alias("camera"),"target_world":[0,0.85,0],"up_world":[0,1,0]},
            {"op":"record_trs_key","clip":alias("move"),"node":alias("camera"),"time":5,"channels":["translation","rotation"]},
            {"op":"set_transform","node":alias("camera"),"local":trs([0.0,0.85,6.0],[1.0;3])}
        ]
    })).map_err(|error| error.to_string())?;
    let prepared =
        authoring::prepare_builtin(&session, request).map_err(|error| error.to_string())?;
    let camera = prepared.created_ids["camera"].clone();
    let action = prepared.document.animation.players[&camera]
        .actions
        .keys()
        .next()
        .ok_or("Fixture action missing.")?
        .clone();
    let shot = Shot {
        name: "Five second product study".into(),
        camera: camera.clone(),
        actions: vec![ActionSelection {
            player: camera,
            action,
        }],
        ..Shot::default()
    };
    let document = document::write(
        &prepared.document,
        &PrevisDocument {
            shots: vec![shot.clone()],
            ..PrevisDocument::default()
        },
    )?;
    session
        .apply_document("Create product scene and shot", document)
        .map_err(|error| error.to_string())?;
    Ok((session, shot))
}

pub fn run() -> Result<(), String> {
    let parent = std::env::current_dir()
        .map_err(|error| error.to_string())?
        .join("target/previs-smoke");
    std::fs::create_dir_all(&parent).map_err(|error| error.to_string())?;
    let base = parent.join(uuid::Uuid::new_v4().to_string());
    std::fs::create_dir(&base).map_err(|error| error.to_string())?;
    pollster::block_on(run_in(base))
}

async fn run_in(base: PathBuf) -> Result<(), String> {
    let (session, shot) = fixture(base.clone())?;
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
        return Err("Export mutated authoring state.".into());
    }
    if first.frames != 120 || first.frame_rgba_sha256[0] == first.frame_rgba_sha256[119] {
        return Err("Expected 120 moving-camera frames.".into());
    }
    let path = base.join("product.mythscene");
    let (saved, loaded) = workflow::save(session, path.clone())
        .await
        .map_err(|error| error.to_string())?;
    drop(loaded);
    if saved.is_dirty() {
        return Err("Saved fixture is dirty.".into());
    }
    let (reopened, loaded) = workflow::open(path)
        .await
        .map_err(|error| error.to_string())?;
    drop(loaded);
    let restored = document::read(&reopened.document)?.shots.remove(0);
    if restored != shot {
        return Err("Shot changed across save/reopen.".into());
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
        return Err("Repeated export changed rendered frames on this GPU.".into());
    }
    let control = ExportControl::default();
    let mut renderer = control.renderer(&reopened.document, &base, &shot).await?;
    for frame in [0, 60, 119] {
        let pixels = renderer.frame(frame, || false)?;
        if format!("{:x}", Sha256::digest(&pixels)) != first.frame_rgba_sha256[frame as usize] {
            return Err(format!("Still/movie sampling differs at frame {frame}."));
        }
        let pose = renderer
            .loaded
            .scene
            .node(
                renderer
                    .loaded
                    .node(&shot.camera)
                    .ok_or("Camera missing.")?,
            )
            .ok_or("Camera missing.")?;
        if (pose.transform.position.x - (frame as f32 / 24.0 / 5.0 * 3.0)).abs() > 1e-4 {
            return Err("Camera was not evaluated at the exact frame time.".into());
        }
        image::save_buffer(
            base.join(format!("frame-{frame:03}.png")),
            &pixels,
            shot.width,
            shot.height,
            image::ColorType::Rgba8,
        )
        .map_err(|error| error.to_string())?;
    }
    if format!("{:x}", Sha256::digest(renderer.frame(0, || false)?)) != first.frame_rgba_sha256[0] {
        return Err("Scrubbing order changed the shot still.".into());
    }
    drop(renderer);
    // Static shots ignore startup actions; TAA stills use the exact same
    // stationary samples as movies, including when scrubbing backwards.
    let static_shot = Shot {
        actions: Vec::new(),
        width: 320,
        height: 180,
        ..shot.clone()
    };
    let mut static_renderer = control
        .renderer(&reopened.document, &base, &static_shot)
        .await?;
    if static_renderer.frame(0, || false)? != static_renderer.frame(119, || false)? {
        return Err("A static shot unexpectedly advanced animation.".into());
    }
    drop(static_renderer);
    let mut taa_document = reopened.document.clone();
    taa_document
        .nodes
        .iter_mut()
        .find(|node| node.id == shot.camera)
        .ok_or("TAA fixture camera missing.")?
        .camera
        .as_mut()
        .ok_or("TAA fixture camera missing.")?
        .anti_aliasing = myth_scene_io::AntiAliasingDocument::Taa {
        feedback_weight: 0.9,
        sharpen_intensity: 0.0,
    };
    let taa_shot = Shot {
        start_frame: 10,
        end_frame: 13,
        width: 320,
        height: 180,
        ..shot.clone()
    };
    let taa_manifest = export_shot(
        &taa_document,
        &base,
        &taa_shot,
        &base.join("taa"),
        &ExportControl::default(),
    )
    .await?;
    let mut taa_renderer = control.renderer(&taa_document, &base, &taa_shot).await?;
    for frame in [10, 12, 10] {
        if format!("{:x}", Sha256::digest(taa_renderer.frame(frame, || false)?))
            != taa_manifest.frame_rgba_sha256[(frame - 10) as usize]
        {
            return Err("TAA still/movie sampling depends on previous frames.".into());
        }
    }
    drop(taa_renderer);
    let control = ExportControl::default();
    let watcher_control = control.clone();
    let done = Arc::new(AtomicBool::new(false));
    let watcher_done = done.clone();
    let watcher = std::thread::spawn(move || {
        let start = Instant::now();
        while !watcher_done.load(Ordering::Acquire) && start.elapsed() < Duration::from_mins(1) {
            if watcher_control.completed() >= 2 {
                watcher_control.cancel();
                return;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    });
    let cancelled = export_shot(
        &reopened.document,
        &base,
        &shot,
        &base.join("cancelled"),
        &control,
    )
    .await;
    done.store(true, Ordering::Release);
    watcher
        .join()
        .map_err(|_| "Cancellation watcher panicked.")?;
    if cancelled.is_ok() || !control.is_cancelled() || base.join("cancelled").exists() {
        return Err("Cancellation published an output or failed to interrupt encoding.".into());
    }
    if std::fs::read_dir(&base)
        .map_err(|error| error.to_string())?
        .any(|entry| {
            entry.is_ok_and(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(".myth-previs-")
            })
        })
    {
        return Err("Failed export left staging output behind.".into());
    }
    if export_shot(
        &reopened.document,
        &base,
        &shot,
        &base.join("after-reopen"),
        &ExportControl::default(),
    )
    .await
    .is_ok()
    {
        return Err("Existing export was overwritten.".into());
    }
    println!(
        "Previs acceptance passed: 120 frames × 2, exact stills/poses, save/reopen, cancellation and no overwrite. {}",
        base.display()
    );
    Ok(())
}
