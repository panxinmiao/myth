//! Read-only Shot diagnostic using a saved scene or recovery snapshot.
//!
//! `cargo run --release -p myth_editor --example previs_render_diagnostic --
//! SCENE OUTPUT_DIRECTORY [--export]`
//!
//! The output directory must be new. Captures the first, middle and last frame,
//! checks their node poses against Sequence playback, and optionally checks
//! those same raw-frame hashes in a complete FFmpeg export. Inputs are never saved.

use std::{error::Error, path::PathBuf};

use myth_editor::{
    animation::inspection::AnimationInspection,
    previs::{
        document,
        export::{ExportControl, export_shot},
        render::ShotRenderer,
    },
    scene::workflow,
};
use sha2::{Digest, Sha256};

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args_os().skip(1);
    let scene = PathBuf::from(args.next().ok_or("Expected scene path")?);
    let output = PathBuf::from(args.next().ok_or("Expected new output directory")?);
    let export = match args.next() {
        None => false,
        Some(value) if value == "--export" => true,
        _ => return Err("Expected optional --export".into()),
    };
    if args.next().is_some() || output.exists() {
        return Err("Unexpected arguments or output directory already exists".into());
    }
    let runtime = tokio::runtime::Runtime::new()?;
    let _guard = runtime.enter();
    let (session, _) = pollster::block_on(workflow::open(scene))?;
    let shot = document::read(&session.document)?
        .shots
        .into_iter()
        .next()
        .ok_or("Scene has no Shot")?;
    let mut renderer = pollster::block_on(ShotRenderer::new(
        &session.document,
        &session.asset_base,
        &shot,
    ))?;
    let mut playback = pollster::block_on(workflow::instantiate_document(
        &session.document,
        &session.asset_base,
    ))?;
    if let Some(sequence) = &shot.sequence {
        AnimationInspection::default().sample_sequence(&mut playback, sequence, 0.0)?;
        playback.scene.set_sequence_playing(true);
    }
    std::fs::create_dir_all(&output)?;
    let frames = [
        shot.start_frame,
        shot.start_frame + shot.frame_count() / 2,
        shot.end_frame - 1,
    ];
    let mut hashes = Vec::new();
    let mut previous_time = 0.0;
    for frame in frames {
        let rgba = renderer.frame(frame, || false)?;
        if shot.sequence.is_some() {
            let time = shot.time_seconds(frame)?;
            playback.scene.advance_sequence(time - previous_time)?;
            previous_time = time;
            for (id, handle) in &renderer.loaded.bindings.nodes {
                let shot_world = renderer.loaded.scene.nodes[*handle].transform.world_matrix;
                let played = playback.scene.nodes[playback.bindings.nodes[id]]
                    .transform
                    .world_matrix;
                if !shot_world.abs_diff_eq(played, 1.0e-4) {
                    return Err(
                        format!("Shot/playback pose mismatch at frame {frame}: {id}").into(),
                    );
                }
            }
        }
        let camera_handle = renderer.loaded.node(&shot.camera).ok_or("Missing camera")?;
        let mut camera = renderer.loaded.scene.cameras[camera_handle].clone();
        camera.update_view_projection(
            &renderer.loaded.scene.nodes[camera_handle]
                .transform
                .world_matrix,
        );
        let camera = camera.extract_render_camera();
        for (node, binding) in &renderer.loaded.scene.skins {
            let skeleton = &renderer.loaded.scene.skeleton_pool[binding.skeleton];
            let Some(local) = skeleton.local_bounds() else {
                continue;
            };
            let old_bounds =
                local.transform(&renderer.loaded.scene.nodes[node].transform.world_matrix);
            let Some(root_bounds) = skeleton.world_bounds(&renderer.loaded.scene.nodes) else {
                continue;
            };
            println!(
                "frame={frame} skin={node:?}: mesh-transformed-bounds visible={} root-transformed-bounds visible={}",
                camera.frustum.intersects_aabb(&old_bounds),
                camera.frustum.intersects_aabb(&root_bounds),
            );
        }
        image::save_buffer(
            output.join(format!("frame-{frame:05}.png")),
            &rgba,
            shot.width,
            shot.height,
            image::ColorType::Rgba8,
        )?;
        hashes.push((frame, format!("{:x}", Sha256::digest(&rgba))));
        println!("Captured frame {frame}");
    }
    drop(renderer);
    drop(playback);
    if export {
        let manifest = pollster::block_on(export_shot(
            &session.document,
            &session.asset_base,
            &shot,
            &output.join("movie"),
            &ExportControl::default(),
        ))?;
        for (frame, hash) in &hashes {
            if manifest.frame_rgba_sha256[(frame - shot.start_frame) as usize] != *hash {
                return Err(format!("Still/movie raw frame mismatch at {frame}").into());
            }
        }
        println!(
            "Exported {} frames; selected still/movie hashes match",
            manifest.frames
        );
    }
    println!(
        "Output: {}. Source scene was not changed.",
        output.display()
    );
    Ok(())
}
