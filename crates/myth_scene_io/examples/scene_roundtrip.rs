//! Run from the repository root:
//! cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- target/scene-demo
//!
//! Optional arguments after the output directory replace the generated sample
//! model and Gaussian source with a static glTF/GLB and a Gaussian PLY file.

use std::io::Write;
use std::path::{Path, PathBuf};

use glam::{Vec3, Vec4};
use myth_resources::GaussianAssetHandle;
use myth_scene::{Camera, GaussianInstance, Light};
use myth_scene_io::{
    AssetDocument, CameraDocument, GaussianDocument, GaussianSourceDocument, LightDocument,
    NodeDocument, SceneDocument,
};

#[tokio::main]
async fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let directory = args
        .next()
        .map_or_else(|| PathBuf::from("target/scene-demo"), PathBuf::from);
    std::fs::create_dir_all(&directory)?;
    let model = if let Some(path) = args.next() {
        std::path::absolute(path)?.to_string_lossy().into_owned()
    } else {
        write_triangle(&directory)?;
        "sample-triangle.gltf".into()
    };
    let gaussian = if let Some(path) = args.next() {
        std::path::absolute(path)?.to_string_lossy().into_owned()
    } else {
        write_gaussian(&directory)?;
        "sample-gaussian.ply".into()
    };

    let mut document = SceneDocument::new();
    document.import_gltf(model, &directory, "model").await?;
    document.assets.insert(
        "scan".into(),
        AssetDocument::Gaussian(GaussianSourceDocument::Ply { uri: gaussian }),
    );
    let mut scan = NodeDocument::new("scan-instance");
    scan.name = Some("Gaussian asset".into());
    scan.transform.translation = [2., 0., 0.];
    scan.gaussian = Some(GaussianDocument::from_runtime(
        &GaussianInstance::new(GaussianAssetHandle::default()),
        "scan".into(),
    )?);
    let mut camera = NodeDocument::new("camera");
    camera.camera = Some(CameraDocument::from_runtime(&Camera::new_perspective(
        50.,
        16. / 9.,
        0.1,
    ))?);
    camera.transform.translation = [0., 1., 7.];
    let mut light = NodeDocument::new("key-light");
    light.light = Some(LightDocument::from_runtime(&Light::new_directional(
        Vec3::ONE,
        3.,
    ))?);
    document.nodes.extend([scan, camera, light]);
    document
        .roots
        .extend(["scan-instance".into(), "camera".into(), "key-light".into()]);
    document.active_camera = Some("camera".into());
    document.settings.environment.ambient = [0.08, 0.09, 0.12];
    document.settings.tone_mapping.exposure = 1.2;

    let mut loaded = document.instantiate(&directory).await?;
    loaded
        .scene
        .edit_node(loaded.node("model").unwrap())
        .set_position(-1., 0., 0.);
    // Modify imported materials through the existing runtime API; saving captures
    // these changes as portable per-material overrides.
    for handle in loaded.bindings.assets.materials.values() {
        if let Some(material) = loaded.assets.materials.get(*handle)
            && let Some(physical) = material.as_physical()
        {
            physical.set_color(Vec4::new(0.3, 0.6, 0.9, 1.));
            physical.set_roughness(0.35);
        }
    }
    let path = directory.join("scene.myth-scene.json");
    loaded.save_to_file(&path)?;
    let expected = SceneDocument::read_from_file(&path)?;
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file(&path).await?;
    let restored = reopened.snapshot()?;
    if restored != expected {
        return Err("saved scene changed during fresh-storage reload".into());
    }
    reopened.save_to_file(directory.join("scene-reloaded.myth-scene.json"))?;
    println!(
        "Verified {} nodes and {} asset records after save, drop and fresh load.",
        restored.nodes.len(),
        restored.assets.len()
    );
    println!("Scene: {}", std::path::absolute(path)?.display());
    Ok(())
}

fn write_triangle(directory: &Path) -> std::io::Result<()> {
    let positions: [f32; 9] = [-1., -1., 0., 1., -1., 0., 0., 1., 0.];
    let bytes: Vec<u8> = positions.into_iter().flat_map(f32::to_le_bytes).collect();
    std::fs::write(directory.join("sample-triangle.bin"), bytes)?;
    let model = serde_json::json!({
        "asset":{"version":"2.0"}, "buffers":[{"uri":"sample-triangle.bin","byteLength":36}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]}],
        "materials":[{"name":"sample","pbrMetallicRoughness":{"metallicFactor":0.2,"roughnessFactor":0.5}}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0},"material":0}]}],
        "nodes":[{"name":"triangle","mesh":0}], "scenes":[{"nodes":[0]}],"scene":0
    });
    std::fs::write(
        directory.join("sample-triangle.gltf"),
        serde_json::to_vec_pretty(&model)?,
    )
}

fn write_gaussian(directory: &Path) -> std::io::Result<()> {
    let mut file = std::fs::File::create(directory.join("sample-gaussian.ply"))?;
    file.write_all(b"ply\nformat binary_little_endian 1.0\nelement vertex 1\n")?;
    for name in [
        "x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ] {
        writeln!(file, "property float {name}")?;
    }
    file.write_all(b"end_header\n")?;
    for value in [
        0_f32, 0., 0., 1., 0.2, 0.1, 3., -1., -1., -1., 1., 0., 0., 0.,
    ] {
        file.write_all(&value.to_le_bytes())?;
    }
    Ok(())
}
