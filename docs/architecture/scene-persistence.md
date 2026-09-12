# Scene persistence

Myth's first scene-persistence milestone introduces `myth_scene_io`, an independent CPU-side document layer for applications and a future visual editor. Enable the umbrella crate's optional `scene-io` feature to use `myth::scene_io`. Existing `gltf`, `3dgs`, `http` and `debug_view` features forward to it when enabled; they do not enable scene persistence by themselves.

## Authoring document and runtime

`SceneDocument` stores `format: "myth-scene"`, `version: 1`, a typed asset map, nodes, ordered roots/children, the active-camera ID and scene settings. Logical node and asset IDs are document-local strings. Runtime handles, component UUIDs and derived render data are rebuilt during loading.

```text
SceneDocument + external source assets
                │ validate and resolve
                ▼
        isolated LoadedScene
        scene + assets + bindings
                │ edit, then snapshot
                ▼
          SceneDocument JSON
```

`instantiate(asset_base).await` returns a fresh `LoadedScene`; callers install it only after success. Keep its scene, asset server and bindings together. `snapshot()` captures supported runtime edits, preserves known node IDs and assigns IDs to newly created ordinary nodes. Bindings connect resource handles to their portable source descriptions. There is no automatic live synchronization between a document and its instantiated scene.

## Minimal roundtrip

For an application using the umbrella crate, add `scene-io` and a Tokio runtime with `macros` and `rt-multi-thread`. Native external asset loaders require Tokio even though the scene APIs are CPU-side.

```rust
use std::path::Path;
use myth::{math::Vec3, scene::{Camera, Light}, scene_io::*};

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert("geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }));
    document.assets.insert("material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1)));

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("geometry", "material"));
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 0.0, 5.0];
    camera.camera = Some(CameraDocument::from_runtime(
        &Camera::new_perspective(60.0, 16.0 / 9.0, 0.1))?);
    let mut sun = NodeDocument::new("sun");
    sun.light = Some(LightDocument::from_runtime(
        &Light::new_directional(Vec3::ONE, 3.0))?);
    document.nodes = vec![object, camera, sun];
    document.roots = vec!["box".into(), "camera".into(), "sun".into()];
    document.active_camera = Some("camera".into());

    let mut loaded = document.instantiate(Path::new(".")).await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    let expected = loaded.snapshot()?;
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert_eq!(reopened.snapshot()?, expected);
    Ok(())
}
```

This compares authored state after rebuilding all runtime storage. It does not depend on stable slot allocations or render a frame.

## Version 1 content

| Content | Persisted state |
| --- | --- |
| Hierarchy and meshes | Local TRS, names, visibility, ordered children/roots, shared geometry/material references, mesh render/shadow flags |
| Cameras and lights | Projection, AA payload, optional debug views; all four light kinds and shadow settings |
| Environment and effects | IBL source/configuration, color/gradient/texture/procedural sky, tone mapping/LUT, bloom, SSAO, SSGI, SSR and SSSS switch |
| Geometry and materials | Box/sphere/plane recipes, static glTF primitive locators; Unlit/Phong/Physical values, texture slots, UV transforms and imported material overrides |
| Textures | Image/HDR sources, color-space/mipmap intent, checkerboards and glTF texture subresources |
| Gaussian (`3dgs`) | PLY/MGS source, instance presentation/reveal, clipping, LOD constraints, native surface/material and shadow-casting state |

Transforms use unit XYZW quaternions. Camera `far: null` represents an infinite perspective far plane. Floating-point authoring values must otherwise be finite. Logical asset references are type-checked before loading.

Built-in material changes are captured, including explicit UV-matrix overrides in manual texture-sync mode. Geometry/image/texture edits that cannot be reproduced from registered source descriptions fail capture; unregistered resource handles also fail. Use `resolve_assets` and retain its `ResolvedAssets` provenance when constructing custom `SceneBindings` for `capture_scene`.

## Importing sources

With `gltf`, add a static model beneath a named document root:

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
```

This imports the mesh hierarchy represented by Myth's static prefab loader. It preserves geometry/material sharing and locates embedded textures through the original source. Animated, skinned and morph-bearing prefabs are rejected. It is not a lossless archive of every glTF extension. Source `node_index` locators are tied to the source/importer version; automatic reimport and content-version migration are not implemented.

For Gaussian content, add a `GaussianSourceDocument::Ply { uri }` or `::Mgs { uri }` asset and a node whose `GaussianDocument` references its logical ID. Use `GaussianDocument::from_runtime(&instance, asset_id)` to capture configured instance properties. MGS loading waits for resident/bootstrap content; adaptive pages retain the engine's streaming behavior. Stored reveal values are snapshots, not executable playback clocks.

The executable example accepts optional glTF and PLY inputs:

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## Saving files and Save As

`from_json` / `to_json` and native `read_from_file` validate document structure without loading external assets. Native async `load_from_file` additionally realizes a fresh scene and asset server. `SceneDocument::save_to_file` writes URIs as authored, relative to the destination directory. `LoadedScene::save_to_file` first snapshots changes and rebases references for Save As; `rebase_assets(old_base, new_base)` exposes that operation separately.

Native file operations enforce a 64 MiB JSON limit. Writes validate first, then write a temporary file beside the destination and replace it. Destination directories must exist. Save As retains relative references where possible, uses absolute paths for other volumes and keeps HTTP URLs unchanged. Source files remain external: there is no packaging, and moving the JSON alone does not guarantee portability.

## Boundaries and acceptance

Unknown versions/fields, malformed hierarchy, missing or wrong-kind references and unsupported state are errors. Version 1 does not provide migrations or broader compatibility guarantees.

Animation, skeletons/skinning, morphs, executable `SceneLogic`, custom shader materials, registry-bound SSS/SSR material data and world-marker batches require future codecs. Saving the scene-level SSR/SSSS switch does not serialize those material registries. Renderer device configuration, GUI layout, selection and undo history are outside the format.

GPU allocations, derived world matrices, processed environment maps, mutation/dirty journals, temporal histories, frame counters, streaming residency and GUI helper batches are transient and excluded.

The acceptance path is construct/import → instantiate → edit → save → release → reload with fresh storage → compare authored values, hierarchy and sharing. CPU tests cover persistence; they make no GPU image-equivalence claim. See the [asset pipeline](/architecture/asset-pipeline) for runtime loading and [Gaussian runtime](/architecture/gaussian-runtime) for streaming ownership.
