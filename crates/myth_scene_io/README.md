# Myth scene persistence

`myth_scene_io` implements version 2 of Myth's authored scene document, with version 1 file migration. It provides a CPU-side save/load boundary that applications and a future editor can share. It does not require a window, renderer or GPU.

The umbrella crate exposes it as `myth::scene_io` when `scene-io` is enabled. The existing `gltf`, `3dgs`, `http` and `debug_view` features forward to the optional crate without enabling `scene-io` themselves. Direct users of `myth_scene_io` select those features on this crate; its default feature set is empty.

## Document and runtime

`SceneDocument` contains `format: "myth-scene"`, `version: 2`, ordered nodes and roots, an active-camera ID, scene settings, animation, behaviors, world markers and a typed map of logical asset IDs. Nodes store local TRS, names, visibility, ordered children and supported components. Rotations are unit XYZW quaternions; angles use radians unless explicitly named otherwise. Runtime node/resource handles and component UUIDs are reconstructed.

`document.instantiate(asset_base).await` validates the document and returns an isolated `LoadedScene` containing `scene`, `assets` and `bindings`. Failure does not replace an application's active scene. Keep the returned scene, asset server and bindings together: handles belong to that resource storage, and bindings retain the source provenance needed for later saves.

`loaded.snapshot()` captures current supported edits as a new document. Existing node IDs survive; newly created ordinary nodes receive IDs. Shared logical material/geometry references remain shared. The document and runtime are not continuously synchronized; take a snapshot when the application needs one.

## Complete primitive example

This native example uses `myth_scene_io`, `myth_scene`, `glam` and Tokio with the `macros` and `rt-multi-thread` features. External async asset loading needs a Tokio runtime; a generic executor alone is insufficient for the native loaders.

```rust
use std::path::Path;
use glam::Vec3;
use myth_scene::{Camera, Light};
use myth_scene_io::*;

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert("box-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }));
    document.assets.insert("box-material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1)));

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("box-geometry", "box-material"));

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
    let object = loaded.node("box").expect("document contains box");
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    let expected = loaded.snapshot()?;
    loaded.save_to_file("example.myth-scene.json")?;
    drop(loaded);

    let mut reopened = SceneDocument::load_from_file("example.myth-scene.json").await?;
    assert_eq!(reopened.snapshot()?, expected);
    Ok(())
}
```

The last load creates fresh scene/resource storage; equality compares authored documents, not runtime handles or GPU pixels.

## Supported content

| Area | Support |
| --- | --- |
| Nodes and meshes | Ordered hierarchy, local TRS, names, visibility, shared geometry/material IDs, mesh render order and shadow flags |
| Cameras and lights | Perspective/orthographic projection, complete AA payload, optional debug views; directional, point, spot and rectangular lights with authored shadow settings |
| Scene settings | IBL/environment, color/gradient/texture/procedural backgrounds, tone mapping and LUT references, bloom, SSAO, SSGI, SSR and the SSSS scene switch |
| Geometry | Box, sphere and plane recipes; glTF primitive locators |
| Materials | Unlit, Phong and Physical values, settings, supported feature flags, texture slots and UV transforms; complete overrides for imported glTF materials |
| Textures | Image URI with color space/mipmaps, HDR URI, checkerboard recipe, glTF texture subresource including source sampler |
| Gaussian instances (`3dgs`) | PLY or MGS source, presentation/reveal values, clip bounds, LOD constraint, native surface/material settings and casting flag |
| Animation, skinning and morphs | Native curves, explicit stable target bindings, startup settings, rest poses, ordered bones, inverse bind matrices, bind modes and default morph weights |
| Extended materials | Logical SSS profiles/references, SSR flags and registered custom Rust materials with verified shader contracts |
| Behaviors | Registered types/versions, configuration, optional state and logical node/asset references |
| World markers | Ordered batches, atlas references, complete marker values, occlusion, visibility and decluttering settings |

Ordinary source images and geometry are source-described assets. Raw resource replacement or image/texture mutation fails capture until the application supplies corresponding portable provenance. Unregistered handles also fail. Built-in material value edits are captured as authored data. In manual texture-sync mode, explicit UV matrices that differ from slot-derived transforms are retained separately. `capture_scene(scene, assets, bindings)` is the lower-level entry point; `resolve_assets` provides consistent source mappings and resource stamps for constructing those bindings.

## glTF and Gaussian sources

With `gltf`, extend the document before instantiation by importing a model's hierarchy and dynamic content beneath a named root:

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
document.save_to_file("model.myth-scene.json")?;
```

The imported geometry, materials and embedded textures retain source locators instead of copying buffers into JSON. A locator's `node_index` is tied to the source/importer; automatic reimport, source-content version migration and stable subresource IDs across source edits are not implemented. Animation curves are native document data, with explicit node bindings independent of names. This API covers content represented by Myth's prefab importer, not a lossless archive of every glTF extension.

With `3dgs`, register a `GaussianSourceDocument::Ply { uri }` or `::Mgs { uri }` in `document.assets`, then attach a `GaussianDocument` referencing that logical ID to a node. `GaussianDocument::from_runtime(&instance, asset_id)` captures a configured instance, replacing its runtime asset handle with that ID. Instantiation resolves a fresh handle. MGS loading waits for the required resident/bootstrap content; adaptive pages remain streamed. Playback clocks and page residency are not saved.

Run the repository example to generate a minimal glTF + PLY scene and save/reload it. Optional input paths replace the generated sample assets:

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## File operations and portability

- `SceneDocument::from_json` / `to_json`: validate and decode/encode the document without loading source assets.
- `SceneDocument::read_from_file`: native, synchronous document read and validation only.
- `SceneDocument::load_from_file`: native, async document and asset loading into a fresh `LoadedScene`.
- `SceneDocument::save_to_file`: native, validates and writes the document as authored. Relative URIs are relative to the destination directory.
- `LoadedScene::save_to_file`: snapshots edits and rebases external references for Save As. `rebase_assets(old_base, new_base)` exposes the rebasing operation separately.

Destination directories must already exist. Native writes use a same-directory temporary file and replacement, so validation/write failures do not truncate the previous document. File reads/writes enforce a 64 MiB JSON limit. Save As keeps references relative when possible, uses absolute paths across volumes and leaves HTTP URLs unchanged. It does not copy or package source assets, and moving the JSON alone is not guaranteed to produce a portable scene.

## Explicit boundaries

Unknown document versions/fields, invalid references, malformed hierarchies, nonfinite authored values and unsupported content fail explicitly. `from_json`/`read_from_file` upgrade version 1 files to version 2 while preserving authored IDs and values.

Custom Rust material and behavior implementations require application codecs registered in `SceneRegistries.materials` / `.behaviors`. Use `instantiate_with_registries(base, &registries)` or `load_from_file_with_registries(path, &registries)`; the loaded scene keeps cloned registries for snapshots. Unknown codecs/versions and arbitrary unregistered closures fail explicitly. Material codecs restore authored parameters and must reproduce the saved shader source/template, defines, uniforms and binding contract. Behavior codecs capture live typed state and map logical references using context helpers.

Animation saving preserves authoring defaults and startup policy, not exact playback checkpoints. `LoadedScene.bindings.animation` exposes the startup policy for editing initial time, enabled and paused settings; ordinary frame advancement does not change those values. Editable runtime speed, weight and loop settings are captured. Animated transforms use rest poses and animated morph targets retain default weights. GPU history and event queues are rebuilt.

Material codecs can implement `validate_parameters` for application schema validation before I/O; the default hook accepts parameters. Generic codec/version/contract/reference checks always run. Complete typed codec examples live in `tests/material_codecs.rs` and `tests/behavior_roundtrip.rs`. Multiple animation players controlling the same node property are rejected until explicit ordering is supported.

Built-in day/night logic has an opt-in `DayNightCycleCodec`: register it with `registries.behaviors.register("myth.day-night-cycle", 1, DayNightCycleCodec)?`. It captures configuration, clock state and logical sun/moon light references. Restore does not advance time. Default registries contain no behavior codecs.

GPU allocations, processed environment maps, derived world matrices, dirty/mutation journals, frame counters, temporal histories, streaming residency and editor helper batches are transient and excluded. Renderer device configuration, GUI layout, selection, undo history, project asset packaging and export to interchange formats are outside this milestone.

Acceptance is an authored roundtrip: construct/import → instantiate → edit → save → release the loaded instance → reload with fresh storage → compare supported state and sharing. CPU tests and the example exercise that boundary; they do not establish rendered image equivalence or GPU behavior.
