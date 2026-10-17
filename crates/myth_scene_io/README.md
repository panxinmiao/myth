# Myth scene persistence

`myth_scene_io` implements version 10 of Myth's authored scene document, with version 1–9 file migration. Version 3 introduced native geometry/image files; version 4 added native animation sample files, version 5 external 3D LUT references, version 6 explicit behavior identities and execution settings, version 7 native Gaussian sources, version 8 animation sequences, version 9 terrain sources and instances, and version 10 world origins. It provides a CPU-side save/load boundary shared by applications and the editor, without requiring a window, renderer or GPU.

The umbrella crate exposes it as `myth::scene_io` when `scene-io` is enabled. The existing `gltf`, `3dgs`, `terrain`, `http` and `debug_view` features forward to the optional crate without enabling `scene-io` themselves. Direct users of `myth_scene_io` select those features on this crate; its default feature set is empty.

For source-file references, creating scenes from scratch and the difference between saving and packaging, see the [user guide](../../docs/guide/scene-io.md) ([中文版](../../docs/zh/guide/scene-io.md)).

## Document and runtime

`SceneDocument` contains `format: "myth-scene"`, `version: 10`, ordered nodes and roots, an active-camera ID, scene settings, `world_origin`, animation, behaviors, world markers and a typed map of logical asset IDs. Nodes store local TRS, names, visibility, ordered children and supported components. Rotations are unit XYZW quaternions; angles use radians unless explicitly named otherwise. Runtime node/resource handles and transient component UUIDs are reconstructed; authored terrain instance UUIDs are preserved.

`document.instantiate(asset_base).await` validates the document and returns an isolated `LoadedScene` containing `scene`, `assets` and `bindings`. Failure does not replace an application's active scene. Keep the returned scene, asset server and bindings together: handles belong to that resource storage, and bindings retain the source provenance needed for later saves.

`loaded.snapshot()` captures current supported edits as a new document without writing files. New or edited raw geometry/image resources require `save_to_file` first. Animation samples remain fully owned arrays in snapshots, including before their first file save. Existing node IDs survive; newly created ordinary nodes receive IDs. Shared logical material/geometry references remain shared. The document and runtime are not continuously synchronized; take a snapshot when the application needs one.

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
| Geometry | Box, sphere and plane recipes; glTF primitive locators; native CPU geometry with attributes, index/layout/sharing, instancing, topology, bounds and morph data |
| Materials | Unlit, Phong and Physical values, settings, supported feature flags, texture slots and UV transforms; complete overrides for imported glTF materials |
| Textures | Image/HDR URI, checkerboard recipe, glTF texture subresource; native CPU image URI, independent image identity and complete texture settings |
| Gaussian instances (`3dgs`) | PLY or MGS source, presentation/reveal values, clip bounds, LOD constraint, native surface/material settings and casting flag |
| Terrain (`terrain`) | Root URI and expected revision, stable instance UUID, integer tile anchor, f64 offsets, material-slot bindings and shadow flags |
| World origin | Integer base cells, common grid spacing and vertical origin; no runtime epoch |
| Animation, skinning and morphs | Native curves, explicit stable target bindings, startup settings, rest poses, ordered bones, inverse bind matrices, bind modes and default morph weights |
| Extended materials | Logical SSS profiles/references, SSR flags and registered custom Rust materials with verified shader contracts |
| Behaviors | Registered types/versions, configuration, optional state and logical node/asset references |
| World markers | Ordered batches, atlas references, complete marker values, occlusion, visibility and decluttering settings |

Unmodified imported images and geometry retain source references. File saving writes native copies for edited CPU resources without overwriting original files. Unregistered handles, unavailable CPU data and unsupported layouts fail explicitly. Built-in material value edits are captured as authored data. In manual texture-sync mode, explicit UV matrices that differ from slot-derived transforms are retained separately. `capture_scene(scene, assets, bindings)` is document-only; `resolve_assets` provides source mappings and stamps for manual bindings.

## Terrain and world origins

Enable `terrain` to load `TerrainSourceDocument { uri, expected_revision }` assets and `TerrainDocument` node components. Loading validates root metadata, expected revisions and material-slot bindings without reading page containers. Runtime-created terrain can register its source through `LoadedScene::register_terrain` or `SceneBindings::register_terrain`. Save As rebases root references; roots and containers remain external dependencies. LOD cuts, generated meshes, collision pins, pending requests, decoded pages and GPU caches are not persisted.

`world_origin` stores integer `base_cells`, common `cell_size_m` and vertical `height_m`. Omitting it means an implicit zero origin: loading infers a common metric from terrain roots referenced by actual scene nodes, or uses `[1, 1]` when there is no terrain. This preserves valid v9 scenes with nonunit terrain spacing. Conflicting referenced metrics fail during loading. An explicit JSON origin or `WorldOriginDocument::new` / `From<WorldOrigin>` supplies a strict metric; even explicit zero with `[1, 1]` cannot be silently changed to match nonunit terrain.

Only an implicit, unchanged zero origin is omitted during serialization. Runtime capture always writes an explicit origin with the resolved metric, so rebased local positions reload in the same global frame. Runtime epochs are not saved. Inline and file-description readers apply the same rules and reject `world_origin` in v1–v9 files. See the [terrain runtime guide](../../docs/zh/guide/terrain-runtime.md) and [P3–P5 validation record](../../docs/zh/architecture/terrain-p3-p5-validation.md) for supported rebase participants and evidence (Chinese).

## Created and edited CPU resources

Use `loaded.register_geometry(id, handle)`, `register_texture(id, handle)` and `register_material(id, handle)` for runtime-created resources. Register textures before materials that reference them; texture registration includes the image dependency. Registration performs no disk I/O. Reuse a registered logical ID for shared handles. For an independently managed runtime scene, corresponding `SceneBindings::register_*` methods take `&AssetServer` as their final argument, and `save_scene_to_file(scene, assets, bindings, asset_base, path)` handles native resource writes.

`myth_assets::native_geometry` encodes `.myth-geometry`; `myth_assets::native_image` encodes `.myth-image` and provides `NativeTextureSettings`. Both codecs have independent file versions and a 512 MiB per-file limit. Geometry attributes, indices, interleaving, instance data, buffer sharing, bounds and morph data retain their CPU representations. Images support RGBA8, RGBA16 float HDR and R8, tightly packed base-level texels, dimensions/layers and dynamic mode. Sampler, color-space, view and mipmap settings remain separate from shared image identity. Identical file contents do not merge independently editable assets.

Dynamic images save the current pixels, not their producer or playback history. Mip count preserves allocation intent; authored mip chains, padded rows and automatic GPU readback are not supported. Pure GPU attachments require an application-provided CPU representation. See the [user guide](../../docs/guide/scene-io.md#register-and-save-created-resources) for a registration and reload example.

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

## Animation samples on disk

Both `SceneDocument::save_to_file` and `LoadedScene::save_to_file` default to native animation storage. Each nonempty clip writes an immutable `<scene filename>.assets/<sha256>.myth-animation` sample file. JSON retains clip names, durations, events, ordered track descriptions and player/action/node bindings. Identical sample payloads share a file without merging clip IDs or actions. Saving does not overwrite the original GLB or its animation data.

`myth_assets::native_animation` stores times and values as unquantized little-endian f32. Translation, scale, quaternion and Morph samples preserve their bits, including signed zero; CubicSpline retains every in-tangent/value/out-tangent row. The file has an independent version and explicit shape/range checks. Limits are 512 MiB per file and per-clip decoded sample allocation, plus 1 GiB of cumulative animation data/allocation per scene; decoded accounting includes Morph row-vector overhead. Scene descriptions retain the 64 MiB file limit.

In memory, `SceneDocument` always owns complete animation arrays. `to_json` / `from_json` remain pure, inline JSON conversion. They do not resolve native references. Use `SceneFileDocument::from_json` or `::read_from_file` to inspect a disk description, `animation_sources()` to enumerate clip IDs and URI/hash/length references, and `hydrate(base)` to read local samples into a full `SceneDocument`. `hydrate_async(base)` also supports sources accepted by the configured async asset reader. Missing/corrupt payloads fail before returning an authoring document.

Inline file export is explicit and remains subject to the JSON file limit:

```rust,ignore
loaded.save_to_file_with_options("inline.myth-scene.json", &SceneSaveOptions {
    animation_storage: AnimationStorage::Inline,
})?;
```

The same options method is available on `SceneDocument`. Native storage reduces disk descriptions; it does not make in-memory clips lazy or change editor undo semantics.

## File operations and portability

- `SceneDocument::from_json` / `to_json`: validate and decode/encode fully populated inline documents without source I/O.
- `SceneFileDocument::from_json` / `read_from_file`: parse the disk description without reading native animation samples.
- `SceneDocument::read_from_file`: native, synchronous document read, native animation hydration and validation; geometry/texture resources remain unloaded.
- `SceneDocument::load_from_file`: native, async document and asset loading into a fresh `LoadedScene`.
- `SceneDocument::save_to_file`: native, validates and writes the document plus native animation files. Other relative URIs are interpreted at the destination directory.
- `LoadedScene::save_to_file`: writes animation samples and new/edited/already native CPU resources, captures edits and rebases references for Save As. `rebase_assets(old_base, new_base)` exposes rebasing separately.

Destination directories must already exist. The writer creates `<complete scene filename>.assets/` as needed and deduplicates native files by SHA-256 content. It completes encoding and validation, writes resource files, then atomically replaces JSON last and updates bindings. Failure preserves the previous scene and bindings, but may leave written unreferenced files; historical files are not garbage-collected. Corrupt or conflicting content-hash files fail rather than being overwritten. File reads/writes enforce a 64 MiB JSON limit.

Save As materializes native resources beside the new scene, keeps remaining references relative when possible, uses absolute paths across volumes and leaves HTTP URLs unchanged. It does not copy or package unmodified external sources. Move the JSON and its resource directory together; mixed scenes additionally require all referenced external files.

## Explicit boundaries

Unknown document versions/fields, invalid references, malformed hierarchies, nonfinite authored values and unsupported content fail explicitly. Supported readers upgrade version 1–9 documents to version 10 while preserving authored IDs, values and native animation references. Terrain sources/instances require version 9; explicit world origins require version 10. Both document readers check feature introduction versions before upgrading. Pure `from_json` accepts inline animation; disk files containing native animation references use `SceneFileDocument` and hydration, or `read_from_file` / `load_from_file`.

`TextureDocument::Lut { uri }` loads external `.cube` or engine baked `.bin` color grading tables as linear 3D textures. Bind its logical ID to `settings.tone_mapping.lut_texture`; contribution remains an independent authored value. Snapshot/Save As preserve and rebase the source URI without rewriting the LUT. Built-in material slots and marker atlases require 2D textures, environment/star sources accept 2D or cube views, and tone mapping requires a 3D LUT; mismatched bindings fail before source loading. Custom material codecs keep their own shader binding contract.

Custom Rust material and behavior implementations require application codecs registered in `SceneRegistries.materials` / `.behaviors`. Use `instantiate_with_registries(base, &registries)` or `load_from_file_with_registries(path, &registries)`; the loaded scene keeps cloned registries for snapshots. Unknown codecs/versions and arbitrary unregistered closures fail explicitly. Material codecs restore authored parameters and must reproduce the saved shader source/template, defines, uniforms and binding contract. Behavior codecs capture live typed state and map logical references using context helpers.

Animation saving preserves authoring defaults and startup policy, not exact playback checkpoints. `LoadedScene.bindings.animation` exposes the startup policy for editing initial time, enabled and paused settings; ordinary frame advancement does not change those values. Editable runtime speed, weight and loop settings are captured. Animated transforms use rest poses and animated morph targets retain default weights. GPU history and event queues are rebuilt.

Material codecs can implement `validate_parameters` for application schema validation before I/O; the default hook accepts parameters. Generic codec/version/contract/reference checks always run. Complete typed codec examples live in `tests/material_codecs.rs` and `tests/behavior_roundtrip.rs`. Multiple animation players controlling the same node property are rejected until explicit ordering is supported.

Built-in day/night logic has an opt-in `DayNightCycleCodec`: register it with `registries.behaviors.register("myth.day-night-cycle", 1, DayNightCycleCodec)?`. It captures configuration, clock state and logical sun/moon light references. Restore does not advance time. Default registries contain no behavior codecs.

GPU allocations, processed environment maps, derived world matrices, dirty/mutation journals, frame counters, temporal histories, streaming residency and editor helper batches are transient and excluded. Renderer device configuration, GUI layout, selection, undo history, project asset packaging and export to interchange formats are outside this milestone.

Acceptance is an authored roundtrip: construct/import → instantiate → edit → save → release the loaded instance → reload with fresh storage → compare supported state and sharing. CPU tests and the example exercise that boundary; they do not establish rendered image equivalence or GPU behavior.
