# Saving scenes and managing resources

`myth_scene_io` saves editable scenes and rebuilds them in a later run. Enable the umbrella crate's `scene-io` feature to use `myth::scene_io`. Loading glTF/GLB, Gaussian, terrain or HTTP sources also requires the corresponding `gltf`, `3dgs`, `terrain` or `http` feature.

Myth Editor uses `.mythscene` files and also opens the older `.myth-scene.json` filenames. Both contain the same JSON document. Moving the scene also requires its sidecar resources and any referenced external files.

## Does saving modify the original files?

No. Saving a scene does not overwrite imported GLB, image, HDR, LUT, PLY or MGS files. Scene edits, such as object transforms and material values, are stored separately from their sources.

For example, import `assets/chair.glb`, move the chair and change its material roughness, then save:

1. The original `chair.glb` stays unchanged.
2. The scene JSON records resource references, the new transform and material overrides.
3. Reopening resolves the referenced resources and restores the saved hierarchy and authored values.

| External content | What the scene stores |
| --- | --- |
| glTF/GLB geometry | Source URI and subresource locator |
| Embedded GLB textures | GLB URI and texture locator, without requiring image extraction |
| External images and HDR | URI and supported loading configuration |
| Color grading LUT (`.cube` / engine `.bin`) | External URI, tone-mapping texture reference and contribution |
| Environment lighting | Texture reference, intensity, rotation, ambient light and environment processing configuration |
| Edited imported nodes and materials | Hierarchy, local transforms, visibility, material values, texture slots and UV transforms |
| Imported animation | Editable curves; native binary sample files on save, with track descriptions, node bindings and startup policy in JSON |
| Gaussian content | PLY/MGS URI and instance reveal, clipping, LOD, surface and shadow settings |
| Terrain | Root URI and expected revision, stable instance UUID, integer tile anchor, metre offsets, material-slot bindings, content prototype geometry/material bindings and shadow flags |

Prefiltered environment maps, GPU allocations and temporal history are derived data and are rebuilt at runtime. Support for HDR/environment sources does not imply support for every application's proprietary `.env` format.

For color grading, add `AssetDocument::Texture(TextureDocument::Lut { uri })`, then assign its logical ID to `settings.tone_mapping.lut_texture`. The source loader creates a linear 3D texture; saving keeps the original file and rebases its reference during Save As. Built-in material slots require 2D textures, environment sources accept 2D or cube views, and the color grading slot requires 3D. Incompatible assignments fail validation before loading assets. Generated 3D LUT pixels can instead use native image storage.

::: warning References do not freeze external content
Deleting or moving a source file can break loading. Editing it in another application can change the next load. glTF locators depend on the source and importer; automatic reimport merging and stable subresource migration across source edits are not implemented.
:::

## Saving terrain and world origins

With `terrain` and `scene-io`, scenes persist terrain source references and authored instances. Roots and page containers remain external dependencies; Save As only rebases the root URI. Loading validates root revisions and material slots without fetching every terrain page. The renderer rebuilds residency; LOD cuts, generated meshes, collision pins, pending requests and GPU caches are not saved.

Version 10's `world_origin` stores `base_cells`, `cell_size_m` and `height_m`, which combine with local node positions to recover global positions. Omitting it means an implicit zero origin whose common spacing is inferred from terrain roots referenced by actual scene nodes; scenes without terrain use `[1, 1]`. This also lets v9 terrain scenes with nonunit spacing migrate. Conflicting referenced terrain metrics fail explicitly.

An explicit `world_origin` object, `WorldOriginDocument::new`, or `From<WorldOrigin>` requires an exact terrain metric match. An explicit zero origin with `[1, 1]` is never silently changed to another spacing. Only an implicit, unchanged zero origin may be omitted. Runtime capture writes an explicit origin to fix the resolved frame; the runtime epoch is not saved. Both document readers reject `world_origin` in v1–v9 files.

Origin rebasing requires a complete transaction. See the [terrain runtime guide](../zh/guide/terrain-runtime.md) for supported participants and the [P3–P5 validation record](../zh/architecture/terrain-p3-p5-validation.md) for evidence (Chinese).

## Starting from an empty scene

A scene does not need an original scene file. Nodes, cameras, lights, material values and animation curves can be authored directly in `SceneDocument`. Standard file saves keep descriptions in JSON and dense animation samples in native files. Supported procedural content, such as boxes, spheres, planes, checkerboards and procedural skies, can store its recipe and be regenerated when loaded.

This example creates a box from an empty document, edits its position, saves it and reloads it with fresh resource storage. It needs no model or image files.

```rust
use myth::scene_io::*;

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "box-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    document.assets.insert(
        "box-material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1,
        )),
    );

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("box-geometry", "box-material"));
    document.nodes.push(object);
    document.roots.push("box".into());

    let mut loaded = document.instantiate(".").await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);

    let reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert!(reopened.node("box").is_some());
    Ok(())
}
```

The example needs Tokio with `macros` and `rt-multi-thread`. Native asynchronous loading requires a Tokio runtime; scene IO itself requires no window or GPU. The example omits cameras and lights; add them as described in [Scene & Node System](/guide/scene-graph) when rendering.

## Custom geometry and pixel data

Recipes suit resources that can be reproduced exactly. Arbitrary custom meshes, edited vertices and generated pixels use native resource files to store their actual CPU data:

| Storage | Appropriate content | Reload behavior |
| --- | --- | --- |
| External reference | Unmodified GLB, image, HDR, LUT, PLY/MGS sources | Read the original file |
| Generation recipe | Supported boxes, spheres, planes and checkerboards | Recreate from JSON parameters |
| `.myth-geometry` | Created or edited CPU geometry | Read the native geometry file |
| `.myth-image` | Created or edited CPU image data | Read the native image file and apply texture settings from JSON |
| `.myth-animation` | Imported or authored animation times and values | Read lossless samples and combine them with clip/track descriptions and bindings from JSON |

Geometry files preserve vertex attributes, indices, layout, topology, draw range and morph data. Vertex attributes used by skinning travel with geometry. Bone relationships, inverse bind matrices and default morph weights remain JSON data; animation curves are fully available in the in-memory document and use native sample files by default on disk.

Nodes sharing one geometry resource, and buffers shared within that geometry, retain their sharing. Buffer aliases across distinct geometry resources are not reconstructed globally.

Image data is separate from texture configuration. Several textures can share one image while using their own color space, sampler, view and mipmap generation settings. Saving retains this sharing without duplicating pixels for each sampler choice.

Native images support the engine's RGBA8, RGBA16 float HDR and R8 formats, with tightly packed base-level texels for 1D, 2D, array and 3D images. A dynamic image saves its current pixels and retains dynamic mode. Reloading does not restore a video decoder, camera or application code that produces later frames. Array/cube texture views can be saved when compatible with the image dimensions.

`mip_level_count` preserves allocation intent; derived mipmaps are regenerated during rendering. Authored mip chains and padded pixel rows are not supported. Resources without CPU data must first be read back by the application; saving performs no automatic GPU readback. Each native geometry or image file is limited to 512 MiB, including its header and metadata.

### Register and save created resources

Given a `Geometry` and a 2D `Image` already built by the application, create, register and save a textured mesh as follows:

```rust
use myth::{
    math::Vec4,
    resources::{Geometry, Image, Material, Mesh, Texture, UnlitMaterial},
    scene_io::{LoadedScene, Result, SceneDocument},
};

async fn save_created_scene(geometry: Geometry, image: Image) -> Result<LoadedScene> {
    let mut loaded = SceneDocument::new().instantiate(".").await?;
    let geometry = loaded.assets.geometries.add(geometry);
    let image = loaded.assets.images.add(image);
    let texture = loaded.assets.textures.add(Texture::new_2d(Some("paint"), image));

    loaded.register_geometry("created-mesh", geometry)?;
    loaded.register_texture("paint-texture", texture)?;

    let mut unlit = UnlitMaterial::new(Vec4::ONE);
    unlit.set_map(Some(texture));
    let material = loaded.assets.materials.add(Material::from(unlit));
    loaded.register_material("paint-material", material)?;
    loaded.scene.add_mesh(Mesh::new(geometry, material));

    loaded.save_to_file("created.myth-scene.json")?;
    drop(loaded);
    SceneDocument::load_from_file("created.myth-scene.json").await
}
```

Register textures before materials that reference them. `register_texture` automatically includes the image dependency; no separate pixel-resource registration is needed. Registration performs no disk writes. Register a runtime resource handle once and reuse its logical ID when several nodes share it.

Newly registered or edited raw geometry/image data must be written with `save_to_file`. `snapshot()` performs no file writes and reports an error while such data is pending. A successful save updates bindings, allowing later snapshots to return a document with native resource references. Animation arrays are already owned by the authoring document, so their snapshots do not require a prior file save.

Applications managing an existing `Scene` and `AssetServer` can use corresponding methods such as `SceneBindings::register_geometry(id, handle, &assets)`, then call `save_scene_to_file(&scene, &assets, &mut bindings, asset_base, path)`. Custom materials still need codecs; registration does not bypass type and reference validation.

### Editing imported resources

For geometry or textures with registered provenance, use the resource storage's update interfaces to edit CPU data. `LoadedScene::save_to_file` then writes a new native copy and updates the scene reference. The original GLB, image or HDR stays unchanged.

Unmodified external resources remain source references. Editing part of an imported model therefore does not guarantee that the scene no longer depends on its GLB. Dynamic images save their current frame; save at the authoring point chosen by the application.

## Keep the bindings

Keep the `scene`, `assets` and `bindings` returned in `LoadedScene` together. Bindings connect logical document IDs to runtime handles in that resource storage and retain descriptions needed for later saves.

Calling runtime `load_gltf`, creating a handle or calling `scene.add_mesh` does not automatically create a complete scene persistence description. For external models, prefer the document import entry point:

```rust
document.import_gltf("assets/model.glb", std::path::Path::new("."), "model").await?;
```

`snapshot()` preserves known node IDs and assigns IDs to newly created ordinary nodes. Node names remain editable; animation and other scene references use logical IDs. Documents and runtime scenes are not continuously synchronized; a snapshot captures current supported edits when requested.

## Standard cameras and application code components

`register_standard_behaviors` includes `myth.orbit-camera`. Use
`create_orbit_camera_behavior(&document, camera_id, optional_target_id)` to
prepare a node-owned behavior, then add it to `document.behaviors`. Parameters
cover target/up, rotate/pan/zoom, damping, distances and angle limits. The default
phase is AfterAnimation; only the active camera responds. Runtime snapshots
retain damping state, while ordinary editor saves retain authoring defaults.
A host must provide input in the camera viewport's pixel coordinates and size.

GPU content is authored in application code. For example, the Grid/Volume code
examples in [`myth_editor_gpu_lights`](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/crates/gpu_lights/README.md)
require explicit registration of behavior and material codecs, plus a host render
extension that installs `GpuLightRenderer`. This unpublished crate lives inside
the editor application; it is not an engine SDK package.
`myth_preview` does not automatically register or select a GPU implementation.
Showcase hosts explicitly install their demonstration adapters. New ordinary
project hosts contain standard behaviors and project code; existing user
projects are not rewritten.

Only component parameters and ordinary resource references are serialized; the
registered code rebuilds GPU buffers at runtime. The editor's explicit demo
compatibility layer preserves loading, saving and previewing existing scenes.
Generic SceneLogic schema forms can edit existing component parameters, and a
project's Build-exported catalog can expose project component types for creation.
These capabilities do not provide fixed GPU mode menus or visual authoring of
arbitrary GPU logic. Scene IO preserves registered components without making
GPU passes part of the file format.

## Custom materials and SceneLogic

Built-in Unlit, Phong and Physical material values are stored directly. SSS profiles have independent logical asset IDs and can be shared by several materials. SSR material markers are preserved by value.

Custom Rust materials and SceneLogic require application codecs. Scenes record their type, version, parameters, optional state and logical references. The loading application still needs the corresponding implementation; files do not contain automatically executable Rust code or arbitrary closures.

```rust
let registries = SceneRegistries { materials, behaviors };
let mut loaded = document.instantiate_with_registries(".", &registries).await?;
loaded.save_to_file("scene.myth-scene.json")?;
let reopened = SceneDocument::load_from_file_with_registries(
    "scene.myth-scene.json", &registries,
).await?;
```

Here, `materials` and `behaviors` are registries configured by the application. Restoring a custom material also checks its shader source/template, defines, uniform data and binding contract. Even the built-in `DayNightCycleCodec` must be registered explicitly; default registries are empty. See [Scene persistence](/architecture/scene-persistence#animation-authoring-and-application-registries) for the full contract.

## Animation files and large scenes

Version 4 saves each nonempty clip's time/value arrays to `<scene filename>.assets/<content-hash>.myth-animation`. Clip names, durations, events, track order, properties, interpolation and source labels stay readable in JSON, together with player/action settings and stable node bindings. An imported GLB remains unchanged. Shared sample contents reuse the same immutable file without merging independently named clips.

The sample format stores raw little-endian f32, without quantization or curve simplification. It preserves Translation/Scale, Quaternion and Morph values, including CubicSpline in-tangents, values and out-tangents. Files have independent versions, explicit shapes and content hashes. The reader rejects missing, truncated, inconsistent or corrupt samples.

`SceneDocument` still contains complete editable arrays. `to_json()` and `from_json()` are pure inline conversions with no file access; a disk description containing sample references instead uses `SceneFileDocument`:

```rust
let description = SceneFileDocument::read_from_file("scene.myth-scene.json")?;
let animation_files = description.animation_sources(); // clip ID -> URI/hash/length
let document = description.hydrate(std::path::Path::new("."))?;
```

`SceneDocument::read_from_file` performs that hydration automatically. `hydrate_async(base)` and `load_from_file` support the configured asynchronous asset sources. Synchronous hydration reads local files only. Description-only tools should use `SceneFileDocument`, and dependency tools must include `animation_sources()` rather than only `document.assets`.

Both document and loaded-scene saves default to native samples. To request an inline file explicitly:

```rust
loaded.save_to_file_with_options("inline.myth-scene.json", &SceneSaveOptions {
    animation_storage: AnimationStorage::Inline,
})?;
```

JSON files remain limited to 64 MiB. Each native animation file and its decoded sample allocation are limited to 512 MiB; cumulative scene animation data/allocation is limited to 1 GiB, including repeated clip contents and Morph row-vector overhead. These are separate budgets: moving arrays out of JSON does not remove validation or make in-memory animation lazy. Inline file export can still exceed the JSON limit and fail.

## Save, Save As and packaging

| Operation | Purpose |
| --- | --- |
| `SceneDocument::from_json` / `to_json` | Parse or encode and validate complete inline documents, without file I/O |
| `SceneFileDocument::from_json` / `read_from_file` | Inspect a disk description without loading animation sample files |
| `SceneDocument::read_from_file` | Read and validate a document, including native animation samples, without instantiating a scene |
| `SceneDocument::load_from_file` | Read the document and resolve assets asynchronously into a fresh `LoadedScene` |
| `SceneDocument::save_to_file` | Write JSON and native animation samples, retaining other URIs as authored |
| `LoadedScene::save_to_file` | Capture runtime edits, write native animation and owned resources, then save JSON and rebase paths |
| Asset packaging | Collect every dependency for distribution; no general packaging entry point is provided yet |

Save As through `LoadedScene::save_to_file` rebases resource references. Paths remain relative where possible, become absolute across volumes, and HTTP URLs stay unchanged. `SceneDocument::save_to_file` does not infer the previous base directory; call `rebase_assets(old_base, new_base)` when moving a document manually.

**Save As is not packaging.** When resources still refer to the original project directory, deleting that directory also breaks the scene saved elsewhere. Preserve every dependency and the correct relative directory layout when sharing a project.

Native resources go in `<complete scene filename>.assets/`. For example:

```text
project/
  scene.myth-scene.json
  scene.myth-scene.json.assets/
    <content-hash>.myth-geometry
    <content-hash>.myth-image
    <content-hash>.myth-animation
  sources/
    chair.glb
    studio.hdr
```

Save As also writes native animation, geometry and images into the new scene's resource directory. Unmodified external sources remain references. If a scene uses only inline data, recipes and these native resources, moving its JSON and resource directory together while preserving relative paths is sufficient. Mixed scenes also need their external dependencies.

Resource filenames use SHA-256 content hashes, allowing identical encodings to reuse files. File deduplication is separate from resource identity: two independently editable resources do not become one runtime resource merely because they share an identical file.

Saving finishes encoding and validation, writes resources, then atomically replaces the scene JSON last. A failure preserves the previous scene file and bindings, but successfully written unreferenced files may remain. Later saves do not delete old resources, and there is no automatic garbage collection. A resource unreferenced by one scene may still be used by another.

File APIs are for native filesystems. Document parsing and instantiation can also be used on other supported platforms. The destination directory must already exist, and the saver creates the adjacent resource directory as needed.

### Upgrading older scenes

The current writer saves **scene v12**. Supported v1–v11 documents are upgraded when read. This preserves logical IDs and keeps the existing native animation references available to the file reader. Terrain instances first appeared in v9, explicit world origins in v10, and terrain prototype `content_bindings` in v11. Version 12 adds exact local affine transforms and action playback settings. Both parsing entry points check the incoming version against its allowed fields before upgrading. Native resources such as `.myth-geometry`, `.myth-image`, `.myth-animation` and `.myth-gaussian` have separate format versions.

1. Copy the original scene or project, including each `<scene filename>.assets/` directory and any external sources it references. Keep the original for readers that support scene v11 or earlier.
2. Open the copy with the required loader features and registered material/behavior codecs. Load through `read_from_file` or `load_from_file` when the scene references native animation samples.
3. Save the migrated copy and reopen it with fresh resource storage. Compare the active camera, logical IDs, material references, animation startup and terrain origin/bindings used by the scene.

## Scene files and runtime checkpoints

Ordinary saves preserve editable rest poses, default morph weights, curves and startup policy. They are not complete checkpoints of an arbitrary paused frame.

Animated nodes save their rest pose. Capture records an action's speed, weight and `LoopMode`. To change its next load's initial time, enabled or paused settings, edit startup configuration in `LoadedScene.bindings.animation`. An automatic pause after a one-shot animation ends does not change the intended startup behavior.

Scene v12 preserves an exact local affine transform in the optional `nodes[].local_affine_override` field. The array contains 12 numbers in column-major order, with three basis columns followed by the translation column. The document keeps the underlying translation, rotation and scale separately. Clearing the override exposes the node's underlying transform, including any sampled animation pose.

Each action can store a `playback_policy` (`cycle_phase` or `frame_crossings`), a `loop_limit` and an `event_layer`. If the fields are absent, the action uses `cycle_phase`, unlimited repeats for looped playback and event layer 0.

GPU history, event queues, streaming page residency, renderer device configuration, GUI layout, selection and undo history are outside ordinary scene files. Application state explicitly saved by a behavior codec is restored separately.

## Common failures

| Situation | Action |
| --- | --- |
| Missing external file | Check the URI, scene directory and whether dependencies still exist at their original locations after Save As |
| New resource handle has no registration | Provide a persistent resource description or use a supported registration entry point, and retain `SceneBindings` |
| `snapshot()` reports new or edited resource data | Write native resources with `LoadedScene::save_to_file`, then request a document-only snapshot |
| Custom material or behavior cannot be restored | Register its codec before loading, then check type, version, parameters and material contract |
| Content has not finished loading | Wait for required CPU resources before saving |
| Image or geometry exists only on the GPU | Read it back in the application and construct a supported CPU resource; render-target attachments cannot be persisted directly |
| Unsupported native layout or size | Check CPU byte lengths, attribute layouts, base-level image packing and per-file limits |
| Corrupt or conflicting content-hash file | Saving fails instead of overwriting it; restore the correct resource file before retrying |
| Native animation references passed to `SceneDocument::from_json` | Use `SceneFileDocument::from_json(...).hydrate(base)` or a file-loading entry point |
| Inline animation exceeds the 64 MiB JSON limit | Use the default native animation file save; unrelated oversized metadata still needs its own fix |
| Invalid references, hierarchy or values | Fix missing/wrong-kind IDs, cyclic hierarchy, nonfinite floats or non-unit quaternions |
| Unknown document version or field | Use a compatible engine; readers accept only supported versions and structures |

Saving does not silently discard unsupported content. General glTF/GLB export, project packaging, exporting arbitrary edits to raw Gaussian data and exact runtime checkpoints remain separate capabilities. For the full component scope, validation rules and extension interfaces, continue with [Scene persistence architecture](/architecture/scene-persistence).

## Scene animation sequences

Scene format v8 adds `animation.sequences` and `animation.active_sequence`. Each sequence stores a duration, loop policy and ordered tracks; tracks bind an existing player, and sections reference that player's stable action name. Sections store scene start/end times, source cropping, playback speed, looping within the section and explicit crossfades. Dense source keyframes remain in the existing clip store and native sample files. Saving a sequence does not create another copy of its clip curves.

`Scene::seek_sequence(time)` evaluates the active sequence at an absolute time, without executing behaviors or animation events. `advance_sequence(dt)` provides the same evaluation for editor playback. Normal `Scene::update` advances the sequence between BeforeAnimation and AfterAnimation behaviors. A non-looping sequence stops at its duration and holds its final pose; seeking clamps to the duration even if normal playback loops. Before the first section a track uses the authored rest pose, and gaps or the end hold the previous section's endpoint. Independent free-running actions are outside the sequence's deterministic sampling scope and keep their ordinary playback during scene updates.

Crossfades require two overlapping consecutive sections on the same track, with matching target properties and fade durations equal to the overlap. Tracks cannot compete for the same node property. Final sections cannot fade out without a following crossfade. A positive source range is required; zero-duration pose clips cannot be scheduled in this version. Sequences are limited to 24 hours, 256 tracks, 4,096 sections and one million section-to-source-track bindings; a scene can contain up to 128 sequences.

The file stores the authored active sequence, not its current cursor or paused state. Versions v1–v7 load with no sequences; readers reject sequence content mislabeled as an older scene version. See [Animation sequences in the editor](../zh/editor/sequences.md) for authoring and Agent workflows.
