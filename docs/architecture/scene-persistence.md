# Scene persistence

`myth_scene_io` is an independent CPU-side document layer for applications and a future visual editor. Enable the umbrella crate's optional `scene-io` feature to use `myth::scene_io`. Existing `gltf`, `3dgs`, `terrain`, `http` and `debug_view` features forward to it when enabled; they do not enable scene persistence by themselves.

Start with [Saving scenes and managing resources](/guide/scene-io) for source references, creating scenes from scratch, Save As and packaging. This page describes document structure, runtime bindings, validation and extension contracts.

## Authoring document and runtime

`SceneDocument` stores `format: "myth-scene"`, `version: 10`, a typed asset map, nodes, ordered roots/children, the active-camera ID, scene settings, the world origin, animation, behaviors and world markers. Logical node and asset IDs are document-local strings. Runtime handles, transient component UUIDs and derived render data are rebuilt during loading; an authored terrain instance's stable UUID is preserved. Supported readers upgrade version 1–9 documents to version 10 while retaining authored values and IDs. Version 3 introduced native geometry/images; version 4 added native animation samples, version 5 external LUT sources, version 6 explicit behavior identities and execution settings, version 7 native resident Gaussian sources, version 8 action-referencing animation sequences, version 9 terrain source references and authored instances, and version 10 `world_origin`.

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

`instantiate(asset_base).await` returns a fresh `LoadedScene`; callers install it only after success. Keep its scene, asset server and bindings together. `snapshot()` captures supported runtime edits, preserves known node IDs and assigns IDs to newly created ordinary nodes. It performs no file writes: new or edited raw geometry/image data must first be written with `save_to_file`. Bindings connect resource handles to persistent descriptions. There is no automatic live synchronization between a document and its instantiated scene.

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

## Supported content

| Content | Persisted state |
| --- | --- |
| Hierarchy and meshes | Local TRS, names, visibility, ordered children/roots, shared geometry/material references, mesh render/shadow flags |
| Cameras and lights | Projection, AA payload, optional debug views; all four light kinds and shadow settings |
| Environment and effects | IBL source/configuration, color/gradient/texture/procedural sky, tone mapping/LUT, bloom, SSAO, SSGI, SSR and SSSS switch |
| Geometry and materials | Box/sphere/plane recipes, glTF primitive locators, native CPU geometry files; Unlit/Phong/Physical values, texture slots, UV transforms and imported material overrides |
| Textures | Image/HDR sources, checkerboards and glTF subresources; native CPU images, shared image identities and independent complete texture settings |
| Gaussian (`3dgs`) | External PLY/MGS or native resident source, instance presentation/reveal, clipping, LOD constraints, native surface/material and shadow-casting state |
| Terrain (`terrain`) | Root URI and expected revision, stable instance UUID, integer tile anchor and f64 metre offsets, material-slot bindings and shadow flags |
| Animation and deformation | Native curves, stable target bindings, startup settings, rest poses, ordered bones, inverse bind matrices, skin binding modes and default morph weights |
| Material extensions | Logical SSS profiles and material references, SSR flags; registered custom material versions, parameters and shader contracts |
| SceneLogic | Registered behavior types/versions, parameters, optional state and logical node/asset references in execution order |
| World markers | Ordered batches/markers, atlas references, anchor/size/pivot/UV/tint/priority, visibility, occlusion and decluttering settings |

Transforms use unit XYZW quaternions. Camera `far: null` represents an infinite perspective far plane. Floating-point authoring values must otherwise be finite. Logical asset references are type-checked before loading.

Built-in material changes are captured, including explicit UV-matrix overrides in manual texture-sync mode. Register created resources with `LoadedScene::register_geometry`, `register_texture`, `register_material` and, with `3dgs`, `register_gaussian`; textures include their image dependency automatically. File saves convert edits to source-described geometry/images/textures into native copies without changing the original source. Registered resident Gaussian data and changes to native Gaussian assets are saved as native copies; external PLY/MGS files retain their original references and are never rewritten. Unregistered handles, unsupported CPU layouts and GPU-only data remain errors.

Use `resolve_assets` and retain its `ResolvedAssets` provenance when constructing custom `SceneBindings`. The corresponding `SceneBindings::register_*` methods additionally take `&AssetServer`. `capture_scene` remains a document-only operation; use `save_scene_to_file(scene, assets, bindings, asset_base, path)` to write native resources.

## Terrain references

Enable `terrain` together with `scene-io` on the umbrella crate, or enable `myth_scene_io/terrain` directly. `AssetDocument::Terrain(TerrainSourceDocument { uri, expected_revision })` refers to a terrain root and its immutable revision UUID. `NodeDocument.terrain` stores a `TerrainDocument` with the source asset ID, stable `instance_id`, `anchor_tile`, `anchor_offset_m`, material bindings and shadow flags. Tile anchors serialize as canonical decimal strings, preserving all i64 bits; metre offsets remain f64. These authored anchors are independent of the streaming manager's runtime render origin.

Each material binding maps a slot declared by a root layer to an existing material `AssetId`; the binding keys must match the root's declared slots exactly. Loading reads and validates the root metadata, checks the expected revision, and restores the component and material handles. It does not fetch terrain page containers or create a streaming manager. Instance UUIDs must be unique within the scene. The current terrain adapter supports translation only, so validation rejects rotation or scale on the owner and its ancestors.

For an existing runtime terrain loaded through `AssetServer`, use `LoadedScene::register_terrain` or `SceneBindings::register_terrain` to retain its registered URI and revision. Capturing after replacing that root allocation fails until a new source reference is registered; saving never silently binds the scene to changed metadata. Save As rebases the root URI, while the root and its page containers remain external dependencies and are not copied or rewritten.

`Scene::mark_terrain_generated_node` identifies a generated subtree for exclusion from capture. Its nodes, descendants and mesh attachments do not receive persistent node IDs or enter the saved hierarchy; the streamer does not register generated Geometry as authored assets. Page payloads, residency and pending requests remain runtime state. Builds without the `terrain` codec explicitly reject authored terrain and runtime terrain enabled through dependency feature unification.

## World origins and saving after rebasing

Version 10's `world_origin` stores integer `base_cells`, the common `cell_size_m` grid spacing and vertical `height_m`, without the runtime epoch. Local node positions and this origin jointly define global positions, so capturing and reloading a rebased Scene preserves its global frame. Generated terrain geometry, LOD cuts, collision pins, upload queues and GPU caches remain runtime data.

An omitted `world_origin` means an implicit zero origin. Loading infers its common spacing from terrain roots referenced by actual scene nodes; scenes without terrain use `[1, 1]`. This allows valid v9 terrain scenes with nonunit spacing to migrate. Conflicting referenced terrain metrics fail explicitly. An explicit JSON object, `WorldOriginDocument::new`, or `From<WorldOrigin>` supplies a strict metric: even an explicit zero origin with `[1, 1]` cannot be silently replaced by a nonunit terrain metric. Only an implicit, unchanged zero origin may be omitted during serialization. Runtime capture always writes an explicit origin, fixing the resolved spacing.

Inline and file-description readers follow the same rules; v1–v9 files cannot contain `world_origin`. See the [terrain runtime guide](../zh/guide/terrain-runtime.md) for supported rebase participants and limits, and the [P3–P5 validation record](../zh/architecture/terrain-p3-p5-validation.md) for evidence (Chinese).

## Native resources and crate boundaries

`myth_assets::native_geometry` and `myth_assets::native_image` provide CPU codecs independent of the scene format. `.myth-geometry` preserves attributes, buffer layouts and sharing, indices, instance attributes, topology, draw range, bounds and morph data. `.myth-image` preserves pixels, dimensions, format and dynamic mode. Each format has its own version and validation, with a 512 MiB per-file limit.

With `3dgs`, `myth_assets::native_gaussian` provides the independent `.myth-gaussian` codec for fully resident `MythPackedV1` assets. It preserves raw packed words, shared SH tables and indices, bounds, LOD, source basis, color space and mip-splatting settings without quantization. The decoder validates lengths and counts before allocation, finite values, table indices and runtime constraints, with a 512 MiB per-file limit. Streaming metadata and other page encodings remain unsupported for native export. `GaussianSourceDocument::Native` requires scene version 7; its resource format version is independent.

`myth_scene_io` owns logical asset IDs, URIs, scene references and file-save transactions. `GeometryDocument::Native` contains a geometry URI and `geometry_id`. `TextureDocument::Native` contains an image URI, `image_id`, `texture_id` and `NativeTextureSettings`. Image identity is independent of texture identity, allowing different color spaces, samplers and views to share an image. Independent images with identical content also remain independent after file deduplication. Buffer sharing is preserved within a geometry file; aliases across distinct geometry resources are not reconstructed globally.

Native images support RGBA8, RGBA16 float and R8, using tightly packed base-level CPU texels. Dimensions, array/3D layouts and texture views must agree. Dynamic images restore their current pixels and dynamic mode, without the application logic that produces later frames. Mip count and generation settings preserve allocation/generation intent; authored mip chains, padded layouts and automatic GPU readback are outside this version.

## Animation sample storage

The authoring representation remains fully hydrated: `AnimationClipDocument.tracks` owns every time/value array, and `snapshot()`, `to_json()` and `from_json()` perform no sample-file I/O. File storage is a separate `SceneFileDocument` representation. Native clips retain name, duration, events and ordered track descriptions (`property`, `interpolation`, `source_path`), with a `samples` reference containing `uri`, `sha256` and `byte_length`. Player/action settings and node-ID bindings remain in scene JSON.

`SceneFileDocument::from_json` / `read_from_file` inspect a bounded description without accessing samples. `animation_sources()` exposes references for dependency and recovery tooling; they are not members of `SceneDocument.assets`. `hydrate(base)` verifies and reads local files into the existing authoring types. `hydrate_async(base)` uses the configured asset reader and supports HTTP when enabled. `SceneDocument::read_from_file` hydrates local samples automatically, while `load_from_file` uses asynchronous hydration before runtime instantiation. Parse an already verified JSON buffer once, then hydrate that same description when checksums or recovery validation matter.

`myth_assets::native_animation` owns the independent `.myth-animation` codec, with no dependency on scene IO or editor types. Version 1 uses an eight-byte `MYTHANIM` magic, little-endian version, track count and total byte length (24-byte header), followed by 40-byte track records and contiguous raw f32 arrays. Records specify value kind, component width, key/value-row counts and offsets. Times and values are both externalized. The codec preserves float bits, including signed zero; TRS, Quaternion, Morph and CubicSpline tangent/value rows are not quantized or simplified. Scene IO validates property/interpolation agreement and quaternion value constraints after decoding.

The binary decoder checks complete file length, canonical non-overlapping ranges, checked size arithmetic and sample shape before allocation. Per-file and per-clip decoded sample allocation limits are 512 MiB. A scene additionally limits cumulative animation data/allocation to 1 GiB, counting repeated clips and Morph vector overhead; the 64 MiB description limit remains separate. These limits bound input processing rather than enabling lazy playback or unlimited animation sizes.

Both standard document and loaded-scene file saves use native samples by default. An immutable sample file is written per nonempty clip under `<scene filename>.assets/<sha256>.myth-animation`; equal payloads deduplicate without merging logical clip identities. Metadata-only changes do not rewrite numeric payloads, and empty clips need no file. `save_to_file_with_options(path, &SceneSaveOptions { animation_storage: AnimationStorage::Inline })` explicitly requests an inline file. Pure `to_json()` remains an inline authoring export and cannot be used to parse unresolved native references back through `SceneDocument::from_json`; use the disk-description API for those files.

`owned.rs` stages animation with geometry and image files in the same save transaction. Save As rematerializes sample files beside the new JSON. In-memory history owns its samples, but stored scene/recovery dependencies must retain and validate native animation files. External GLB data is never overwritten by this process.

## Importing sources

With `gltf`, add a model beneath a named document root:

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
```

This imports the hierarchy, skeletons, skinning, morphs and animation represented by Myth's prefab loader. Geometry/material sharing and original embedded texture locators are preserved. Animation curves become native document data with stable node-ID bindings, so renaming a node does not require guessing its target from a name path. It is not a lossless archive of every glTF extension. Geometry/texture `node_index` locators remain tied to the source/importer version; automatic reimport and content-version migration are not implemented.

For Gaussian content, add a `GaussianSourceDocument::Ply { uri }` or `::Mgs { uri }` asset and a node whose `GaussianDocument` references its logical ID. Use `GaussianDocument::from_runtime(&instance, asset_id)` to capture configured instance properties. MGS loading waits for resident/bootstrap content; adaptive pages retain the engine's streaming behavior. Stored reveal values are snapshots, not executable playback clocks.

The executable example accepts optional glTF and PLY inputs:

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## Saving files and Save As

`SceneDocument::from_json` / `to_json` validate complete inline documents without file I/O. `SceneFileDocument` parses disk descriptions; native `SceneDocument::read_from_file` also reads animation samples but leaves geometry/images unloaded. Native async `load_from_file` additionally realizes a fresh scene and asset server. `SceneDocument::save_to_file` writes native animation plus JSON, retaining other URIs as authored relative to the destination directory. `LoadedScene::save_to_file` also encodes new, edited and already native runtime resources into `<complete scene filename>.assets/`, captures the scene and rebases references for Save As. `rebase_assets(old_base, new_base)` exposes rebasing separately for hydrated document asset references.

Native file operations enforce a 64 MiB JSON limit. Saving encodes and validates first, writes resource files named by SHA-256 content hashes, then atomically replaces JSON using a same-directory temporary file. New bindings are committed only after success. File reuse does not merge logical identities; corrupt or conflicting content files are not overwritten. Failure preserves the previous scene and bindings but may leave written unreferenced files. Historical resources and failed-save leftovers are not automatically collected.

Destination directories must exist; the adjacent resource directory is created as needed. Save As retains relative references where possible, uses absolute paths for other volumes and keeps HTTP URLs unchanged. Already native resources are also materialized at the new destination; unmodified external sources are not copied. Native persistence is not project packaging: a native-only scene needs its resource directory, and a mixed scene also needs its external dependencies.

## Boundaries and acceptance

Unknown versions/fields, malformed hierarchy, missing or wrong-kind references and unsupported state are errors. Version 1–9 files can be upgraded to version 10; arbitrary future versions are not accepted. Older files retain their inline animation semantics; native sample references require version 4, external LUT sources version 5, native Gaussian sources version 7, terrain sources/instances version 9, and explicit world origins version 10. Both inline and file-description readers check resource introduction versions before upgrading. Version 6 behavior IDs, ownership, enabled states and phases are preserved exactly; only version 2–5 behaviors receive deterministic legacy identities.

Custom material and behavior implementations are provided by the application; scene files persist their data. Unregistered Rust material types, arbitrary closures and unknown codec versions fail explicitly. Renderer device configuration, GUI layout, selection and undo history are outside the format.

GPU allocations, derived world matrices, processed environment maps, mutation/dirty journals, temporal histories, frame counters, streaming residency and GUI helper batches are transient and excluded.

The acceptance path is construct/import → instantiate → edit → save → release → reload with fresh storage → compare authored values, hierarchy and sharing. CPU tests cover persistence; they make no GPU image-equivalence claim. See the [asset pipeline](/architecture/asset-pipeline) for runtime loading and [Gaussian runtime](/architecture/gaussian-runtime) for streaming ownership.

## Animation authoring and application registries

Ordinary scene saving stores rest poses, default morph weights, curves and startup policy. It does not checkpoint playback clocks, consumed events or previous-frame rendering state. `LoadedScene.bindings.animation` retains authoring startup policy: edit it to change initial time, enabled or paused state. Capture reads editable runtime speed, weight and loop settings without treating automatic end-of-clip pauses as authoring edits.

`SceneRegistries` contains `materials` and `behaviors`. Register application codecs, then call `instantiate_with_registries(asset_base, &registries)` or `load_from_file_with_registries(path, &registries)`. Loaded scenes retain cloned registries for later snapshots. Behavior codecs capture actual logic configuration/state and convert handles through context helpers. Material restoration checks the saved source/template, defines, uniform data and binding contract so a changed implementation cannot silently restore a different shader.

SSS profiles are independent logical assets shared by Physical materials. Fresh loading allocates registry IDs and rebinds materials; process-local IDs are never used as persistent references. SSR material IDs are flags and are preserved by value.

For the engine's built-in day/night logic, explicitly register `DayNightCycleCodec` as `"myth.day-night-cycle"`, version `1`. It persists configuration, clock state and sun/moon node references, validates directional lights and restores without advancing the clock. Default registries remain empty.

`MaterialCodec::validate_parameters` is an optional application schema preflight hook (default: accept). Strict codecs should validate typed payloads with unknown-field rejection and use checked JSON conversion such as `behavior_json_value` for nonfinite floats. Generic codec/version/contract/reference checks always run. See the crate's `material_codecs` and `behavior_roundtrip` integration tests for complete codecs.

The original implementation stages were static scene persistence (M1), dynamic glTF/native animation and deformation (M2), material/behavior registries plus world markers (M3), and native CPU geometry/image persistence with registration, edited-source copies, sharing and file deduplication (M4). Scene format version 4 added lossless binary animation and a separate disk-description/hydration layer; version 7 adds lossless resident Gaussian persistence. Source reimport merging is an application/editor workflow; streaming Gaussian export, interchange export, project packaging, automatic GPU readback and exact runtime checkpoints remain separate work. Multiple animation players driving the same node property are rejected until explicit evaluation ordering is supported.

## Sequence persistence and evaluation

`AnimationDocument.sequences` maps stable sequence IDs to duration, loop policy and tracks. Each track references a player NodeId, and its sections reference actions by stable player-local names. Sections carry start/end, source crop, speed, interval looping and fade windows; they contain no keyframe arrays. `active_sequence` is the authored startup selection. `SceneBindings.animation` preserves that choice while runtime selection, cursor and playback state remain ephemeral. Version 8 is required for nonempty sequence data; older descriptions are upgraded without adding a schedule.

The runtime compiles one active sequence into independent section cursors sharing the source clip allocations. Its property mask prevents ordinary mixers from overwriting sequence-owned properties while unrelated animation continues. Deterministic seek and sequence-only advance use the same pose evaluator as normal scene playback, with no behavior/event side effects during sampling. AfterAnimation behaviors still run after the sequence in normal scene updates. Ordinary free-running animation is not part of this deterministic sequence clock.

Validation checks references, finite timing, positive crop ranges, ordering, explicit two-section crossfades and disjoint ownership across tracks, plus bounded sequence/track/section/binding counts. File descriptions validate scheduling against source metadata before following native animation URIs. Inline and native file roundtrips preserve sequence definitions without duplicating source curves. See the [scene IO guide](../guide/scene-io.md#scene-animation-sequences) for endpoint and limit semantics.
