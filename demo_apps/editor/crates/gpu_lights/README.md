# Fixed GPU light-field code example

`myth_editor_gpu_lights` is an unpublished, editor-private code example of Myth's
GPU local-light injection API, stored under `demo_apps/editor/crates/gpu_lights`. It
supplies two fixed distributions, Grid and Volume, together with a serializable
behavior, matching emitter material and opt-in renderer adapter. It is not a
general GPU-light authoring model or a particle system. Its twelve-second motion
is evaluated analytically; it has no spawning, lifetime, force or collision model.

The editor has no dedicated creation menu or field panel for these patterns.
Existing scene documents retain their codecs and can be opened through explicit
demonstration compatibility support. Applications choose and register this example
in their own code; the standard `myth_preview` host does not include it implicitly.

`Parameters` controls 1–2048 lights, dimensions, motion, colors, intensity, range,
marker size and visibility within these two patterns. A field's node transform
moves both the lights and their markers. Hiding the emitter node suppresses its
illumination. Visibility is node-local in Myth: hiding an ancestor does not hide
the emitter. Disabling the behavior freezes its clock. `local_lights` and
`show_emitters` are separate switches. These GPU point lights do not cast shadows.

For custom hosts:

1. Call `register(&mut SceneRegistries)` before loading a scene.
2. Own a `GpuLightRenderer` alongside the renderer.
3. After `scene.prepare_render()`, call `prepare(renderer, scene, assets)` and
   handle errors before beginning the frame.
4. Pass the frame composer through `inject(frame)` before rendering it.

For a complete, opt-in native host, see
[`gpu_field_host.rs`](../../examples/gpu_field_host.rs). It calls
`register` and implements `PreviewRenderExtension` explicitly; it can be copied
into project code and used with `myth_preview::run_with_extension`. Add an explicit
`myth_editor_gpu_lights` path dependency to the project's `code/Cargo.toml`, pointing
at this private example directory; the other engine types come from `myth_preview`
re-exports. This example is not an engine SDK package or a supported GPU authoring API.
A project that
previously relied on automatic GPU support must add this adapter and rebuild its
host. The example accepts the normal `--request` and `--controlled` arguments.

Scene JSON stores behavior parameters and ordinary asset references; GPU buffers
and pipelines are rebuilt. The existing `myth.gpu-light-field` behavior and
`myth.gpu-light-field.emitter` material type IDs and document versions are retained.
Emitter geometry must carry the validated `gpu_light_id` vertex attribute;
`emitter_geometry()` and `emitter_material()` provide matching resources.

The frame composer currently has one GPU local-light producer slot. Multiple
fields and combinations with Lumen Tides are rejected. Hosts composing multiple
extensions must let the leaving producer restore its renderer configuration
before the entering producer enables clustering. The
[`gpu_field_authoring` acceptance example](../../examples/gpu_field_authoring.rs)
verifies saved-scene compatibility and producer transitions with actual GPU output.
Its code-only fixture factories live in the editor's `demo_support` module and are
not editor UI controls.

For source ownership, template boundaries and the Rust package/module migration,
see the editor's [architecture guide](../../ARCHITECTURE.md). Engine crates and
the standard preview host do not depend on this private example.
