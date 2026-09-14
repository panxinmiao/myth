# Authored GPU light fields

`myth_gpu_lights` supplies a serializable, node-owned GPU light-field behavior,
its emitter material codec, and the renderer extension used by Myth Editor and
`myth_preview`. Grid and Volume distributions are independent of showcase code.

`Parameters` controls 1–2048 lights, dimensions, motion, colors, intensity, range,
marker size and visibility. A field's node transform moves both the lights and
their markers. Hiding the node or a parent suppresses illumination; disabling
the behavior freezes its clock. `local_lights` and `show_emitters` are separate
switches. These GPU point lights currently do not cast shadows.

For custom hosts:

1. Call `register(&mut SceneRegistries)` before loading a scene.
2. Own a `GpuLightRenderer` alongside the renderer.
3. After `scene.prepare_render()`, call `prepare(renderer, scene, assets)` and
   handle errors before beginning the frame.
4. Pass the frame composer through `inject(frame)` before rendering it.

The preview host performs these steps automatically. Scene JSON stores behavior
parameters and ordinary asset references; GPU buffers and pipelines are rebuilt.
Emitter geometry must carry the validated `gpu_light_id` vertex attribute;
`emitter_geometry()` and `emitter_material()` provide matching resources.

The frame composer currently has one GPU local-light producer slot. Multiple
fields and combinations with Lumen Tides are rejected. Hosts composing multiple
extensions must let the leaving producer restore its renderer configuration
before the entering producer enables clustering. The editor's
`gpu_field_authoring` example verifies this transition with actual GPU output.
