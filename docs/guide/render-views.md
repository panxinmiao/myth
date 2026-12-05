---
description: Publish a scene once, render it from several cameras, and keep separate outputs and temporal history for each view.
---

# Multi-view rendering and migration

Update a scene once and render it from several cameras. You can also use one camera for views with different output sizes or anti-aliasing settings. Each view advances its own render history.

The editor uses these APIs for its main viewport, camera monitor, asset preview, separate preview host, and offline shot rendering. Asset previews have their own scenes and cameras and share the main viewport's GPU device. Orbiting, zooming, or resetting an asset preview affects that preview only. The built-in app loop manages one native window. Multi-window creation and scheduling belong to the host application.

## Choose an entry point

| Goal | API |
| --- | --- |
| Render the active scene and camera | Use `Engine::compose_frame` or `Engine::render_active_scene`. The app uses `engine.default_view`. |
| Render one custom view | Keep a `ViewInstance` across frames and call `Renderer::begin_view_frame`. |
| Render several cameras from one scene update | Call `Scene::publish_frame` once and pass a reference to that publication to each `Renderer::begin_view` call. |
| Keep two images available at the same time | Use separate output backends. `create_offscreen_view` reuses the initialized GPU device and queue. |
| Render several views in turn on one backend | Complete or drop each composer before calling `begin_view` again. |
| Adjust the clip-space projection for a panel or letterbox | Call `prepare_view_camera`, adjust the prepared camera, then call `begin_prepared_view`. |
| Display one image in several regions | Reuse a current `ViewOutput` and its backend texture. Map each region with a `PresentationViewport`. |

Keep each `ViewInstance` across frames. A fresh instance gets a new `ViewId` and starts a new history. The view stores its submitted camera state, and the backend tracks object, skeleton, morph, and effect history by `ViewId`. A single `Renderer` composes and submits its views in sequence.

For native background rendering, `OwnedViewExtractor` can extract a transferable view. The receiving renderer uses `begin_snapshot_view` for an offscreen target or `begin_snapshot_surface_view` for a window. A window request needs the current `SnapshotSurfaceTarget`. Query the target again after resizing or recreating the surface. Sky or environment lighting backed by render attachments uses the ordinary composition path on the renderer that owns those attachments.

## Two views from one scene publication

Start with an initialized `main_renderer` and a scene with two camera nodes, `camera_a` and `camera_b`. Here, `assets` is the scene's `AssetServer`, and `time` is the application's current `FrameTime`. Create the renderer and views outside the frame loop.

```rust
use myth::renderer::ViewInstance;
use myth::resources::AntiAliasingMode;

let mut main_view = ViewInstance::new();
let mut monitor_view = ViewInstance::new();
monitor_view.show_helpers = false;
monitor_view.camera_settings.aa_mode = Some(AntiAliasingMode::None);

// A separate retained target on the same GPU device and queue.
let mut monitor_renderer = main_renderer.create_offscreen_view(640, 360)?;
```

Update the scene once per simulation tick, then publish it for both views.

```rust
// Omit this call if the host already updated the scene.
scene.update(&input, dt);

let frame = scene.publish_frame();
let sample_a = frame.scene().camera(camera_a).unwrap().sample();
let sample_b = frame.scene().camera(camera_b).unwrap().sample();

if let Some(composer) = monitor_renderer.begin_view(
    &frame, &mut monitor_view, &sample_b, &assets, time,
) {
    composer.render();
}
if let Some(composer) = main_renderer.begin_view(
    &frame, &mut main_view, &sample_a, &assets, time,
) {
    composer.render();
}

// Release the scene borrow before editing the scene or starting the next tick.
drop(frame);
```

Either view can render first or skip a frame. To render the same camera at both sizes, pass `&sample_a` to both calls.

`SceneFrame` borrows the scene and finishes the preparation required for publication. Call `Scene::update` separately to advance behaviors and animation. The scene's mutation journal tracks published changes. A slow view that falls behind the retained journal range resynchronizes from the current scene.

To render both cameras sequentially on one backend, give each camera its own view instance and use the same renderer for both calls.

```rust
if let Some(composer) = renderer.begin_view(
    &frame, &mut first_view, &sample_a, &assets, time,
) {
    composer.render();
}
let first_output = first_view.output();

// Consume the first image here, or copy it to a texture you manage.
if let Some(composer) = renderer.begin_view(
    &frame, &mut second_view, &sample_b, &assets, time,
) {
    composer.render();
}
```

The views have independent histories, but the backend owns one default target. A successful second render overwrites that target. `first_output` describes a submission, and a `TextureView` refers to a texture whose contents can change. Use two output backends when both images must remain available.

## Cameras, resolution, and framing

`Camera::sample()` reads the cached camera pose and lens settings. Use `sample_for_world(&world)` when you already have an explicit world transform. Both calls leave the cut marker and jitter sequence alone. Call `Camera::mark_camera_cut()` when an external camera pose jumps.

By default, `CameraProjectionFit::MatchOutput` fits the projection to the target dimensions. `Engine::resize` leaves the authored camera aspect ratio alone. Set `view.camera_settings.projection_fit = CameraProjectionFit::PreserveAspect` to preserve the authored ratio. The presentation layer or a render pass can add letterboxing or crop the image.

The camera stores the authored AA setting. `view.camera_settings.aa_mode` overrides it per view. `None` inherits the camera setting. The scene document stores authored camera settings. It omits jitter, render history, output dimensions, and temporary view interaction.

For advanced clip-space mapping, prepare the camera first and adjust its projection before starting the composer.

```rust
let mut camera = renderer.prepare_view_camera(
    &mut view, &sample, frame.scene().id(), (width, height),
).unwrap();

// If the projection changes, update the VP matrices, frustum, and jitter
// mapping consistently. Keep the same pixel dimensions used for jitter.

if let Some(composer) = renderer.begin_prepared_view(
    &frame, &mut view, camera, &assets, time,
) {
    composer.render();
}
```

The non-copyable `PreparedViewCamera` exposes `camera_mut()` and mutable access to its camera fields. It records the attempt and target generation. `begin_prepared_view` rejects a preparation superseded by another prepare, an abandoned attempt, a different backend, or a recreated target. A same-size resize leaves the target intact. Prepare again after changing a camera source, lens, or AA setting. For ordinary views, use `begin_view`.

## Reuse an output and map input

`ViewOutput` describes a successful submission. It contains the view and scene publication IDs, target generation, submission serial, dimensions, and output kind. A `RetainedTexture` can be reused while it is still current on its backend. A `SurfaceTransient` is usable within the acquired native surface frame.

This example maps one offscreen output to two UI regions. It uses the same image for both regions and leaves the scene and TAA history untouched.

```rust
use myth::math::Vec2;
use myth::renderer::{PresentationFit, PresentationViewport, ViewportRect};

if let Some(output) = view.output().filter(|output| renderer.is_output_current(*output)) {
    let large = PresentationViewport::new(
        ViewportRect::new(Vec2::new(20.0, 40.0), Vec2::new(800.0, 500.0)),
        PresentationFit::Contain,
    );
    let small = PresentationViewport::new(
        ViewportRect::new(Vec2::new(850.0, 40.0), Vec2::new(240.0, 160.0)),
        PresentationFit::Contain,
    );
    let texture = renderer.headless_texture().unwrap();
    let large_image = large.content_rect(output).unwrap();
    let small_image = small.content_rect(output).unwrap();
    // Draw the same texture into both image rectangles.
    // Fill unused space with Contain, or clip to the outer rectangle with Cover.

    if let Some(pixel) = small.map_to_output(pointer_position, output) {
        // pixel is a continuous position in physical output pixels.
        // Keep output with an asynchronous pick and validate it before applying the result.
    }
}
```

Use the same units for the presentation rectangle and pointer position, either UI points or physical pixels. The mapped position always uses the output's pixel dimensions. With `Contain`, input in the letterbox bars or outside the region returns `None`. Before applying an asynchronous pick, check `is_output_current` again and verify that `output.scene_frame.scene_id()` matches the scene that will receive the edit.

`create_offscreen_view` creates a `Rgba8UnormSrgb` target. For gamma-space UI shaders such as `myth_egui`, sample the texture through a `Rgba8Unorm` view to avoid a second sRGB decode. Keep the render attachment in its original format. An additional texture view uses the same underlying image.

## Submission, cancellation, and offline accumulation

Once the GPU queue accepts a frame, the composer advances the view's camera, object, and deformation history, then publishes the new output descriptor. GPU execution can still be in flight after submission.

Dropping the composer before `render()` cancels the attempt. A failed surface acquisition or a frame that fails before submission leaves the previous history intact. The renderer commits ordinary view attempts. Use `Renderer::is_output_current` to check whether a previous offscreen image is still available.

When the scene is paused, you can render one publication repeatedly to accumulate TAA.

```rust
view.restart_sequence(); // Restart jitter while keeping the view ID and submission serial.
let frame = scene.publish_frame();
let sample = frame.scene().camera(camera_node).unwrap().sample();
for _ in 0..8 {
    if let Some(composer) = renderer.begin_view(&frame, &mut view, &sample, &assets, time) {
        composer.render();
    }
}
```

Keep scene updates and scene-wide GPU simulation outside the loop. `restart_sequence` resets camera continuity and makes the next frame reject history. Use it at the start of a reproducible offline capture. `invalidate()` discards history and preserves the jitter sequence. Moving a view to another backend also invalidates its histories. Repositioning a UI region keeps the view and backend.

On the same backend, a view can redraw one publication, and it rejects an earlier publication of the same scene after successfully submitting a newer one. Restart its sequence or use a separate `ViewInstance` if you need to submit earlier publications or switch offline sequences.

## Migrate rendering extensions

`Engine::compose_frame`, `Engine::render_active_scene`, and `Renderer::begin_frame` remain available. The `begin_frame` path keeps the legacy camera-source identity. Use `ViewInstance` to maintain several histories from the same camera.

- `ComposerContext.scene` provides the published `SceneInput`. Read its publication ID with `frame_id()`. Capture authoring data for custom passes during publication, for example with `Engine::compose_frame_with`. Apply scene, behavior, animation, and camera changes before publishing.
- `Skeleton` stores the current joint pose. If an extension previously used `prev_joint_matrices` or `latch_previous_matrices`, save joint transforms on successful submission for each view that needs them.
- The built-in morph path computes previous GPU data per view. An extension that reads a mesh's legacy morph payload needs its own per-view previous state.
- Read `ExtractedScene::render_items` with the `RenderRows::iter()` or `get(index)` methods. Use `get_mut(index)` for rows that this view owns. Edit scene meshes before publication. `ExtractedScene::previous_world_matrix(index)` returns the same draw's previous model matrix. Transparent companion draws inherit history from their source mesh. Newly visible draws use the current matrix when no earlier one is available.
- On the view path, `RenderCamera.camera_id` represents the effective `ViewId`. Use `CameraSample::source_id` or `ViewInstance::camera_source_id()` to identify the actual scene camera.
- Advance GPU simulation once at the scene level. Prepare projection, culling, and sorting for each view. Custom dispatches in several view passes execute for each view.

## What views share

An extractor reuses a `RenderWorldFrame` for the same scene publication and asset namespace. The parent renderer and its `create_offscreen_view` backends share an extractor. They can reuse base mesh rows, selected asset versions, shadow bounds, and joint poses. Independently created renderers have separate extractors. Pass them the same `RenderWorldFrame` explicitly when they should share one publication.

Each view still performs projection, culling, and transparent sorting and reads its own submitted history. Separate backends maintain their own targets, GPU preparation and caches even when they share the device and queue. The first extraction determines the sample time for its world publication.

For example, the GPU light extensions in the repository advance their simulation clock once. Separate backends run `GPU_Field_Generate` or `Lumen_Tide_Light_Generate` independently to populate their own buffers at that same time.

An idle view's temporal resources on a backend can be pruned after 120 rendering attempts. Closing an offscreen backend releases its caches. Environment caches are partitioned by scene and asset store. Streamed SOG combines demand leases from active views. A slow view retains its demand between renders, while an empty frame, scene switch, or explicit cancellation releases that view's demand. Demand expires after 30 seconds without a refresh. The views share the streaming budgets and may settle at different levels of detail.

The view output descriptor itself adds no target allocation, full-screen copy, or composition pass. To measure the cost of using the view APIs, compare whole frames at the same scene, quality settings, and number of views.

The editor loads and renders asset previews as they become visible. Its preview scenes are static and their caches have size limits. Evicted previews may need to load again when shown. Separate scenes retain their resource-loading costs, and cached images and offscreen targets use GPU memory.

The native runner manages a single window. Applications that create more OS windows supply their own surface lifecycle, DPI and input handling. Reusing a retained image requires rendering on the GPU device that owns its texture.
