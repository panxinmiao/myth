# Headless & Offscreen Rendering

Myth can run with **no window at all**, reading rendered results directly back into CPU memory. This makes the engine a natural fit for **CI/CD automated testing, cloud rendering, server-side thumbnail generation, and offline video composition**.

## 1. Headless Initialization

Unlike the windowed `App`-based flow, headless rendering operates the `Engine` directly, initializing the GPU at a given resolution (without a surface) via `init_headless`:

```rust
use myth::prelude::*;

fn main() {
    let mut engine = Engine::default();

    let (width, height) = (800, 600);
    // Initialize the GPU in headless mode — no window, no surface
    pollster::block_on(engine.init_headless(width, height, None))
        .expect("headless init failed");

    // …build the scene (see below)
}
```

## 2. Building the Scene

In headless mode, the scene is built exactly as in the windowed flow:

```rust
let scene = engine.scene_manager.create_active();

// A cube with a checkerboard material
let image = engine.assets.images.add(Image::checkerboard(512, 512, 64));
let tex = engine.assets.textures.add(Texture::new_2d(Some("checker"), image));
let _cube = scene.spawn_box(2.0, 2.0, 2.0, UnlitMaterial::new(Vec4::ONE).with_map(tex), &engine.assets);

// Camera
let cam = scene.add_camera(Camera::new_perspective(45.0, width as f32 / height as f32, 0.1));
scene.edit_node(cam).set_position(0.0, 3.0, 8.0).look_at(Vec3::ZERO);
scene.active_camera = Some(cam);

// Directional light
let light = scene.add_light(Light::new_directional(Vec3::ONE, 5.0));
scene.edit_node(light).set_position(5.0, 10.0, 5.0).look_at(Vec3::ZERO);
```

## 3. Render and Read Back Pixels

Manually advance a frame, render the active scene, then read the framebuffer back to the CPU:

```rust
// Advance one frame of logic (dt in seconds)
engine.update(0.016);

// Render the active scene
let rendered = engine.render_active_scene();
assert!(rendered, "render_active_scene returned false");

// Read back pixels (RGBA8)
let pixels = engine.readback_pixels().expect("readback failed");

// Save as PNG with the image crate
image::save_buffer(
    "output.png",
    &pixels,
    width,
    height,
    image::ColorType::Rgba8,
).expect("failed to save output.png");
```

::: tip Complete Example
The repository's [`examples/headless_export.rs`](https://github.com/panxinmiao/myth/blob/main/examples/headless_export.rs) provides a ready-to-run complete example:
```bash
cargo run --example headless_export --no-default-features
```
:::

## 4. Capture a single submitted frame

In Myth 0.4, windowed and headless renderers can request a one-shot capture
of the next successfully submitted final-LDR frame. The engine captures
that frame before surface-only hooks and native editing helpers are composited.

```rust
let request = engine.request_frame_readback()?;

// Render normally. Poll from a later application tick until it returns a frame.
if let Some(frame) = engine.try_take_frame_readback(request)? {
    // Use frame.width, frame.height, frame.pixel_format, and frame.color_space
    // to encode frame.pixels, then remove the completed request from app state.
}
```

Keep the request paired with the renderer that created it. Each renderer
allows one outstanding request. A skipped frame leaves it pending.
`frame_readback_was_submitted()` can tell you when temporary capture settings
are safe to restore. `try_take_frame_readback()` polls without blocking and
consumes the result when ready. If the capture is no longer needed, use
`cancel_frame_readback()` on the issuing renderer.

The returned pixels are tightly packed in rows from top to bottom.
The format reports RGBA8 or BGRA8 and the color space reports linear or
sRGB. Preserve that metadata when passing the bytes to an encoder.

## 5. High-Throughput Readback Stream

Use the headless `ReadbackStream` for continuous frame export. As in 0.3,
first render the headless target successfully and then submit it to the
stream. `submit_to_stream()` returns a ring-full error when all slots are
in use. Real-time callers can drop that frame or drain the stream and retry.
`submit_to_stream_blocking()` waits for capacity and keeps completed frames
in a bounded stash. Call `poll_device()` in the non-blocking loop and drain
completed frames regularly.

## Use Cases

- **CI / regression testing:** Render reference images on a GPU server with no display and do pixel-level comparison.
- **Cloud rendering / thumbnail services:** Generate preview images of 3D models on demand.
- **Offline video generation:** Render frame-by-frame at a fixed step and encode to video.

## Next Steps

- Understand the full frame composition flow → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand the underlying resource scheduling → [Render Graph](/architecture/render-graph)
