# Myth Engine Python Bindings

Official Python bindings for Myth Engine, built on top of the same Rust and wgpu renderer used by the main engine.

The Python layer mirrors the current engine architecture closely:

- `App` for a built-in window and event loop
- `Renderer` for embedding Myth into an external GUI or headless pipeline
- `Engine` and `Scene` proxies for scene construction
- typed component proxies, readback helpers, dynamic textures, and Gaussian splatting support

---

## Installation

### From PyPI

```bash
pip install myth-py
```

### From source

```bash
git clone https://github.com/panxinmiao/myth.git
cd myth/bindings/python

pip install maturin
maturin develop --release
```

The bindings target Python 3.10+.

Before building a wheel or source archive for distribution, run `python ../../scripts/prepare-python-licenses.py` from `bindings/python` to include the repository licenses.

---

## Quick Start

```python
import myth

app = myth.App(
    title="Myth Python Quickstart",
    render_path=myth.RenderPath.HIGH_FIDELITY,
)

orbit = myth.OrbitControls(position=[0.0, 2.0, 5.0], target=[0.0, 0.0, 0.0])
camera_node = None
cube_node = None


@app.init
def on_init(ctx: myth.Engine) -> None:
    global camera_node, cube_node

    scene = ctx.create_scene()

    cube_node = scene.add_mesh(
        myth.BoxGeometry(width=1.0, height=1.0, depth=1.0),
        myth.PhysicalMaterial(color="#ff7a33", roughness=0.35, metalness=0.0),
    )

    camera_node = scene.add_camera(myth.PerspectiveCamera(fov=45.0, near=0.1))
    camera_node.position = [0.0, 1.5, 4.0]
    camera_node.look_at([0.0, 0.0, 0.0])
    scene.active_camera = camera_node

    sun = scene.add_light(myth.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=4.0))
    sun.position = [4.0, 6.0, 2.0]
    sun.look_at([0.0, 0.0, 0.0])

    scene.set_background_color(0.08, 0.09, 0.12)


@app.update
def on_update(ctx: myth.Engine, frame: myth.FrameState) -> None:
    orbit.update(camera_node, frame.dt)
    cube_node.rotate_y(frame.dt)


app.run()
```

Notes for the current bindings:

- `App` and `Renderer` default to the basic render path if you omit `render_path`.
- Use `RenderPath.HIGH_FIDELITY` explicitly for bloom, tone mapping, SSAO, SSGI, SSR, IBL-heavy scenes, and all 3D Gaussian splatting examples.
- `OrbitControls.update(...)` expects the camera node and `frame.dt`.

---

## Two Runtime Modes

| Mode | Entry point | Best for |
| --- | --- | --- |
| App mode | `myth.App(...)` | Built-in windows on Windows, macOS and Linux (X11 or Wayland) |
| Renderer mode | `myth.Renderer(...)` | External native windows and headless rendering |

### App mode

`App` owns the window and runs the event loop. You register callbacks with `@app.init` and `@app.update`.

### Renderer mode

Use `init_headless()` for offscreen rendering with a compatible GPU backend. For
an external window, `init_with_handle()` takes a Win32 `HWND`, a macOS `NSView*`
on the main thread, or a Linux X11 window ID. On X11, pass the toolkit's Xlib
`Display*` as `display_handle` or let Myth connect to `DISPLAY`. Native Wayland
embedding is unsupported. Keep the window and any borrowed display alive until
`dispose()` completes. See the [GLFW example](examples/glfw_demo.py) for the
platform-specific calls.

```python
import myth

renderer = myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY)
renderer.init_with_handle(window_handle, width, height)

scene = renderer.create_scene()

while running:
    poll_events()
    renderer.frame(1.0 / 60.0)

renderer.dispose()
```

---

## Current Capability Highlights

### glTF loading and animation

The Python package supports glTF assets that use `EXT_meshopt_compression`.

```python
root = ctx.load_gltf("path/to/model.glb")
scene.play_if_any_animation(root)
```

### Dynamic textures

The bindings expose the current dynamic texture workflow directly:

```python
texture = ctx.create_dynamic_texture(
    "video-frame",
    width,
    height,
    initial_rgba_bytes,
    color_space="srgb",
)

texture.update_data(next_rgba_bytes)
```

`data` can be `bytes`, `bytearray`, `memoryview`, or other C-contiguous `uint8` buffers.

### Headless rendering and readback

Render a procedural cube to tightly packed RGBA8 bytes. The example uses a GPU-backed offscreen target and requires no window or asset files.

```python
import myth

renderer = myth.Renderer()
renderer.init_headless(256, 256)

scene = renderer.create_scene()
scene.add_mesh(myth.BoxGeometry(1, 1, 1), myth.UnlitMaterial(color=[0.2, 0.6, 1.0]))
camera = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))
camera.position = [0, 2, 5]
camera.look_at([0, 0, 0])
scene.active_camera = camera

renderer.frame(1.0 / 60.0)
pixels = renderer.readback_pixels()
print(len(pixels))  # 262144 bytes
renderer.dispose()
```

For continuous capture, use `create_readback_stream(...)`, `try_submit(...)`, and `try_recv_into(...)`.

### Screen-space lighting

```python
scene.set_ssgi(True, quality="high", intensity=1.0, max_distance=6.0)
scene.set_ssgi_atrous_passes(2)

scene.set_ssr(True, quality="high", intensity=1.0, spatial_radius=1)
scene.set_ssr_max_steps(24)
```

Use the headless smoke test in `examples/headless_screen_space_test.py` for a compact end-to-end setup, or `examples/screen_space_demo.py` for an interactive scene.

### 3D Gaussian splatting

```python
asset = ctx.load_gaussian_npz("path/to/point_cloud.npz")

node = scene.add_gaussian_asset("gaussian_asset", asset)
node.rotation_euler = [90, 0, 0]
```

An initialized `Renderer` and the `Engine` passed to an `App` callback both load resident PLY, NPZ, SPZ and bundled SOG v2 assets. Attach each asset to a scene from the same engine. Run the [Gaussian splatting example](examples/gaussian_splatting.py) with `RenderPath.HIGH_FIDELITY`. Set `asset.color_space` to `"lin_rec709_display"` only when the source stores linear Rec.709 values.

### Advanced customization

The Python bindings now expose a focused subset of the engine's advanced extension surface:

- `Engine.register_shader_template(...)` / `Renderer.register_shader_template(...)` for named WGSL template registration.
- `ShaderMaterial(...)` for custom mesh materials in either `shader_mode="body"` or `shader_mode="template"`.
- `FullscreenPostPass(...)` plus `add_fullscreen_post_pass(...)` for reusable fullscreen HDR post-process passes.

`ShaderMaterial` provides a stable uniform block with:

- `u_material.base_color`, `accent_color`, `edge_color`, `emissive_color`
- `u_material.opacity`, `alpha_test`
- `u_material.params0` .. `u_material.params3`
- optional `t_map` / `s_map`

---

## Examples

The examples directory reflects the current binding surface:

| Example | Coverage |
| --- | --- |
| `examples/demo.py` | Basic scene setup, mesh creation, orbit controls |
| `examples/earth.py` | Textures and layered scene composition |
| `examples/bloom_demo.py` | High-fidelity post-processing |
| `examples/screen_space_demo.py` | Interactive SSGI/SSR tuning |
| `examples/video_texture.py` | Dynamic texture updates |
| `examples/custom_shader_material.py` | Custom mesh materials via `ShaderMaterial` |
| `examples/custom_post_fx.py` | Named shader templates and reusable fullscreen post passes |
| `examples/gaussian_splatting.py` | 3DGS pipeline and asset metadata |
| `examples/shadows.py` | Light setup and shadow toggles |
| `examples/sponza.py` | Large glTF scene loading |
| `examples/gltf_viewer.py` | Generic GLB viewer |
| `examples/glfw_demo.py` | External windows on Windows, macOS and Linux/X11 |
| `examples/pyside_demo.py` | Qt embedding on Windows |
| `examples/rendercanvas_demo.py` | RenderCanvas embedding on Windows |
| `examples/headless_simple_test.py` | Minimal offscreen render |
| `examples/headless_stream_test.py` | Readback stream usage |
| `examples/headless_readback_test.py` | Direct pixel readback |
| `examples/headless_screen_space_test.py` | Headless SSGI/SSR smoke test |
| `examples/headless_area_light_test.py` | Area-light descriptors, live components, and classic/clustered GPU rendering |
| `examples/headless_shadow_test.py` | PCF/PCSS configuration and real area-shadow rendering in both lighting paths |

---

## Documentation

| File | Purpose |
| --- | --- |
| [Python API reference](docs/API.md) | Classes, methods, and configuration |
| [Python API reference (中文)](docs/API_zh.md) | Chinese API reference |
| [Python user guide](docs/UserGuide.md) | Installation, scene setup, and rendering |
| [Python user guide (中文)](docs/UserGuide_zh.md) | Chinese user guide |
| [Python type stubs](myth/__init__.pyi) | Editor completion and static analysis |
| [Rust quick start](https://myth.panxinmiao.com/docs/guide/quick-start/) | Set up a Rust application with Myth |

---

## Practical Notes

- `rotation` uses radians, while `rotation_euler` uses degrees.
- `FrameState` exposes both `delta_time` and the alias `dt`, plus `elapsed` and the alias `time`.
- `TextureHandle.update_data(...)` only works for textures created through `create_dynamic_texture(...)`.
- `Renderer.poll_device()` is part of the readback-stream workflow and should be called in headless streaming loops.

## Third-party Notices

The extension embeds the LTC lookup tables from [selfshadow/ltc_code](https://github.com/selfshadow/ltc_code)
for rectangular area-light shading. Their full redistribution notice is included
in every wheel at [myth/third-party/ltc-LICENSE.txt](myth/third-party/ltc-LICENSE.txt).
