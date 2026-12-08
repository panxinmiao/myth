# Myth Engine Python API Reference

This reference describes the current public Python binding surface implemented under bindings/python/src and surfaced to users through the myth module and myth/__init__.pyi.

Use this document together with [UserGuide.md](UserGuide.md) when you want practical examples.

---

## Module Overview

| Entry | Purpose |
| --- | --- |
| `myth.App` | Built-in window + event loop |
| `myth.Renderer` | External-window or headless renderer |
| `myth.Engine` | Callback-time engine proxy |
| `myth.Scene` | Handle to a scene and its settings |
| `myth.Object3D` | Scene node handle with transform helpers |
| `myth.TextureHandle` | Opaque texture handle, including dynamic updates |
| `myth.ReadbackStream` | High-throughput headless readback |
| `myth.GaussianAsset` | Loaded 3D Gaussian splat asset |
| `myth.OrbitControls` | Camera orbit helper |

Important conventions in the current bindings:

- `rotation` uses radians.
- `rotation_euler` uses degrees.
- `FrameState` exposes both `delta_time` and the alias `dt`, plus `elapsed` and the alias `time`.
- `App` and `Renderer` default to the basic render path unless you set `render_path` explicitly.

---

## RenderPath

```python
myth.RenderPath.BASIC
myth.RenderPath.HIGH_FIDELITY
```

| Value | Meaning |
| --- | --- |
| `RenderPath.BASIC` | Forward LDR path |
| `RenderPath.HIGH_FIDELITY` | HDR + post-processing path |

The bindings also accept legacy strings such as `"basic"`, `"hdr"`, and `"high_fidelity"`, but the enum is preferred in new code.

Use `HIGH_FIDELITY` when you need bloom, tone mapping, SSAO, or Gaussian splatting.

---

## ClusteredShadingMode

```python
myth.ClusteredShadingMode.force_off()
myth.ClusteredShadingMode.force_on()
myth.ClusteredShadingMode.auto(threshold=16)
```

| Mode | Meaning |
| --- | --- |
| `force_off()` | Always use the classic forward light loop |
| `force_on()` | Always run clustered-lighting compute passes |
| `auto(threshold=N)` | Switch to clustered shading once the scene light count reaches `N` |

---

## App

`App` is the highest-level entry point.

```python
app = myth.App(
    title="Myth Engine",
    render_path=myth.RenderPath.HIGH_FIDELITY,
    vsync=True,
    clustered_shading=myth.ClusteredShadingMode.auto(20),
    clear_color=[0.1, 0.1, 0.1, 1.0],
)
```

Core members:

| Member | Type | Notes |
| --- | --- | --- |
| `title` | `str` | Window title |
| `render_path` | `str | RenderPath` | Defaults to the basic path when omitted |
| `clustered_shading` | `str | ClusteredShadingMode` | Controls classic-vs-clustered forward lighting routing |
| `vsync` | `bool` | Presentation mode toggle |
| `clear_color` | RGBA sequence | Default background for new scenes created by this `App`. Use `scene.set_background_color(...)` to override it |

Decorator workflow:

```python
@app.init
def on_init(ctx: myth.Engine) -> None:
    ...

@app.update
def on_update(ctx: myth.Engine, frame: myth.FrameState) -> None:
    ...

app.run()
```

The engine context is valid during `@app.init` and `@app.update` callbacks. If a
callback raises, `app.run()` closes the window and re-raises the original exception
with its traceback.

---

## Renderer

`Renderer` draws into a native host window or to a headless target. `App`
creates its own winit window on Windows, macOS and Linux (X11 or Wayland).

```python
renderer = myth.Renderer(
    render_path=myth.RenderPath.HIGH_FIDELITY,
    vsync=True,
    clustered_shading=myth.ClusteredShadingMode.force_on(),
)
```

Initialization methods:

| Method | Purpose |
| --- | --- |
| `init_with_handle(window_handle, width, height, *, display_handle=None)` | Bind to a host window using framebuffer dimensions in pixels |
| `init_headless(width, height, format=None)` | Start an offscreen renderer |
| `dispose()` | Release GPU resources |

| Host platform | `window_handle` | `display_handle` |
| --- | --- | --- |
| Windows | Win32 `HWND` | Omit |
| macOS | `NSView*` on the application main thread | Omit |
| Linux/X11 | X11 window ID | Optional Xlib `Display*`. When omitted, Myth connects to `DISPLAY` |

Keep the window and any supplied display alive until `dispose()` completes.
The Linux raw-window entry point supports X11. Native Wayland surfaces are
unsupported here. `init_headless()` requires a compatible GPU backend and
takes no window or display handle.

Frame-control methods:

| Method | Purpose |
| --- | --- |
| `update(dt=None)` | Advance engine time and scene logic |
| `render()` | Draw one frame |
| `frame(dt=None)` | `update()` + `render()` |
| `resize(width, height)` | Notify the renderer about a new size |

Scene and asset methods mirrored from `Engine`:

- `create_scene()`
- `active_scene()`
- `set_active_scene(scene)`
- `remove_scene(scene)`
- `load_texture(...)`
- `create_dynamic_texture(...)`
- `load_hdr_texture(...)`
- `load_gltf(...)`
- `load_gaussian_ply(...)`
- `load_gaussian_npz(...)`
- `load_gaussian_spz(...)`
- `load_gaussian_sog(...)`

`Renderer.load_scene(path)` loads an editor `.mythscene` and returns the newly
active `Scene`. Relative assets and sidecars are resolved from the scene file's
directory. If loading fails, the previously active scene stays active.

Input injection methods for external windows:

- `inject_key_down(key)`
- `inject_key_up(key)`
- `inject_mouse_move(x, y)`
- `inject_mouse_down(button)`
- `inject_mouse_up(button)`
- `inject_scroll(dx, dy)`

Read-only runtime properties:

- `time`
- `frame_count`
- `input`

---

## Engine

`Engine` is the proxy object passed into App callbacks.

Read-only properties:

| Property | Meaning |
| --- | --- |
| `time` | Elapsed time in seconds |
| `frame_count` | Number of frames processed |
| `input` | Input proxy |

Primary methods:

| Method | Purpose |
| --- | --- |
| `create_scene()` | Create and activate a scene |
| `active_scene()` | Get the current scene proxy |
| `set_active_scene(scene)` | Activate an existing scene in this engine |
| `remove_scene(scene)` | Remove a scene and invalidate its scene and node handles |
| `load_texture(path, color_space="srgb", generate_mipmaps=True)` | Load an image texture |
| `create_dynamic_texture(name, width, height, data, color_space="srgb", generate_mipmaps=False)` | Create a mutable RGBA texture |
| `load_hdr_texture(path)` | Load an HDR environment texture |
| `load_gltf(path)` | Load and instantiate a glTF/GLB asset into the active scene |
| `load_gaussian_ply(path)` | Load a Gaussian splat asset from PLY |
| `load_gaussian_npz(path)` | Load a Gaussian splat asset from NPZ |
| `load_gaussian_spz(path, *, untagged_source_frame="official_rub")` | Load a Gaussian splat asset from SPZ v4 |
| `load_gaussian_sog(path)` | Load a bundled PlayCanvas / SuperSplat SOG v2 asset |
| `set_title(title)` | Update the built-in window title when App mode is active |

The Gaussian loaders return resident assets from an initialized `Renderer`
or the callback `Engine` proxy. Attach an asset with
`scene.add_gaussian_asset(name, asset)` on a scene owned by the same engine.

For known untagged SplatTransform output that retains raw RDF coordinates, pass
`untagged_source_frame="splat_transform_raw_rdf"`. This is an explicit
compatibility choice, not auto-detection; a concrete Adobe coordinate tag in
the file always takes precedence.

---

## FrameState

`FrameState` is passed to `@app.update`.

| Property | Alias | Meaning |
| --- | --- | --- |
| `delta_time` | `dt` | Seconds since the previous frame |
| `elapsed` | `time` | Total elapsed seconds |
| `frame_count` | none | Total frame index |

---

## Scene

`create_scene()` creates a scene and makes it active. A `Scene`, its `Object3D`
handles, and their components stay bound to that scene when the active scene changes.
Parent and child nodes passed to `attach()` and the node assigned to `active_camera`
must belong to the receiving scene.

Use `set_active_scene(scene)` to switch back to an existing scene. Removing the
active scene leaves `active_scene()` as `None` until another scene is activated.
Using a removed scene or node raises `ReferenceError`; passing a scene to a
different engine raises `ValueError`.

Scenes made by `create_scene()` can share their engine's geometry, materials,
textures and Gaussian assets. Geometry and material descriptors bind to the
engine when first used by `add_mesh()`. A scene loaded from disk keeps its own
assets. You can change its camera or transforms in memory. Directly attaching
engine-owned meshes, textures or Gaussian assets to it raises `ValueError`.
Disposing a renderer invalidates the handles it created.

### Core node creation

| Method | Returns |
| --- | --- |
| `create_node(name=None)` | Empty root `Object3D` for grouping or transforms |
| `add_mesh(geometry, material)` | `Object3D` |
| `add_camera(camera)` | `Object3D` |
| `add_light(light)` | `Object3D` |
| `add_gaussian_asset(name, asset)` | `Object3D` |
| `attach(child, parent)` | `None` |
| `remove_node(node)` | `None` |
| `find_node_by_name(name)` | `Object3D | None` |

### Active camera

`remove_node(node)` removes the entire subtree. If it contains the active camera,
the selection becomes `None`. Assign `scene.active_camera = None` to clear the
selection manually.

```python
scene.active_camera = camera_node
```

If no active camera is set, nothing is rendered.

### Background and environment

| Method | Purpose |
| --- | --- |
| `set_background_color(r, g, b)` | Set a solid background color |
| `set_environment_map(texture)` | Set the IBL/skybox source texture |
| `set_environment_intensity(value)` | Control environment light strength |
| `set_ambient_light(r, g, b)` | Set ambient contribution |

### Post-processing helpers

| Method | Purpose |
| --- | --- |
| `set_bloom(enabled, strength=None, radius=None)` | Convenience bloom toggle and tuning |
| `set_bloom_enabled(enabled)` | Toggle bloom |
| `set_bloom_strength(value)` | Tune bloom strength |
| `set_bloom_radius(value)` | Tune bloom radius |
| `set_ssao_enabled(enabled)` | Toggle SSAO |
| `set_ssao_radius(value)` | Tune SSAO radius |
| `set_ssao_bias(value)` | Tune SSAO bias |
| `set_ssao_intensity(value)` | Tune SSAO intensity |
| `set_ssgi(enabled, quality=None, intensity=None, max_distance=None, thickness=None)` | Convenience SSGI toggle and tuning |
| `set_ssgi_enabled(enabled)` | Toggle SSGI |
| `set_ssgi_quality(value)` | Select an SSGI quality preset |
| `set_ssgi_intensity(value)` | Tune indirect light intensity |
| `set_ssgi_max_distance(value)` | Tune SSGI trace distance |
| `set_ssgi_thickness(value)` | Tune thickness rejection |
| `set_ssgi_max_steps(value)` | Tune SSGI trace steps |
| `set_ssgi_atrous_passes(value)` | Tune SSGI denoiser passes |
| `set_ssr(enabled, quality=None, intensity=None, max_distance=None, thickness=None, spatial_radius=None)` | Convenience SSR toggle and tuning |
| `set_ssr_enabled(enabled)` | Toggle SSR |
| `set_ssr_quality(value)` | Select an SSR quality preset |
| `set_ssr_intensity(value)` | Tune reflection intensity |
| `set_ssr_max_distance(value)` | Tune SSR trace distance |
| `set_ssr_thickness(value)` | Tune thickness rejection |
| `set_ssr_max_steps(value)` | Tune SSR trace steps |
| `set_ssr_spatial_radius(value)` | Tune SSR spatial cleanup radius |
| `set_tone_mapping_mode(mode)` | Change tone-mapper |
| `set_tone_mapping(mode, exposure=None, gamma=None)` | Tone-mapper + exposure/gamma |

Supported tone-mapping strings:

- `"linear"`
- `"neutral"`
- `"reinhard"`
- `"cineon"`
- `"aces"`
- `"agx"`
- `"agx_punchy"`

Supported SSGI/SSR quality strings:

- `"low"`
- `"medium"`
- `"high"`
- `"ultra"`
- `"custom"`

### Animation helpers

| Method | Purpose |
| --- | --- |
| `play_animation(node, name)` | Play a named animation clip |
| `play_if_any_animation(node)` | Play the first available clip |
| `play_any_animation(node)` | Alias for `play_if_any_animation` |
| `list_animations(node)` | Return available clip names |
| `get_animation_mixer(node)` | Return `AnimationMixer` or `None` |

---

## Object3D

`Object3D` is a scene node handle with transform helpers and optional typed component proxies.

### Transform properties

| Property | Units |
| --- | --- |
| `position` | xyz coordinates |
| `rotation` | radians |
| `rotation_euler` | degrees |
| `scale` | xyz scale |

### General properties

| Property | Meaning |
| --- | --- |
| `visible` | Node visibility |
| `cast_shadows` | Mesh shadow-casting toggle |
| `receive_shadows` | Mesh shadow-receive toggle |
| `name` | Optional node name |

### Transform helpers

- `set_uniform_scale(s)`
- `rotate_x(angle)`
- `rotate_y(angle)`
- `rotate_z(angle)`
- `rotate_world_x(angle)`
- `rotate_world_y(angle)`
- `rotate_world_z(angle)`
- `look_at(target)`

### Component proxies

| Property | Returns |
| --- | --- |
| `light` | `DirectionalLightComponent \| PointLightComponent \| SpotLightComponent \| RectAreaLightComponent \| None` |
| `camera` | `PerspectiveCameraComponent | OrthographicCameraComponent | None` |
| `mesh` | `MeshComponent | None` |

---

## Geometry, Materials, Cameras, and Lights

### Geometry classes

- `BoxGeometry`
- `SphereGeometry`
- `PlaneGeometry`
- `Geometry` for custom vertex/index data

### Material classes

- `UnlitMaterial`
- `PhongMaterial`
- `PhysicalMaterial`

Use `PhysicalMaterial` for most PBR scenes. The bindings accept color strings such as `"#ff7a33"` as well as float sequences.

### Camera classes

- `PerspectiveCamera`
- `OrthographicCamera`
- `AntiAliasing`

`PerspectiveCamera` uses an infinite far plane. Its legacy `far` argument is
accepted for compatibility. `OrthographicCamera.far` sets the far clipping plane.

### Light classes

- `DirectionalLight`
- `PointLight`
- `SpotLight`
- `RectAreaLight`
- `ShadowConfig` and `ShadowFilter`

The runtime node proxies expose their components through `node.camera` and `node.light`, so you can create a node first and tune the attached component later.

```python
panel = scene.add_light(myth.RectAreaLight(
    color=[1.0, 0.9, 0.8], intensity=12.0, width=3.0, height=2.0, range=15.0,
))
panel.position = [0, 4, 3]
panel.look_at([0, 0, 0])
panel.light.width = 4.0
panel.light.intensity = 10.0
```

`RectAreaLight` defaults to white, intensity 1, width/height 1, and range 10.
It emits from its local XY plane toward local -Z. `color * intensity` is linear
surface radiance: increasing width or height increases total emitted power.
Width and height are full local-space extents; range is a finite positive
world-space cutoff from the nearest point on the panel and is not scaled with
the node. Invalid dimensions, range, intensity, or degenerate transforms disable
the light, matching the Rust API. It does not create a visible mesh.

Descriptors and `RectAreaLightComponent` expose mutable `color`, `intensity`,
`width`, `height`, `range`, and `cast_shadows`. Changes to a descriptor after
`scene.add_light()` do not affect the scene; use `node.light` for live edits.

### PCF, PCSS, and area-light shadows

All four light descriptors accept keyword-only `shadow=ShadowConfig(...)`.
Existing positional arguments are unchanged; `RectAreaLight` also accepts
keyword-only `cast_shadows=False`. Shadows remain opt-in for every light.

```python
panel = scene.add_light(myth.RectAreaLight(
    intensity=12.0, width=2.0, height=1.0, range=15.0,
    cast_shadows=True,
    shadow=myth.ShadowConfig(filter=myth.ShadowFilter.PCSS, map_size=512),
))
panel.position = [0, 4, 3]
panel.look_at([0, 0, 0])

# shadow is a snapshot on both descriptors and live components.
settings = panel.light.shadow
settings.filter = myth.ShadowFilter.PCF
panel.light.shadow = settings  # apply the modified copy
panel.light.shadow = None      # restore RectAreaLight defaults (PCF, 512)
panel.light.cast_shadows = False  # disable shadows
```

`ShadowFilter.PCF` preserves fixed-radius filtering and is the default.
`ShadowFilter.PCSS` searches blockers, estimates the penumbra, then performs
variable-radius PCF. Lights can use different filters in the same scene.

| `ShadowConfig` field | Default | Meaning |
| --- | --- | --- |
| `filter` | `ShadowFilter.PCF` | Per-light shadow filtering |
| `bias`, `normal_bias` | `0.0`, `0.02` | Shadow depth and world-space normal offsets |
| `map_size` | `2048` | Shadow-map dimension per face; implicit Area default is `512` |
| `cascade_count` | `4` | Directional cascade count |
| `cascade_split_lambda` | `0.5` | Directional logarithmic/uniform split blend |
| `max_shadow_distance` | `100.0` | Directional shadow distance |
| `light_radius` | `0.1` | Point/Spot PCSS source radius in world units |
| `angular_radius` | `0.00465` | Directional PCSS angular radius in radians |
| `blocker_samples`, `filter_samples` | `16`, `32` | PCSS blocker-search and filtering budgets, clamped to 1–64 |
| `max_filter_radius` | `32.0` | PCSS radius cap in shadow-map texels |

Constructor `shadow=None` and assigning `light.shadow=None` restore per-kind
defaults. The `.shadow` getter always returns an independent `ShadowConfig`:
changing `light.shadow.filter` alone does not update the light. Assign the
modified copy back. Runtime getters preserve the authored values; the renderer
sanitizes unsupported numeric values before GPU use.

Area-light shadows approximate visibility from the panel center and modulate
the LTC lighting result using six shadow-map faces per light. PCSS softness uses the transformed panel dimensions;
`light_radius` and `angular_radius` do not override it. This approximation does
not integrate per-point visibility over the emitter and can miss partial
occlusion of a rectangular highlight. At most four CPU area lights receive
shadow maps; additional area lights remain illuminated without shadows.
GPU-generated lights do not automatically allocate shadow maps. Enable area
shadows for a small number of main lights and keep secondary lights unshadowed.

---

## TextureHandle and Dynamic Texture Updates

`TextureHandle` is the opaque reference returned by texture-loading and texture-creation APIs.

Dynamic-texture workflow:

```python
texture = ctx.create_dynamic_texture(
    "dynamic-rgba",
    width,
    height,
    initial_bytes,
    color_space="srgb",
)

texture.update_data(next_frame_bytes)
```

Accepted input buffers include:

- `bytes`
- `bytearray`
- `memoryview`
- other C-contiguous `uint8` buffers such as NumPy arrays

`update_data(...)` only works on textures created through `create_dynamic_texture(...)`.

---

## OrbitControls and Input

### OrbitControls

```python
orbit = myth.OrbitControls(position=[0.0, 2.0, 5.0], target=[0.0, 0.0, 0.0])
orbit.update(camera_node, frame.dt)
```

Important members:

- `enable_damping`
- `damping_factor`
- `rotate_speed`
- `zoom_speed`
- `pan_speed`
- `min_distance`
- `max_distance`
- `set_target(...)`
- `fit(node)`

### Input

`Engine.input` and `Renderer.input` expose the current input proxy. In external-window mode you populate it with the `inject_*` methods on `Renderer`.

---

## ReadbackStream

`ReadbackStream` is the expert-mode API for high-throughput offscreen capture.

`Renderer.init_headless()` requires positive dimensions within the GPU device
limit. A readback stream is tied to its initial output dimensions and pixel
format. After a resize, use `flush(renderer)` to collect pending frames and create
a new stream for the new size.

Creation:

```python
stream = renderer.create_readback_stream(buffer_count=3, max_stash_size=64)
```

Core methods:

| Method | Purpose |
| --- | --- |
| `try_submit(renderer)` | Non-blocking submission |
| `submit_blocking(renderer)` | Submission with back-pressure |
| `try_recv()` | Return a dict with freshly allocated bytes |
| `try_recv_into(buffer)` | Reuse a caller-supplied bytearray |
| `flush(renderer)` | Drain all in-flight frames |

Read-only properties:

- `buffer_count`
- `frames_submitted`
- `dimensions`
- `frame_byte_size`

Simple mode on `Renderer` wraps the same machinery with:

- `start_recording(...)`
- `render_and_record(...)`
- `try_pull_frame()`
- `flush_recording()`

---

## GaussianAsset

`GaussianAsset` represents a loaded splat dataset before it is attached to a scene.

```python
asset = ctx.load_gaussian_npz("point_cloud.npz")
print(asset.count)
asset.color_space = "lin_rec709_display"
```

Properties:

| Property | Meaning |
| --- | --- |
| `count` | Number of splats |
| `num_points` | Compatibility alias for `count` |
| `sh_degree` | Spherical harmonics degree |
| `aabb_min` | Bounding box minimum corner |
| `aabb_max` | Bounding box maximum corner |
| `center` | Bounding-box center |
| `scene_extent` | Scene extent derived from the bounds |
| `color_space` | `"srgb_rec709_display"` (default) or `"lin_rec709_display"`; declares the KHR Gaussian color space |

Attach it with `scene.add_gaussian_asset(name, asset)`.

---

## Example Index

Use these Python examples as the canonical API reference when in doubt:

| Example | Coverage |
| --- | --- |
| `../examples/demo.py` | Core scene and orbit workflow |
| `../examples/video_texture.py` | Dynamic texture updates |
| `../examples/gaussian_splatting.py` | Gaussian assets and high-fidelity path |
| `../examples/headless_stream_test.py` | `ReadbackStream` workflow |
| `../examples/glfw_demo.py` | External windows on Windows, macOS and Linux/X11 |
| `../examples/pyside_demo.py` | Qt embedding on Windows |
