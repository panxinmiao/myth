# Python Bindings

Use `myth.App` for a desktop window with a built-in event loop, or `myth.Renderer` to render offscreen or into an application you already host.

| Entry point | Window support |
| --- | --- |
| `App` | Creates a window on Windows, macOS or Linux (X11 or Wayland). |
| `Renderer.init_headless()` | Renders offscreen with a compatible GPU backend. |
| `Renderer.init_with_handle()` | Takes a Win32 `HWND`, a macOS `NSView*` on the main thread, or a Linux X11 window ID. |

For X11, pass the toolkit's Xlib `Display*` as `display_handle` or let Myth
connect to `DISPLAY`. Keep the host window and any borrowed display alive until
`dispose()` completes. Use `App` to create a native Wayland window on Linux.

## Install the bindings

The package is named `myth-py` and is imported as `myth`. Use CPython 3.10 or newer. In an activated virtual environment, build and install the bindings from the root of the Myth 0.4 checkout with Rust 1.92 or newer installed.

```sh
python -m pip install ./bindings/python
python -c "import myth; print(myth.Renderer)"
```

If you have the matching 0.4 wheel, install it in that environment with `python -m pip install` followed by the wheel's filename.

## Display a scene in a window

Save this example as `myth_demo.py` in the checkout root and run `python myth_demo.py` from that directory. It uses the bundled `Michelle.glb` and environment map to display an animated character with shadows.

```python
import myth

app = myth.App(title="Shadows & Skinning", render_path=myth.RenderPath.BASIC)
orbit = myth.OrbitControls(position=[0, 1.5, 4], target=[0, 1, 0])
cam = None


@app.init
def on_init(ctx: myth.Engine):
    global cam
    scene = ctx.create_scene()

    # Environment map (IBL)
    env_tex = ctx.load_texture(
        "examples/assets/envs/royal_esplanade_2k.hdr.jpg",
        color_space="srgb",
        generate_mipmaps=False,
    )
    scene.set_environment_map(env_tex)

    # Shadow-casting directional light
    sun = scene.add_light(
        myth.DirectionalLight(color=[1, 1, 1], intensity=5.0, cast_shadows=True)
    )
    sun.position = [0, 12, 6]
    sun.look_at([0, 0, 0])

    # Shadow-receiving ground plane
    ground = scene.add_mesh(
        myth.PlaneGeometry(width=30, height=30),
        myth.PhongMaterial(color=[0.2, 0.3, 0.4], side="double"),
    )
    ground.rotation_euler = [-90, 0, 0]
    ground.cast_shadows = False
    ground.receive_shadows = True

    # Load and play animation
    model = ctx.load_gltf("examples/assets/Michelle.glb")
    anims = scene.list_animations(model)
    if anims:
        scene.play_animation(model, anims[0])

    # Camera
    cam = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))
    cam.position = [0, 1.5, 4]
    cam.look_at([0, 1, 0])
    scene.active_camera = cam


@app.update
def on_update(ctx: myth.Engine, frame: myth.FrameState):
    orbit.update(cam, frame.dt)


app.run()
```

`App` and `Renderer` default to `RenderPath.BASIC`. Select `RenderPath.HIGH_FIDELITY` for HDR post-processing, screen-space effects or 3D Gaussian splatting.

## Manage scenes and nodes

`Renderer` and the `Engine` passed to `App` callbacks both activate each scene
created by `create_scene()`. Keep the returned `Scene` to switch back with
`set_active_scene(scene)`. Call `remove_scene(scene)` when you no longer need it.

Use `scene.create_node("group")` to create an empty root and
`scene.attach(child, group)` to group objects under its transform. Calling
`scene.remove_node(group)` removes the whole subtree.

## Record headless output

Use one recording session per output size and pixel format. Create a scene and set its active camera before the first capture. If you have installed a fullscreen post pass on the renderer, the recorded image includes the effect.

```python
import myth


def consume(frame: dict) -> None:
    print(frame["frame_index"], len(frame["pixels"]))


with myth.Renderer() as renderer:
    renderer.init_headless(320, 180, format="rgba8")
    scene = renderer.create_scene()
    scene.set_background_color(0.08, 0.09, 0.12)
    scene.active_camera = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))
    renderer.start_recording()

    for _ in range(60):
        renderer.render_and_record(dt=1 / 60)
        while (frame := renderer.try_pull_frame()) is not None:
            consume(frame)

    for frame in renderer.flush_recording():
        consume(frame)
```

The example prints each zero-based frame index and the size of its packed RGBA8 data. Replace `consume` to save or encode the pixels. `render_and_record()` raises `RuntimeError` when the current call submits no output, such as when the scene has no active camera. The simulation may advance before such an error. A failed capture leaves the recording index unchanged.

Pull completed frames regularly to limit memory use. Call `flush_recording()` to receive the remaining frames and end the session before changing output size or format. Then start a new session.

## Render an editor scene offscreen

`Renderer.load_scene()` opens a `.mythscene` and activates it after loading its
assets. Keep the generated `.mythscene.assets/` directory and any linked files
with the scene so relative paths still resolve.

```python
from pathlib import Path

import myth

with myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY) as renderer:
    renderer.init_headless(1280, 720)
    scene = renderer.load_scene(Path("scenes/main.mythscene"))
    renderer.frame(0.0)
    rgba = renderer.readback_pixels()
```

Save the scene with an active camera, or assign `scene.active_camera` in Python
before rendering. Loading and in-memory edits leave the scene and its assets on
disk untouched. Saved animations are restored, while behavior components remain inactive.

## Load Gaussian assets

Load a resident PLY, NPZ, SPZ or bundled SOG v2 asset with the corresponding `load_gaussian_*` method on an initialized `Renderer` or the `Engine` passed to an `App` callback. Call `scene.add_gaussian_asset(name, asset)` on a scene from the same engine, and select `RenderPath.HIGH_FIDELITY` to render it. `GaussianAsset.color_space` accepts `"srgb_rec709_display"` or `"lin_rec709_display"`.

For more examples and the full API, see the [Python bindings directory](https://github.com/panxinmiao/myth/tree/main/bindings/python).
