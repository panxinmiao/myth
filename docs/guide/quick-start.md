# Quick Start

Build a desktop app that draws a rotating cube with a checkerboard texture.

## 1. Create the project

Use Rust 1.92 or newer and a Myth 0.4 source checkout. Run these commands from
the parent directory of the checkout.

```bash
cargo new myth-hello
cd myth-hello
```

Add Myth to your project's `Cargo.toml`. The example assumes the source checkout
is named `myth`. Adjust `path` if you used a different name.

```toml
[dependencies]
myth-engine = { path = "../myth" }
```

If you already have a 0.3 project, follow the [0.4 upgrade guide](/guide/upgrade-0.4).
The [0.3.0 tag](https://github.com/panxinmiao/myth/tree/0.3.0/examples) has examples for the earlier API.

::: info Cargo features
The default features include `winit` for the desktop window, `gltf` for models,
`http` and `advanced_noise`. This app uses `winit`. Enable optional features such
as `scene-io`, `terrain` or `3dgs` as you need them. See the [feature overview](/guide/features).
:::

## 2. Create the scene

Replace the contents of `src/main.rs` with this example.

```rust
use myth::prelude::*;

struct MyApp;

impl AppHandler for MyApp {
    fn init(engine: &mut Engine, _window: &dyn Window) -> Self {
        let scene = engine.scene_manager.create_active();

        let tex_handle = engine.assets.checkerboard(512, 64);
        let cube = scene.spawn_box(
            1.0, 1.0, 1.0,
            PhongMaterial::new(Vec4::new(1.0, 0.76, 0.33, 1.0)).with_map(tex_handle),
            &engine.assets,
        );

        let camera = scene.add_camera(Camera::new_perspective(45.0, 16.0 / 9.0, 0.1));
        scene.edit_node(camera).set_position(0.0, 0.0, 5.0).look_at(Vec3::ZERO);
        scene.active_camera = Some(camera);
        scene.add_light(Light::new_directional(Vec3::ONE, 5.0));

        // Scale the rotation by elapsed time in seconds.
        scene.on_update(move |scene, _input, dt| {
            scene.edit_node(cube).rotate_y(1.2 * dt).rotate_x(0.6 * dt);
        });

        Self
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new()
        .with_title("Myth-Engine Hello World")
        .with_settings(RendererSettings {
            path: RenderPath::HighFidelity,
            ..Default::default()
        })
        .run::<MyApp>()
}
```

## 3. Run the app

From `myth-hello`, run:

```bash
cargo run --release
```

::: tip Choose a render path
`HighFidelity` supports HDR, bloom, screen-space effects and 3D Gaussian splatting.
`BasicForward` supports PBR materials, lighting, shadows and MSAA with LDR output.

See [3DGS integration](/advanced/3dgs-integration) for loading Gaussian assets and rendering them alongside meshes.
:::

## 4. Run the repository examples

Switch back to the Myth source checkout to run its examples and apps:

```bash
# Earth demo
cargo run --locked --release --example earth

# glTF viewer
cargo run --locked --release -p gltf_viewer

# Native scene editor
cargo run --locked --release -p myth_editor
```

For web builds, see the [Myth xtask guide](https://github.com/panxinmiao/myth/blob/main/xtask/README.md).

## Next Steps

- [Build a scene with nodes and transforms](/guide/scene-graph)
- [Load glTF models and play animations](/guide/assets-animation)
- [Explore more examples](/guide/examples)
