[简体中文](README_zh.md)

---

<div align="center">

# Myth

**A real-time 3D rendering engine built with Rust and wgpu.**

[![CI](https://github.com/panxinmiao/myth/actions/workflows/ci.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue.svg)](#license)
[![WebGPU](https://img.shields.io/badge/WebGPU-Ready-green.svg)](https://gpuweb.github.io/gpuweb/)

[![Lantern Drift · Paper lanterns rising above a moonlit river](demo_apps/studies/images/lantern.webp)](https://myth3d.com/gallery/studies/?scene=lantern)

<p align="center">
  <a href="https://myth3d.com/gallery/studies/?scene=umbra"><img src="demo_apps/studies/images/umbra.webp" width="32%" alt="Umbra · A solar eclipse reflected in the sea"></a>
  <a href="https://myth3d.com/gallery/studies/?scene=meridian"><img src="demo_apps/studies/images/meridian.webp" width="32%" alt="Meridian · A brass ring above stone steps"></a>
  <a href="https://myth3d.com/gallery/studies/?scene=filament"><img src="demo_apps/studies/images/filament.webp" width="32%" alt="Filament · A luminous trefoil knot"></a>
</p>

[**Website**](https://myth3d.com/) · [**Docs**](https://myth3d.com/docs/) · [**WebGPU Gallery**](https://myth3d.com/gallery/) · [**Scene source**](demo_apps/studies/) · [**Rust examples**](examples/) · [**Python**](bindings/python/)

</div>

---

Myth shares Rust scene and material code between native applications and WebGPU browsers. Embed the renderer in an existing app, or use Python to build a scene, move the camera and render individual frames.

## Core Features

- **Materials and lighting.** Light a scene with clustered point and spot lights, rectangular area lights, or an HDR environment. PBR materials support clearcoat and transmission. The HighFidelity path adds screen-space reflections, indirect lighting and temporal anti-aliasing. [PBR materials](https://myth3d.com/docs/advanced/pbr-materials/) · [Render paths](https://myth3d.com/docs/architecture/rendering-pipeline/)
- **Scenes and animation.** Load glTF and GLB assets asynchronously, play skeletal animations and animate morph targets. [Assets and animation](https://myth3d.com/docs/guide/assets-animation/)
- **Render graph and camera views.** Cameras share extracted scene data while keeping their own output and frame history. Add a custom render pass or WGSL material. The graph prunes passes whose outputs are unused. [Render graph](https://myth3d.com/docs/architecture/render-graph/) · [Custom shaders](https://myth3d.com/docs/advanced/custom-shader/)
- **Editor and scene files.** Import a model, edit materials and keyframe a camera in the native editor preview. Load saved `.mythscene` files in Rust with `scene-io`, or render them offscreen in Python. [Scene IO](https://myth3d.com/docs/guide/scene-io/) · [Python guide](https://myth3d.com/docs/guide/python/)
- **Streamed terrain.** The native `terrain` preview streams cooked heightfield pages as the camera moves and exposes ground queries for gameplay. [Terrain system](https://myth3d.com/docs/architecture/terrain-system/)
- **Gaussian splats.** The experimental `3dgs` renderer draws splats and meshes in the same view. Packed MGS assets support HTTP range streaming. [3DGS integration](https://myth3d.com/docs/advanced/3dgs-integration/)

[Feature overview](https://myth3d.com/docs/guide/features/) · [What’s new in 0.4](https://myth3d.com/docs/guide/whats-new-0.4/) · [Migrating from 0.3](https://myth3d.com/docs/guide/upgrade-0.4/)

## Quick Start

Myth **0.4.0** requires **Rust 1.92 or newer**.

### Run an example

From the repository root, open a window with the bundled triangle example.

```sh
cargo run --locked --release --example hello_triangle
```

### Create a Rust application

Create a project and install the published engine from crates.io.

```sh
cargo new myth-hello
cd myth-hello
cargo add myth-engine@0.4.0 --rename myth
```

Replace `src/main.rs` with the following code, then run `cargo run --release` to see a rotating checkerboard cube.

```rust
use myth::prelude::*;

struct Cube;

impl AppHandler for Cube {
    fn init(engine: &mut Engine, _: &dyn Window) -> Self {
        let checker = engine.assets.checkerboard(512, 64);
        let material = PhongMaterial::new(Vec4::new(1.0, 0.76, 0.33, 1.0)).with_map(checker);
        let scene = engine.scene_manager.create_active();
        let cube = scene.spawn_box(1.0, 1.0, 1.0, material, &engine.assets);
        scene.add_light(Light::new_directional(Vec3::ONE, 5.0));

        let camera = scene.add_camera(Camera::new_perspective(45.0, 16.0 / 9.0, 0.1));
        scene.edit_node(camera).set_position(2.0, 1.5, 4.0).look_at(Vec3::ZERO);
        scene.active_camera = Some(camera);

        scene.on_update(move |scene, _, dt| {
            scene.edit_node(cube).rotate_y(dt);
        });
        Self
    }
}

#[myth::main]
fn main() -> myth::Result<()> {
    App::new().with_title("Myth — Hello Cube").run::<Cube>()
}
```

[Quick-start guide](https://myth3d.com/docs/guide/quick-start/) · [Run Bistro Night](demo_apps/showcase/scenes/bistro/) · [Python and offscreen rendering](https://myth3d.com/docs/guide/python/)

## License

Myth Engine is dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option.
