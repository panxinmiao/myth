[简体中文](README_zh.md)

---

<div align="center">

# Myth

**A real-time 3D rendering engine built with Rust and wgpu.**

[![CI](https://github.com/panxinmiao/myth/actions/workflows/ci.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue.svg)](#license)
[![WebGPU](https://img.shields.io/badge/WebGPU-Ready-green.svg)](https://gpuweb.github.io/gpuweb/)

[![Bistro Night rendered by Myth, with strings of colored lights above a cobbled street](docs/public/images/bistro-night.webp)](demo_apps/showcase/scenes/bistro/)

[**Homepage**](https://panxinmiao.github.io/myth/) | [**Live gallery**](https://panxinmiao.github.io/myth/gallery/) | [**Examples**](examples/)

</div>

---

## Introduction

Myth renders animated 3D scenes in native applications and WebGPU browsers. Use Rust to build a viewer or embed the renderer in an existing application. The Python bindings can build the same scenes and render them to images offscreen.

## Core Features

- **Materials and lighting.** Light a scene with clustered point and spot lights, rectangular area lights, or an HDR environment. PBR materials support clearcoat and transmission. The HighFidelity path adds screen-space reflections, indirect lighting and temporal anti-aliasing. [PBR materials](docs/advanced/pbr-materials.md) · [Render paths](docs/architecture/rendering-pipeline.md)
- **Scenes and animation.** Load glTF and GLB assets asynchronously, play skeletal animations and animate morph targets. [Assets and animation](docs/guide/assets-animation.md)
- **Render graph and camera views.** Cameras share extracted scene data while keeping their own output and frame history. Add a custom render pass or WGSL material. The graph prunes passes whose outputs are unused. [Render graph](docs/architecture/render-graph.md) · [Custom shaders](docs/advanced/custom-shader.md)
- **Editor and scene files.** Import a model, edit materials and keyframe a camera in the native editor preview. Load saved `.mythscene` files in Rust with `scene-io`, or render them offscreen in Python. [Scene IO](docs/guide/scene-io.md) · [Python guide](docs/guide/python.md)
- **Streamed terrain.** The native `terrain` preview streams cooked heightfield pages as the camera moves and exposes ground queries for gameplay. [Terrain system](docs/architecture/terrain-system.md)
- **Gaussian splats.** The experimental `3dgs` renderer draws splats and meshes in the same view. Packed MGS assets support HTTP range streaming. [3DGS integration](docs/advanced/3dgs-integration.md)

[Feature overview](docs/guide/features.md) · [What’s new in 0.4](docs/guide/whats-new-0.4.md) · [Migrating from 0.3](docs/guide/upgrade-0.4.md)

## Quick Start

Myth **0.4.0** requires **Rust 1.92 or newer**.

### Run an example

From the repository root, open a window with the bundled triangle example.

```sh
cargo run --locked --release --example hello_triangle
```

### Create a Rust application

Run these commands from the directory that contains your Myth checkout. Replace `../myth` with the path to the checkout if you named it differently.

```sh
cargo new myth-hello
cd myth-hello
cargo add --path ../myth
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

[Quick-start guide](docs/guide/quick-start.md) · [Run Bistro Night](demo_apps/showcase/scenes/bistro/) · [Python and offscreen rendering](docs/guide/python.md)

## License

Myth Engine is dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option.
