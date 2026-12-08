[English](README.md)

---

<div align="center">

# Myth

**基于 Rust 和 wgpu 的实时 3D 渲染引擎。**

[![CI](https://github.com/panxinmiao/myth/actions/workflows/ci.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue.svg)](#开源许可)
[![WebGPU](https://img.shields.io/badge/WebGPU-Ready-green.svg)](https://gpuweb.github.io/gpuweb/)

[![Myth 渲染的 Bistro 夜景，街灯和彩灯照亮石板路与街角餐馆](docs/public/images/bistro-night.webp)](demo_apps/showcase/scenes/bistro/)

[**主页**](https://panxinmiao.github.io/myth/zh/) | [**在线演示**](https://panxinmiao.github.io/myth/gallery/) | [**示例代码**](examples/)

</div>

---

## 简介

Myth 可以在原生应用和支持 WebGPU 的浏览器中渲染 3D 动画场景。你可以用 Rust 编写模型查看器，把渲染器嵌入已有应用，也可以用 Python 搭建场景并离屏输出图像。

## 核心特性

- **材质与光照。** 分簇光照系统可处理动态点光源和聚光灯。你也可以用矩形面光源或 HDR 环境照亮场景。PBR 材质支持清漆和透射，HighFidelity 渲染路径还提供屏幕空间反射、间接光照和时序抗锯齿。[PBR 材质](docs/zh/advanced/pbr-materials.md) · [渲染路径](docs/zh/architecture/rendering-pipeline.md)
- **场景与动画。** 异步载入 glTF 和 GLB 资产，播放骨骼动画，也可通过变形目标驱动表情和形体变化。[资产与动画](docs/zh/guide/assets-animation.md)
- **渲染图与多相机。** 多个相机共享已提取的场景数据，各自保留输出和时序历史。可以插入自定义渲染 Pass、编写 WGSL 材质。渲染图会裁剪输出未被使用的 Pass。[渲染图](docs/zh/architecture/render-graph.md) · [自定义着色器](docs/zh/advanced/custom-shader.md)
- **编辑器与场景文件。** 在原生编辑器预览版中导入模型、调整材质、为相机设置关键帧。Rust 应用可通过 `scene-io` 载入保存的 `.mythscene` 文件，Python 也可载入并离屏渲染。[场景读写](docs/zh/guide/scene-io.md) · [Python 指南](docs/zh/guide/python.md)
- **地形流式加载。** 原生 `terrain` 预览支持随相机移动加载已烘焙的高度场分页，并为角色移动等玩法提供地面查询。[地形系统](docs/zh/architecture/terrain-system.md)
- **3D 高斯渲染。** 实验性 `3dgs` 渲染器可在同一视图中绘制高斯与网格，打包的 MGS 资产支持通过 HTTP 按范围加载。[3DGS 集成](docs/zh/advanced/3dgs-integration.md)

[功能总览](docs/zh/guide/features.md) · [0.4 新特性](docs/zh/guide/whats-new-0.4.md) · [从 0.3 迁移](docs/zh/guide/upgrade-0.4.md)

## 快速开始

Myth **0.4.0** 需要 **Rust 1.92 或更高版本**。

### 运行自带示例

在仓库根目录运行以下命令，打开三角形示例窗口。

```sh
cargo run --locked --release --example hello_triangle
```

### 创建 Rust 应用

从 Myth 源码目录的上一级执行以下命令。若源码目录名不同，将 `../myth` 替换为实际路径。

```sh
cargo new myth-hello
cd myth-hello
cargo add --path ../myth
```

用下面的代码替换 `src/main.rs`，再运行 `cargo run --release`，即可看到一个带棋盘格纹理的旋转立方体。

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

[快速入门指南](docs/zh/guide/quick-start.md) · [运行 Bistro 夜景](demo_apps/showcase/scenes/bistro/) · [Python 与离屏渲染](docs/zh/guide/python.md)

## 开源许可

Myth Engine 采用双重许可，可选择 [MIT](LICENSE-MIT) 或 [Apache 2.0](LICENSE-APACHE)。
