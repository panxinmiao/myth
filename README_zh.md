[English](README.md)

---

<div align="center">

# Myth

**基于 Rust 和 wgpu 的实时 3D 渲染引擎。**

[![CI](https://github.com/panxinmiao/myth/actions/workflows/ci.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/ci.yml)
[![GitHub Pages](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml/badge.svg)](https://github.com/panxinmiao/myth/actions/workflows/deploy.yml)
[![License](https://img.shields.io/badge/license-MIT%20or%20Apache--2.0-blue.svg)](#开源许可)
[![WebGPU](https://img.shields.io/badge/WebGPU-Ready-green.svg)](https://gpuweb.github.io/gpuweb/)

[![《千灯》 · 月下的天灯从江边双塔间升起，Myth 0.4.0 原生渲染](demo_apps/studies/images/lantern.webp)](demo_apps/studies/)

[**官网**](https://myth.panxinmiao.com/zh/) · [**文档**](https://myth.panxinmiao.com/zh/docs/) · [**WebGPU 画廊**](https://myth.panxinmiao.com/gallery/) ([镜像](https://panxinmiao.github.io/myth/gallery/)) · [**四个光影场景**](demo_apps/studies/) · [**Rust 示例**](examples/) · [**Python**](bindings/python/)

</div>

---

Myth 让桌面应用和 WebGPU 浏览器共用 Rust 场景与材质代码。可以把渲染器嵌入已有应用，也可以通过 Python 搭建场景、控制机位并逐帧导出图像。

## 从《千灯》开始

上图的群山、双塔、天灯和水面都由一块平面上的 WGSL 材质画出。用 Rust 1.92 或更新版本，在当前仓库根目录运行下面的命令，无需另行下载模型。

```sh
cargo run --locked --release -p studies -- lantern
```

按空格暂停时间，再按住鼠标左键左右拖动。近处的灯笼掠过月亮时，远山几乎不动。打开[精简版示例](examples/lantern_drift.rs)，试着把各层的视差系数改成一样的值，观察画面的变化。

| [蚀海](demo_apps/studies/src/umbra.wgsl) | [日晷](demo_apps/studies/src/meridian.wgsl) | [丝核](demo_apps/studies/src/filament.rs) |
| :---: | :---: | :---: |
| ![日环食倒映在海上](demo_apps/studies/images/umbra.webp) | ![石阶上方的铜环与红球](demo_apps/studies/images/meridian.webp) | ![发光的三叶结](demo_apps/studies/images/filament.webp) |
| 波面与反射 · `umbra` | 距离场与软阴影 · `meridian` | 72 根管状网格 · `filament` |

把命令末尾的 `lantern` 换成表中的场景名。[场景工程](demo_apps/studies/)支持桌面交互、浏览器运行和离屏录制。[丝核教学示例](examples/filament_tubes.rs)展示了顶点着色器如何把管状网格编成三叶结。

## 核心特性

- **材质与光照。** 分簇光照系统可处理动态点光源和聚光灯。你也可以用矩形面光源或 HDR 环境照亮场景。PBR 材质支持清漆和透射，HighFidelity 渲染路径还提供屏幕空间反射、间接光照和时序抗锯齿。[PBR 材质](https://myth.panxinmiao.com/zh/docs/advanced/pbr-materials/) · [渲染路径](https://myth.panxinmiao.com/zh/docs/architecture/rendering-pipeline/)
- **场景与动画。** 异步载入 glTF 和 GLB 资产，播放骨骼动画，也可通过变形目标驱动表情和形体变化。[资产与动画](https://myth.panxinmiao.com/zh/docs/guide/assets-animation/)
- **渲染图与多相机。** 多个相机共享已提取的场景数据，各自保留输出和时序历史。可以插入自定义渲染 Pass、编写 WGSL 材质。渲染图会裁剪输出未被使用的 Pass。[渲染图](https://myth.panxinmiao.com/zh/docs/architecture/render-graph/) · [自定义着色器](https://myth.panxinmiao.com/zh/docs/advanced/custom-shader/)
- **编辑器与场景文件。** 在原生编辑器预览版中导入模型、调整材质、为相机设置关键帧。Rust 应用可通过 `scene-io` 载入保存的 `.mythscene` 文件，Python 也可载入并离屏渲染。[场景读写](https://myth.panxinmiao.com/zh/docs/guide/scene-io/) · [Python 指南](https://myth.panxinmiao.com/zh/docs/guide/python/)
- **地形流式加载。** 原生 `terrain` 预览支持随相机移动加载已烘焙的高度场分页，并为角色移动等玩法提供地面查询。[地形系统](https://myth.panxinmiao.com/zh/docs/architecture/terrain-system/)
- **3D 高斯渲染。** 实验性 `3dgs` 渲染器可在同一视图中绘制高斯与网格，打包的 MGS 资产支持通过 HTTP 按范围加载。[3DGS 集成](https://myth.panxinmiao.com/zh/docs/advanced/3dgs-integration/)

[功能总览](https://myth.panxinmiao.com/zh/docs/guide/features/) · [0.4 新特性](https://myth.panxinmiao.com/zh/docs/guide/whats-new-0.4/) · [从 0.3 迁移](https://myth.panxinmiao.com/zh/docs/guide/upgrade-0.4/)

## 快速开始

Myth **0.4.0** 需要 **Rust 1.92 或更高版本**。

### 运行自带示例

在仓库根目录运行以下命令，打开三角形示例窗口。

```sh
cargo run --locked --release --example hello_triangle
```

### 创建 Rust 应用

创建一个新项目，并从 crates.io 安装 Myth。

```sh
cargo new myth-hello
cd myth-hello
cargo add myth-engine@0.4.0 --rename myth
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

[快速入门指南](https://myth.panxinmiao.com/zh/docs/guide/quick-start/) · [运行 Bistro 夜景](demo_apps/showcase/scenes/bistro/) · [Python 与离屏渲染](https://myth.panxinmiao.com/zh/docs/guide/python/)

## 开源许可

Myth Engine 采用双重许可，可选择 [MIT](LICENSE-MIT) 或 [Apache 2.0](LICENSE-APACHE)。
