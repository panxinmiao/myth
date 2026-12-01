# Myth Engine

**用 Rust 和 wgpu 构建的实时 3D 渲染引擎，支持原生应用与 WebGPU 浏览器。**

支持 glTF 动画和 PBR 材质，可嵌入应用或离屏渲染。

[0.4 有什么新变化](https://panxinmiao.github.io/myth/zh/guide/whats-new-0.4) · [中文文档](https://panxinmiao.github.io/myth/zh/) · [WebGPU 在线演示](https://panxinmiao.github.io/myth/gallery/) · [Rust 示例源码](examples/) · [English](README.md)

[![海岸的光线落在 Cute Girl 的脸颊和黑发上](docs/public/images/cute-girl-coast.webp)](https://panxinmiao.github.io/myth/gallery/?example=showcase)

[打开角色演示](https://panxinmiao.github.io/myth/gallery/?example=showcase)，切换三组灯光，比较皮肤的明暗变化。画面由 Myth 渲染，模型为 [tcube 的 CuteGirl G1](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b)，采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)，HDR 环境来自 [Greg Zaal / Poly Haven](https://polyhaven.com/a/blouberg_sunrise_2)。

## 运行 0.4 候选版

当前源码版本为 **`0.4.0-rc.1`**，需要 **Rust 1.92 或更新版本**。在仓库根目录运行以下命令，即可在原生窗口中看到一个带纹理的三角形。

```sh
cargo run --locked --release --example hello_triangle
```

运行 `cargo run --locked --release -p myth_editor` 可打开原生编辑器预览版。创建自己的 Rust 应用，请从[快速开始](docs/zh/guide/quick-start.md)入手。已有 0.3 项目可参阅[升级指南](docs/zh/guide/upgrade-0.4.md)。

## Myth 实时渲染示例

| [光阑习作 · 金属与面光源](bindings/python/examples/aperture_study.py) | [Prism Folio · 玻璃折射](https://panxinmiao.github.io/myth/gallery/?example=prism_folio) |
| --- | --- |
| ![蓝色与铜色高光勾勒出三圈弧形金属叶片](docs/public/images/aperture-study-macro.webp) | ![背景线条透过三片玻璃产生弯折](docs/public/images/prism-folio-glass.webp) |

| [光潮穹廊](demo_apps/showcase/scenes/lumen_tides/) | [Bistro 夜景](demo_apps/showcase/scenes/bistro/) |
| --- | --- |
| ![青色光带掠过白瓷拱肋，暖光沿着下方的曲桥延伸](docs/public/images/lumen-tides-current.webp) | ![蓝色踏板车停在街角咖啡馆前，橱窗和架空灯串照亮路面](docs/public/images/bistro-corner.webp) |

| [Memory Grove](demo_apps/showcase/scenes/memory_grove/) | [杉林河谷](examples/terrain_showcase.rs) |
| --- | --- |
| ![青绿色高斯树冠覆盖在网格树干上](docs/public/images/showcase-memory-grove.webp) | ![石桥横跨林间山谷的河流](docs/public/images/showcase-cedar-crossing.webp) |

[运行示例](https://panxinmiao.github.io/myth/zh/guide/examples)

Bistro 场景来自 NVIDIA ORCA 分发的 Amazon Lumberyard Bistro（2017）。[署名与 CC BY 4.0 许可](examples/assets/bistro/ATTRIBUTION.md)

## 0.4 新增能力

- **一个场景，多个视图。** 场景变更只需发布一次，各视图可以使用独立的相机、输出和时域历史。渲染图先剔除无用的 Pass，再为保留的 Pass 准备资源。[渲染图](docs/zh/architecture/render-graph.md) · [渲染视图](docs/render-views.md)
- **可编辑的场景工程。** 在原生编辑器预览版中导入模型、调整材质、为相机设置关键帧，再在自己的应用中启用 `scene-io` 加载保存的场景。[编辑器手册](docs/zh/editor/index.md) · [场景读写](docs/zh/guide/scene-io.md)
- **分页地形。** 将高程数据烘焙为分级资产，运行时按需载入，并向游戏逻辑提供地表查询。原生 `terrain` 预览还支持分层 PBR 地表、植被、道路和水体。[地形系统](docs/zh/architecture/terrain-system.md)
- **网格与高斯混合渲染。** 启用实验性 `3dgs`，在同一视图里绘制网格和高斯。打包的 MGS 资源支持 HTTP 分段流式加载。开启高斯光照与阴影后，两类物体可以相互投影。[3DGS 集成](docs/zh/advanced/3dgs-integration.md)

MGS、Gaussian Package 和 Myth Collision Stream 格式仍处于预发布阶段。资产制作与校验可使用独立的 [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)。其余渲染、API 和资产变更见[更新日志](CHANGELOG.md)。

## 在项目中使用 Myth

| 开发方式 | 入口 |
| --- | --- |
| 从 crates.io 安装 Myth 0.3.0 | 运行 `cargo add myth-engine@=0.3.0`，在代码中使用 `myth` 导入。[0.3.0 示例](https://github.com/panxinmiao/myth/tree/0.3.0/examples) · [0.3.0 API](https://docs.rs/myth-engine/0.3.0/myth/index.html) · [发布记录](https://github.com/panxinmiao/myth/releases/tag/0.3.0) |
| 扩展渲染 | 选择渲染路径、编写 WGSL 材质，或向一帧中插入自己的 Pass。[渲染路径](docs/zh/architecture/rendering-pipeline.md) · [自定义着色器](docs/zh/advanced/custom-shader.md) |
| Python 与离屏渲染 | 用 Python 搭建场景，并读取渲染后的图像。[Python 绑定](bindings/python/) · [Python 指南](docs/zh/guide/python.md) |

## 开源许可

Myth Engine 采用双重许可，可选择 [MIT](LICENSE-MIT) 或 [Apache 2.0](LICENSE-APACHE)。
