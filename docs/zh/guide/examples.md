---
description: 运行 Myth 的 Rust 示例和 WebGPU 演示，查看高斯资产，或用 Python 渲染光阑习作封面。
---

# 运行示例

请使用 Rust 1.92 或更新版本，在 Myth 0.4 源码根目录运行下列命令。也可在支持 WebGPU 的浏览器中打开[在线示例画廊](/gallery/)。

## 从立方体开始 {#start-with-a-cube}

第一个示例在窗口中显示旋转的立方体。第二个示例使用 GPU 离屏渲染棋盘格立方体，生成 800 × 600 的 `output.png`。两个示例都通过代码创建场景所需的素材。

```sh
cargo run --locked --example rotating_cube
cargo run --locked --example headless_export --no-default-features
```

[快速开始](./quick-start.md) · [无窗口渲染](../advanced/headless-rendering.md)

## Lightborne · 千灯 {#lightborne}

在当前仓库中运行 `cargo run --locked --release -p studies -- lantern`。按空格暂停，拖动画面比较天灯与远山的位移。左右键改变夜色，上下键变焦，按 R 复位。也可以把场景名改为 `umbra`、`meridian` 或 `filament`。

[千灯](/gallery/?example=lantern) · [蚀海](/gallery/?example=umbra) · [日晷](/gallery/?example=meridian) · [丝核](/gallery/?example=filament)

下面两个独立示例分别演示分层视差和管状网格的顶点变形。第一个示例支持暂停后横拖，第二个示例可拖动旋转、滚轮缩放。

```sh
cargo run --locked --release --example lantern_drift
cargo run --locked --release --example filament_tubes
```

## Aperture Study · 光阑习作 {#aperture-study}

![《光阑习作》：用 Myth Python 绑定渲染的蓝铜双色螺旋叶片。](/images/aperture-study-cover.webp)

需要 Python 3.10 或更新版本及支持离屏渲染的 GPU。从源码目录安装会构建 Python 绑定。`cover` 和 `macro` 机位分别输出 2400 × 1000 和 1920 × 1080 的 PNG。

```sh
python -m pip install ./bindings/python
python bindings/python/examples/aperture_study.py --view cover --output aperture-cover.png
python bindings/python/examples/aperture_study.py --view macro --output aperture-detail.png
```

[Python 绑定](./python.md) · [矩形面光源](../advanced/area-lights.md)

## Cute Girl 角色肖像 {#cute-girl}

[打开角色演示](/gallery/?example=showcase)。在 **Cinematic**、**Studio** 和 **Daylight** 之间切换，观察同一张动态面孔在不同灯光与 HDR 环境下的变化。脸颊上的明暗过渡柔和，发丝边缘则会出现更细、更亮的高光。

```sh
cargo run --locked --release -p showcase --bin showcase
```

模型为 [tcube 的 CuteGirl G1](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b)，采用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。HDR 环境采用 [Greg Zaal 的 Blouberg Sunrise 2，来自 Poly Haven（CC0）](https://polyhaven.com/a/blouberg_sunrise_2)。

## Myth Orrery {#myth-orrery}

环绕机械雕塑，观察陶瓷和黄铜在三种布光下的变化。按 **1**、**2** 或 **3** 切换灯光，按**空格**暂停或继续动画。 [打开 Myth Orrery](/gallery/?example=myth_orrery)

```sh
cargo run --locked --release -p showcase --bin myth_orrery
```

## Prism Folio 玻璃书页 {#prism-folio}

[打开 Prism Folio](/gallery/?example=prism_folio)。转动视角，沿着背景的一条线看它穿过三片玻璃时如何偏折。在原生窗口按 **F** 改变书页折叠姿态，按 **D** 比较琥珀色玻璃开启和关闭色散的差异。网页版的 **Inside the glass** 也可以切换色散。

```sh
cargo run --locked --release -p showcase --bin prism_folio
```

## 灯火阶庭 {#lantern-court}

观察局部光源在夜间和黎明照亮庭院与楼梯的效果。按 **1** 或 **2** 切换灯光，按 **G** 播放灯光导览，按 **L** 开关庭院壁灯。 [打开灯火阶庭](/gallery/?example=lantern_court)

```sh
cargo run --locked --release -p showcase --bin lantern_court
```

## 光潮穹廊 {#lumen-tides}

GPU 计算通道在桌面视口驱动 2,048 盏局部光源，小视口使用 512 盏。

[在浏览器中打开光潮穹廊](/gallery/?example=lumen_tides)

```sh
cargo run --locked --release -p showcase --bin lumen_tides
```

要对比局部光照，按 **1** 选择 **Tide**，按 **V** 切换到 **The current**，开启泛光。在 12 秒循环的第 4.75 秒按**空格**暂停，按 **L** 开关局部光照。

建筑和材质采用 CC0-1.0 许可，摄影棚 HDR 采用 MIT 或 Apache-2.0 许可。

## Bistro 夜景 {#bistro-night}

桌面查看器需要外景模型和 HDR 环境。将 [Bistro v5.2 源素材压缩包](https://developer.nvidia.com/bistro)保存为 `.local-showcase/bistro/Bistro_v5_2.zip`，将 Blender 5.2.1 LTS 加入 `PATH`，在 Python 环境中安装 Pillow 和 NumPy，再运行准备脚本。

```sh
python scripts/prepare-bistro-assets.py --blender blender
```

脚本会将素材安装到 `examples/assets/bistro`。外部素材包及其他选项见源码目录中的 `examples/assets/bistro/README.md`。

```sh
cargo run --locked --release -p showcase --bin bistro
```

按住鼠标右键调整视角，用 WASD 移动，按 **1** 或 **2** 切换灯光。

使用第 1 套布光拍摄街角机位。

```sh
cargo run --locked --release -p showcase --bin bistro -- --headless --width 2160 --height 1092 --eye "-18.65,3.22,2.15" --target "-4.2,4.34,-9.3" --fov 49 --lighting 1 --aa fxaa --warmup-frames 48 --timeout 120 --capture target/bistro-corner.png
```

Myth 将外景模型转换后重新布置了夜间灯光。原始场景 Amazon Lumberyard Bistro 由 Amazon Lumberyard（2017）创作，经 NVIDIA ORCA 分发。[原始素材](https://developer.nvidia.com/bistro) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Memory Grove {#memory-grove}

[在浏览器中打开 Memory Grove](/gallery/?example=memory_grove)

```sh
cargo run --locked --release -p showcase --bin memory_grove --features 3dgs
```

按 **A** 重播树冠展开，按 **L** 移动主光，按 **P** 切换点与叶片显示。[Gaussian 集成](../advanced/3dgs-integration.md)

## 高斯资产查看器 {#gaussian-viewer}

使用此示例打开已有的高斯资产或流式场景。`3dgs-full` 会启用查看器要求的各项格式特性。 [支持的输入与导航方式](../advanced/3dgs-viewer-navigation.md)

```sh
cargo run --locked --release --example gaussian_splatting_viewer --features 3dgs-full
```

## 杉林河谷 {#cedar-crossing}

先准备地形素材缓存，再启动原生地形示例。 [素材准备、操作与导出](./terrain-showcase.md)

```sh
cargo run --locked --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

如需打开已导出的地图，启用 `scene-io`，并将完整地图目录中的 `.mythscene` 文件传给 `--map`。

```sh
cargo run --locked --release --example terrain_showcase --features terrain,scene-io -- --map .local-showcase/maps/CedarCrossing/CedarCrossing.mythscene
```

[地形系统](../architecture/terrain-system.md)
