---
description: 运行 Myth 的角色肖像、玻璃折射、灯光、高斯和地形示例，或用 Python 复现光阑习作封面。
---

# 运行示例

[WebGPU 在线演示](/gallery/)。原生示例需要 Rust 1.92 或更新版本。请在 Myth 0.4 源码根目录运行。

## Aperture Study · 光阑习作 {#aperture-study}

![冷暖色矩形灯照亮三圈弯曲的金属叶片](/images/aperture-study-macro.webp)

使用 Python 3.10 或更新版本。`cover` 和 `macro` 机位分别输出 2400 × 1000 和 1920 × 1080 的 PNG。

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

海岸肖像取自 0.3.0 README，由 Myth 渲染，本次为网页重新裁切并编码。模型为 [tcube 的 CuteGirl G1](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b)，肖像沿用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。HDR 环境采用 [Greg Zaal 的 Blouberg Sunrise 2，来自 Poly Haven（CC0）](https://polyhaven.com/a/blouberg_sunrise_2)。

## Prism Folio 玻璃书页 {#prism-folio}

[打开 Prism Folio](/gallery/?example=prism_folio)。转动视角，沿着背景的一条线看它穿过三片玻璃时如何偏折。在原生窗口按 **F** 改变书页折叠姿态，按 **D** 比较琥珀色玻璃开启和关闭色散的差异。网页版的 **Inside the glass** 也可以切换色散。

```sh
cargo run --locked --release -p showcase --bin prism_folio
```

## 光潮穹廊 {#lumen-tides}

GPU 计算通道在桌面视口驱动 2,048 盏局部光源，小视口使用 512 盏。

[在浏览器中打开光潮穹廊](/gallery/?example=lumen_tides)

```sh
cargo run --locked --release -p showcase --bin lumen_tides
```

复现首页机位时，按 **1** 选择 **Tide**，按 **V** 切换到 **The current**，开启泛光。截图取自 12 秒循环的第 4.75 秒。按**空格**暂停，按 **L** 开关局部光照。

建筑和材质采用 CC0-1.0 许可，摄影棚 HDR 采用 MIT 或 Apache-2.0 许可。

## Bistro 夜景 {#bistro-night}

按 `examples/assets/bistro/README.md` 准备外部模型与环境。

```bash
cargo run -p showcase --bin bistro --release
```

按住鼠标右键调整视角，用 WASD 移动，按 **1** 或 **2** 切换灯光。

使用第 1 套布光拍摄街角机位。

```sh
cargo run --locked --release -p showcase --bin bistro -- --headless --width 2160 --height 1092 --eye "-18.65,3.22,2.15" --target "-4.2,4.34,-9.3" --fov 49 --lighting 1 --aa fxaa --warmup-frames 48 --timeout 120 --capture target/bistro-corner.png
```

Myth 将外景模型转换后重新布置了夜间灯光。原始场景 Amazon Lumberyard Bistro 由 Amazon Lumberyard（2017）创作，经 NVIDIA ORCA 分发。[原始素材](https://developer.nvidia.com/bistro) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Memory Grove {#memory-grove}

[在浏览器中打开 Memory Grove](/gallery/?example=memory_grove)

```bash
cargo run -p showcase --bin memory_grove --release --features 3dgs
```

按 **A** 重播树冠展开，按 **L** 移动主光，按 **P** 切换点与叶片显示。[Gaussian 集成](../advanced/3dgs-integration.md)

## 杉林河谷 {#cedar-crossing}

此示例支持预先准备的地形缓存或已导出的场景。

```bash
cargo run --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

[素材准备、操作与导出](./terrain-showcase.md) · [地形系统](../architecture/terrain-system.md)
