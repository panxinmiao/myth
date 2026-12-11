# 千灯 · Lightborne

[English](README.md)

四个场景共用一个 Rust 程序和一个 WebGPU 模块。程序启动后会生成场景中的几何体和材质，无需下载外部模型。

[![江面上的天灯与月亮](images/lantern.webp)](src/lantern.wgsl)

| 场景名 | 可调参数 | 对应代码 |
| --- | --- | --- |
| `lantern` 千灯 | 薄暮到深夜 | [山谷、灯笼与视差](src/lantern.wgsl) |
| `umbra` 蚀海 | 偏食到环食 | [波面法线与反射过滤](src/umbra.wgsl) |
| `meridian` 日晷 | 晨光到正午 | [距离场、软阴影与倒影](src/meridian.wgsl) |
| `filament` 丝核 | 紧束到舒展 | [生成管状网格](src/filament.rs)与[顶点变形](src/filament/weave.wgsl) |

## 桌面运行

在仓库根目录运行以下命令。桌面程序和离屏录制都需要 GPU。

```sh
cargo run --locked --release -p studies -- lantern
```

按住鼠标左键拖动视角。左右键调整场景参数，上下键或滚轮调整变焦。按空格暂停后仍能操作，按 R 回到初始画面。

想了解实现，可以从两个小示例开始。[天灯视差](../../examples/lantern_drift.rs)只画一块平面，拖动时给远山和灯笼不同的偏移量。[光管编织](../../examples/filament_tubes.rs)在 CPU 上生成网格，再由顶点着色器把光管编成三叶结。

## 离屏拍摄

```sh
cargo run --locked --release -p studies -- lantern --capture target/lantern 360 0.72
ffmpeg -framerate 30 -i target/lantern/%04d.png -frames:v 360 -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart target/lantern.mp4
```

每帧输出一张 1920 × 1080 的 PNG，从 0000 开始。请为每次拍摄指定单独目录，程序会覆盖该目录下同编号的帧。省略帧数只拍一帧。最后的场景参数可省略，范围为 0 到 1。每秒 30 帧时，360 帧正好循环一次。宣传片另有专门设计的镜头，《丝核》使用了更高分辨率的 Python 制作版本。

## 浏览器

准备 `wasm32-unknown-unknown`、Clang 和[对应版本的 wasm-bindgen CLI](../../xtask/README_zh.md)。已有画廊如只需更新程序，可运行 `cargo xtask build-app studies --release`。下面的命令会重新生成画廊清单，并将 `dist/gallery/` 替换为仅包含这四件作品的预览。构建完整画廊时去掉 `--only studies`。

```sh
cargo xtask build-gallery --release --only studies
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

打开[本地画廊](http://127.0.0.1:8000/gallery/?example=lantern)或[独立播放器](http://127.0.0.1:8000/gallery/studies/?scene=lantern)，将网址中的 `lantern` 换成表格里的场景名即可切换。开启减少动态效果偏好的浏览器会在暂停状态启动。
