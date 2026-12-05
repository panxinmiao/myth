# 快速开始

创建一个桌面应用，渲染带棋盘格纹理的旋转立方体。

## 1. 创建项目

准备 Myth 0.4 源码和 Rust 1.92 或更新版本。在源码所在的父目录中运行以下命令。

```bash
cargo new myth-hello
cd myth-hello
```

在新项目的 `Cargo.toml` 中添加 Myth 依赖。示例使用名为 `myth` 的源码目录，若目录名称不同，请修改 `path`。

```toml
[dependencies]
myth-engine = { path = "../myth" }
```

已有 0.3 项目可按 [0.4 升级指南](/zh/guide/upgrade-0.4) 迁移。旧版 API 的用法见 [0.3.0 标签下的示例](https://github.com/panxinmiao/myth/tree/0.3.0/examples)。

::: info Cargo 特性
默认启用桌面窗口所需的 `winit`、加载模型所需的 `gltf`，以及 `http` 和 `advanced_noise`。本示例使用 `winit`。可按需启用 `scene-io`、`terrain` 或 `3dgs`，详见[特性总览](/zh/guide/features)。
:::

## 2. 创建场景

用以下示例替换 `src/main.rs` 的内容。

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

        // 根据以秒计的帧间隔计算旋转角度。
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

## 3. 运行应用

在 `myth-hello` 项目目录中运行：

```bash
cargo run --release

```

::: tip 选择渲染路径
`HighFidelity` 支持 HDR、泛光、屏幕空间效果和 3D 高斯溅射。`BasicForward` 支持 PBR 材质、灯光、阴影和 MSAA，输出为 LDR。

高斯资产的加载与网格混合渲染见 [3DGS 集成](/zh/advanced/3dgs-integration)。
:::

## 4. 运行仓库中的示例

回到 Myth 源码根目录，即可运行仓库中的示例和应用。

```bash
# 地球示例
cargo run --locked --release --example earth

# glTF 查看器
cargo run --locked --release -p gltf_viewer

# 原生场景编辑器
cargo run --locked --release -p myth_editor
```

网页构建方式见 [Myth xtask 指南](https://github.com/panxinmiao/myth/blob/main/xtask/README.md)。

## 下一步

- [用节点和变换搭建场景](/zh/guide/scene-graph)
- [加载 glTF 模型并播放动画](/zh/guide/assets-animation)
- [探索更多示例](/zh/guide/examples)
