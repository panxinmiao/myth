# Python 绑定

使用 `myth.App` 创建带内置事件循环的桌面窗口，或用 `myth.Renderer` 离屏渲染，也可将渲染器嵌入已有应用。

| 入口 | 窗口支持范围 |
| --- | --- |
| `App` | 在 Windows、macOS 或 Linux（X11 或 Wayland）上创建窗口。 |
| `Renderer.init_headless()` | 使用兼容的 GPU 后端离屏渲染。 |
| `Renderer.init_with_handle()` | 接受 Win32 `HWND`、macOS 主线程上的 `NSView*` 或 Linux X11 窗口 ID。 |

使用 X11 时，可通过 `display_handle` 传入工具包的 Xlib `Display*`，也可由 Myth 连接到
`DISPLAY`。宿主窗口和借用的显示连接须保留到 `dispose()` 完成。Linux 下的原生 Wayland
窗口可以由 `App` 创建。

## 安装 Python 绑定

安装包名为 `myth-py`，导入名为 `myth`。使用 CPython 3.10 或更新版本。安装 Rust 1.92 或更新版本后，激活 Python 虚拟环境，在 Myth 0.4 源码根目录构建并安装绑定。

```sh
python -m pip install ./bindings/python
python -c "import myth; print(myth.Renderer)"
```

已有匹配的 0.4 wheel 时，也可以在同一环境中运行 `python -m pip install` 并传入该 wheel 的文件名。

## 在窗口中显示场景

将此示例保存为源码根目录下的 `myth_demo.py`，然后在该目录运行 `python myth_demo.py`。示例使用仓库自带的 `Michelle.glb` 和环境贴图，播放角色动画并显示阴影。

```python
import myth

app = myth.App(title="Shadows & Skinning", render_path=myth.RenderPath.BASIC)
orbit = myth.OrbitControls(position=[0, 1.5, 4], target=[0, 1, 0])
cam = None


@app.init
def on_init(ctx: myth.Engine):
    global cam
    scene = ctx.create_scene()

    # 环境贴图（IBL）
    env_tex = ctx.load_texture(
        "examples/assets/envs/royal_esplanade_2k.hdr.jpg",
        color_space="srgb",
        generate_mipmaps=False,
    )
    scene.set_environment_map(env_tex)

    # 投射阴影的方向光
    sun = scene.add_light(
        myth.DirectionalLight(color=[1, 1, 1], intensity=5.0, cast_shadows=True)
    )
    sun.position = [0, 12, 6]
    sun.look_at([0, 0, 0])

    # 接收阴影的地面
    ground = scene.add_mesh(
        myth.PlaneGeometry(width=30, height=30),
        myth.PhongMaterial(color=[0.2, 0.3, 0.4], side="double"),
    )
    ground.rotation_euler = [-90, 0, 0]
    ground.cast_shadows = False
    ground.receive_shadows = True

    # 加载并播放动画
    model = ctx.load_gltf("examples/assets/Michelle.glb")
    anims = scene.list_animations(model)
    if anims:
        scene.play_animation(model, anims[0])

    # 相机
    cam = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))
    cam.position = [0, 1.5, 4]
    cam.look_at([0, 1, 0])
    scene.active_camera = cam


@app.update
def on_update(ctx: myth.Engine, frame: myth.FrameState):
    orbit.update(cam, frame.dt)


app.run()
```

`App` 和 `Renderer` 默认使用 `RenderPath.BASIC`。需要 HDR 后处理、屏幕空间效果或 3D 高斯溅射时，使用 `RenderPath.HIGH_FIDELITY`。

## 管理场景和节点

`Renderer` 和 `App` 回调传入的 `Engine` 都会激活 `create_scene()` 创建的场景。保留返回的
`Scene`，就能用 `set_active_scene(scene)` 切回该场景。用完后可调用 `remove_scene(scene)`。

用 `scene.create_node("group")` 创建空根节点，再用 `scene.attach(child, group)` 将物体
置于同一个父节点下，一起变换。`scene.remove_node(group)` 会删除整棵子树。

## 录制离屏输出

每个录制会话对应一种输出尺寸和像素格式。首次录制前创建场景并指定活动相机。若渲染器安装了全屏后期 pass，录制的图像包含该效果。

```python
import myth


def consume(frame: dict) -> None:
    print(frame["frame_index"], len(frame["pixels"]))


with myth.Renderer() as renderer:
    renderer.init_headless(320, 180, format="rgba8")
    scene = renderer.create_scene()
    scene.set_background_color(0.08, 0.09, 0.12)
    scene.active_camera = scene.add_camera(myth.PerspectiveCamera(fov=45, near=0.1))
    renderer.start_recording()

    for _ in range(60):
        renderer.render_and_record(dt=1 / 60)
        while (frame := renderer.try_pull_frame()) is not None:
            consume(frame)

    for frame in renderer.flush_recording():
        consume(frame)
```

示例打印从 0 开始的帧索引和紧凑排列的 RGBA8 数据字节数。可改写 `consume` 来保存或编码像素。缺少活动相机等原因导致本次调用未提交输出时，`render_and_record()` 会抛出 `RuntimeError`。这种情况下模拟可能已经推进，失败的录制不会占用帧索引。

定期取出已完成的帧以控制内存占用。更改尺寸或像素格式前，先调用 `flush_recording()` 取完剩余帧并结束当前会话，再按新配置开启会话。

## 离屏渲染编辑器场景

`Renderer.load_scene()` 打开 `.mythscene`，并在所需资产加载完成后激活场景。移动场景时，
请保留关联的 `.mythscene.assets/` 目录和引用文件，使相对路径仍然有效。

```python
from pathlib import Path

import myth

with myth.Renderer(render_path=myth.RenderPath.HIGH_FIDELITY) as renderer:
    renderer.init_headless(1280, 720)
    scene = renderer.load_scene(Path("scenes/main.mythscene"))
    renderer.frame(0.0)
    rgba = renderer.readback_pixels()
```

保存场景前在编辑器中指定活动相机，也可以在 Python 渲染前设置 `scene.active_camera`。
加载和运行时调整都只影响内存中的场景，磁盘上的场景和资产保留原样。场景动画会恢复，行为组件不执行。

## 加载 Gaussian 资产

在初始化后的 `Renderer` 或 `App` 回调传入的 `Engine` 上，调用对应的 `load_gaussian_*` 方法加载常驻 PLY、NPZ、SPZ 或打包 SOG v2 资产。在同一个引擎的场景上调用 `scene.add_gaussian_asset(name, asset)` 挂接资产，并选择 `RenderPath.HIGH_FIDELITY` 渲染。`GaussianAsset.color_space` 接受 `"srgb_rec709_display"` 或 `"lin_rec709_display"`。

更多示例与完整 API 见 [Python 绑定目录](https://github.com/panxinmiao/myth/tree/main/bindings/python)。
