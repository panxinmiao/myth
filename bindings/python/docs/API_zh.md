# Myth Engine Python API 参考

本文档描述 bindings/python/src 当前实现并通过 myth 模块与 myth/__init__.pyi 暴露出来的公开 Python 绑定能力面。

如果你想看工作流和实践示例，请配合 [UserGuide_zh.md](UserGuide_zh.md) 一起阅读。

---

## 模块概览

| 入口 | 用途 |
| --- | --- |
| myth.App | 内置窗口和事件循环 |
| myth.Renderer | 外部窗口或 headless 渲染入口 |
| myth.Engine | 回调期间可用的引擎代理 |
| myth.Scene | 场景及其设置的句柄 |
| myth.Object3D | 带变换助手的场景节点句柄 |
| myth.TextureHandle | 纹理句柄，也用于动态纹理更新 |
| myth.ReadbackStream | 高吞吐 headless 回读流 |
| myth.GaussianAsset | 已加载但尚未挂入场景的 3DGS 资产 |
| myth.OrbitControls | 相机轨道控制器 |

当前绑定的几个关键约定：

- rotation 使用弧度。
- rotation_euler 使用角度。
- FrameState 同时暴露 delta_time 与别名 dt，以及 elapsed 与别名 time。
- App 和 Renderer 在未显式指定时默认使用基础渲染路径。

---

## RenderPath

```python
myth.RenderPath.BASIC
myth.RenderPath.HIGH_FIDELITY
```

| 值 | 含义 |
| --- | --- |
| RenderPath.BASIC | 前向 LDR 路径 |
| RenderPath.HIGH_FIDELITY | HDR 与后处理路径 |

绑定层仍兼容旧字符串，如 "basic"、"hdr"、"high_fidelity"，但新代码应优先使用枚举。

如果需要 bloom、色调映射、SSAO 或 Gaussian splatting，请显式使用 HIGH_FIDELITY。

---

## ClusteredShadingMode

```python
myth.ClusteredShadingMode.force_off()
myth.ClusteredShadingMode.force_on()
myth.ClusteredShadingMode.auto(threshold=16)
```

| 模式 | 含义 |
| --- | --- |
| `force_off()` | 永远使用普通 forward 光照循环 |
| `force_on()` | 永远启用 clustered lighting compute passes |
| `auto(threshold=N)` | 当场景灯光数量达到 `N` 时切换到 clustered 路径 |

---

## App

App 是最高层入口。

```python
app = myth.App(
    title="Myth Engine",
    render_path=myth.RenderPath.HIGH_FIDELITY,
    vsync=True,
    clustered_shading=myth.ClusteredShadingMode.auto(20),
    clear_color=[0.1, 0.1, 0.1, 1.0],
)
```

核心成员：

| 成员 | 类型 | 说明 |
| --- | --- | --- |
| title | str | 窗口标题 |
| render_path | str | RenderPath | 未显式设置时默认走基础路径 |
| clustered_shading | str | ClusteredShadingMode | 控制普通 forward 与 clustered 路由 |
| vsync | bool | 呈现同步开关 |
| `clear_color` | RGBA 序列 | 该 `App` 创建新场景时的默认背景色，可通过 `scene.set_background_color(...)` 覆盖 |

装饰器工作流：

```python
@app.init
def on_init(ctx: myth.Engine) -> None:
    ...

@app.update
def on_update(ctx: myth.Engine, frame: myth.FrameState) -> None:
    ...

app.run()
```

`Engine` 上下文在 `@app.init` 和 `@app.update` 回调期间有效。回调抛出异常时，
`app.run()` 会关闭窗口，再带着原有回溯重新抛出异常。

---

## Renderer

`Renderer` 可以在宿主窗口中或离屏绘制。`App` 则通过 winit 自行创建窗口，支持 Windows、macOS 和 Linux（X11 或 Wayland）。

```python
renderer = myth.Renderer(
    render_path=myth.RenderPath.HIGH_FIDELITY,
    vsync=True,
    clustered_shading=myth.ClusteredShadingMode.force_on(),
)
```

初始化方法：

| 方法 | 用途 |
| --- | --- |
| `init_with_handle(window_handle, width, height, *, display_handle=None)` | 绑定宿主窗口，宽高使用帧缓冲像素尺寸 |
| init_headless(width, height, format=None) | 启动离屏渲染器 |
| dispose() | 释放 GPU 资源 |

| 宿主平台 | `window_handle` | `display_handle` |
| --- | --- | --- |
| Windows | Win32 `HWND` | 省略 |
| macOS | 主线程上的 `NSView*` | 省略 |
| Linux/X11 | X11 窗口 ID | 可选的 Xlib `Display*`。省略时 Myth 会连接到 `DISPLAY` |

宿主窗口和传入的显示连接须保留到 `dispose()` 完成。Linux 外部窗口入口仅支持 X11，
原生 Wayland surface 无法通过该入口嵌入。`init_headless()` 需要兼容的 GPU 后端，
无需窗口或显示句柄。

帧控制方法：

| 方法 | 用途 |
| --- | --- |
| update(dt=None) | 推进时间与场景逻辑 |
| render() | 渲染一帧 |
| frame(dt=None) | update() + render() |
| resize(width, height) | 通知新的输出尺寸 |

从 Engine 镜像过来的场景与资产方法：

- create_scene()
- active_scene()
- set_active_scene(scene)
- remove_scene(scene)
- load_texture(...)
- create_dynamic_texture(...)
- load_hdr_texture(...)
- load_gltf(...)
- load_gaussian_ply(...)
- load_gaussian_npz(...)
- load_gaussian_spz(...)
- load_gaussian_sog(...)

`Renderer.load_scene(path)` 加载编辑器的 `.mythscene` 并返回新激活的 `Scene`。相对引用
及附属资产从场景文件所在目录解析。加载失败时，原活动场景仍可使用。

外部窗口输入注入方法：

- inject_key_down(key)
- inject_key_up(key)
- inject_mouse_move(x, y)
- inject_mouse_down(button)
- inject_mouse_up(button)
- inject_scroll(dx, dy)

只读运行时属性：

- time
- frame_count
- input

---

## Engine

Engine 是传入 App 回调的代理对象。

只读属性：

| 属性 | 含义 |
| --- | --- |
| time | 当前累计时间，单位秒 |
| frame_count | 已处理帧数 |
| input | 输入状态代理 |

主要方法：

| 方法 | 用途 |
| --- | --- |
| create_scene() | 创建并激活一个场景 |
| active_scene() | 获取当前活动场景 |
| set_active_scene(scene) | 激活当前引擎中已有的场景 |
| remove_scene(scene) | 移除场景并使该场景和节点句柄失效 |
| load_texture(path, color_space="srgb", generate_mipmaps=True) | 加载普通图像纹理 |
| create_dynamic_texture(name, width, height, data, color_space="srgb", generate_mipmaps=False) | 创建可更新的 RGBA 动态纹理 |
| load_hdr_texture(path) | 加载 HDR 环境纹理 |
| load_gltf(path) | 加载并实例化 glTF/GLB 到当前场景 |
| load_gaussian_ply(path) | 从 PLY 加载 Gaussian splat 资产 |
| load_gaussian_npz(path) | 从 NPZ 加载 Gaussian splat 资产 |
| load_gaussian_spz(path, *, untagged_source_frame="official_rub") | 从 SPZ v4 加载 Gaussian splat 资产 |
| load_gaussian_sog(path) | 加载打包的 PlayCanvas / SuperSplat SOG v2 资产 |
| set_title(title) | 在 App 模式下更新窗口标题 |

初始化后的 `Renderer` 和回调中的 `Engine` 代理都能加载常驻 Gaussian 资产。
在同一个引擎的场景上调用 `scene.add_gaussian_asset(name, asset)` 即可挂接资产。

对于已知未写入坐标 tag、但保留原始 RDF 坐标的 SplatTransform 输出，可传入
`untagged_source_frame="splat_transform_raw_rdf"`。这是显式兼容选择，不是自动检测；
文件中的具体 Adobe 坐标 tag 始终优先。

---

## FrameState

FrameState 会传给 @app.update。

| 属性 | 别名 | 含义 |
| --- | --- | --- |
| delta_time | dt | 距离上一帧经过的秒数 |
| elapsed | time | 从启动到当前的总秒数 |
| frame_count | 无 | 累计帧索引 |

---

## Scene

`create_scene()` 会创建一个场景并将其设为活动场景。切换活动场景后，已有的 `Scene`、
`Object3D` 和组件仍然访问原来的场景。传给 `attach()` 的父、子节点以及赋给
`active_camera` 的节点都必须属于接收操作的场景。

用 `set_active_scene(scene)` 可以切回已有场景。移除活动场景后，`active_scene()` 返回
`None`，直到激活其他场景。访问已移除的场景或节点会抛出 `ReferenceError`，跨引擎传入场景
会抛出 `ValueError`。

`create_scene()` 创建的场景可以共享所属引擎的几何体、材质、纹理和高斯资产。几何体与材质
描述对象在首次传给 `add_mesh()` 时绑定到所属引擎。从磁盘加载的场景保留独立资产，可以在
内存中调整相机或节点变换。将引擎中的网格、纹理或高斯资产直接挂到该场景会抛出 `ValueError`。
调用 `dispose()` 后，该渲染器创建的句柄会失效。

### 核心节点创建

| 方法 | 返回值 |
| --- | --- |
| create_node(name=None) | 用于分组或变换的空根节点 Object3D |
| add_mesh(geometry, material) | Object3D |
| add_camera(camera) | Object3D |
| add_light(light) | Object3D |
| add_gaussian_asset(name, asset) | Object3D |
| attach(child, parent) | None |
| remove_node(node) | None |
| find_node_by_name(name) | Object3D | None |

### 活动相机

`remove_node(node)` 会移除整个子树。如果子树中有活动相机，相机选择会被清空。也可以通过
`scene.active_camera = None` 手动清空选择。

```python
scene.active_camera = camera_node
```

如果没有设置活动相机，场景不会出图。

### 背景与环境

| 方法 | 用途 |
| --- | --- |
| set_background_color(r, g, b) | 设置纯色背景 |
| set_environment_map(texture) | 设置 IBL 或 skybox 的环境贴图 |
| set_environment_intensity(value) | 调整环境光强度 |
| set_ambient_light(r, g, b) | 设置环境补光 |

### 后处理辅助方法

| 方法 | 用途 |
| --- | --- |
| set_bloom(enabled, strength=None, radius=None) | 一次性切换并设置 bloom |
| set_bloom_enabled(enabled) | 开关 bloom |
| set_bloom_strength(value) | 设置 bloom 强度 |
| set_bloom_radius(value) | 设置 bloom 半径 |
| set_ssao_enabled(enabled) | 开关 SSAO |
| set_ssao_radius(value) | 设置 SSAO 半径 |
| set_ssao_bias(value) | 设置 SSAO 偏移 |
| set_ssao_intensity(value) | 设置 SSAO 强度 |
| set_ssgi(enabled, quality=None, intensity=None, max_distance=None, thickness=None) | 一次性切换并设置 SSGI |
| set_ssgi_enabled(enabled) | 开关 SSGI |
| set_ssgi_quality(value) | 设置 SSGI 质量预设 |
| set_ssgi_intensity(value) | 设置间接光强度 |
| set_ssgi_max_distance(value) | 设置 SSGI 最大追踪距离 |
| set_ssgi_thickness(value) | 设置厚度判定值 |
| set_ssgi_max_steps(value) | 设置 SSGI 追踪步数 |
| set_ssgi_atrous_passes(value) | 设置 SSGI A-Trous 降噪轮数 |
| set_ssr(enabled, quality=None, intensity=None, max_distance=None, thickness=None, spatial_radius=None) | 一次性切换并设置 SSR |
| set_ssr_enabled(enabled) | 开关 SSR |
| set_ssr_quality(value) | 设置 SSR 质量预设 |
| set_ssr_intensity(value) | 设置反射强度 |
| set_ssr_max_distance(value) | 设置 SSR 最大追踪距离 |
| set_ssr_thickness(value) | 设置厚度判定值 |
| set_ssr_max_steps(value) | 设置 SSR 追踪步数 |
| set_ssr_spatial_radius(value) | 设置 SSR 空间清理半径 |
| set_tone_mapping_mode(mode) | 切换 tone mapper |
| set_tone_mapping(mode, exposure=None, gamma=None) | 同时设置 tone mapper 与曝光/伽马 |

支持的色调映射字符串：

- "linear"
- "neutral"
- "reinhard"
- "cineon"
- "aces"
- "agx"
- "agx_punchy"

支持的 SSGI / SSR 质量字符串：

- "low"
- "medium"
- "high"
- "ultra"
- "custom"

### 动画辅助方法

| 方法 | 用途 |
| --- | --- |
| play_animation(node, name) | 播放指定名字的动画片段 |
| play_if_any_animation(node) | 播放第一个可用动画 |
| play_any_animation(node) | play_if_any_animation 的别名 |
| list_animations(node) | 返回动画片段名字列表 |
| get_animation_mixer(node) | 返回 AnimationMixer 或 None |

---

## Object3D

Object3D 是场景节点句柄，包含变换助手和可选的类型化组件代理。

### 变换属性

| 属性 | 单位 |
| --- | --- |
| position | xyz 坐标 |
| rotation | 弧度 |
| rotation_euler | 角度 |
| scale | xyz 缩放 |

### 通用属性

| 属性 | 含义 |
| --- | --- |
| visible | 节点可见性 |
| cast_shadows | 网格投射阴影开关 |
| receive_shadows | 网格接收阴影开关 |
| name | 可选节点名 |

### 变换辅助方法

- set_uniform_scale(s)
- rotate_x(angle)
- rotate_y(angle)
- rotate_z(angle)
- rotate_world_x(angle)
- rotate_world_y(angle)
- rotate_world_z(angle)
- look_at(target)

### 组件代理

| 属性 | 返回值 |
| --- | --- |
| light | DirectionalLightComponent \| PointLightComponent \| SpotLightComponent \| RectAreaLightComponent \| None |
| camera | PerspectiveCameraComponent | OrthographicCameraComponent | None |
| mesh | MeshComponent | None |

---

## 几何体、材质、相机与灯光

### 几何体类型

- BoxGeometry
- SphereGeometry
- PlaneGeometry
- Geometry，用于自定义顶点和索引数据

### 材质类型

- UnlitMaterial
- PhongMaterial
- PhysicalMaterial

对于大多数 PBR 场景，优先使用 PhysicalMaterial。颜色既可以传 #ff7a33 这样的字符串，也可以传浮点序列。

### 相机类型

- PerspectiveCamera
- OrthographicCamera
- AntiAliasing

`PerspectiveCamera` 使用无限远平面，仍接受旧版 `far` 参数以兼容现有调用。
`OrthographicCamera.far` 用于设置远裁剪面。

### 灯光类型

- DirectionalLight
- PointLight
- SpotLight
- RectAreaLight
- ShadowConfig 与 ShadowFilter

运行时创建节点后，可以通过 node.camera 与 node.light 继续调整对应组件。

```python
panel = scene.add_light(myth.RectAreaLight(
    color=[1.0, 0.9, 0.8], intensity=12.0, width=3.0, height=2.0, range=15.0,
))
panel.position = [0, 4, 3]
panel.look_at([0, 0, 0])
panel.light.width = 4.0
panel.light.intensity = 10.0
```

`RectAreaLight` 默认白色、强度 1、宽高各 1、范围 10。
光源位于节点局部 XY 平面，沿局部 -Z 单面发光。`color * intensity` 表示
线性表面辐亮度；增大宽高会增加总发光功率。宽高是局部空间的完整尺寸，
`range` 是从灯板最近点开始计算的有限正数世界空间截断距离，不随节点缩放。
无效的尺寸、范围、强度或退化变换会禁用光照，与 Rust API 一致。
创建光源不会自动生成可见灯板网格。

描述符和 `RectAreaLightComponent` 的 `color`、`intensity`、`width`、`height`、
`range`、`cast_shadows` 都可读写。`scene.add_light()` 会复制描述符；创建后请通过
`node.light` 实时修改场景中的灯光。

### PCF、PCSS 与区域光阴影

四种灯光描述符均接受仅限关键字的 `shadow=ShadowConfig(...)`，原有位置参数保持兼容。
`RectAreaLight` 新增仅限关键字的 `cast_shadows=False`。所有灯光的阴影默认关闭。

```python
panel = scene.add_light(myth.RectAreaLight(
    intensity=12.0, width=2.0, height=1.0, range=15.0,
    cast_shadows=True,
    shadow=myth.ShadowConfig(filter=myth.ShadowFilter.PCSS, map_size=512),
))
panel.position = [0, 4, 3]
panel.look_at([0, 0, 0])

# 描述符与实时组件的 shadow 都返回独立快照。
settings = panel.light.shadow
settings.filter = myth.ShadowFilter.PCF
panel.light.shadow = settings  # 赋回后生效
panel.light.shadow = None      # 重置区域光默认配置（PCF、512）
panel.light.cast_shadows = False  # 关闭阴影
```

`ShadowFilter.PCF` 是默认模式，保留固定半径过滤。`ShadowFilter.PCSS` 先搜索遮挡物、
估计半影，再进行可变半径 PCF。同一场景中可以按灯选择不同过滤方式。

| `ShadowConfig` 字段 | 默认值 | 含义 |
| --- | --- | --- |
| `filter` | `ShadowFilter.PCF` | 逐灯选择过滤方式 |
| `bias`、`normal_bias` | `0.0`、`0.02` | 阴影深度偏移、世界空间法线偏移 |
| `map_size` | `2048` | 每个阴影面的贴图边长；区域光的隐式默认值是 `512` |
| `cascade_count` | `4` | 平行光级联数量 |
| `cascade_split_lambda` | `0.5` | 平行光对数/均匀级联划分混合比例 |
| `max_shadow_distance` | `100.0` | 平行光阴影距离 |
| `light_radius` | `0.1` | Point/Spot 的 PCSS 光源半径，世界单位 |
| `angular_radius` | `0.00465` | Directional 的 PCSS 角半径，弧度 |
| `blocker_samples`、`filter_samples` | `16`、`32` | PCSS 遮挡搜索与过滤采样预算，限制在 1–64 |
| `max_filter_radius` | `32.0` | PCSS 过滤半径上限，以阴影贴图 texel 为单位 |

构造参数 `shadow=None` 与赋值 `light.shadow=None` 均恢复该灯种的默认配置。
读取 `.shadow` 总会得到独立的 `ShadowConfig`；仅修改 `light.shadow.filter` 不会作用到
灯光，必须将修改后的配置赋回。读取返回作者设置的值；渲染器在提交 GPU 前会对不支持的
数值进行规范化。

区域光阴影从灯板中心的六面阴影贴图近似估计可见性，再调制 LTC 光照结果。PCSS 软度取自变换后的灯板
尺寸，`light_radius` 和 `angular_radius` 不会覆盖它。这并不积分灯板各点的实际可见性，
无法准确表现矩形高光的局部遮挡。最多为四盏 CPU 区域光分配阴影贴图，超出预算的区域光
继续照明但不投射阴影。GPU 生成的光源不会自动分配阴影贴图。建议仅为少量区域主灯启用
阴影，辅助光保持无阴影。

---

## TextureHandle 与动态纹理

TextureHandle 是纹理加载与创建 API 返回的句柄。

动态纹理工作流：

```python
texture = ctx.create_dynamic_texture(
    "dynamic-rgba",
    width,
    height,
    initial_bytes,
    color_space="srgb",
)

texture.update_data(next_frame_bytes)
```

可接受的输入缓冲包括：

- bytes
- bytearray
- memoryview
- NumPy 等提供的 C 连续 uint8 缓冲

update_data(...) 只适用于通过 create_dynamic_texture(...) 创建的纹理。

---

## OrbitControls 与 Input

### OrbitControls

```python
orbit = myth.OrbitControls(position=[0.0, 2.0, 5.0], target=[0.0, 0.0, 0.0])
orbit.update(camera_node, frame.dt)
```

常用成员：

- enable_damping
- damping_factor
- rotate_speed
- zoom_speed
- pan_speed
- min_distance
- max_distance
- set_target(...)
- fit(node)

### Input

Engine.input 和 Renderer.input 暴露输入状态代理。在外部窗口模式下，需要用 Renderer 的 inject_* 方法把事件送进去。

---

## ReadbackStream

ReadbackStream 是高吞吐离屏回读的专家接口。

`Renderer.init_headless()` 要求宽高为正且不超过 GPU 设备上限。读回流的输出尺寸和
像素格式在创建时确定。调整尺寸后，用 `flush(renderer)` 取完已提交的帧，再为新尺寸
创建读回流。

创建方式：

```python
stream = renderer.create_readback_stream(buffer_count=3, max_stash_size=64)
```

核心方法：

| 方法 | 用途 |
| --- | --- |
| try_submit(renderer) | 非阻塞提交一帧回读 |
| submit_blocking(renderer) | 带背压的阻塞提交 |
| try_recv() | 返回包含新分配 bytes 的字典 |
| try_recv_into(buffer) | 复用调用方提供的 bytearray |
| flush(renderer) | 等待并回收所有飞行中的帧 |

只读属性：

- buffer_count
- frames_submitted
- dimensions
- frame_byte_size

Renderer 还提供基于内部流的简单录制方法：

- start_recording(...)
- render_and_record(...)
- try_pull_frame()
- flush_recording()

---

## GaussianAsset

GaussianAsset 表示一个已加载但尚未挂到场景里的 splat 数据集。

```python
asset = ctx.load_gaussian_npz("point_cloud.npz")
print(asset.count)
asset.color_space = "lin_rec709_display"
```

属性：

| 属性 | 含义 |
| --- | --- |
| count | splat 数量 |
| num_points | count 的兼容别名 |
| sh_degree | 球谐系数阶数 |
| aabb_min | 包围盒最小角 |
| aabb_max | 包围盒最大角 |
| center | 包围盒中心 |
| scene_extent | 由包围盒估算出的场景尺度 |
| color_space | `"srgb_rec709_display"`（默认）或 `"lin_rec709_display"`；声明 KHR Gaussian 颜色空间 |

将它挂入场景时使用 scene.add_gaussian_asset(name, asset)。

---

## 示例索引

下列 Python 示例最能体现当前公开 API：

| 示例 | 覆盖内容 |
| --- | --- |
| ../examples/demo.py | 基础场景与轨道控制 |
| ../examples/video_texture.py | 动态纹理更新 |
| ../examples/gaussian_splatting.py | GaussianAsset 与高保真渲染路径 |
| ../examples/headless_stream_test.py | ReadbackStream 工作流 |
| ../examples/glfw_demo.py | Windows、macOS 和 Linux/X11 外部窗口嵌入 |
| ../examples/pyside_demo.py | Windows Qt 嵌入 |
