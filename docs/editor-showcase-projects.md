# 编辑器演示工程

编辑器内置演示以普通 Myth 项目生成到用户选择的目录。场景、材质、动画、行为组件与渲染配置使用正常保存和加载流程；生成后可以编辑、复制场景、切换启动场景，也可以继续添加自己的 Rust Behavior。

## 演示内容

| 工程 | 场景 | 可验证的能力 |
| --- | --- | --- |
| Portrait | Cinematic、Studio、Daylight | 导入角色、骨骼动画、皮肤 SSS 注册表、LUT、环境与相机设置 |
| Myth Orrery | Cinematic、Studio、Daylight | 导入动画、玻璃和金属材质、三种灯光环境 |
| Prism Folio | Day、Dusk | 三片折叠玻璃的姿态与循环、透射、体积吸收和色散对照 |
| Lantern Court | Night、Dawn | 28 盏局部灯、灯罩发光材质、单次引导点亮、庭院壁灯开关 |
| Memory Grove | Awaken、Formed、Points | 39,600 个定向 Gaussian surfel、四秒单次显现、移动主灯、点与叶片、四种阴影对照 |
| Lumen Tides | Tide、Afterglow、Local lights off、Bloom off | 自定义材质及 WGSL、GPU 生成局部光源、光点动画、照明与 Bloom 独立对照 |

共六个工程模板、十七个场景。四个新增工程沿用对应 Showcase 的共享 rig、资源和着色器；动态控制由可序列化的 SceneLogic/Behavior 组件提供。工程中的各场景拥有自己的相机、灯光、材质参数与行为数据。

## 使用与预览

1. 在 **File > Create demo project** 选择模板，在目录选择器中新建或选择空目录。编辑器生成标准 `project.myth-project.json`、`scenes/`、`assets/`、`code/`、README 和 `.gitignore`；无需指定 JSON 文件名。
2. 在 Project 场景列表切换不同配置。修改场景后使用普通 Save；修改启动场景等项目配置后保存项目。
3. 在 SceneLogic 中选择演示行为，编辑可见参数与节点/材质引用。编辑器内预览使用场景模拟时间，暂停时动态逻辑随模拟一起停止。
4. 使用 Viewport preview 检查场景内动画与内置演示行为。使用 Play project 检查真实项目宿主及自己添加的 Rust 行为。
5. 使用 New Rust behavior 创建自己的类型，Build 后添加实例；修改 Rust 源码后重新构建并重启播放会话。

每个演示项目均自动生成 `code/Cargo.toml`、`code/src/main.rs` 和 `code/src/behaviors.rs`。宿主显式注册 Showcase 行为与自定义材质；保留 `behaviors::run` 提供的渲染扩展，Lumen Tides 的 GPU 光源才能参与渲染。编辑器生成的新行为模块与原注册文件分开存放。

以后通过 **Open project folder...** 打开整个项目目录；**Save project** 更新当前目录内的清单。新建准备失败时保留当前作者会话，目标目录可重试。现有项目只打开，不覆盖重建。标准结构、旧清单兼容及搬迁规则见[项目目录指南](editor-projects.md)。

## 重点对照

**Prism Folio**：在同一灯光、相机和时间下比较色散开关，再暂停并调整玻璃页姿态。保存后重开应保持配置。折射仍遵循引擎现有的屏幕空间实现，视野外物体、投射焦散和多次折射不属于本示例新增能力。

**Lantern Court**：检查 Night/Dawn 的光照和阴影设置。单次 Follow the light 在六秒处停留；暂停应同时冻结灯光强度与灯罩材质。庭院开关只影响对应壁灯，不应改变整个场景的环境、曝光或其它灯具。

**Memory Grove**：Awaken 在播放时执行一次四秒显现，然后保持完整叶片；Formed 和 Points 的编辑态也应分别显示完整叶片与点。行为参数可以启用移动主灯，并选择 Natural、Off、Mesh to leaves、Leaves to mesh。阴影角色仅应用到行为引用的模型，不应修改其它实例。保存运行快照会保留独立的显现和光照时钟。

**Lumen Tides**：比较局部光源开关时光点仍应存在；比较 Bloom 时真实局部照明仍应存在。运行宿主通过 GPU 渲染扩展生成光源，而不是用发光材质或少量 CPU 灯光替代。自定义渲染宿主必须同时安装注册表和该渲染扩展。

## 资源与持久化

- 原始 GLB、HDR 等外部文件仍按来源引用，不会因保存演示场景而改写。移动工程到其它机器时仍需提供这些外部依赖；生成演示工程并非自动制作完全独立的资源发布包。
- 新生成的 CPU 几何、纹理和原生 Gaussian 数据通过普通 Save 写入 `<场景文件名>.assets/`，场景内采用相对路径和按内容命名的文件。保存完成后的生成资产不依赖模板构建时的临时缓存。
- Memory Grove 使用 `.myth-gaussian` 二进制保存几何 packed words、共享 SH 表和索引、页面边界、坐标基底、颜色空间及抗锯齿相关设置。39,600 个 surfel 的密集数据不会嵌入 JSON。
- 原生 Gaussian 格式第一版支持完整驻留的 `MythPackedV1` 页面。流式 MGS 和其它编码继续引用其原始可移植来源；不会静默降级为 PLY，也不会隐式转码改变精度。
- 行为文件只保存类型 ID、版本、参数、状态和声明的节点/资产引用。运行时句柄、GPU 缓冲区和外部可执行代码不写进场景文档。

## 从命令行生成示例工程

在仓库根目录运行：

```sh
cargo run -p myth_editor --release --example showcase_projects
```

默认输出为 `target/showcase-demo-projects/<slug>/`。每个新工程使用标准 `project.myth-project.json`；已有可识别项目会被重新打开，不会覆盖重建。

桌面演示工程使用桌面质量配置；浏览器版的触摸交互、页面按钮、设备自动降级和媒体偏好不作为场景内容复制。演示源码通过 SDK 路径依赖构建，复制到另一台机器后需要配置可用的 Myth SDK 与 Rust 工具链。

各示例的源资源、参数与通用制作边界见 [Showcase 制作能力与参数参考](editor-showcase-authoring.md)。
