# 编辑器演示工程与 Showcase 对照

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

## 验收方法

自动化覆盖分为两层：`showcase_projects` 测试创建工程、相对场景路径、切换、保存重开、宿主注册和冲突保护；各场景独立测试检查共享 rig 对照、动画时钟、材质、灯光和生成资产。其中 Memory Grove 还验证原始 canopy 与二进制重载结果逐字节一致，并在删除私有临时源、移动场景目录后重新打开。

视觉验收使用相同桌面质量设置、场景相机、宽高比与模拟时间，对比原 Showcase、编辑器预览和保存重开。不要使用不同的编辑器导航姿态判断场景相机的一致性。

2026-09-14 的 Windows Release GPU 验收通过了十一种新增配置在 0/1 秒的三方对比，并额外验证 Lumen 发光节点移动、旋转和缩放后的灯光与几何一致性，共生成 69 张 1280×720 图像。各次对比的平均 RGB 误差均小于 0.00001/255；动态配置还通过实际画面变化断言。切入 Lumen 时启用 GPU 聚类照明，离开后恢复此前渲染设置。图像及完整指标位于运行目录 `target/editor-showcase-remaining-parity/` 和 `target/showcase-gpu-parity.log`。

生成的 Rust 宿主已完成真实构建，导出包含四个演示行为在内的七种行为类型，并对全部十七个保存场景执行 120 帧模拟。Prism、Grove、Lumen 的独立窗口通过渲染、暂停、单步、恢复和停止确认；故意添加第二个 Lumen 灯场时，宿主报告具体诊断并返回非零退出状态。编辑器保留退出前的尾部日志，失败不会伪装成正常停止。记录位于 `target/showcase-native-host-verification.log` 和 `target/showcase-host-verification/`。

最后一轮回归通过 156 项编辑器单元测试、10 项宿主单元测试和 35 项格式/迁移测试；各新增场景、项目生成、Gaussian 编辑与原生二进制测试亦已通过。严格 Clippy 检查覆盖 `myth_scene_io`、`myth_preview`、`showcase`、`myth_editor` 的全部 targets，使用 `--no-deps -- -D warnings`。

可用以下命令重复生成工程及画面对照。默认工程目录为 `target/showcase-demo-projects/<slug>/`，每个新工程使用标准 `project.myth-project.json`；已有可识别项目会被重开验证，不会覆盖重建。

```sh
cargo run -p myth_editor --release --example showcase_projects
cargo run -p myth_editor --release --example showcase_remaining_parity -- all
```

桌面演示工程采用明确的桌面配置；浏览器版的触摸交互、页面按钮、设备自动降级和无障碍媒体偏好不作为场景内容复制。编辑器提供对应的场景、行为和预览控制。演示源码当前通过 SDK 路径依赖构建，复制项目到另一台机器后需要配置可用的 Myth SDK 与 Rust 工具链。
