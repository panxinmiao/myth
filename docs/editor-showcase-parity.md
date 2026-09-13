# Showcase 场景与编辑器的一致性基准

Showcase 是编辑器的真实内容验收集。目标是把模型、材质、相机、灯光、环境及动画转为可编辑的场景资产，经过 Save / Open 后仍保持相同参数和播放效果。只导入示例的 GLB 不等于导入完整示例：示例程序还会设置 HDR、LUT、SSS profile、灯光和镜头。

## 当前入口

在编辑器选择 **File → New showcase scene**，可以创建以下六个可编辑场景：

| 示例 | 预设 | 覆盖能力 |
| --- | --- | --- |
| Portrait | Cinematic / Studio / Daylight | GLB 蒙皮、Morph 与动画；Object_9 皮肤材质和 SSS profile；HDR IBL；独立背景；3D LUT；后处理；场景相机和 AA |
| Myth Orrery | Cinematic / Studio / Daylight | GLB 层级、共享物理材质、持续循环动画；HDR；三点灯光、阴影；镜头与后处理 |

新建示例和重新打开示例场景时，编辑器采用活动场景镜头取景。可以切换回 Editor camera 自由检查场景，也可以编辑镜头、材质、灯光和动画，然后保存为普通 `.mythscene` 文件。

示例资源默认来自仓库 `examples/assets`。保存时仍引用原 GLB / HDR / LUT 文件，路径按场景文件所在目录重定位。原美术资源不会被覆盖；动画密集数据由普通场景保存流程写入原生动画侧文件。迁移到另一台机器时，需要一并携带场景、原生资源目录及引用的外部文件；Project 面板可查看和修复依赖路径，目前没有自动打包功能。

这些模板复用原 viewer 的 Rust 构建代码：Portrait 的预设、镜头和皮肤绑定位于 [`scenes/portrait/rig.rs`](../demo_apps/showcase/scenes/portrait/rig.rs)，原 Portrait 应用和编辑器通过 `showcase::portrait` 同时调用；Myth Orrery 继续复用原 [`rig.rs`](../demo_apps/showcase/scenes/myth_orrery/rig.rs)。编辑器的 [`showcase_scenes.rs`](../demo_apps/editor/src/showcase_scenes.rs) 只负责资源来源、持久 ID、动画启动策略及普通场景文档转换。修改示例艺术参数时，修改共享 rig 即可，避免维护另一份编辑器参数表。

## 一致性的边界

| 数据 | 保存位置 / 运行方式 |
| --- | --- |
| 镜头姿态、透视参数、AA | 场景的 Camera 节点；编辑器 Look Through 使用同一设置并拥有自己的渲染历史 |
| 灯光、阴影、背景、Ambient、IBL、后处理 | 普通场景设置和 Light 节点 |
| 物理材质、SSS profile、HDR 与 3D LUT | 场景资产表；材质引用持久 profile ID，加载时分配实际注册表槽位 |
| 模型动画、蒙皮、Morph | 场景动画与资源数据；启动动作在 Play 时按保存的策略运行 |
| 各向异性过滤 | 渲染器 / 编辑器项目设置；桌面 Showcase 使用 4，场景文件不冒充保存此全局选项 |
| Web 按钮、OrbitControls 输入、Portrait 60 秒后自动绕镜 | 原 viewer 的交互行为；不写成隐藏的场景脚本，编辑器使用自己的导航和播放控制 |

基准采用桌面配置、固定 16:9 画幅和固定动画采样时间。原网页为了小屏幕调整视场角或关闭部分效果的设备策略，不是另一套待保存的场景内容。Cinematic 的胶片颗粒等效果及 GPU 浮点计算也意味着跨设备不要求 PNG 字节完全相同；验收同时检查参数和画面差异。

## 自动验收

在仓库根目录运行（PowerShell）：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo test -p myth_editor --test showcase_scenes
cargo run -p myth_editor --release --example showcase_parity
```

CPU 测试检查六个预设的资源、材质/profile、相机、启动动画、完整保存重开数据及源 GLB 不被改写。GPU 示例对每个预设在 0 秒和 1 秒分别生成：

1. 原生 glTF 加载器与原 Showcase 共享 rig 的参考画面。
2. 普通编辑器场景的 `Viewport::ActiveScene` 画面。
3. 通过正常 Save / Open 后，在同一个视口流程中的画面。

三者使用同样的 960 × 540 画幅、4 级各向异性过滤、镜头 AA 和渲染管线；检查图像包含实际内容，并比较 RGB 平均误差与明显变化的像素比例。结果及可直接在编辑器打开的六份场景位于 `target/editor-showcase-parity/`。这个基准使用真实相机预览通路，后续增加相机、材质或 IO 能力时可重跑。

另外使用独立几何场景验证 Editor camera：继承活动场景 TAA 与本地 MSAA 4 覆盖各连续渲染八帧，检查相机身份、抖动与 Camera Cut，并确认作者相机未被修改。六个示例也检查 0/1 秒之间存在实际动画变化；灯光按 rig 角色对应，不依赖组件容器迭代顺序。

2026-09-13 本机 Release 验收通过：六预设 × 两个时间点，共 24 次画面对比的 RGB 平均误差均为 0；自由相机两组验收通过。编辑器 CPU 回归合计 262 项通过、1 项可选外部模型测试跳过，Scene IO 77 项通过，量化/稀疏 Morph 专项 6 项通过。编辑器全部目标、Scene IO、Morph loader 以及两个原 Showcase 应用通过严格 Clippy 检查。像素结果描述本机固定配置，不承诺不同 GPU 或分辨率之间逐字节一致。

## 后续场景应补充的能力

剩余示例继续按完整场景行为纳入，不以静态截图或单帧导出代替其交互和运动语义。

| 示例 | 已有可复用数据 | 纳入一致性基准前需要补充 |
| --- | --- | --- |
| Prism Folio | HDR、镜头、灯光、Folio_Cycle；物理透射、IOR、厚度、吸收与色散均已有场景数据表示 | 共享玻璃材质的创建/注册，三块玻璃节点覆盖与阴影约定；将两种光照、色散开关和页面姿态作为显式可编辑状态；加入透射画面回归 |
| Lantern Court | GLB、28 盏局部灯光、阴影、24 个发光材质、背景/HDR | `CourtRig::animate` 随时间改变灯光强度并切换材质；需要可序列化的灯光/材质动画属性或注册的 SceneLogic codec，保留时序、courtyard 开关和停止位置 |
| Memory Grove | GLB、原生受光 Gaussian 材质/阴影、径向 Reveal 表现参数 | 自定义 `.bin` 树冠数据源的可持久加载描述，或可靠原生 Gaussian 资产导出；四秒 Reveal 和移动主灯的可保存时间/行为；验证 Gaussian 与网格双向投射/接收阴影 |
| Lumen Tides | 建筑 GLB、HDR、相机与后处理 | `GpuLightField` 的自定义发光材质 codec、程序几何资产，以及每帧 GPU 灯光缓冲生成/渲染图注入的显式宿主能力；保存数量/预设/时间等参数并由注册代码重建，不能把 GPU handle 写入 JSON |

推进顺序建议为 Prism Folio → Lantern Court → Memory Grove → Lumen Tides。前两项扩展常规材质和动画/SceneLogic 工作流，后两项再验证自定义资源源描述及 GPU 渲染扩展的生命周期。
