# Showcase 制作能力与参数参考

本文列出六个 Showcase 的源资源与场景参数，并区分当前通用编辑器能制作的内容和需要项目代码的内容。**File → New empty scene** 可用于资源导入、材质、普通灯光、相机、动画及渲染设置；原始模型仍由 DCC 工具制作。从空场景复刻示例用于发现通用能力缺口，当前不承诺所有代码示例都能仅通过 UI 完整重建。

普通 Add 菜单不提供 GPU 固定模式或 Prism/Lantern 对象配方，Object 不提供专用 GPU 制作面板。对应工厂、codec 与渲染兼容集中在 [`myth_editor::demo_support`](../demo_apps/editor/src/demo_support/mod.rs)，作为代码和演示支持；工厂分别位于 [`demo_support::showcase_authoring`](../demo_apps/editor/src/demo_support/showcase_authoring.rs) 和 [`demo_support::gpu_fields`](../demo_apps/editor/src/demo_support/gpu_fields.rs)。File 的演示模板可以打开参考内容，但不等同于从空场景完成制作。

| 示例 | 通用 UI 可制作的部分 | 代码或演示适配要求 |
| --- | --- | --- |
| Portrait | 导入、蒙皮动画、SSS 材质、镜头、灯光、HDR、LUT | 原始模型资源 |
| Orrery | 导入机械动画、材质、镜头、普通灯光和环境 | 原 Viewer 快捷键逻辑 |
| Prism | 导入翻页动画，手工制作和应用玻璃材质 | 动态光学对照行为及专用批量配方 |
| Lantern | 手工添加 CPU 灯光、发光材质、镜头和环境 | 灯组批量配方与引导时序行为 |
| Grove | 导入 Gaussian，编辑静态表面、灯光、阴影与镜头 | 叶片展开和运动光源行为 |
| Lumen | 导入建筑、创建镜头、Sun、环境和后处理 | GPU 灯场及对应发光几何由代码创建和渲染 |

## 1. 通用工作流程

1. 使用 **File → New project...** 选择新建或空目录，生成标准项目；然后选择 **File → New empty scene**。已有项目通过 **Open project folder...** 选择其根目录。如果只需要单个场景，也可以先建空场景，稍后保存到项目。
2. 通过 **File → Import glTF / GLB** 或 Content Browser 的 **Import → glTF / GLB...** 导入下表中的原始模型。各项路径相对仓库根目录。
3. 在 Content Browser 的 **Scene library → Models** 中选择源模型，使用 **Place in scene** 可再次放置。每次放置获得独立的场景节点、动画绑定和骨骼绑定。源模型条目在删除全部实例后仍保留。
4. 创建相机、灯光和所需组件。相机、灯光和材质的修改只影响当前场景文档；Play 的运行时变更不自动覆盖编辑状态。
5. 在 **Environment** 中导入 HDR、设置 IBL 强度和背景，在 **Scene rendering** 中设置色调映射、Bloom、SSAO 和 SSSS。
6. 对有导入动画的模型，在 Animation 面板选择模型的 action，启用 **Enabled at startup**，确认 player 也处于启用状态。Play Scene 才会从该启动策略播放；拖动时间轴只是在编辑动画。
7. 设置场景主相机，并选择场景相机预览。需要鼠标导航时，在该相机 Inspector 中点击 **Add Orbit controller**，然后到 Scene Logic 设置 Target、距离和角度限制。
8. 保存场景，关闭后重开，再用内部 Play Scene 和独立项目预览分别检查。普通新项目宿主只含标准行为和项目代码；自定义行为及 GPU 渲染扩展需要项目显式接入。修改 Rust 后重新 Build，再启动新的预览会话。

文中的内部 Play 对应工具栏 **Viewport preview**，独立预览对应 **Play project**。先完成一个基础场景，再用 **Project → Scenes → Duplicate active...** 创建光照变体；工程内 Save As 更新当前场景条目的路径，不会同时保留两个场景条目。

项目使用根目录中的固定 `project.myth-project.json`，Save project 自动管理该文件；场景默认位于 `scenes/`，原生资源保存在各场景旁的 `.assets/`。可以先把源模型、HDR 等放入项目 `assets/` 再导入，或继续使用外部源；导入不会自动复制外部文件。普通项目首次创建 Rust Behavior 或初始化 Run settings 模板时生成 `code/`。目录及代码开发说明见[项目目录指南](editor-projects.md)。

SceneLogic 默认新建目录仅包含标准通用类型。已有演示和旧 GPU 组件通过兼容层及通用 schema 表单继续查看、编辑、保存；要在普通项目中创建相应类型，应在项目代码中注册它，再 **Build / refresh behaviors** 导入类型目录。需要渲染扩展的组件还须接入宿主适配器，类型目录本身不包含可执行代码。演示项目模板显式接入这些依赖，编辑器不会重写已有用户项目。

| 场景 | 原始模型 | 额外源资源 |
| --- | --- | --- |
| Portrait | `examples/assets/cute_girl.glb` | `examples/assets/envs/blouberg_sunrise_2_1k.hdr`、`spruit_sunrise_1k.hdr`；LUT 见 Portrait 小节 |
| Myth Orrery | `examples/assets/myth_orrery/myth_orrery.glb` | `examples/assets/myth_orrery/studio.hdr` |
| Prism Folio | `examples/assets/prism_folio/prism_folio.glb` | `examples/assets/prism_folio/studio.hdr` |
| Lantern Court | `examples/assets/lantern_court/lantern_court.glb` | `examples/assets/myth_orrery/studio.hdr` |
| Memory Grove | `examples/assets/memory_grove/memory_grove.glb` | `examples/assets/memory_grove/canopy.surfels`、`examples/assets/myth_orrery/studio.hdr` |
| Lumen Tides | `examples/assets/lumen_tides/lumen_tides.glb` | `examples/assets/myth_orrery/studio.hdr`；GPU 光场由项目代码或演示支持创建 |

### 内容库与文件浏览

- **Scene library** 显示当前场景已登记的源模型、Gaussian、材质、纹理、几何体和 SSS profile。材质显示作者名称，导入的 Gaussian 保留原始名称。
- **Type / Source / Collection** 分别按类型、当前资源来源、逻辑集合分类。选择条目后填写 `Characters/Heroes` 等集合名并点击 **Move**；这是可撤销的元数据编辑，不移动磁盘文件。
- **Project files** 显示项目资产目录扫描结果；按 Folder 分组时遵循真实目录。支持的模型、Gaussian、图片、HDR、LUT 可以导入，场景文件可以打开。几何体、原生图片、原生动画等支持文件需要通过包含它们的场景使用。
- Models 的 **Place in scene** 是“重新实例化原始源模型”。它不会复制某个已编辑实例的所有覆盖项，也不是带继承、覆盖合并和变体传播的完整 Prefab 系统。节点 **Duplicate** 用于符合复制条件的静态子树；动画、蒙皮及外部行为引用的限制仍适用，不能用它代替完整 Prefab 复制。
- 同一 Gaussian 源的多次放置共享资源，但 Transform、可见性、原生表面设置和显示效果属于各个实例。改变后重新导入的 `.surfels` 会产生新的不可变资源，不会悄悄替换旧实例。
- 保留的模型来源会出现在 **Project → Dependencies**；删除全部实例后仍可以用 **Replace path...** 修复缺失来源。库 URI 随 Save As、撤销历史和 Recovery 一起重定位。移动工程时需保持相对路径关系并携带外部文件；跨盘来源仍可能使用绝对路径。此流程不自动归档外部资源。

### 相机与构图

以下为桌面、16:9 的主镜头。Position 和 Target 直接来自各场景共享 rig；XYZ Rotation 是根据相同 `look_at(target, +Y)` 换算的编辑器 XYZ 欧拉角，单位为度，保留三位小数。输入 Rotation 可先得到近似的编辑状态构图；Orbit 使用精确 Target 在 Play 中建立朝向。需逐像素对比时，应使用源码中的原始浮点相机变换和相同分辨率。

| 场景 | Position | Target / Orbit Target | XYZ Rotation（度） | FOV | Near |
| --- | --- | --- | --- | ---: | ---: |
| Portrait | `(-0.1, 1.45, -0.45)` | `(0, 1.5, 0)` | `(173.660, -12.455, 178.627)` | 45 | 0.01 |
| Orrery | `(4.2, 4.5, 9.8)` | `(0, 2.6, 0)` | `(-10.972, 22.818, 4.300)` | 34 | 0.05 |
| Prism | `(3.6, 4.8, 13.6)` | `(-0.45, 0.9, 0)` | `(-16.001, 15.974, 4.512)` | 43 | 0.05 |
| Lantern | `(12.3, 8.3, 16.3)` | `(0, 2.55, 0)` | `(-19.431, 35.436, 11.559)` | 43 | 0.1 |
| Grove | `(8.2, 5.6, 13.8)` | `(-0.45, 2.45, 0)` | `(-12.858, 31.429, 6.788)` | 40 | 0.05 |
| Lumen | `(3, 4.3, 20)` | `(0, 3.8, -3)` | `(-1.245, 7.430, 0.161)` | 48 | 见 Lumen 小节 |

桌面 AA 使用 **MSAA + FXAA，4 samples**；Grove 使用 **FXAA**。Project rendering 的纹理各向异性设为 **4x**。编辑器相机的渲染设置与场景镜头姿态是不同概念：比较最终输出时请选场景相机。

Orbit 可以左键拖动旋转、右键拖动平移、滚轮缩放；关闭 Enable pan 的示例不响应平移。下面是原始主镜头的限制，角度已换算成度。未列项保持标准 Orbit 默认值，Up 为 `(0, 1, 0)`。

| 场景 | Min / Max distance | Min / Max polar | Azimuth limit | 其他 |
| --- | --- | --- | --- | --- |
| Portrait | `0.1 / 20` | `54 / 126` | 不限制 | 允许平移 |
| Orrery | `6.5 / 24` | `14.324 / 98.594` | 不限制 | Pan speed `0.5` |
| Prism | `9 / 19` | `6.875 / 88.808` | `-68.755 / 68.755` | 禁止平移；Rotate speed `0.08` |
| Lantern | `13 / 28` | `11.459 / 87.663` | `-12.605 / 84.798` | 禁止平移；Rotate speed `0.08` |
| Grove | `8 / 23` | `8.594 / 87.663` | `-74.485 / 74.485` | 禁止平移；Rotate speed `0.10` |
| Lumen | `8 / 36` | `8.594 / 84.798` | 不限制 | 禁止平移；Rotate speed `0.08` |

## 2. Portrait：蒙皮动画、SSSS、HDR 与 LUT

1. 导入 `cute_girl.glb`，启用导入的第一个动画 action。保留导入根节点默认 Transform。
2. 创建主相机，按通用镜头表配置并添加 Orbit。
3. 在 SSS profiles 中点击 **Portrait skin preset**。其 Scatter color 为线性 RGB `(0.85, 0.25, 0.15)`，Scatter radius 为 `0.15`。
4. 在层级中选择 **Object_9**。为该网格使用的 Physical 材质启用 PBR extensions 中的 Subsurface scattering，并绑定刚创建的 profile。也可在 profile 面板使用 **Bind to selected mesh material**。
5. 在 Scene rendering 中启用 SSSS。Profile 资产、材质绑定、全局 SSSS 开关三者均需配置。
6. 选择下表的一列配置环境和后处理。Cinematic、Studio 使用 `envs/blouberg_sunrise_2_1k.hdr`；Daylight 使用 `envs/spruit_sunrise_1k.hdr`。
7. 创建三盏 Directional light。Cinematic / Studio 的 Key 为位置 `(5,5,5)`、颜色 `(1,0.85,0.6)`、强度 `5`；Fill 为位置 `(-5,2,-2)`、颜色 `(0.3,0.5,1)`、强度 `1`；Rim 强度 `0`。Key 和 Fill 都朝向原点，Rotation 分别为 `(-45,35.264,30)` 和 `(-135,-60.504,-138.964)`。三盏均不投影。
8. Daylight 只启用 Key，位置 `(1,1,1)`、朝向原点、颜色 `(1,0.95,0.9)`、强度 `2.5`；Fill / Rim 强度为 `0`。

| 设置 | Cinematic | Studio | Daylight |
| --- | --- | --- | --- |
| IBL intensity | 0.8 | 0.3 | 3 |
| Ambient RGB | `(0.02,0.02,0.02)` | 同左 | `(0.1,0.1,0.1)` |
| Background | HDR，强度 1 | Color `(0.03,0.03,0.04,1)` | HDR，强度 1 |
| Tone mapping | AgX / None | AgX / None | Neutral |
| Exposure / Contrast / Saturation | `1 / 1.1 / 1.05` | `1.2 / 1.1 / 1.05` | `0.7 / 1 / 1.05` |
| LUT，位于 `examples/assets/luts/` | `Rec709 Fujifilm 3513DI D65.bin` | `Rec709 Kodak 2383 D65.bin` | 无 |
| LUT contribution | 1 | 0.4 | 0 |
| Vignette intensity / smoothness | `0.4 / 0.6` | 同左 | `0 / 0.5` |
| Vignette color | 黑色 | 黑色 | 黑色 |
| Chromatic aberration / Film grain | `0.002 / 0.03` | `0.002 / 0` | `0 / 0` |
| Bloom strength / radius | `0.06 / 0.005` | 同左 | `0.04 / 0.005` |
| SSAO | 开，radius `0.5`，intensity `1.5` | 同左 | 关 |
| SSSS | 开 | 开 | 开 |

原始参数以 [Portrait rig](../demo_apps/showcase/scenes/portrait/rig.rs) 的 `build_presets`、`skin_profile` 和 `apply_skin_material` 为准。

## 3. Myth Orrery：导入动画与三点照明

Orrery 的机械运动来自 GLB 中的 **Orrery_Cycle**，无需再编写旋转脚本。导入后启用这个 action 的 Enabled at startup，并保持循环播放。

创建三盏 Directional light，均朝向 `(0,2.6,0)`：

| 灯 | Position | XYZ Rotation（度） |
| --- | --- | --- |
| Key | `(5,9,6)` | `(-46.848,29.681,27.842)` |
| Fill | `(-6,4,3)` | `(-25.017,-61.112,-22.225)` |
| Rim | `(1,7,-6)` | `(-143.746,7.655,174.421)` |

只让 Key 投影：map size `2048`、cascade count `1`、max shadow distance `30`、normal bias `0.008`。环境使用 `myth_orrery/studio.hdr`，Ambient 为 `(0.018,0.018,0.018)`。

| 设置 | Cinematic | Studio | Daylight |
| --- | --- | --- | --- |
| Gradient top RGB | `(0.018,0.023,0.031)` | `(0.78,0.82,0.86)` | `(0.26,0.49,0.70)` |
| Gradient bottom RGB | `(0.006,0.009,0.014)` | `(0.48,0.55,0.63)` | `(0.84,0.81,0.69)` |
| IBL / Exposure | `0.6 / 0.95` | `1.05 / 1` | `1.3 / 0.95` |
| Key RGB / intensity | `(1,0.86,0.68) / 3` | `(1,0.96,0.89) / 2.5` | `(1,0.92,0.78) / 3.7` |
| Fill RGB / intensity | `(0.44,0.70,1) / 0.85` | `(0.82,0.90,1) / 1.3` | `(0.62,0.79,1) / 1.3` |
| Rim RGB / intensity | `(0.58,0.84,1) / 1.7` | `(1,1,1) / 1.2` | `(1,0.95,0.86) / 0.6` |

背景 Alpha 均为 1。Tone mapping 为 AgX / None，Contrast `1.05`，Saturation `1.02`；关闭暗角、色差、颗粒、LUT 和 SSSS。Bloom 开启，strength `0.006`、radius `0.005`、Karis average 开启。SSAO 开启，radius `0.22`、intensity `1.15`。

参数来源：[Orrery rig](../demo_apps/showcase/scenes/myth_orrery/rig.rs)。把 Cinematic、Studio 和 Daylight 分别保存为同一项目的多个场景即可。

## 4. Prism Folio：玻璃光学与材料对照

1. 导入 `prism_folio.glb`，选中此次导入的最外层根节点。
2. 在 Materials 中手工创建以下 Physical 材质，分别应用到 `Glass_Clear`、`Glass_Violet`、`Glass_Amber`；关闭三个玻璃网格的普通阴影。
3. 在材质 Inspector 中编辑 IOR、Transmission、Thickness、Attenuation、Roughness 和 Dispersion。静态对照可以直接切换网格的材质引用，或保存为不同场景。
4. 启用导入的 **Folio_Cycle** action。玻璃翻页来自普通动画。动态 **Prism Folio · Optical comparison** 是项目代码组件：项目注册并 Build 后可通过 SceneLogic 创建；已有演示实例可直接查看参数和引用。
5. 创建相机、三盏 Directional light 和 IBL，按下列参数完成场景。

所有玻璃的 Base color 为白色、Transmission 为 `1`。每种建立 `on` / `off` 两个变体；仅 Amber 的 on 变体有非零色散。

| 玻璃 | IOR | Roughness | Thickness | Attenuation distance | Attenuation color | Dispersion on / off |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| Clear | 1.52 | 0.030 | 0.45 | 4 | `(0.96,0.99,1)` | `0 / 0` |
| Violet | 1.48 | 0.240 | 0.50 | 1.3 | `(0.62,0.38,0.95)` | `0 / 0` |
| Amber | 1.65 | 0.025 | 0.85 | 2 | `(1,0.72,0.38)` | `2.5 / 0` |

项目已提供 Optical comparison 类型时，`clear / violet / amber` 引用三个网格；六个材质引用分别绑定 `clear_on/off`、`violet_on/off`、`amber_on/off`。这六个引用是普通材质资产，不是 shader 源文件。`demo_support` 保留按这些特定节点名生成组件的代码工厂，但普通 Add 菜单不提供该配方。

| 灯 | Position | XYZ Rotation（度） | Day RGB / intensity | Dusk RGB / intensity |
| --- | --- | --- | --- | --- |
| Key | `(-4,7,6)` | `(-45.474,-22.534,-21.286)` | `(1,0.95,0.85) / 2.5` | `(1,0.63,0.32) / 1.3` |
| Fill | `(6,4,4)` | `(-37.776,51.882,31.372)` | `(0.72,0.84,1) / 1.2` | `(0.34,0.50,1) / 0.35` |
| Rim | `(-1,6,-4)` | `(-128.108,-4.850,-173.847)` | `(1,0.95,0.87) / 2` | `(0.70,0.80,1) / 0.9` |

灯均朝向主相机 Target。只让 Key 投影：map size `2048`、cascade `1`、max distance `30`、normal bias `0.005`。

| 设置 | Day | Dusk |
| --- | --- | --- |
| Gradient top / bottom RGB | `(0.55,0.60,0.66)` / `(0.22,0.25,0.30)` | `(0.022,0.030,0.065)` / `(0.007,0.009,0.016)` |
| IBL / Exposure | `0.95 / 1` | `0.18 / 0.9` |

共用 Ambient `(0.015,0.015,0.015)`，AgX / None、Contrast `1.02`、Saturation `1`，SSAO radius `0.18`、intensity `0.9`；关闭 Bloom、SSSS、暗角、色差和颗粒。环境是 `prism_folio/studio.hdr`。

原始参数与光学变体：[Prism rig](../demo_apps/showcase/scenes/prism_folio/rig.rs)。不同导入实例使用独立的节点引用；是否共享材质由其资产绑定决定。

## 5. Lantern Court：普通灯具与代码时序

1. 导入 `lantern_court.glb`，选中导入根节点。
2. 静态灯光可使用普通 Add 菜单逐盏创建，按下表配置。`LampAnchor_00` 至 `LampAnchor_27` 是模型的灯具定位节点，`LampLens_00` 至 `LampLens_27` 是对应的发光网格。
3. 将每盏灯作为对应 Anchor 的子节点，局部位置为零，使模型或 Locator 移动时灯光跟随；Spot 的朝向见下文。静态场景可以为 Lens 绑定完全点亮的发光材质。
4. 原始动态效果需要 **Lantern Court · Lighting sequence** 代码组件及完整引用：28 盏灯、28 个 Lens、24 个发光等级材质。项目注册并 Build 后可以在通用 SceneLogic 表单创建和绑定；大量灯具及引用也可以直接由项目代码构造。`demo_support` 中保留专用批量工厂，不提供普通 Add 配方。
5. 已有 Lighting sequence 实例默认 Start time `6`，呈现稳定点亮状态。设为 `0` 可以从最早的导光过程开始；Loop the full sequence 开启后循环完整的 12 秒。其代码支持 `G` 重新开始导光、`L` 切换四盏 courtyard lamps。
6. 创建主相机、独立 Directional sun 和 HDR 环境。Night / Dawn 需要同时切换下表中的场景参数和行为的 **Night lamp levels**；只改行为不会改变环境、Sun 或背景。

以下是该示例的规格，来自共享 `fixture_light` 和 `animate_bound`，不是编辑器内置灯光模式：

| 索引 | 类型 | Range | 完全点亮时 Night intensity |
| --- | --- | ---: | ---: |
| 00–19 | Point | 1.65 | 1.65 |
| 20–21 | Point | 3.1 | 7 |
| 22 | Spot | 8.5 | 7 |
| 23 | Point | 3.1 | 6 |
| 24–27 | Point | 3.1 | 3.7 |

颜色均为 `(1,0.47,0.17)`。Spot 的源参数 angle `0.48`、penumbra `1`，朝向模型局部坐标 `(-0.7,1.4,0.6)`。Night 仅22、23号局部灯投影；Dawn intensity 为上述值的 `0.35` 倍，局部阴影关闭。局部阴影 map size `1024`、normal bias `0.006`、max distance `12`。行为运行时按这些原始曲线控制强度与投影；要手动独立调整它们，应先停用对应行为。

Diffuser 材质的 Base color 为 `(0.24,0.12,0.035,1)`、Roughness `0.4`、Emissive color `(1,0.47,0.12)`。第 `i` 个等级的 Emission strength 为 `i / 23 × 3.5`。Lens 不投普通阴影；若存在 `Architecture | Stage | blue-black seamless`，它只接收阴影。

Sun 位置 `(7,12,5)`、目标 `(0,2,0)`、Rotation `(-63.435,32.051,46.704)`；阴影 map size `2048`、cascade `1`、normal bias `0.006`、max distance `45`。

| 设置 | Night | Dawn |
| --- | --- | --- |
| Sun RGB / intensity / cast shadows | `(0.42,0.58,1) / 0.85 / 关` | `(1,0.76,0.53) / 2.3 / 开` |
| Gradient top / bottom RGB | `(0.029,0.041,0.065)` / `(0.008,0.012,0.022)` | `(0.38,0.40,0.45)` / `(0.12,0.16,0.22)` |
| IBL / Exposure | `0.17 / 1.3` | `0.65 / 1.05` |
| Bloom strength | 0.075 | 0.025 |

共用 `myth_orrery/studio.hdr`、Ambient `(0.005,0.005,0.005)`、AgX / None、Contrast `1.04`、Saturation `1.03`、Bloom radius `0.005`、SSAO radius `0.16` / intensity `0.8`；关闭 SSSS、暗角、色差和颗粒。

参数来源：[Lantern rig](../demo_apps/showcase/scenes/lantern_court/rig.rs)。普通灯光和材质参数可以手工编辑；引导曲线与快捷键仍由项目行为代码负责。

## 6. Memory Grove：独立 Gaussian 源与行为

1. 导入 `memory_grove.glb`。再通过 **File → Import 3D Gaussian...** 导入 `memory_grove/canopy.surfels`。这是第二个独立资产，不包含在 GLB 中。
2. `.surfels` 是具有 `MGROVE1` 文件头的专用叶片表面格式。编辑器使用原始解码器生成39,600个 surfel，转为无损 `.myth-gaussian`，不经 PLY 转换。若同格式文件改名为 `.bin`，必须使用 **Import Memory Grove surfels...** 显式选择格式；普通 `.bin` 不会被猜测为 Gaussian。
3. 导入同时创建一个 Gaussian 节点。Native lighting 自动使用 Max density plane；材质 Roughness `0.68`、Metalness `0`、Baked radiance `0`、Direct strength `1`、IBL strength `0.55`、Ambient strength `1`，Cast / Receive shadows 开启。源数据是已知线性反照率，因此不能当作已经烘焙光照的扫描照片。
4. 创建相机、Key、Rim 和环境，按下列参数配置。Gaussian 与模型均保持原始坐标，先完成同一构图再调整整体布局。
5. 若需原始动态效果，项目代码应注册 **Memory Grove / Canopy and light** 并 Build 导入类型目录，再到 SceneLogic 创建实例，Owner 为 Scene、阶段为 After animation。绑定下列引用，再 Add instance。普通项目默认目录不提供此演示类型；已有演示实例可通过通用表单编辑。

| 引用 | 绑定对象 |
| --- | --- |
| Model root | 此次导入的 `memory_grove.glb` 根节点 |
| Scene camera | 新建的场景相机 |
| Leaf canopy | 刚导入的 Gaussian 节点 |
| Key light | 下表中的 Key |
| Backdrop (never casts) | 模型内 `Stage` 网格，可选 |

| 灯 | Position | Target | XYZ Rotation（度） | RGB / intensity | 阴影 |
| --- | --- | --- | --- | --- | --- |
| Key | `(-3.920154,8,6.393934)` | `(-0.7,2.5,0)` | `(-40.702,-20.897,-17.057)` | `(1,0.88,0.70) / 2.8` | 开；2048、cascade 1、max distance 30、normal bias 0.012 |
| Rim | `(-4,6,-5)` | `(-0.45,2.45,0)` | `(-144.625,-30.067,-160.418)` | `(0.43,0.72,0.81) / 1.3` | 关 |

Key 的完整位置公式是 `(sin(-0.55) × 7.5, 8, cos(-0.55) × 7.5)`。环境为 `myth_orrery/studio.hdr`，IBL `0.38`，Ambient `(0.045,0.060,0.060)`；背景 Gradient top `(0.063,0.087,0.093,1)` / bottom `(0.013,0.025,0.028,1)`。AgX / None、Exposure `1.15`、Contrast `1.03`、Saturation `1`；SSAO radius `0.16`、intensity `0.7`；Bloom、SSSS 关闭。

- **Awaken**：Reveal on play 开启，Reveal duration `4`，Show points 关闭。
- **Formed**：Reveal on play 关闭，Show points 关闭。
- **Points**：Reveal on play 关闭，Show points 开启。
- Move key light 可选，Light loop duration 默认为 `12`。Shadow comparison 提供 natural / off / mesh_to_leaves / leaves_to_mesh。

行为启用时，原生材质、阴影、Reveal 等受该行为管理的字段会显示管理提示。编辑静态 Gaussian 时可先停用行为。初始导入展示完整叶片；行为参数的动态效果在 Play 中评估。

保存后，Native Gaussian 进入场景旁的 `<场景文件名>.assets` 目录。直接导入 `.myth-gaussian` 同样保留不可变数据快照；`.surfels` 先无损转换为该格式。删除原文件或临时导入缓存不会影响已保存场景加载；原路径仅作为导入溯源保留，Content Browser 悬停信息区分 Current source 和 Imported from。普通 PLY、MGS 则保留外部源引用，MGS 的关联资源必须和原流文件一起可用。

参考：[Grove rig](../demo_apps/showcase/scenes/memory_grove/rig.rs)、[Grove behavior](../demo_apps/showcase/src/editor_support/grove.rs)、[Scene IO 用户文档](zh/guide/scene-io.md)。

## 7. Lumen Tides：代码 GPU 光场与场景布置

1. 导入 `lumen_tides.glb`。
2. GPU 灯场由项目代码创建：构造发光几何、自定义材质、节点和行为，注册对应 codec，并在宿主中显式接入 Lumen 渲染适配器。可以参考共享 Lumen 实现及 `myth_editor::demo_support` 的代码工厂；普通 Add 和 Object 不提供 Lumen/Grid/Volume 创作入口。直接打开 File 演示模板可以查看效果，但不能作为此步骤已经由用户从零完成的证明。
3. 原始桌面代码参数为 Preset `Tide`、Count `2048`、Loop time `0`、Speed `1`、Pause motion 关闭、Local illumination 开启。Count `512` 是移动端档位。已有组件可通过通用 SceneLogic schema 查看和修改暴露的参数；新的生成逻辑和渲染行为仍由代码定义。
4. 在 Inspector 中修改已有光场节点的 Transform，可同时移动、旋转、缩放该实现的 GPU 灯与可见发光标记。若先移动了建筑，应对光场采用匹配的坐标变换。
5. 创建相机、Sun、HDR 和渲染设置，按下面配置。编辑器私有的 [`myth_editor_gpu_lights`](../demo_apps/editor/crates/gpu_lights/README.md) 提供 Grid/Volume 代码示例，不是编辑器的固定 GPU 模式或引擎 SDK；如何显式接入这类组件可参考 [GPU 代码宿主示例](../demo_apps/editor/examples/gpu_field_host.rs)。Lumen 的河流与拱顶编排使用自己的实现。

Sun 位置 `(5,13,8)`、目标 `(0,2,-3)`、Rotation `(-45,17.818,17.014)`。阴影开启，map size `2048`、cascade `1`、normal bias `0.008`、max distance `75`。

| 设置 | Tide | Afterglow |
| --- | --- | --- |
| GPU choreography Preset | Tide | Afterglow |
| IBL intensity | 0.08 | 0.13 |
| Sun RGB / intensity | `(0.43,0.57,1) / 0.35` | `(1,0.55,0.3) / 0.5` |

共用环境 `myth_orrery/studio.hdr`，Ambient `(0.003,0.003,0.003)`；Gradient top `(0.012,0.021,0.035,1)` / bottom `(0.003,0.006,0.012,1)`；AgX / None、Exposure `1.08`、Contrast `1.04`、Saturation `1.04`。Bloom 开启，strength `0.025`、radius `0.005`；SSAO radius `0.26`、intensity `0.65`；SSSS、暗角、色差和颗粒关闭。

主镜头的固定构图使用 Near 约 `4.30125`、Lighting far 约 `40.109975`，由 [Lumen rig](../demo_apps/showcase/scenes/lumen_tides/rig.rs) 的 `fit_depth_range` 对场景包围盒计算。在相机 Object Inspector 中设置 **Near**，勾选 **Finite lighting depth range**，再输入 **Lighting far**。这个远距离控制聚类灯光深度范围和方向光阴影的最大覆盖；透视几何及 Gaussian 仍使用无限远裁剪，不会被该值直接截断。

原 Showcase 会随交互镜头重新拟合该范围；通用 Orbit 当前不会执行这个特定场景函数。自由浏览时可使用 Near `0.5` / Lighting far `75`，避免靠近建筑时受到固定 Near 截面裁切；此时聚类深度划分与原始拟合方式不同。取消 Finite lighting depth range 使用引擎自动照明深度范围，这也不是 Lumen 的专用包围盒拟合。

“Local lights off”保留发光几何体并关闭 Local illumination；“Bloom off”只关闭场景 Bloom。可以将四种状态保存为同一工程的不同场景。

## 8. 验收范围与仍需补齐的能力

通用编辑能力与代码组件兼容需要分别验证：

- 关闭再打开项目时，原始资源条目、Collection、材质名称和场景节点仍在；再次 Place 源模型时不会串用另一个实例的动画或骨骼。
- 常规 Add 和 Object 不包含固定 GPU 模式或特定 Showcase 配方；普通新项目不隐式依赖演示代码。项目 Build 导入的行为类型仍可以创建。
- 已有演示和旧 GPU 组件通过兼容层读取、编辑参数、保存和预览；独立宿主必须显式提供所需 codec 和渲染适配器。场景主相机装有 Orbit 时可以导航。
- Grove 保存后的 Native Gaussian 由场景 sidecar 提供；Lumen 代码实现的光源与标记位置相符。代码组件的画面对照不能替代编辑器 UI 制作能力的验证。

资源回归入口包括 [`gaussian_import`](../demo_apps/editor/tests/gaussian_import.rs) 和 [`content_library`](../demo_apps/editor/tests/content_library.rs)。[`showcase_authoring`](../demo_apps/editor/tests/showcase_authoring.rs) 验证的是演示支持中的代码工厂；它从空文档构造对象，但不再代表普通 UI 有这些专用入口。本轮具体测试结果以对应构建日志为准。

### 此前验证：2026-09-15 的扩展边界（目录整理前）

以下记录对应编辑器按职责拆分目录、GPU 示例迁入私有 crate 之前的版本。记录中的旧包名 `myth_gpu_lights` 现为 [`myth_editor_gpu_lights`](../demo_apps/editor/crates/gpu_lights/README.md)，场景 type ID 与载荷未变。这些结果不代表目录调整后的编译和运行已验证；当前代码归属与 Rust 路径见[编辑器架构](../demo_apps/editor/ARCHITECTURE.md)。

Windows / MSVC 上，编辑器与预览宿主的 168 项单元测试通过；23 项集成测试通过，覆盖真实 egui 菜单、通用行为表单、项目目录优先级、旧 GPU 场景保存重载、代码工厂及演示工程。默认创建列表仅含标准行为，打开旧组件不扩大该列表；项目显式提供的类型仍可创建。普通项目模板在没有 Showcase SDK 目录的情况下也能生成，其实际源码在测试中参与编译。

Release 的代码灯场验收通过 24 项实际 GPU 图像比较，使用当时的 `PreviewAdapter` 检查保存重开、运动、可见性、变换以及 Lumen / Grid 交接和离场恢复；预期相同的画面逐像素一致。`myth_editor`、`myth_preview`、`myth_gpu_lights`（旧包名）的所有 targets 通过严格 Clippy，Release 编辑器和显式 GPU 宿主示例构建成功。

新普通项目完成独立 Cargo 构建，导出 4 个标准行为加项目 Spinner；显式 GPU 示例宿主导出同样的标准行为加 GPU 组件，均不含 Showcase 类型。普通项目 Spinner、代码宿主 Grid / Volume 分别通过 120 帧模拟、窗口渲染和暂停 / 单步 / 继续 / 停止控制验证。

### 历史验证：2026-09-14 的专用制作工具阶段

以下为当时 Windows / MSVC 上的验证记录，保留用于追踪回归。**它们不是本轮场景无关编辑器边界的最新验收**：当时存在的 GPU/Prism/Lantern 专用菜单和 GPU 面板现已移除，普通宿主也不再自动包含下表中的演示及 GPU 类型。

| 验证对象 | 结果 |
| --- | --- |
| Gaussian 导入 | 8 项通过，包含 PLY、MGS、原生 Gaussian、Grove 转换及保存后脱离原生源文件 |
| 内容库 | 10 项通过，包含重复放置真实动画/蒙皮 GLB、逻辑集合、Save As、路径修复、工程搬迁和 Recovery |
| Prism / Lantern 对象组件 | 4 项通过，直接导入原始模型后添加组件，检查独立引用、Undo 和保存重开 |
| 真实 egui 与窗口输入 | 6 项界面测试及 8 项输入测试通过，包含密集资源面板尺寸、灯场草稿、镜头光照范围、黑边、DPI、离窗与失焦 |
| Orbit | 标准行为 9 项、原控制器限制 5 项通过；17 个演示场景的相机交互与状态恢复通过 |
| GPU 灯场 | 3 项制作流程测试通过；Debug、Release 各 24 项实际 GPU 图像比较通过，覆盖参数、变换、可见性、保存重开、切换生成器和离场恢复 |
| 新建普通项目宿主 | 实际 Cargo 构建成功，目录包含 10 个行为类型；项目 Spinner、Grid、Volume、Prism、Grove、Lumen 均通过 120 帧模拟和窗口渲染，暂停/单步/继续/停止均有确认 |

该历史版本的资源恢复、重新导入、项目场景管理及 Showcase 回归通过，`myth_scene_io`、`myth_gpu_lights`（旧包名）、`myth_preview`、`showcase` 和 `myth_editor` 的所有 targets 通过严格 Clippy。其 GPU 回归程序保留为代码组件验证，可运行：

```sh
cargo run -p myth_editor --example gpu_field_authoring -j 1
cargo run -p myth_editor --release --example gpu_field_authoring -j 1
```

该程序通过代码从普通 Box 接收体、相机和灯场构造测试场景，不加载 Showcase 模型或 HDR；输出位于 `target/gpu-field-authoring`。历史运行中，保存重开、停止照明与生成器往返的预期相同画面逐像素一致。这证明对应代码路径的渲染行为，不证明存在通用 GPU 可视化创作工具。

### 当前制作边界

仍需明确区分以下边界：

1. **源模型实例与完整 Prefab 系统不同。** 当前已有可复用源条目和独立实例；尚未提供 Prefab 变体、覆盖继承、嵌套及更新传播。
2. **GPU 内容暂由代码制作。** 编辑器不提供固定布局菜单或任意 GPU 行为的可视化创作。当前兼容的 Grid/Volume/Lumen 实现仍受单个 GPU producer 的限制，不生成逐灯阴影；它们可与普通 CPU 灯光共存。这是这些代码实现的边界，不是编辑器组件类型体系。
3. **Showcase 的所有快捷键和前端控件尚未变成通用输入事件图。** Orbit、导入动画、已登记行为和场景配置可以组合；原 Viewer 的数字键切换整套灯光、Prism 的 D/V/F、Grove 的 A/P 等仍不能仅靠通用可视化事件映射完整重建。需要这种运行时交互时，应编写项目 Rust 行为并启动独立 Preview。Lantern 行为已包含 G/L，不代表其他 Viewer 快捷键自动存在。独立预览窗口目前仍可在镜头黑边区域触发鼠标导航，操作速度也按窗口尺寸计算；后续应统一为编辑器视口已经使用的镜头画面输入范围。
4. **相机镜头切换与场景资源预设不是同一件事。** 可以创建多个相机与多个场景；通用运行时快捷键调度、相机过渡和按场景包围盒自动拟合裁剪范围仍需继续抽象。
5. **资源库不等于打包导出。** GLB、图片、HDR、PLY、MGS 默认仍引用外部文件；本地生成的原生资源在 Save 时落 sidecar。移动项目时必须携带所有外部依赖，必要时手工归档并修复引用；编辑器当前没有一键项目打包入口。

后续使用 Showcase 检查通用资源、属性、引用和持久化能力；需要代码的组件保持显式代码路径，不以更多专用按钮或新的复杂系统替代这个边界。
