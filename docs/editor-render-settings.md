# 编辑器灯光、环境与渲染设置

本文描述编辑器中的渲染参数及其归属。作者场景继续通过 Scene IO 保存、撤销和同步；导航相机与宿主渲染偏好存于项目配置。外部 LUT 来源随场景文件保存。

## 为什么关掉方向光后仍然有照明

编辑器初始场景为便于观察模型，设置了 `environment.ambient = [0.2, 0.22, 0.28]`。这是场景的恒定环境补光，不是无法删除的隐藏灯光节点；引擎空场景的 Ambient 默认为零。

**Ambient light → Clear ambient** 将它设为黑色，Undo 可以恢复。关闭方向光只移除该光源贡献；Ambient、IBL、发光材质与材质自带的光照贴图仍可能影响画面。IBL intensity 只控制 IBL，不能用它关闭 Ambient。

## 参数归属

| 所属位置 | 当前参数 | 保存位置 |
| --- | --- | --- |
| 场景环境 | Ambient、IBL 资源/强度/旋转/烘焙尺寸、背景与天空 | `SceneSettingsDocument` |
| 灯光对象 | 类型、颜色、强度、范围/锥角/面积、阴影参数 | `NodeDocument.light` |
| 相机对象 | 投影、取景、裁剪、AA 模式与对应参数 | `NodeDocument.camera` |
| 场景后处理 | Exposure、Tone Mapping、颜色调整、Bloom、SSAO、SSGI、SSR、SSSS | `SceneSettingsDocument` |
| 编辑器相机 | 继承场景 AA 或独立覆盖、导航 FOV/近裁剪面 | `.myth-editor/project.json`，不进入场景 |
| 渲染器/项目策略 | 各向异性过滤已可设置；RenderPath、VSync、Clustered 与 GPU-driven 策略仍由宿主配置 | 过滤存于项目配置，其余 `RendererSettings` 持久化待实现 |
| 启动设备配置 | Backend、GPU 选择、设备能力、深度格式 | `RendererInitConfig`；变更需要重建 GPU 上下文 |

场景后处理目前对所有相机使用同一组设置。界面不会把 Exposure 等现有场景参数伪装成某台相机的独立设置。

## Ambient、IBL 与 Background

三者分别控制恒定补光、基于环境图像的照明和相机看到的背景。

- **Ambient light**：颜色可清空；HDR 数值区可以输入大于 1 的分量。
- **IBL**：明确显示当前实际来源。`Disable IBL` 将强度设为零，保留贴图引用；再次设置正强度恢复照明。`Clear stored IBL map` 只移除已存贴图引用。
- **Background**：支持纯色、渐变、纹理与程序化天空。普通背景贴图不会自动成为 IBL。

颜色选择器使用独立草稿，点击 **Apply color** 后才修改作者值，**Cancel** 或点击外部可放弃。打开选择器、展开面板或选择器内部的 HSV 规整都不会改变已有 HDR 颜色；色板选择范围为 0..1，Ambient 的 HDR 数值区可保留和编辑更高分量。

当前渲染器有一个必须明确的限制：**程序化天空同时生成 IBL，并且优先于存储的 IBL 贴图。** 在这个模式下，清除贴图并不会关闭天空的 IBL；要关闭照明，应将 IBL intensity 设为零。界面会显示存储贴图处于未使用状态，禁止产生无效操作的单独导入按钮。

HDR/EXR 的导入提供三个明确的应用范围：

| 操作 | 改动 |
| --- | --- |
| Import HDR for IBL | 替换 IBL 贴图，保留背景 |
| Import HDR for background only | 替换背景纹理，保留纹理 IBL |
| Import HDR for IBL + background | 同时替换 IBL 与背景；原程序天空会被 HDR 背景替换 |

若当前使用程序天空，前两个范围都不可用：它们无法独立保留当前背景/天空照明。应选择同时应用，或先主动切换背景类型。导入保留已有 Ambient、IBL 强度、旋转和背景亮度，强度为零时需要主动调高。

背景纹理的 Cube/Panorama/Screen backdrop 选择受纹理维度约束。IBL 资源列表接受 2D 和 Cube 纹理；颜色 LUT 接受原生 3D 纹理以及外部 `.cube/.bin` LUT，不接受普通 PNG/HDR。新增 LUT 需先完成加载和格式校验才应用；Scene IO v5 保存来源路径，另存为调整引用，不重写原文件。

程序天空提供太阳/月亮方向与强度、星空强度与旋转、月面/星空纹理，以及主要大气散射参数。方向修改后会单位化，零向量被拒绝；未修改时不会调整已有值。未暴露的行星尺寸和其他字段会原样保留。Play 中的 Day/Night SceneLogic 可以继续更新它所控制的天空参数。

## 灯光和阴影

灯光类型为 Directional、Point、Spot 和 Rectangle。类型切换只替换该类型需要的形状参数，保留颜色、强度、标志和阴影配置。被 SceneLogic 引用的灯光仍须满足该逻辑的类型约束。

阴影提供分辨率、Depth Bias、Normal Bias、PCF/PCSS。方向光另外提供 CSM 数量、分割系数和最大距离；PCSS 另外提供光源半径/角半径、Blocker/Filter 采样数和最大过滤半径。

矩形光源位于局部 XY 平面、朝向局部 -Z，其大小还受节点变换影响。矩形阴影目前采用中心投影近似，不能当作完整面积光源可见性积分。

关闭 Cast shadows 会保留配置；没有配置时，首次开启会创建对应默认配置。UI 不会因为展开 Inspector 而把历史文件里的值钳制到推荐范围。

## 相机 AA 与后处理

编辑器自由相机采用“默认继承 AA，可独立覆盖”的策略。其姿态、FOV、近裁剪面独立于作者镜头，继承对象是场景的活动相机；没有活动相机时使用本地覆盖值。通过 Render 中的 Editor camera 设置，用户可复制当前场景 AA 再修改，也可恢复继承。编辑器相机同样保持连续 TAA 历史，切换配置、跳转视角和改变布局时产生 Camera Cut。精确构图、正交投影和镜头动画仍通过场景相机预览。

这组偏好以及项目各向异性过滤只修改项目配置，旧项目文件自动补默认值；不进入场景 Save/Undo。各向异性过滤默认 4x，对齐桌面 Portrait/Orrery。场景曝光、环境及后处理在自由视图和场景镜头下共享，尚无每相机后处理覆盖。

AA 已经属于相机，包含 None、FXAA、MSAA、MSAA + FXAA、TAA、TAA + FXAA。切换相邻组合模式时保留仍然适用的参数，例如 MSAA 与 MSAA + FXAA 之间的采样数。编辑器 MSAA 控件目前只提供 1x 和 4x：这两个采样数属于当前 HDR、材质颜色和深度附件格式的基础支持范围。文档中已有的其他采样数在查看时保留并显示说明，不会静默改写。

相机请求与渲染路径的实际能力需区分。Basic Forward 支持硬件 MSAA；FXAA、TAA 和场景后处理需要 High Fidelity。2x、8x、16x 等采样数不能只凭 IO 能保存就提供为可用选项；后续须为每个实际附件格式检查设备支持，并在渲染前明确处理不支持的请求。当前 MSAA 大于 1 采样时，该视图的 SSGI/SSR 不生效；SSAO 仍可使用。

编辑器场景镜头预览已使用独立缓存相机，逐帧推进 TAA 抖动与历史，将视口内的抖动换算到整个渲染目标的 NDC。镜头配置、视口尺寸或镜头目标变化时重新建立预览相机并请求 Camera Cut，作者相机参数不被修改。主动跳转动画时间、切换播放动作或应用作者修改也会丢弃旧时间点的历史，正常连续播放保留历史。

场景后处理提供：

- Tone Mapping、Exposure multiplier、Gamma compensation、Contrast、Saturation、3D LUT、暗角、色差与颗粒。
- Bloom 开关、强度、半径、Mip 层数与 Karis averaging。
- SSAO 开关、强度、半径、Bias 和采样数；主动修改采样数会重新生成有效采样核，未使用的自定义数据保持。
- SSGI/SSR 开关、质量预设和主要追踪/时域过滤参数。选择预设会主动应用该预设全部参数，保留开关状态；手动调整把质量标为 Custom。仅打开面板不重置自定义参数。
- SSSS 场景开关；相应材质仍需配置 SSS profile 和材质功能。SSR 同样要求材质启用对应功能。

SSS 注册表在编辑器中以 profile 资产呈现：Materials 面板管理创建、复制、显示名、散射参数与材质绑定。场景文件保存稳定 ID，加载时向运行时注册表分配槽位，即使注册表已有其他 profile 也不依赖固定索引。被任何材质引用的 profile（包括功能暂时关闭时）不可删除，参数编辑沿用 Apply/Revert 与全局未应用草稿保护。Portrait 的皮肤预设直接复用 showcase 的定义。

## 保存与撤销

作者参数修改支持 Undo/Redo，保存后重新打开保留原值。仅打开面板不会改写 HDR 颜色、历史范围外的阴影数值、自定义采样核或未暴露字段。

新增 HDR 资源需先完成加载与校验才应用；不兼容的程序天空导入范围会在改动前拒绝，并保留当前场景。
