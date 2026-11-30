# 场景保存与加载

Myth 的 `myth_scene_io` 提供应用和 Myth Editor 共用的场景文档层。它处理 CPU 侧数据，可以独立于窗口、渲染器和 GPU 使用。总入口 crate 启用 `scene-io` 后，通过 `myth::scene_io` 访问。启用持久化后，`gltf`、`3dgs`、`terrain`、`http`、`debug_view` 会将各自能力转发给该 crate。

第一次使用时，先阅读[场景保存与资源管理指南](/zh/guide/scene-io)，了解源文件引用、从空场景开始、另存为和资源打包的区别。本页说明文档结构、运行时绑定、校验及扩展契约。

## 编辑文档与运行时

`SceneDocument` 保存 `format: "myth-scene"`、`version: 12`、带类型的资源表、节点、有序根节点和子节点、活动相机 ID，以及场景设置、世界原点、动画、行为和 world-marker。节点与资源使用文档范围内的字符串 ID；运行时句柄、临时组件 UUID 和派生渲染数据在加载时重新建立，地形实例的持久 UUID 则按作者数据保留。受支持的读取器将第一至十一版文件升级到第十二版，保留原有 ID 和作者参数。第三版引入原生几何/图片，第四版新增原生动画样本，第五版新增外部 LUT，第六版新增显式行为身份和执行设置，第七版新增常驻原生 Gaussian，第八版新增引用既有动作的动画序列，第九版新增地形来源引用及作者实例，第十版新增 `world_origin`，第十一版新增地形 `content_bindings` 的原型几何与材质引用，第十二版新增精确局部仿射覆盖和动作播放设置。

```text
SceneDocument + 外部源资源
            │ 校验、解析资源
            ▼
     独立的 LoadedScene
     scene + assets + bindings
            │ 编辑后 snapshot
            ▼
      SceneDocument JSON
```

`instantiate(asset_base).await` 返回新的 `LoadedScene`，由调用方在成功后决定是否替换当前场景。应一起保留其场景、资源服务器和绑定信息：句柄属于对应的资源存储，绑定信息记录后续保存所需的资源来源。

`snapshot()` 捕获当前受支持的编辑结果，保留已有节点 ID，并为新建的普通节点分配 ID。它不执行文件写入：新登记或修改后的原始几何/图片数据需要先通过 `save_to_file` 落盘，随后才能生成纯文档快照。文档与运行时不会持续自动同步，需要保存或检查编辑结果时再生成快照。

## 最小保存与重载示例

使用总入口 crate 时启用 `scene-io`，并添加启用 `macros`、`rt-multi-thread` 的 Tokio。原生外部资源加载需要 Tokio 运行时，仅使用通用异步执行器不足以驱动这些加载器。

```rust
use std::path::Path;
use myth::{math::Vec3, scene::{Camera, Light}, scene_io::*};

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert("geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }));
    document.assets.insert("material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1)));

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("geometry", "material"));
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 0.0, 5.0];
    camera.camera = Some(CameraDocument::from_runtime(
        &Camera::new_perspective(60.0, 16.0 / 9.0, 0.1))?);
    let mut sun = NodeDocument::new("sun");
    sun.light = Some(LightDocument::from_runtime(
        &Light::new_directional(Vec3::ONE, 3.0))?);
    document.nodes = vec![object, camera, sun];
    document.roots = vec!["box".into(), "camera".into(), "sun".into()];
    document.active_camera = Some("camera".into());

    let mut loaded = document.instantiate(Path::new(".")).await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    let expected = loaded.snapshot()?;
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert_eq!(reopened.snapshot()?, expected);
    Ok(())
}
```

重载会建立全新的场景和资源存储。比较的是作者保存的内容，不依赖句柄分配顺序，也不涉及 GPU 渲染。

## 内容范围

| 内容 | 保存的数据 |
| --- | --- |
| 层级与 Mesh | 局部 TRS、名称、可见性、根节点和子节点顺序、共享几何/材质引用、渲染顺序和阴影标志 |
| 相机与灯光 | 投影、完整抗锯齿参数、可选调试视图；四种灯光及阴影设置 |
| 环境与效果 | IBL 来源及配置、纯色/渐变/纹理/程序化天空、色调映射和 LUT、Bloom、SSAO、SSGI、SSR 及 SSSS 开关 |
| 几何与材质 | Box/Sphere/Plane 生成参数、glTF 几何定位信息、原生 CPU 几何文件；Unlit/Phong/Physical 参数、纹理槽、UV 变换及导入材质覆盖 |
| 纹理 | 图片/HDR 来源、棋盘纹理、glTF 纹理子资源；原生 CPU 图片、共享 Image 身份和独立的完整纹理配置 |
| Gaussian（`3dgs`） | PLY/MGS 来源、实例显现参数、裁剪范围、LOD 约束、原生表面/材质及投射阴影设置 |
| 地形（`terrain`） | root URI 与预期修订、持久实例 UUID、整数 tile 锚点和 f64 米制偏移、材质槽绑定及阴影标志 |
| 动画与变形 | 原生动画曲线、稳定节点绑定、启动设置、默认姿态、有序骨骼、逆绑定矩阵、蒙皮模式和 Morph 默认权重 |
| 注册表与自定义材质 | 具有逻辑 ID 的 SSS profile、材质 SSS 引用和 SSR 标记；已注册自定义材质的版本、参数及着色器契约 |
| SceneLogic | 已注册行为的类型、版本、参数、可选状态及节点/资源引用，保留执行顺序 |
| World-marker | 有序批次与标记、图集引用、位置/尺寸/UV/颜色/优先级、遮挡策略、显隐及去重叠参数 |

旋转使用单位 XYZW 四元数，未特别注明的角度使用弧度。相机 `far: null` 表示透视相机的无限远平面；其他作者浮点数据要求为有限值。资源引用会检查目标是否存在且类型正确。

内置材质的参数修改可以直接捕获，包括关闭自动纹理同步时显式设置的 UV 矩阵覆盖。通过 `LoadedScene::register_geometry`、`register_texture`、`register_material` 登记新建资源；纹理入口自动包含 Image 依赖。已有来源的几何/图片/纹理发生修改时，文件保存将其转为原生资源副本，保留源文件。未登记句柄、不支持的 CPU 布局和 GPU-only 数据仍然报错。

需要自行构建绑定时，可通过 `resolve_assets` 获得包含资源来源和版本记录的 `ResolvedAssets`，再配合 `SceneBindings` 使用。对应的 `SceneBindings::register_*` 方法额外接收 `&AssetServer`。`capture_scene` 保持纯文档捕获语义；原生资源落盘使用 `save_scene_to_file(scene, assets, bindings, asset_base, path)`。

## 地形引用

总入口 crate 同时启用 `terrain` 与 `scene-io`，或直接启用 `myth_scene_io/terrain`。`AssetDocument::Terrain(TerrainSourceDocument { uri, expected_revision })` 引用地形 root 及其不可变修订 UUID。`NodeDocument.terrain` 中的 `TerrainDocument` 保存来源资源 ID、持久 `instance_id`、`anchor_tile`、`anchor_offset_m`、材质槽绑定及阴影标志。tile 锚点序列化为规范十进制字符串，完整保留 i64；米制偏移使用 f64。这些作者锚点独立于流式管理器的运行时渲染原点。

材质绑定将 root 图层声明的槽名映射到已有材质 `AssetId`，绑定键必须与 root 声明的槽集合完全一致。加载读取并校验 root 元数据、检查预期修订，再恢复组件与材质句柄；不会读取地形页容器或自动创建流式管理器。实例 UUID 在场景内必须唯一。当前地形适配器仅支持平移，文档校验会拒绝地形节点及祖先上的旋转或缩放。

已经由 `AssetServer` 加载的运行时地形，可通过 `LoadedScene::register_terrain` 或 `SceneBindings::register_terrain` 登记其真实来源 URI 与修订。替换 root 资源分配后，原绑定的捕获会报错，需要显式登记新的来源引用；保存不会静默改绑到变化后的元数据。另存为调整 root URI，root 与页容器继续作为外部依赖，不复制或改写。

`Scene::mark_terrain_generated_node` 将生成的子树标记为不参与捕获。其节点、后代及 Mesh 附件不会获得持久节点 ID，也不会进入保存后的层级；流式管理器不会将生成 Geometry 登记为作者资源。页 payload、驻留状态和在途请求留在运行时。未启用 `terrain` 编解码功能的构建，会明确拒绝地形文档，以及因依赖特性合并而出现的运行时地形组件。

## 世界原点与迁移后的保存

v10 的 `world_origin` 保存整数 `base_cells`、共同网格间距 `cell_size_m` 和垂直原点 `height_m`，不保存运行时 epoch。局部节点位置与该原点共同确定全局位置；捕获已经迁移的 Scene 后重新加载，仍使用同一个全局坐标系。正式地形路径的生成网格、LOD cut、碰撞 pins、上传队列和 GPU 缓存均不进入文档。

缺省 `world_origin` 表示隐式零原点。加载时从实际节点引用的地形 roots 推导共同间距；没有地形时使用 `[1, 1]`。因此合法 v9 非 1m 地形可升级后继续加载。多个被引用地形的间距不一致会明确失败。显式 JSON 对象，以及 `WorldOriginDocument::new` / `From<WorldOrigin>`，均指定必须严格匹配的间距；即使显式指定零原点和 `[1, 1]`，也不会被非 1m 地形静默覆盖。仅隐式且未修改的零原点可在序列化时省略；运行时 capture 总是写出显式原点，固定已解析的间距。

内联与磁盘描述读取入口遵循同一规则；v1–v9 文件不能携带 `world_origin` 字段。运行时迁移事务的参与者与限制见[地形运行时](../guide/terrain-runtime.md)，对应证据见 [P3–P5 验证记录](terrain-p3-p5-validation.md)。

## 原生资源与 crate 边界

`myth_assets::native_geometry` 和 `myth_assets::native_image` 提供独立于场景格式的 CPU 编解码器。`.myth-geometry` 保存几何属性与缓冲区布局、共享关系、索引、实例属性、拓扑、绘制范围、边界和 Morph 数据；`.myth-image` 保存像素、尺寸、格式和动态模式。两种资源文件均有独立版本和大小校验，单文件上限为 512 MiB。

`myth_scene_io` 负责逻辑资源 ID、URI、场景引用和文件保存事务。`GeometryDocument::Native` 包含几何 URI 和 `geometry_id`；`TextureDocument::Native` 包含图片 URI、`image_id`、`texture_id` 和 `NativeTextureSettings`。图片身份独立于 Texture 身份，因此不同色彩空间、采样器和视图可以共享同一 Image；内容相同的独立 Image 也不会仅因文件去重而合并身份。缓冲共享在单个几何文件内保留，不同几何资源之间的底层缓冲别名目前不做全局恢复。

原生图片当前支持 RGBA8、RGBA16 浮点、R8，以及紧密排列的基础层 CPU 像素。尺寸、数组/3D 布局和纹理视图需匹配。动态图片保存当前像素并以动态模式恢复，不包含生产后续帧的应用逻辑。mip 数量和生成设置是分配/生成意图，手工 mip 链、带行填充的布局和自动 GPU readback 不属于本版本。

## 动画样本存储

内存作者文档始终完整：`AnimationClipDocument.tracks` 拥有全部时间、数值数组，`snapshot()`、`to_json()`、`from_json()` 不访问样本文件。磁盘存储使用独立的 `SceneFileDocument` 表示。原生片段保留名称、时长、事件及有序轨道描述（`property`、`interpolation`、`source_path`），另以 `samples` 引用记录 `uri`、`sha256`、`byte_length`。播放器/动作参数和节点 ID 绑定继续写入场景 JSON。

`SceneFileDocument::from_json` / `read_from_file` 只解析有大小限制的描述，不读取样本。`animation_sources()` 为依赖和恢复工具提供引用；这些引用不属于 `SceneDocument.assets`。`hydrate(base)` 校验并读取本地文件，返回已有的完整作者类型；`hydrate_async(base)` 使用配置好的资源读取器，启用 HTTP 功能后也支持 HTTP 来源。`SceneDocument::read_from_file` 自动读取本地样本，`load_from_file` 则在实例化运行时之前异步读取。涉及校验和或恢复验证时，应解析已经验证的 JSON 字节，再对同一个描述执行 hydration，避免重新读取另一份 JSON。

`myth_assets::native_animation` 提供独立的 `.myth-animation` 编解码器，不依赖 Scene IO 或编辑器类型。资源格式第一版使用八字节 `MYTHANIM` 标记、小端序版本、轨道数量和完整文件长度组成 24 字节文件头，随后是每项 40 字节的轨道表及连续原始 f32 数组。轨道表记录数值类型、分量宽度、关键帧/数值行数量及偏移。时间与数值共同外置，逐位保留浮点数据及有符号零；TRS、Quaternion、Morph、CubicSpline 切线与数值行不做量化或简化。解码后由 Scene IO 检查目标属性、插值及四元数值约束。

二进制解码器在分配前检查完整长度、连续且不重叠的范围、整数溢出和样本形状。单文件与单片段样本解码分配分别限制为 512 MiB；场景累计动画数据/解码分配限制为 1 GiB，计入重复片段和 Morph 行向量开销。JSON 描述的 64 MiB 限制独立保留。这些预算约束输入处理，并不表示动画已支持按需读取或无限大小。

文档及运行时场景的标准文件保存均默认使用原生样本。每个非空片段写入 `<完整场景文件名>.assets/<sha256>.myth-animation`，相同样本去重而不合并片段 ID。只改名称等元数据不会改写数值文件，空片段无需额外文件。`save_to_file_with_options(path, &SceneSaveOptions { animation_storage: AnimationStorage::Inline })` 可以显式请求内联文件。纯 `to_json()` 仍导出内联作者数据；含未解析原生引用的磁盘 JSON 应使用磁盘描述 API，不能直接交给 `SceneDocument::from_json`。

`owned.rs` 将动画、几何、图片放入同一保存事务。另存为在新 JSON 旁重新物化样本文件。内存撤销历史已经拥有样本，但已保存场景和恢复快照的依赖需要保留、验证对应文件。这一过程不会改写外部 GLB。

## 导入 glTF 与 Gaussian

启用 `gltf` 后，可以把模型放到指定的文档根节点下：

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
```

该接口导入 Myth Prefab 加载器所表达的层级、骨骼、蒙皮、Morph 和动画，保留几何/材质共享，并通过原始文件定位内嵌纹理。动画曲线转为原生文档数据，目标绑定到持久化节点 ID，重命名节点不会重新按名称猜测绑定。它不保证无损保存所有 glTF 扩展。几何和纹理的 `node_index` 仍与外部源文件及导入器相关；自动重新导入、源内容版本迁移及跨源文件修改的稳定子资源标识尚未实现。

启用 `3dgs` 后，在资源表登记 `GaussianSourceDocument::Ply { uri }` 或 `::Mgs { uri }`，并让节点的 `GaussianDocument` 引用对应的逻辑 ID。`GaussianDocument::from_runtime(&instance, asset_id)` 可以捕获已配置实例的作者参数，加载时再解析新的资源句柄。

MGS 加载会等待必要的常驻/启动内容就绪，其他页面仍按引擎流式机制加载。保存的是当前显现参数，不包含负责推进动画的时钟或回调，也不固定当时的页面驻留状态。

仓库示例支持可选的 glTF 和 PLY 输入：

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## 文件保存与另存为

`SceneDocument::from_json` / `to_json` 校验完整内联文档，不执行文件 I/O。`SceneFileDocument` 只解析磁盘描述；原生 `SceneDocument::read_from_file` 还会读取动画样本，但不加载几何/图片。原生异步 `load_from_file` 进一步建立新的场景和资源服务器。

`SceneDocument::save_to_file` 写入原生动画及 JSON，其他资源相对路径仍以目标文件目录为基准，不导出运行时几何/图片。`LoadedScene::save_to_file` 还将新建、修改后及已有原生资源编码到 `<完整场景文件名>.assets/`，捕获场景并为另存为调整路径；也可以单独调用 `rebase_assets(old_base, new_base)` 调整完整作者文档中的资源引用。

原生文件读写限制 JSON 大小为 64 MiB。保存先完成编码与校验，再写入以 SHA-256 内容哈希命名的资源文件，最后使用同目录临时文件原子替换 JSON，成功后提交新绑定。资源复用不会改变逻辑身份；冲突或损坏的内容文件不会被覆盖。失败保留旧场景和绑定，但可能留下已写入的未引用资源。旧版本资源和失败后遗留文件不自动回收。

目标目录需要预先存在，旁边的资源目录按需创建。另存为尽可能保留相对路径，跨磁盘使用绝对路径，HTTP URL 保持原样。已有原生资源也物化到新目录；未修改的外部源文件不复制。

外部源资源仍然是外部文件。原生资源持久化不等于项目资源打包，也不保证只移动 JSON 就能迁移整个场景。纯原生资源场景需要同时保留旁边的资源目录；混合场景还需要收集外部依赖。

## 明确的边界与验收

未知版本或字段、非法层级、丢失或类型错误的引用都会报错。兼容入口将支持的 v1–v11 文件升级至 v12。两种读取器都会在升级前检查字段的最低版本，例如地形来源与实例需要 v9，显式世界原点需要 v10，地形内容绑定需要 v11，精确局部仿射覆盖与动作播放设置需要 v12。地形使用 owner 节点及祖先的作者平移，这些节点的仿射覆盖必须与作者平移一致。

自定义材质和行为的代码由应用提供，文件保存可恢复的数据。未注册的 Rust 材质类型、任意闭包及未知编解码器版本会明确报错。渲染器设备配置、GUI 布局、选择状态和撤销历史不属于本格式。

GPU 分配、世界矩阵等派生数据、预处理环境贴图、脏标记和变更日志、时域历史、帧计数、流式驻留和编辑辅助图形批次属于临时状态，不写入文档。

验收链路为：构建/导入 → 实例化 → 编辑 → 保存 → 释放 → 使用全新存储重载 → 比较作者参数、层级、共享关系和恢复后的行为。CPU 测试验证持久化行为，不宣称验证了 GPU 图像等价性。运行时加载可参阅[资源管线](/zh/architecture/asset-pipeline)，流式资源归属可参阅[Gaussian 运行时](/zh/architecture/gaussian-runtime)。

## 动画编辑状态与播放状态

场景文件保存默认姿态、默认 Morph 权重、动画曲线和启动配置，不是任意一帧的完整运行时检查点。采样中的节点使用 rest pose 保存；播放时钟、已触发事件和上一帧渲染数据不写入普通场景。

`LoadedScene.bindings.animation` 保留明确的启动策略。需要修改下次加载时的启动时间、启用或暂停设置时，编辑该文档配置；运行时可编辑的速度、权重、循环模式由捕获流程读取。这样一次性动画播放结束导致的自动暂停不会改变下次打开场景的预期行为。

## 应用注册表

`SceneRegistries` 包含 `materials` 与 `behaviors` 两个注册表。应用注册自定义材质编解码器和行为编解码器后，使用：

```rust
let registries = SceneRegistries { materials, behaviors };
let mut loaded = document.instantiate_with_registries(".", &registries).await?;
loaded.save_to_file("scene.myth-scene.json")?;
let reopened = SceneDocument::load_from_file_with_registries(
    "scene.myth-scene.json", &registries,
).await?;
```

加载器保留注册表供后续 `snapshot()` 使用。行为编解码器从真实逻辑实例捕获参数和可选状态，通过上下文将句柄转为逻辑 ID；恢复时再解析新句柄。材质编解码器恢复后还会验证着色器源码/模板、defines、uniform 数据和纹理绑定契约，避免类型实现变化后静默加载成不同效果。

引擎内建的昼夜循环提供 `DayNightCycleCodec`：显式调用 `registries.behaviors.register("myth.day-night-cycle", 1, DayNightCycleCodec)?` 即可保存配置、时钟状态与太阳/月亮节点引用。加载不额外推进时钟；恢复后继续更新天空和方向光。默认注册表仍为空。

SSS profile 是资源表中的独立记录，可以被多个 Physical 材质共享。加载时分配新的注册表 ID，文档不会依赖进程内的 ID。SSR 的材质 ID 是标记值，按值保存。

材质编解码器可以通过 `validate_parameters` 在资源 I/O 前验证应用参数结构；默认实现不约束参数。严格的编解码器应使用拒绝未知字段的 DTO，并通过 `behavior_json_value` 等受检查的转换拒绝非有限浮点。类型、版本、着色器契约和资源引用的通用校验始终执行。

## 阶段与后续边界

| 阶段 | 成果 |
| --- | --- |
| M1 | 版本化静态场景、资源来源、稳定 ID、原子保存、另存为和 Gaussian |
| M2 | 动态 glTF、原生曲线、骨骼/蒙皮、Morph 与作者启动配置 |
| M3 | SSS/SSR 材质数据、自定义材质编解码器、行为编解码器和 world-marker |
| M4 | 自创 CPU 几何/图片的原生格式、运行时资源登记、修改源资源后的原生副本、资源共享与文件去重 |

上述原始阶段完成了可编辑场景及受支持 CPU 资源的持久化。场景格式第四版进一步加入无损二进制动画，以及独立的磁盘描述/样本读取层。源文件重新导入合并由应用/编辑器工作流负责；任意 Gaussian 数据修改后的导出、glTF/GLB 通用导出、项目资源打包、自动 GPU readback 和精确运行时检查点仍属于独立工作。多个动画播放器同时驱动同一节点属性需要明确执行顺序，当前文档会拒绝此类歧义。

## 动画序列的持久化与求值

`AnimationDocument.sequences` 使用稳定序列 ID 保存时长、循环策略和轨道。轨道引用播放器 NodeId，片段通过播放器内稳定动作名称建立绑定，只记录开始/结束、源裁剪、速度、区间循环和淡化窗口，不包含关键帧数组。`active_sequence` 表示作者指定的启动选择；`SceneBindings.animation` 保留该选择，运行时临时选择、游标与暂停状态不会覆盖它。非空序列数据需要版本 8，旧文件升级不会自动添加序列。

运行时为当前序列编译独立片段游标，共享源 Clip 分配。属性所有权掩码阻止普通 mixer 覆盖序列拥有的属性，无关动画继续播放。确定性 seek、仅序列推进和正常场景播放使用同一姿态求值器；采样不执行行为或事件。常规场景更新中的 AfterAnimation 行为仍在序列求值之后运行；独立自由运行动作不属于序列确定性时钟。

校验覆盖引用、有限时间、正裁剪区间、排序、显式双片段交叉淡化、轨道间属性互斥，以及序列/轨道/片段/绑定数量预算。文件描述会先依据动作元数据校验序列，再读取原生动画 URI。内联和原生文件往返保留编排定义，不复制源曲线。端点规则和数量限制参见[场景 IO 指南](../guide/scene-io.md#场景动画序列)。
