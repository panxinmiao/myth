# 场景保存、加载与资源管理

`myth_scene_io` 用于保存可编辑场景，并在下一次运行时重建它。启用总入口 crate 的 `scene-io` 功能后，通过 `myth::scene_io` 使用。读取 glTF/GLB、Gaussian、地形或 HTTP 资源时，还需启用对应的 `gltf`、`3dgs`、`terrain` 或 `http` 功能。

Myth Editor 使用 `.mythscene`，也能打开旧的 `.myth-scene.json`。两种扩展名都保存同一类 JSON 文档。移动场景时，应保留对应的原生资源侧文件和外部引用。

## 保存场景时，原始文件会被修改吗？

不会。保存场景不会覆盖导入的 GLB、图片、HDR、LUT、PLY 或 MGS 文件。场景中的节点位置、材质参数等编辑结果与原始文件分开保存。

例如，导入 `assets/chair.glb`，移动椅子并修改材质粗糙度后保存：

1. 原始 `chair.glb` 保持原样。
2. 场景 JSON 保存模型的资源引用、节点的新位置和材质覆盖值。
3. 重开场景时，加载器读取所引用的资源，再恢复保存的层级和作者参数。

| 外部内容 | 场景保存的内容 |
| --- | --- |
| glTF/GLB 几何体 | 源文件 URI 和子资源定位信息 |
| GLB 内嵌纹理 | GLB 的 URI 和纹理子资源定位信息，不要求先提取图片 |
| 外部图片、HDR | URI 和受支持的加载配置 |
| 调色 LUT（`.cube` / 引擎 `.bin`） | 外部 URI、色调映射中的贴图引用与贡献强度 |
| 环境照明 | 贴图引用、强度、旋转、环境光及环境处理配置 |
| 导入后的节点与材质编辑 | 层级、局部变换、可见性、材质参数、纹理槽和 UV 变换等覆盖值 |
| 导入后的动画 | 可编辑曲线；保存时写入原生二进制样本，JSON 保留轨道描述、节点绑定和启动配置 |
| Gaussian | PLY/MGS 或原生 `.myth-gaussian` URI，以及实例的显现、裁剪、LOD、表面及阴影配置 |
| 地形 | root URI 与预期修订、持久实例 UUID、整数 tile 锚点、米制偏移、材质槽绑定及阴影标志 |

环境贴图的预过滤结果、GPU 分配和时域历史属于派生数据，会在运行时重新生成。支持加载 HDR/环境贴图，不代表支持所有软件自定义的 `.env` 文件格式。

使用调色 LUT 时，新增 `AssetDocument::Texture(TextureDocument::Lut { uri })`，再把它的逻辑 ID 赋给 `settings.tone_mapping.lut_texture`。加载器创建线性色彩空间的 3D 纹理；保存保持原文件不变，另存为仅调整引用路径。内置材质槽要求 2D 纹理，环境贴图允许 2D 或 Cube 视图，调色槽要求 3D 纹理；不兼容的绑定在读取资源前就会被校验拒绝。程序生成的 3D LUT 像素也可以通过原生图片文件保存。

::: warning 外部引用不会冻结源文件
删除或移动源文件会使重载失败；在其他软件中修改源文件，也可能改变下次加载的内容。glTF 子资源定位与源文件及导入器有关，目前没有自动重新导入合并或跨源文件修改的稳定子资源迁移。
:::

## 保存地形与世界原点

启用 `terrain` 和 `scene-io` 后，场景保存地形来源引用与作者实例；root 和页容器仍是外部依赖，另存为只调整 root URI。加载验证 root 修订与材质槽，不预读所有地形页。正式渲染路径自行重建驻留内容，LOD cut、生成网格、碰撞 pins、在途请求和 GPU 缓存不保存。

v10 的 `world_origin` 保存 `base_cells`、`cell_size_m` 和 `height_m`，与局部节点位置共同恢复全局位置。省略该字段表示隐式零原点，加载时从实际节点引用的地形 roots 推导共同间距；没有地形则采用 `[1, 1]`。这也适用于升级后的 v9 非 1m 地形。多个被引用地形的间距冲突会报错。

显式 `world_origin` 对象，以及 Rust 的 `WorldOriginDocument::new` / `From<WorldOrigin>`，要求间距严格匹配地形；显式零原点 `[1, 1]` 不会被自动改为其他间距。只有隐式且未修改的零原点可以省略，运行时 capture 会写出显式原点，固定已解析的坐标系。epoch 属于运行时，不保存。两个文档读取入口都拒绝 v1–v9 携带 `world_origin`。

原点迁移需使用完整事务，支持范围见[地形运行时](terrain-runtime.md)；实现证据见 [P3–P5 验证记录](../architecture/terrain-p3-p5-validation.md)。

## 从空场景开始

场景本身不需要对应的原始场景文件。节点、相机、灯光、内置材质参数、动画曲线等可以直接在 `SceneDocument` 中创建。标准文件保存将描述写入 JSON，将密集动画样本写入原生文件。Box、Sphere、Plane、棋盘纹理和程序天空等受支持的程序化内容，可以保存生成参数，加载时重新创建。

下面的例子从空文档创建一个立方体，修改位置，然后保存并使用全新资源存储重载。它不依赖任何模型或图片文件。

```rust
use myth::scene_io::*;

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert(
        "box-geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }),
    );
    document.assets.insert(
        "box-material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1,
        )),
    );

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("box-geometry", "box-material"));
    document.nodes.push(object);
    document.roots.push("box".into());

    let mut loaded = document.instantiate(".").await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);

    let reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert!(reopened.node("box").is_some());
    Ok(())
}
```

示例需要 Tokio 的 `macros` 和 `rt-multi-thread` 功能。原生异步资源加载需要 Tokio 运行时；场景 IO 本身不需要窗口或 GPU。例子没有添加相机和灯光；需要渲染时，请按[场景与节点系统](/zh/guide/scene-graph)设置它们。

## 自创网格与像素数据

生成参数适合能够准确重建的资源。任意自创网格、手工修改的顶点或程序生成的像素，使用原生资源文件保存实际 CPU 数据：

| 存储方式 | 适用内容 | 重载方式 |
| --- | --- | --- |
| 外部引用 | 未修改的 GLB、图片、HDR、LUT、PLY/MGS 等 | 读取原始文件 |
| 生成配方 | 受支持的 Box/Sphere/Plane、棋盘纹理等 | 按 JSON 中的参数重新创建 |
| `.myth-geometry` | 自创或修改后的 CPU 几何数据 | 读取原生几何文件 |
| `.myth-image` | 自创或修改后的 CPU 图片数据 | 读取原生图片文件，并结合 JSON 中的纹理配置 |
| `.myth-gaussian` | 常驻内存的 MythPackedV1 Gaussian 页、共享 SH 表及来源配置 | 无损重建 Gaussian 资产；需启用 `3dgs` |
| `.myth-animation` | 导入或自创动画的时间与数值数组 | 读取无损样本，结合 JSON 中的片段/轨道描述与绑定 |

几何文件保存顶点属性、索引、布局、拓扑、绘制范围和 Morph 数据。蒙皮所需的顶点属性随几何保存；骨骼关系、逆绑定矩阵和默认 Morph 权重保留在 JSON 中。内存场景文档始终拥有完整动画曲线，磁盘保存默认使用原生动画样本文件。

多个节点引用同一几何资源，以及单个几何资源内部的缓冲共享，都可以恢复。不同几何资源之间共用底层缓冲的关系，目前不做全局恢复。

图片文件与纹理配置分离：多个 Texture 可以共享同一份 Image，同时使用各自的色彩空间、采样器、视图和 mipmap 生成配置。保存保持这些共享关系，不需要为每种采样方式复制一份像素。

原生图片支持当前引擎的 RGBA8、RGBA16 浮点 HDR 和 R8 格式，以及紧密排列的 1D、2D、数组和 3D 基础层像素。动态 Image 保存当前像素并保留动态模式，重载不会恢复视频解码器、摄像头或继续生成内容的应用逻辑。纹理的数组/cube 视图配置可以保存，但必须与底层图片尺寸匹配。

`mip_level_count` 保存分配意图，派生 mipmap 在渲染时重新生成。目前不保存手工提供的完整 mip 链或带行填充的像素布局。没有 CPU 数据的 GPU 资源需要应用先读回；保存器不会自动执行 GPU readback。每个原生几何或图片文件的上限为 512 MiB，包含文件头和元数据。

原生 Gaussian v1 保存完整常驻 `MythPackedV1` 页的原始字、共享 SH 表及索引、包围盒、LOD、来源轴向、色彩空间与 mip-splatting 配置，不量化、不转换为 PLY。单文件上限为 512 MiB；读取时检查页/表数量、长度、索引、版本及运行时数据约束。流式元数据或其他页编码仍需保留原始来源，当前不能通过这一格式导出。

程序生成的 Gaussian 可以通过 `loaded.register_gaussian(id, handle)` 登记，再调用 `LoadedScene::save_to_file` 写入场景资源目录。已有原生 Gaussian 在另存为时也会写入新场景目录，避免新文件继续依赖旧场景的自有数据。新登记或修改的数据必须先保存，随后才能取得纯文档 `snapshot()`；外部 PLY/MGS 没有修改时仍保持源文件引用。

### 登记并保存自创资源

对于应用已经构建好的 `Geometry` 和二维 `Image`，可以这样创建、登记并保存一个带纹理的网格：

```rust
use myth::{
    math::Vec4,
    resources::{Geometry, Image, Material, Mesh, Texture, UnlitMaterial},
    scene_io::{LoadedScene, Result, SceneDocument},
};

async fn save_created_scene(geometry: Geometry, image: Image) -> Result<LoadedScene> {
    let mut loaded = SceneDocument::new().instantiate(".").await?;
    let geometry = loaded.assets.geometries.add(geometry);
    let image = loaded.assets.images.add(image);
    let texture = loaded.assets.textures.add(Texture::new_2d(Some("paint"), image));

    loaded.register_geometry("created-mesh", geometry)?;
    loaded.register_texture("paint-texture", texture)?;

    let mut unlit = UnlitMaterial::new(Vec4::ONE);
    unlit.set_map(Some(texture));
    let material = loaded.assets.materials.add(Material::from(unlit));
    loaded.register_material("paint-material", material)?;
    loaded.scene.add_mesh(Mesh::new(geometry, material));

    loaded.save_to_file("created.myth-scene.json")?;
    drop(loaded);
    SceneDocument::load_from_file("created.myth-scene.json").await
}
```

先登记纹理，再登记引用它的材质。`register_texture` 自动包含 Image 依赖，不需要另行登记像素资源。登记不会立即写文件，同一运行时资源句柄只需登记一次；多个节点共享它时复用该资源 ID。

新登记或修改后的原始几何/图片数据需要通过 `save_to_file` 落盘。`snapshot()` 不写文件，遇到这种待保存数据会报错；成功保存后，绑定信息更新，后续 `snapshot()` 可以返回包含原生文件引用的文档。动画数组已经由作者文档完整持有，其快照无需先保存文件。

如果应用直接管理现有的 `Scene` 和 `AssetServer`，使用 `SceneBindings::register_geometry(id, handle, &assets)` 等对应入口，再调用 `save_scene_to_file(&scene, &assets, &mut bindings, asset_base, path)`。自定义材质仍需配置 codec；登记材质不会绕过其类型和引用校验。

### 编辑导入资源

对于已经登记来源的几何或纹理，按资源存储提供的修改接口更新 CPU 数据后，`LoadedScene::save_to_file` 会保存新的原生副本，并更新该场景中的引用。原始 GLB、图片或 HDR 保持不变。

未修改的外部资源继续引用源文件，因此编辑一个模型的部分资源，并不保证场景已经完全摆脱原始 GLB。动态图片保存的是当前帧；应在应用认为合适的编辑时点调用保存。

## 保留绑定信息

`LoadedScene` 包含 `scene`、`assets` 和 `bindings`，应一起保留。绑定信息连接文档中的逻辑 ID 与当前资源存储中的运行时句柄，并记录后续保存所需的资源描述。

直接在运行时调用 `load_gltf`、创建资源句柄或 `scene.add_mesh`，并不会自动构建完整的场景持久化描述。对于外部模型，优先使用场景文档的导入入口：

```rust
document.import_gltf("assets/model.glb", std::path::Path::new("."), "model").await?;
```

调用 `snapshot()` 时，已知节点保留 ID，新建普通节点分配新的 ID。节点的名称可以修改；动画等场景内引用使用逻辑 ID。文档和运行时不会持续自动同步，快照用于捕获当前受支持的编辑结果。

## 标准相机与应用代码组件

`register_standard_behaviors` 包含 `myth.orbit-camera`。调用 `create_orbit_camera_behavior(&document, camera_id, optional_target_id)` 得到节点拥有的行为，再加入 `document.behaviors`。参数包括目标/up、旋转/平移/缩放、阻尼、距离及角度限制。默认在动画之后执行，只有活动相机响应输入；运行快照保留阻尼状态，编辑器普通保存保留作者设置。宿主需要传入相机视口内的像素坐标及尺寸。

GPU 内容由应用代码创建。以 [`myth_editor_gpu_lights`](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/crates/gpu_lights/README.md) 中的 Grid/Volume 代码示例为例，应用需要显式注册行为和材质 codec，并通过宿主的渲染扩展接入 `GpuLightRenderer`。该 crate 位于编辑器应用内部，设置 `publish = false`，不属于引擎 SDK。`myth_preview` 不自动注册或选择任何 GPU 实现。Showcase 的专用效果同样由演示宿主显式接入适配器。普通新项目只含标准行为和项目代码，已有用户项目不会被编辑器改写。

文件只保存组件参数和普通资源引用，GPU 缓冲区由已注册的代码在运行时重新构建。编辑器通过显式演示兼容层保留已有场景的读取、保存及预览，通用 SceneLogic schema 可以编辑已有组件参数；这不代表提供固定 GPU 模式菜单或任意 GPU 逻辑的可视化创作。项目 Build 导出的类型目录仍可供编辑器创建项目组件。这些组件遵循注册资源持久化协议，不把渲染 pass 写入场景格式。

## 自定义材质与 SceneLogic

内置 Unlit、Phong 和 Physical 材质的参数直接保存。SSS profile 使用独立的逻辑资源 ID，可以由多个材质共享；SSR 材质标记按值保存。

自定义 Rust 材质和 SceneLogic 需要应用提供 codec。场景记录类型、版本、参数、可选状态和逻辑引用；执行它的应用仍需要注册对应实现。文件不会包含可自动执行的 Rust 代码或任意闭包。

```rust
let registries = SceneRegistries { materials, behaviors };
let mut loaded = document.instantiate_with_registries(".", &registries).await?;
loaded.save_to_file("scene.myth-scene.json")?;
let reopened = SceneDocument::load_from_file_with_registries(
    "scene.myth-scene.json", &registries,
).await?;
```

`materials` 和 `behaviors` 是应用事先配置的注册表。自定义材质恢复时还会校验着色器源码/模板、defines、uniform 数据和绑定契约。默认行为注册表为空；可以只注册 `DayNightCycleCodec`，也可以调用 `register_standard_behaviors(&mut registries.behaviors)` 一次注册 DayNightCycle、Rotator、FollowCamera 和 Orbit camera。完整规则参见[场景持久化架构](/zh/architecture/scene-persistence#应用注册表)。

### v6 行为组件

`BehaviorDocument` 保留原有的 `type_id`、`version`、`params`、`state`、`node_refs` 和 `asset_refs`，并为每个实例保存以下字段：

| 字段 | 含义 |
| --- | --- |
| `id` | 场景内唯一、保存后稳定的实例 ID；同一类型可以拥有多个实例 |
| `owner` | `"scene"` 表示场景行为，`{ "node": "节点 ID" }` 表示挂载到节点 |
| `enabled` | 是否执行；禁用实例的配置和状态仍可保存 |
| `phase` | `"before_animation"` 或 `"after_animation"`，决定在动画求值前还是之后执行 |

节点所有者和命名节点引用均使用 `NodeId`；资源引用使用 `AssetId` 与资源类型，不保存运行时句柄。删除所有者节点会一并移除它的组件，包括尚无实现的组件；其他仍存在的组件若引用被删除节点，保存会因悬空引用报错。实例 ID 的范围是单个场景：复制整份场景可以保留 ID，在同一场景中复制组件则应分配新 ID。

需要编辑尚未安装实现的场景时，使用 `document.instantiate_for_editing(base, &registries)`。未知类型或版本的原始行为文档按 ID 保留，缺失诊断位于 `LoadedScene::behavior_diagnostics`，这些组件不会执行；后续快照和保存不会丢弃它们。`instantiate_with_registries`、严格文件加载和项目宿主仍要求实际注册的 codec，缺失实现时拒绝启动。仅导入类型目录只能生成编辑表单，不能代替可执行实现；自定义材质的加载仍按原有严格规则处理。

读取 v2–v5 旧行为时，加载器按原数组位置生成确定性的 `legacy/behavior/{index}`，默认所有者为 Scene、启用为 true、执行阶段为 BeforeAnimation；v1 原本没有行为。保存为当前版本后显式记录这些 ID，重排实例不改变身份。v6 升级到当前版本时保留已有 ID、所有者、启用状态和执行阶段，不重新生成旧版身份。场景格式升级不会自动升级自定义 codec 的数据版本；codec 迁移需应用显式提供。编辑器操作、Rust 项目宿主、生命周期及完整数据契约参见[行为组件与项目 Rust 逻辑](../editor/behavior-components.md)。

## 动画文件与大型场景

第四版将每个非空片段的时间、数值数组保存到 `<完整场景文件名>.assets/<内容哈希>.myth-animation`。片段名称、时长、事件、轨道顺序、目标属性、插值方式、来源名称，以及播放器/动作设置和稳定节点绑定仍保留在 JSON 中。原始 GLB 不会被修改；相同样本内容复用同一不可变文件，但不会合并独立的片段 ID。

样本使用原始小端序 f32，不做量化或曲线简化。Translation/Scale、Quaternion、Morph，以及 CubicSpline 的入切线、值、出切线均完整保留。文件拥有独立版本、明确形状和内容哈希；缺失、截断、形状冲突或损坏的数据会明确报错。

`SceneDocument` 在内存中仍包含全部可编辑数组。`to_json()` / `from_json()` 只进行内联文档转换，不执行文件 I/O；包含样本引用的磁盘描述应使用 `SceneFileDocument`：

```rust
let description = SceneFileDocument::read_from_file("scene.myth-scene.json")?;
let animation_files = description.animation_sources(); // 片段 ID -> URI/哈希/长度
let document = description.hydrate(std::path::Path::new("."))?;
```

`SceneDocument::read_from_file` 会自动完成上述样本读取。`hydrate_async(base)` 和 `load_from_file` 支持已配置的异步资源来源；同步 `hydrate` 只读取本地文件。仅检查描述的工具应使用 `SceneFileDocument`，依赖管理还需遍历 `animation_sources()`，不能只检查 `document.assets`。

文档和运行时场景的标准保存均默认外置动画。如需显式内联文件：

```rust
loaded.save_to_file_with_options("inline.myth-scene.json", &SceneSaveOptions {
    animation_storage: AnimationStorage::Inline,
})?;
```

JSON 文件仍限制为 64 MiB。原生动画单文件及单片段的样本解码分配分别限制为 512 MiB；场景累计动画数据/解码分配限制为 1 GiB，并计算重复片段内容与 Morph 行向量的额外开销。这些预算分别校验。数组外置不会取消数据检查，也不会让内存动画变成按需加载；显式内联保存仍可能因 JSON 超限而失败。

## 保存、另存为与打包

| 操作 | 用途 |
| --- | --- |
| `SceneDocument::from_json` / `to_json` | 解析或生成完整内联文档并校验，不执行文件 I/O |
| `SceneFileDocument::from_json` / `read_from_file` | 检查磁盘描述，不读取动画样本文件 |
| `SceneDocument::read_from_file` | 同步读取并校验文档及原生动画样本，不实例化场景 |
| `SceneDocument::load_from_file` | 异步读取文档、解析资源并建立新的 `LoadedScene` |
| `SceneDocument::save_to_file` | 写入 JSON 和原生动画样本，其他 URI 按文档保留 |
| `LoadedScene::save_to_file` | 捕获运行时编辑，写入原生动画及自有资源，再保存 JSON 并调整资源路径 |
| 资源打包 | 收集所有依赖以便分发；目前没有通用打包入口 |

`LoadedScene::save_to_file` 的另存为会重新计算资源引用路径。同磁盘尽可能使用相对路径，跨磁盘使用绝对路径，HTTP URL 保持原样。`SceneDocument::save_to_file` 不会自动推断旧目录；手工移动文档时，可以先调用 `rebase_assets(old_base, new_base)`。

**另存为不等于打包。** 如果资源仍引用原始项目目录，删除该目录后，新位置的 JSON 也无法重新加载这些资源。分享项目时，应保留全部依赖和正确的相对目录关系。

原生资源写入 `<完整场景文件名>.assets/`。例如：

```text
project/
  scene.myth-scene.json
  scene.myth-scene.json.assets/
    <内容哈希>.myth-geometry
    <内容哈希>.myth-image
    <内容哈希>.myth-animation
  sources/
    chair.glb
    studio.hdr
```

另存为会将原生动画、几何、图片和 Gaussian 写入新场景对应的资源目录；未修改的外部源文件仍保持引用。若场景只使用内联数据、生成配方和这些原生资源，保持相对结构移动 JSON 与其资源目录即可；混合使用外部资源时，还必须带上那些依赖。

资源文件使用 SHA-256 内容哈希命名，相同编码内容复用文件。文件去重与资源身份分开：两份独立可编辑资源即使字节相同，也不会仅因为共用文件就变成同一个运行时资源。

保存先完成编码和校验，再写入资源文件，最后原子替换场景 JSON。失败时旧场景文件和绑定信息保留；已经写入但没有被引用的新资源可能留下。再次保存不会自动清理历史资源，也没有自动垃圾回收；不要仅凭当前场景没有引用就删除可能仍被其他场景使用的文件。

文件保存和加载接口用于原生文件系统。文档解析和实例化也可用于其他支持的平台。目标目录需预先存在，旁边的资源目录由保存器按需创建。

### 升级旧场景

当前写出 **场景 v12**，读取时可升级受支持的 v1–v11 文档，保留逻辑 ID 和已有原生动画引用。v9 引入地形来源和实例，v10 引入显式世界原点，v11 引入地形原型的 `content_bindings`，v12 新增精确局部仿射和动作播放设置。两个解析入口都会在升级前校验文件中的字段是否符合其声明版本。原生几何、图片、动画、Gaussian 和地形烘焙资源各自使用独立的文件格式版本。

1. 复制原场景或工程，同时保留每个 `<完整场景文件名>.assets/` 目录和外部源资源。需要用旧版打开时，继续使用原件。
2. 启用匹配的加载功能，注册应用使用的材质和行为 codec。有原生动画样本引用时，使用 `read_from_file` 或 `load_from_file`。
3. 保存副本后，使用全新的资源存储重开，核对活动相机、逻辑 ID、材质引用、动画启动状态和实际使用的地形原点及绑定。

## 场景文件与运行时检查点

普通保存保留可编辑的默认姿态、默认 Morph 权重、动画曲线和启动策略。它不是暂停在任意一帧的完整运行时快照。

播放中的动画节点保存 rest pose，动作的速度、权重和 `LoopMode` 会被捕获。修改下一次加载时的初始时间、启用或暂停状态，应编辑 `LoadedScene.bindings.animation` 中的启动配置。一次性动画播完后的自动暂停不会改变下次打开场景的预期启动行为。

场景 v12 的可选字段 `nodes[].local_affine_override` 保存精确局部仿射。数组按列存放 12 个数，前三列是基向量，最后一列是平移。文档单独保留底层平移、旋转和缩放。清除覆盖后，节点使用底层变换，包含已经求值的动画姿态。

每个动作可保存 `playback_policy`（`cycle_phase` 或 `frame_crossings`）、`loop_limit` 和 `event_layer`。缺少相应字段时，动作使用 `cycle_phase`，循环模式下不设次数上限，事件层为 0。

GPU 历史、事件队列、流式页面驻留、渲染器设备配置、GUI 布局、选中状态和撤销历史不在普通场景文件中。通过行为 codec 显式保存的应用状态另行恢复。

## 常见加载和保存失败

| 情况 | 处理方式 |
| --- | --- |
| 外部文件找不到 | 检查 URI、场景文件目录，以及另存为后依赖文件是否仍在原处 |
| 新资源句柄没有登记 | 为资源提供可持久化描述或使用受支持的登记入口，并保留 `SceneBindings` |
| `snapshot()` 提示新资源或数据已改变 | 先通过 `LoadedScene::save_to_file` 写入原生资源，再获取纯文档快照 |
| 自定义材质或行为无法恢复 | 在加载前注册相应 codec，并检查类型、版本、参数和材质契约 |
| 内容尚未加载完成 | 等待必要的 CPU 资源就绪后再保存 |
| 图片或几何只有 GPU 数据 | 由应用先读回并构建受支持的 CPU 资源；渲染目标 attachment 不能直接持久化 |
| 原生资源布局或大小不受支持 | 检查 CPU 数据长度、属性布局、图片基础层排列和每个文件的大小上限 |
| 哈希命名的原生文件损坏或内容冲突 | 保存器会报错而非覆盖；恢复正确的资源文件后重试 |
| 将原生动画引用交给 `SceneDocument::from_json` | 改用 `SceneFileDocument::from_json(...).hydrate(base)` 或文件加载入口 |
| 内联动画使 JSON 超过 64 MiB | 使用默认的原生动画文件保存；与动画无关的超大元数据仍需另行处理 |
| 引用、层级或数值非法 | 修正缺失/类型错误的 ID、循环层级、非有限浮点或非单位四元数 |
| 未知文档版本或字段 | 使用匹配的引擎版本；读取器只接受已支持的版本和结构 |

保存不会静默丢弃不支持的内容。通用 glTF/GLB 导出、项目资源打包、流式或其他 Gaussian 编码导出以及精确运行时检查点，仍是独立能力。需要了解完整组件范围、底层校验和扩展接口，请继续阅读[场景保存与加载架构](/zh/architecture/scene-persistence)。

## 场景动画序列

场景格式 v8 增加 `animation.sequences` 和 `animation.active_sequence`。序列保存时长、循环策略和有序轨道；轨道绑定既有播放器，片段引用该播放器的稳定动作名称。片段记录场景开始/结束时间、源动作裁剪、播放速度、区间循环和显式交叉淡化。密集关键帧仍存放于原有 Clip 和原生样本文件中，编排不会复制源动作曲线。

`Scene::seek_sequence(time)` 按绝对时间求值，不执行行为或动画事件；`advance_sequence(dt)` 使用同一求值过程提供编辑器播放。常规 `Scene::update` 在 BeforeAnimation 和 AfterAnimation 行为之间推进序列。不循环的序列到达时长后暂停并保持最后姿态；即使启用循环，显式 seek 仍将时间限制到时长而不取模。轨道首片段前使用作者默认姿态，片段间空隙和结束后保持上一片段末态。独立自由运行的动作不属于序列的确定性采样范围，在常规场景更新中继续按照自身配置播放。

交叉淡化仅允许同一轨道相邻两片段重叠，目标属性集合须相同，两侧淡化时长须等于重叠时长。不同轨道不能竞争同一节点属性；末片段不能在没有后续交叉淡化时单独淡出。源片段裁剪区间必须为正，首版不能编排零时长姿态片段。每个序列最多 24 小时、256 轨道、4,096 片段及一百万个片段到源轨道绑定；每个场景最多 128 个序列。

文件保存作者指定的活动序列，不保存当前游标或暂停状态。v1–v7 文件加载后没有序列；读取器拒绝将序列内容标记为旧场景版本。编辑器与 Agent 的使用流程参见[动画序列](../editor/sequences.md)。
