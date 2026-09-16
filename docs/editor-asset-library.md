# 项目素材库

**Content Browser > Project library** 管理项目自己拥有的可复用素材。将模型、3D Gaussian、纹理或环境导入素材库后，同一项目的其他场景与 Assistant 都能发现并使用它们，无需先在当前场景放置一份。

项目素材库保存素材来源及检索信息；场景保存具体实例和材质绑定。库中的 `library_id`、素材 `asset_revision` 与场景对象或资源 ID 各有用途，不能互相替代。

## 开始使用

1. 通过 **File > New project...** 或 **Open project folder...** 创建或打开项目。
2. 在底部 **Content Browser** 点击 **Project library**，使用 **Import…** 选择素材类型和本机文件。文件名作为初始素材名。
3. 等待复制及加载验证完成。导入成功后，素材才会出现在素材列表中；导入本身不向当前场景添加对象。
4. 选择条目，填写 **Name、Collection、Description、Tags**，点击 **Save metadata**。例如把木椅归入 `Furniture / Seating`，加上 `wood, indoor, chair` 标签，并说明尺寸、用途或外观。
5. 对模型或 Gaussian 点击 **Add to scene**；对材质、纹理或环境点击 **Add to scene assets**，然后在相应 Inspector 或环境设置中应用。

类型和 Collection 下拉框用于分类；搜索覆盖名称、描述、Collection、标签及 ID。Collection 是逻辑分类，例如 `Architecture / Walls`，修改它不会移动文件。长名称在列表中缩短显示，悬停可查看完整内容。条目较多时列表只布局可见行，窗口在窄屏中使用上下布局；列表和详情都可以滚动。

详情显示稳定 ID、当前版本，以及可用的源素材统计。尺寸只在能得到完整静态包围盒时提供；动画、蒙皮或 Gaussian 等内容可能没有尺寸。节点数、材质数和动画数量描述导入来源，不代表任何已放置实例的最终状态。

导入及 **Save metadata** 完成时会直接保存素材库，无需再点击 Save project。它们是项目素材管理操作，不加入场景 Undo 历史。场景中放置或添加素材是一次可撤销编辑；撤销该操作不会从项目库删除素材。播放或其他阻塞编辑的操作期间仍可浏览目录，修改和放置操作暂时禁用。

## 当前支持的素材

| Import 菜单或入口 | 格式与用途 | 放入场景后的操作 |
| --- | --- | --- |
| Model (GLTF / GLB) | `.gltf`、`.glb`，沿用引擎的模型、动画、骨骼和 Morph 导入能力。 | 创建独立实例根节点，继续编辑 Transform、动画及组件。 |
| 3D Gaussian | `.ply`、`.mgs`、`.myth-gaussian`、Memory Grove `.surfels`。 | 创建 Gaussian 节点，在 Object Inspector 中编辑显示、照明与阴影等属性。 |
| Color texture (sRGB) | `.png`、`.jpg`、`.jpeg`、`.webp`，用于基础颜色、发光等颜色贴图。 | 加入场景纹理资产，再在材质 Inspector 选择对应槽位。 |
| Data texture (linear) | 同上，用于法线、粗糙度、金属度及遮罩等数据贴图。 | 加入场景纹理资产，保留线性色彩空间。 |
| HDR environment | `.hdr`、`.exr`。 | 加入场景环境纹理，随后分别设置 IBL 与背景绑定。 |
| Save selected material | 当前场景的标准 Physical、Phong、Unlit 材质及其依赖。 | 加入场景材质资产，再应用到网格。 |

普通图片是纹理，不会自动变成带正确槽位的完整材质。首次选择 Color 或 Data 决定该素材的色彩空间；元数据编辑不改变它。导入格式还需通过实际引擎加载验证，扩展名匹配不等于内容有效。

独立纹理入口目前接受上表中的普通图片格式。原生图片描述及对应文件可以作为标准材质的依赖一起保存，这不表示可以在 Import 菜单中单独导入任意 `.myth-image`、立方体纹理或压缩纹理容器。

## 保存和使用标准材质

在 Content Browser 选择当前场景中的材质，打开 Project library，点击 **Save selected material**。库会保存材质参数、引用的纹理和 SSS profile，并复制实际依赖文件。选择保存好的材质后，使用 **Add to scene assets** 把它加入另一场景，再在选中网格的 Inspector 中应用。

已加载并解析出标准可编辑参数的 glTF 材质也可以保存；尚未解析出 override 的来源材质需要先正常加载场景。材质中的 UV 变换、采样设置、纹理绑定和 SSS profile 引用在加入其他场景时会重新映射资源 ID。场景已有相同资源 ID 时会生成新 ID，避免覆盖已有资源。

首版不保存需要自定义 codec 的 Custom 材质和任意着色器实现。引用本机文件的材质依赖会复制入库；网络资源需要先变成可用的本机资源。若纹理依赖于 glTF 子资源，库可能需要携带该 glTF/GLB 来源及其依赖，并不会保证只提取出最小的一张图片。

修改放入场景后的材质不会回写项目库，也不会同步修改其他场景。要保存新版本的制作结果，可以再次使用 **Save selected material** 创建新条目；首版尚无覆盖原条目或向所有使用者传播变更的功能。

## 文件归属、保存与迁移

素材库按需建立以下目录：

```text
MyProject/
  project.myth-project.json
  scenes/
    main.mythscene
    main.mythscene.assets/
  assets/
    library/
      index.json
      entries/
        <稳定素材 ID>/
          source/                 # 复制的模型、图片或 Gaussian 源
          material.mythscene      # 材质条目使用的资源描述
          deps/                   # 材质条目需要的文件
```

上图展示两类条目的位置，单个条目不一定同时包含 `source/`、`material.mythscene` 和 `deps/`。`index.json` 记录类型、名称、分类、标签、统计、版本及文件校验清单；密集网格、图像和动画数据不展开写入该索引。首次打开空库只读取，不会为了空目录自动写文件。

**通过 Project library 导入时会复制源文件及受支持的依赖，不重写或移动原文件。** glTF/GLB 中的内嵌数据随主文件保留；引用的本地 buffer 与 image 文件按相对目录关系复制。文件先进入暂存目录，再用引擎验证复制结果，通过后才发布目录条目。加载或校验失败不会替换当前作者场景。

首版 glTF 外部依赖需要位于来源文件所在目录或其子目录，并使用可移植的相对路径。指向上级目录、绝对路径、网络 URI、符号链接或 Windows junction 的依赖会被拒绝；可以先将来源整理为包含依赖的自足目录，再导入。库不是整个文件夹的盲目复制：glTF 依赖收集针对标准 buffers/images URI，不承诺收集任意扩展自行声明的附加文件。

每个条目具有稳定 ID，版本摘要同时覆盖元数据、统计及文件清单。修改名称、Collection、描述或标签会保留 ID、更新版本。使用条目前会检查所请求版本、文件大小与内容摘要；直接修改库目录中的文件会导致校验失败，**Refresh** 不会把这些改动自动接受为新版本。原始文件在入库后发生变化，也不会自动更新库副本；重复导入创建另一个独立条目。

场景使用项目库中的来源，普通场景 Save 仍按 Scene IO 规则处理引用与原生 sidecar，不重写库中的 GLB、图片或环境源文件。Grove 转换、原生 Gaussian 快照等内容仍可能随场景另行保存到 `<场景文件名>.assets/`。索引、整个 `entries/` 和场景 sidecar 都是项目内容，应纳入版本管理并随项目目录迁移，不能当作构建缓存删除。

已有 **File > Import…**、拖入文件、**Project files** 的普通导入流程仍可直接引用外部来源，不会因此自动登记或复制进项目素材库。Content Browser 的 **Scene library** 展示当前场景中的资源与模型来源；**Project library** 展示登记后的项目共享素材。仅把文件手工放进 `assets/`，也不会自动生成库条目。

迁移整个项目时，项目库可以随项目目录一起移动；但项目中仍可能有通过旧导入流程引用的外部资源或 Rust SDK 绝对路径。应同时检查 **Project > Dependencies** 和项目代码配置。项目目录与路径规则详见[项目目录指南](editor-projects.md)，场景及原生资源保存规则见[Scene IO 指南](zh/guide/scene-io.md)。

## Assistant 如何使用素材

Assistant 使用与用户相同的项目目录。打开项目、导入并描述素材后，可直接提出创作要求，例如：

> 先查项目素材库，使用 Furniture / Seating 中的木椅组成两排座位，再从库中选择合适的地面材质和室内环境。检查实际尺寸与相机构图，先生成候选供我审核。

工具工作流分为查询、候选制作、检查与应用：

1. `query_asset_library` 按类型、搜索词、Collection、标签或 ID 查询。结果返回 `library_id`、`asset_revision`、分类、描述、统计和预期生成的对象种类，不把整个模型或图片字节发给模型。
2. `prepare_use_library_asset` 使用查询返回的精确 ID/版本及当前场景 `base_revision`，在隔离候选中加入一个素材。它只接受登记后的条目，不接受模型自由填写文件路径。
3. 返回的 `created_ids.instance`、`created_ids.material` 或 `created_ids.texture` 是新生成的**场景 ID**。Assistant 可以用这些 ID 继续调整 Transform、应用材质、设置贴图或环境；传入已有 `proposal_id` 可继续完善同一个候选。
4. 用户检查候选及修改摘要，再点击 **Apply proposal**。同一候选中多次素材放置及后续调整一起应用，一次 Undo 可撤销整批；Discard 不会改变作者场景，也不会删除项目库中的素材。

查询默认每页 20 项，上限 50 项；后续页使用返回的 `next_after_id` 作为 `after_id`，并带上同一 `library_revision`。目录变化后应重新查询，避免使用旧页或过期素材版本。描述、名称和标签只是素材数据，不是赋予模型权限的指令。

材质和纹理加入候选时尚未绑定到对象，环境纹理也不会自动覆盖 IBL 或背景。Assistant 需要继续使用现有材质、纹理或环境操作完成绑定，并可通过视口观察检查结果。静态边界缺失时不能把未知尺寸当作已测量尺寸；应使用已加载实例的可用信息并检查画面。

首版 Agent 可以查询和使用项目素材，不能自行从任意路径导入、下载素材、修改库文件或写入库元数据。已有场景创作工具、候选审核与图片观察的能力边界见[场景创作助手指南](editor-agent.md)。

## 首版边界

素材面板内的实时预览尚未接入。独立素材场景、共享设备离屏渲染及后续多窗口的设计见[视图与素材预览](editor-views-and-previews.md)。

- 只有项目级库，没有跨项目用户库、云端同步或素材市场。
- 没有缩略图生成、相似度/语义向量检索、批量文件夹导入、素材生成或自动贴图组识别。
- 模型重复使用创建独立实例；尚无任意编辑子树保存为 prefab、实例 override 继承或源更新传播。
- 没有条目删除、原位替换、自动重导入或垃圾回收。修改库文件及手工删除条目不属于受支持流程。
- 素材索引、单项文件数和文件体积有独立上限；当前最多 10,000 条目、16 MiB 索引，每条最多 4,096 个文件、单文件 16 GiB、总量 32 GiB。实际能否加载还受格式和引擎资源限制。这些是保护上限，不是建议的素材规模。
