# 素材库与项目资源

**Asset Library** 统一浏览可复用素材，使用 **Source** 切换 **Project、Local / 库名、Built-in**。项目库由同一项目的多个场景共享；本地库由本机的不同项目共享；内置库提供白模、角色和动作。选择、预览和查询素材不会向场景放置对象。角色内容包安装、动作预览与绑定方式见[角色与动作素材库](editor-character-library.md)。

**Project Resources** 查看当前项目的场景、源文件和资源依赖，其中 **Assets** 与 **Asset Library > Project** 使用同一份目录。素材库保存可复用来源及检索信息；场景保存具体实例和材质绑定。来源 `library_source`、条目 `library_id`、版本 `asset_revision` 与场景对象或资源 ID 各有用途，不能互相替代。

## 开始使用

1. 通过 **File > New project...** 或 **Open project folder...** 创建或打开项目。
2. 使用 **File > Import asset…**、素材库中的 **Import…**，或将素材文件拖入编辑器。统一导入窗口中选择 **Destination** 与素材类型，默认导入项目库，也可选择已登记的本地库。文件名作为初始素材名。**Source files** 中的导入入口使用相同流程。
3. 等待复制及加载验证完成。导入成功后，素材才会出现在素材列表中；导入本身不向当前场景添加对象。
4. 选择条目，填写 **Name、Collection、Description、Tags**，点击 **Save metadata**。例如把木椅归入 `Furniture / Seating`，加上 `wood, indoor, chair` 标签，并说明尺寸、用途或外观。
5. 对模型或 Gaussian 点击 **Add to scene**，也可将卡片拖入视口创建实例。材质和纹理可 **Add to scene assets** 后绑定；选中网格后，材质可直接 **Apply to selected mesh**。环境条目提供 **Apply to IBL、Apply to background、Apply to IBL + background**，加载和绑定作为一次 Undo。

类型和 Collection 筛选用于分类；搜索覆盖名称、描述、Collection、标签及 ID。Collection 是逻辑分类，例如 `Architecture / Walls`，修改它不会移动文件。浏览器支持 Grid / List，右键卡片可收藏，收藏记录随项目本地偏好保存。长名称缩短显示，悬停可查看完整内容；列表只布局可见行，窄面板将侧栏改为筛选菜单。Source files 按目录浏览实际文件，默认隐藏素材库副本及场景 sidecar，避免重复列出依赖文件。

详情显示稳定 ID、当前版本，以及可用的源素材统计。尺寸只在能得到完整静态包围盒时提供；动画、蒙皮或 Gaussian 等内容可能没有尺寸。节点数、材质数和动画数量描述导入来源，不代表任何已放置实例的最终状态。

导入及 **Save metadata** 完成时会直接保存所选素材库，无需再点击 Save project。它们是素材管理操作，不加入场景 Undo 历史。场景中放置、绑定或应用素材是一次可撤销编辑；撤销不会删除库条目或已经复制入项目的资源。播放或其他阻塞编辑的操作期间仍可浏览目录，修改和放置操作暂时禁用。

## 当前支持的素材

| Import 菜单或入口 | 格式与用途 | 放入场景后的操作 |
| --- | --- | --- |
| Model (GLTF / GLB) | `.gltf`、`.glb`，沿用引擎的模型、动画、骨骼和 Morph 导入能力。 | 创建独立实例根节点，继续编辑 Transform、动画及组件。 |
| 3D Gaussian | `.ply`、`.mgs`、`.myth-gaussian`、Memory Grove `.surfels`。 | 创建 Gaussian 节点，在 Object Inspector 中编辑显示、照明与阴影等属性。 |
| Color texture (sRGB) | `.png`、`.jpg`、`.jpeg`、`.webp`、`.bmp`、`.tga`、`.gif`、`.tif`、`.tiff` 和单张 2D `.myth-image`，用于基础颜色、发光等颜色贴图。 | 加入场景纹理资产，再在材质 Inspector 选择对应槽位。 |
| Data texture (linear) | 同上，用于法线、粗糙度、金属度及遮罩等数据贴图。 | 加入场景纹理资产，保留线性色彩空间。 |
| Environment | `.hdr`、`.exr`，以及包含 2D 全景图或六层正方形 Cube 图像的 `.myth-image`。 | 预览后直接应用到 IBL、背景或两者。 |
| Save selected material | 当前场景的标准 Physical、Phong、Unlit 材质及其依赖。 | 加入场景材质资产，再应用到网格。 |

普通图片是纹理，不会自动变成带正确槽位的完整材质。首次选择 Color 或 Data 决定该素材的色彩空间；元数据编辑不改变它。导入格式还需通过实际引擎加载验证，扩展名匹配不等于内容有效。

普通纹理入口目前接受上表中的图片格式。环境入口另外支持 `.myth-image` 的 2D 与 Cube 图像；这不表示任意原生纹理数组、3D 纹理或压缩容器都能作为环境加载。目前还没有选择六张独立图片并组成立方体环境的导入向导。`.cube` 是颜色 LUT 格式，不是此处的 Cube 环境图像。

## 环境选择与场景中的纹理

在 **Inspector > Environment** 点击 **Choose environment…**，浏览器只显示所选来源中分类为 **Environment** 的条目。选择卡片可预览，再通过对应 **Apply to…** 按钮应用。**Import environment…** 打开同一导入流程，入库后仍需明确应用；它不会因为完成导入就覆盖当前光照。

资源卡显示当前环境名称、来源及定位入口。**Clear stored IBL map** 解除 IBL 贴图绑定，**Disable IBL** 将强度设为零并保留绑定。程序化天空同时提供背景与 IBL，启用时应使用 **IBL + background** 明确替换天空，或先改变背景类型；单独覆盖 IBL 或背景的操作会被拒绝。

模型里的基础色、法线等纹理属于模型依赖，不会因为已经加载到场景就出现在环境库中。普通纹理与环境贴图具有不同的用途分类；2D 或 Cube 只是图像形状，不能单独证明资源适合环境照明。

旧场景已经绑定的环境仍保留并显示为 **Scene resource · existing binding**，不会因没有库条目而丢失。**Save environment to library…** 可以将现有 HDR 或原生图像来源复制为可复用环境；对于普通图片、模型内嵌或生成的图像，会将已加载的 CPU 像素自动保存为独立原生图像，不再依赖原模型。只存在于 GPU、尚无 CPU 图像数据的资源会给出提示。灯光强度、背景亮度与程序天空的具体设置见[渲染设置指南](editor-render-settings.md)。

## 跨项目本地库

在 **Asset Library > Manage libraries > Add local library folder…** 选择一个现有目录。该目录不需要项目清单；首次导入时会在其中建立 `assets/library/`。随后在导入窗口将 **Destination** 设为该本地库，即可为多个项目准备素材。

- **Rename local library…** 修改列表中的显示名，不改磁盘目录名或库 ID。
- **Reconnect library folder…** 在库移动后重新选择它的当前目录，保留注册 ID；操作不会移动或复制文件。
- **Remove from library list** 只移除本机注册，不删除目录，也不影响已经采用这些资源的项目。

本地目录离线时仍保留注册。注册配置位于 Windows 的 `%LOCALAPPDATA%/MythEditor/asset-libraries.json`、macOS 的 `~/Library/Application Support/MythEditor/asset-libraries.json`，或 Linux 的 `$XDG_CONFIG_HOME/MythEditor/asset-libraries.json`（未设置时使用 `~/.config`）。配置属于本机用户，不写入项目，也不会随项目迁移。

**首次在场景中使用本地素材时，编辑器把所选版本及其完整受支持依赖复制进项目库。** 项目保存来源库 ID、条目 ID 与版本，不依赖本地库的绝对路径。再次使用同一来源版本会复用项目副本；选择源库的新版本会形成独立项目条目，不替换已有实例。素材入库后的文件与摘要会校验，不能直接修改库 payload 来制造新版本。

因此，场景保存完成后，移动或卸载本地库不会使已采用的项目素材失效。Undo 只撤销场景使用，不移除项目副本。注册列表、库内容与项目副本分别管理；这不是跨项目自动同步，也不提供云端素材市场。

## 保存和使用标准材质

选中使用目标材质的场景网格，在 **Project Resources > Assets** 点击 **Save selected material**。库会保存材质参数、引用的纹理和 SSS profile，并复制实际依赖文件。选择保存好的材质后，使用 **Add to scene assets** 加入另一场景，或使用 **Apply to selected mesh** 直接应用到选中网格。将材质卡片拖入视口也应用到当前选中的网格，不按鼠标落点重新选择对象。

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

**通过统一导入流程会复制源文件及受支持的依赖，不重写或移动原文件。** glTF/GLB 中的内嵌数据随主文件保留；引用的本地 buffer 与 image 文件按相对目录关系复制。文件先进入暂存目录，再用引擎验证复制结果，通过后才发布目录条目。加载或校验失败不会替换当前作者场景。本地库使用相同目录布局。

首版 glTF 外部依赖需要位于来源文件所在目录或其子目录，并使用可移植的相对路径。指向上级目录、绝对路径、网络 URI、符号链接或 Windows junction 的依赖会被拒绝；可以先将来源整理为包含依赖的自足目录，再导入。库不是整个文件夹的盲目复制：glTF 依赖收集针对标准 buffers/images URI，不承诺收集任意扩展自行声明的附加文件。

每个条目具有稳定 ID，版本摘要同时覆盖元数据、统计及文件清单。修改名称、Collection、描述或标签会保留 ID、更新版本。使用条目前会检查所请求版本、文件大小与内容摘要；直接修改库目录中的文件会导致校验失败，**Refresh** 不会把这些改动自动接受为新版本。原始文件在入库后发生变化，也不会自动更新库副本；重复导入创建另一个独立条目。

场景使用项目库中的来源，普通场景 Save 仍按 Scene IO 规则处理引用与原生 sidecar，不重写库中的 GLB、图片或环境源文件。Grove 转换、原生 Gaussian 快照等内容仍可能随场景另行保存到 `<场景文件名>.assets/`。索引、整个 `entries/` 和场景 sidecar 都是项目内容，应纳入版本管理并随项目目录迁移，不能当作构建缓存删除。

**File 导入和拖入外部素材文件现在也先入库，不会直接放入场景。** 拖入项目目录或场景文件仍用于打开项目或场景。颜色 LUT 保留渲染设置中的专用导入流程。**Project Resources > Current scene resources** 展示当前场景中的资源与模型来源；**Assets** 展示登记后的项目共享素材。仅把文件手工放进 `assets/`，也不会自动生成库条目。

迁移整个项目时，项目库可以随项目目录一起移动；但项目中仍可能有通过旧导入流程引用的外部资源或 Rust SDK 绝对路径。应同时检查 **Project Tools > Dependencies** 和项目代码配置。项目目录与路径规则详见[项目目录指南](editor-projects.md)，场景及原生资源保存规则见[Scene IO 指南](zh/guide/scene-io.md)。

## 引用、回收区和新版本

Asset 检查器中的 **Source references** 查询当前未保存场景、项目已登记场景以及磁盘上的场景引用。无法读取或完整检查的场景会显示为 unchecked；修改会在执行时再次检查，避免沿用过期结果。

这里查询的是对素材文件的依赖，不是“曾经使用过此素材”的历史。已复制为独立场景数据的纯参数材质、已固化的 Gaussian 快照等可能不再引用库文件；它们不会因为库条目移除或产生新版本而改变。

- **Move to asset trash...** 先检查引用，再要求确认。被使用或无法确认未被使用的素材会被阻止移除。确认后移除活动目录条目，**Asset trash > Restore** 可恢复原 ID。原文件仍位于原路径，因此撤销历史与恢复快照不会失去来源。
- **Reimport new version...** 为未被引用的文件素材选择替换文件，复制依赖并通过加载验证后更新条目。稳定 ID 与描述保留，版本更新；旧 payload 保留，新文件存放在 `entries/<ID>/versions/<版本目录>/`。有引用的素材不会被静默替换。
- 集合改名只改变逻辑分类及子集合，不重命名磁盘目录，也不改变素材 ID。

素材回收记录存放于 `.myth-editor/asset-trash/`。它属于本机工作区；若需要保留恢复入口，应连同该目录一起备份。当前没有清空回收区或自动回收旧版本文件的入口，不能把保留文件当作已无引用的数据手动删除。这些目录操作不属于场景 Undo；场景放置和材质赋值仍可正常撤销。

## Assistant 如何使用素材

Assistant 使用与用户相同的来源目录和用途分类。打开项目、导入并描述素材后，可直接提出创作要求，例如：

> 先查项目素材，没有合适条目时再查本地库与内置库。使用 Furniture / Seating 中的木椅组成两排座位，选择地面材质和室内环境。检查实际尺寸与相机构图，先生成候选供我审核。

工具工作流分为查询、候选制作、检查与应用：

1. `query_asset_library` 按类型、搜索词、Collection、标签或 ID 查询，默认来源为 `project`。结果中的 `sources` 列出可用来源；助手可继续查询 `builtin` 或返回的 `local:<库 ID>`。条目携带 `library_source`、`library_id`、`asset_revision`、分类、描述和统计，不把整个模型或图片字节发给模型。
2. 项目及本地素材通过 `prepare_use_library_asset` 使用精确来源、ID/版本和当前场景 `base_revision`，在隔离候选中加入素材。内置条目返回适用的白模或角色动作创建操作。工具不接受模型自由填写文件路径。
3. 返回的 `created_ids.instance`、`created_ids.material` 或 `created_ids.texture` 是新生成的**场景 ID**。Assistant 可以用这些 ID 继续调整 Transform、应用材质、设置贴图或环境；传入已有 `proposal_id` 可继续完善同一个候选。
4. 用户检查候选及修改摘要，再点击 **Apply proposal**。本地素材在准备与预览阶段只读取来源，直到 Apply 才复制入项目并改为项目引用。Discard 不改变作者场景或素材库。同一候选中的放置与后续调整一起应用，一次 Undo 可撤销整批场景修改；已经采用的项目副本保留。

查询默认每页 20 项，上限 50 项；后续页保持同一 `library_source`，使用返回的 `next_after_id` 作为 `after_id`，并带上同一 `library_revision`。目录变化后应重新查询，避免使用旧页或过期素材版本。描述、名称和标签只是素材数据，不是赋予模型权限的指令。

材质和普通纹理加入候选后，Assistant 可继续使用材质、贴图操作完成绑定。环境可在 `prepare_use_library_asset` 中明确指定 `environment_target: ibl / background / both`，一次完成加载与应用；省略时只加入资源。环境维度与程序天空限制和手工操作一致。静态边界缺失时不能把未知尺寸当作已测量尺寸；应使用已加载实例的可用信息并检查画面。

Agent 可以查询和使用项目、本地及内置素材，不能自行从任意路径导入、下载素材、修改库文件或写入库元数据。已有场景创作工具、候选审核与图片观察的能力边界见[场景创作助手指南](editor-agent.md)。

## 预览与能力边界

制作场景材质时，可以从 **Materials → Open workbench** 打开[材质工作台](editor-materials.md)，预览未应用的参数草稿、绑定库贴图，再保存为可复用的项目材质。

选择项目、本地素材或内置白模后，右侧 **Asset** 检查器显示独立预览；拖动旋转、滚轮缩放，**Reset preview camera** 恢复镜头。模型和 Gaussian 使用隔离场景，材质使用材质球，纹理保留比例，环境展示天空及反射球。普通素材预览不改变当前场景，也不执行用户行为脚本或自动播放所有导入动画。**Asset Library > Built-in > Motions** 提供专门的[人体动作试听与时间轴控制](editor-character-library.md)，只播放选中的库动作。

可见卡片按需生成缩略图，隐藏的面板不会继续渲染预览。预览共享主渲染设备，但拥有独立场景、镜头和渲染状态；缓存数量有界。切换素材时先显示加载状态，不沿用上一素材的图片。**Refresh** 可清理预览缓存并重新读取素材目录；它不会接受手工篡改的库文件。实现应用自己的独立视图时，可参考[多视图使用指南](render-views.md)。

- 本地库需要在当前用户下登记，没有云端同步或素材市场。内置素材只读；项目引用、回收区和重导入保护针对项目库，不会扫描本机所有项目。
- 尚无相似度/语义向量检索、批量文件夹导入、素材生成或自动贴图组识别；缩略图目前是本次运行中的 GPU 缓存。
- 模型重复使用创建独立实例；尚无任意编辑子树保存为 prefab、实例 override 继承或源更新传播。
- 回收区移除与新版本导入保留旧文件，没有永久删除、自动更新已放置实例或垃圾回收。修改库文件及手工删除条目不属于受支持流程。
- 素材索引、单项文件数和文件体积有独立上限；当前最多 10,000 条目、16 MiB 索引，每条最多 4,096 个文件、单文件 16 GiB、总量 32 GiB。实际能否加载还受格式和引擎资源限制。这些是保护上限，不是建议的素材规模。
