# 编辑器快速开始

Myth Editor 当前面向原生桌面。先取得引擎源码并安装 Rust 1.92 或更新版本。视频导出另需 PATH 中的 ffmpeg（libx264）和 ffprobe。首次打开旧项目时，从项目副本开始验证场景升级。 [项目升级步骤](projects.md#旧项目兼容)

## 启动

在仓库根目录执行：

```powershell
cargo run --locked -p myth_editor --release
```

应用优先恢复记住的工程；没有可恢复项目时显示 **Projects** 欢迎窗口，可新建、打开或选择最近项目，也可继续编辑独立示例场景。**File > Projects...** 随时打开该窗口；从最近列表移除记录不会删除项目文件。也可以指定项目目录或已有场景：

```powershell
cargo run -p myth_editor --release -- "./projects/MyProject/scenes/main.mythscene"
cargo run -p myth_editor --release -- "./projects/MyProject"
```

首次编译会构建引擎和图形依赖，耗时长于后续启动。


## 基本工作流

1. 在 **Projects** 中新建或打开工程，再用 **Project Resources > Scenes** 管理场景。也可使用 `File > New scene` 创建独立场景，或通过 `Open scene...` 打开 `.mythscene`（兼容旧 `.myth-scene.json`）。
2. 使用 `Add` 创建节点、几何体、相机或灯光。内置白模位于 **Asset Library**；可复用素材先导入项目库或本地库，再通过 Inspector 使用或拖入视口。导入、实例化和文件复制规则见[素材库](asset-library.md)。
3. 在左侧 `Hierarchy` 中选中节点，或在视口中点击可拾取的对象。搜索框按节点名称和 ID 过滤结果。
4. 使用视口 Gizmo 或右侧 `Inspector` 修改对象。`Object`、`Material / Texture` 和 `SceneLogic` 标签分别提供对象属性、资源编辑及场景逻辑。
5. 使用 `Viewport preview` 快速检查动画和内置行为，或用 `Play project` 在独立窗口运行项目 Rust 行为；动画面板的 `Play selected` 播放所选动作。停止预览后用 `Save` 或 `Save scene to new location...`（Save As）保存。项目运行配置见[行为组件指南](behavior-components.md)。

节点属性面板支持名称、可见性和局部位置、旋转、缩放。相机面板提供投影、视场角、裁剪距离等参数，并可指定场景相机。灯光面板提供颜色、强度、阴影开关及对应类型的基础参数。网格面板提供渲染和阴影开关；内置材质面板提供基础颜色，以及 Physical 材质的粗糙度、金属度等参数。

`File > New empty scene` 创建没有模型、相机或灯光的场景；若当前已有工程，新场景直接加入工程。通过 `Add` 逐项准备对象、相机与灯光，再按普通流程保存。希望先观察完整配置时，可以从[演示工程](showcase-projects.md)开始。

底部 **Project Resources** 分为 **Assets**（项目素材）、**Scenes**（项目场景）、**Source files**（磁盘源文件）与 **Current scene resources**（当前场景引用的资源）。**Asset Library** 统一浏览 Project、Local 和 Built-in 素材；**Project Tools** 集中显示 Dependencies、Model imports 与 Recovery。Materials、Animation、Previs、Assistant 和 Log 保留各自工作区。

项目素材支持 Grid / List、集合与类型筛选、搜索和收藏。Source files 按真实目录浏览，选中文件后可在 Inspector 导入项目；场景文件可双击打开。Current scene resources 继续支持按 Type / Source / Collection 分组、List / Tiles、模型重复放置和已有实例定位；其中的 Collection 是可撤销的场景元数据，不移动磁盘文件。Materials 集中管理场景材质。日志记录编辑器操作与错误，不接管引擎的完整日志输出。

顶栏保留全局菜单、项目/场景上下文和场景播放控制，`Window` 提供各工作区入口。移动、旋转、缩放和 Local/World 放在视口左上；相机、比例及辅助显示收进右上相机图标菜单。`Editing`、`Animation pose`、`Playing` / `Paused` 区分当前模式。编辑工具仅在场景编辑和姿态制作时显示。

Animation 标题栏的 `Maximize` 扩大时间轴工作区，`Restore` 返回原面板高度；`Reset layout` 恢复动画面板默认高度。面板高度、时间轴列宽及筛选属于会话布局，不写入场景文件。数值和曲线编辑集中在右侧 Inspector。

动画、轨道、节点和资源引用的名称默认最多显示 32 个字符，长名保留首尾并以 `…` 省略中间；较窄的控件还会按宽度截断。悬停查看完整名称及 ID。实际名称、搜索内容、动画绑定和保存数据保持完整；名称输入框仍编辑完整内容。路径列使用稍长的显示预算，避免挤压其他操作。

## 继续创作

- [视口、相机与快捷键](viewport.md)
- [项目目录与多场景](projects.md)
- [素材库](asset-library.md)与[材质工作台](materials.md)
- [动画制作](animation.md)、[场景动画编排](sequences.md)与[镜头预演](previs.md)
- [Rust 行为与项目运行](behavior-components.md)
