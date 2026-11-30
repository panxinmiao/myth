# Myth 项目目录与开发工作流

Myth Editor 以**项目目录**作为创建、打开和保存项目的入口。项目中的 `project.myth-project.json` 是编辑器管理的元数据文件，记录项目身份、场景目录、启动项和共享配置；日常操作无需为它选择文件名。

项目包含多个独立场景。场景保存对象、材质、动画、灯光、镜头和行为实例；Rust 源码定义可执行行为；编辑器本地状态另行存放。目录结构不会把场景数据、项目代码和当前播放状态合成一个存档。

## 标准目录

```text
MyProject/
  project.myth-project.json
  README.md
  .gitignore
  scenes/
    main.mythscene
    main.mythscene.assets/       # 按需生成的原生二进制资源
    studio.mythscene
    studio.mythscene.assets/
  assets/
    models/
    textures/
    environments/
    library/                    # 首次导入项目素材时生成
      index.json                # 分类、标签、稳定 ID 与资源版本
      entries/                  # 素材及其完整受支持依赖
  code/                         # 普通项目按需创建，演示项目包含宿主
    Cargo.toml
    Cargo.lock
    src/
      main.rs
      behaviors.rs
      generated_behaviors.rs    # 创建自定义行为后生成
      behaviors/
        camera_motion.rs
  .myth-editor/                 # 按需生成的本地工作区
    project.json
    recovery/
    preview/
    build/
```

| 路径 | 用途与保存规则 |
| --- | --- |
| `project.myth-project.json` | 固定项目清单。保存 ProjectId、显示名、SceneId 与相对场景路径、启动场景、共享渲染设置和可选 Rust 构建配置。当前项目 schema 为 1。 |
| `scenes/` | 默认场景目录。清单可登记项目目录内的其他场景路径；每份场景保持独立作者状态。 |
| `<场景文件名>.assets/` | 场景 Save 生成的原生几何、图片、动画和 Gaussian 等二进制数据。它是场景内容，应随场景保存和迁移，不是可随意删除的构建缓存。 |
| `assets/` | 共享源模型、纹理、HDR、LUT 等的推荐位置。子目录由用户按内容需要组织；新模板只创建 `assets/` 本身。 |
| `assets/library/` | [项目素材库](asset-library.md)管理的索引与文件副本。多个场景和 Assistant 共享，随项目迁移；属于项目内容，不是缓存。 |
| `code/` | 可选 Rust 应用。普通项目首次创建 Behavior 或初始化 Rust 模板时生成；已有代码可通过 Run settings 绑定。 |
| `.myth-editor/` | 编辑器本地偏好、恢复快照、临时预览和默认构建产物。新项目的 `.gitignore` 排除此目录，也排除 `code/target/`。 |
| `README.md`、`.gitignore` | 新建项目自带的使用说明与版本管理默认规则。打开旧项目不会补写或覆盖已有文件。 |

`code/Cargo.lock` 应随应用源码保留。场景 sidecar、源资产和作者代码均应纳入项目版本管理；`.myth-editor/recovery/` 虽属本地状态，仍可能包含尚未正式保存的恢复内容，应先确认或正常保存恢复场景再清理。

## 创建、打开与保存

1. 使用欢迎页或 **File > Projects... > New project...**。填写显示名、父目录和模板；默认自动创建项目子目录，向导会显示最终路径。也可关闭创建子目录，使用已有的空目录。点击 **Create project** 后生成标准清单、`scenes/main.mythscene`、`assets/`、README 和 `.gitignore`。Empty 是空场景，Basic 3D 包含基础相机、灯光和对象，演示模板包含对应示例。
2. 使用 **File > Open project folder...** 选择已有项目根目录，也可将目录拖入编辑器。Project 面板显示根目录；悬停可查看实际清单路径。
3. 在 **Project Resources > Scenes** 新建、加入、打开或复制场景。通过 **Set startup** 指定默认场景；重新打开时优先恢复该项目记住的有效最近场景，否则使用启动项。
4. **Save project** 更新当前目录中的项目清单，不再弹出 JSON 文件选择器。修改项目显示名不会改目录名。**Close project** 结束项目编辑，并保留独立场景工作入口。

新建项目先在相邻临时目录准备场景、原生资源及模板，完成后发布到选定目录。创建失败保留当前作者会话，不留下可误当成成功项目的半成品；可以修正资源或路径后重试。目标目录有已有内容时不会被覆盖，应使用 Open 或另选空目录。

**Projects** 保存最近项目列表。移除最近记录只影响这个列表，不删除项目目录或资源；缺失的项目也会保留记录并提示重新定位。项目显示名与目录名分别处理，修改显示名不会重命名文件夹。取消创建向导不会写入项目文件。

底部 **Project Resources** 管理当前项目的资产、场景和源文件；**Asset Library** 统一浏览项目、本地共享库和内置素材。两个面板中的项目资产使用同一份目录。**Project Tools** 集中放置依赖检查、模型重导入和恢复记录，不再与日常资产浏览混排。

**项目与场景分别维护修改状态。** Save project 不替代场景 Save / Ctrl+S。保存已登记的当前场景时，会同时提交待保存的清单修改。创建、加入、复制和移除场景条目也会保存相应清单。切换场景、打开或关闭项目时沿用未保存修改保护。

场景 **Save scene to new location...** 更新当前条目路径并保留 SceneId；**Duplicate active...** 才生成独立的新 SceneId。移除条目不删除磁盘场景或资源。已有场景保存仍按“先写场景及侧文件，再提交清单”执行：若后一步失败，已写出的场景文件可能保留，错误会说明部分完成的状态。

当前没有 Project Save As 或一键项目打包。项目可以包含独立场景编辑会话；保存独立场景不会自动登记到项目，需要使用 **Add existing...**。

同一项目应只保留一个写入会话。清单保存会原子替换该文件，多个会话的清单修改不会自动合并。在其他进程中修改清单后，先确认本会话的未保存变更，再重开项目以读取最新清单。

命令行也接受项目目录或独立场景文件：

```powershell
cargo run -p myth_editor --release -- "D:/Projects/MyProject"
cargo run -p myth_editor --release -- "D:/Projects/MyProject/scenes/main.mythscene"
```

## 在项目中编写 Rust 行为

普通项目不强制包含 Rust 代码。通过 SceneLogic 的 **New Rust behavior...** 创建首个自定义类型，或在 **Run settings > Create Rust project template** 初始化宿主，即可建立 `code/`。初始化前核对 **Myth SDK root**；已有 `code/` 不会被覆盖，已有应用可用 Manifest / Package / Binary 接入。

- `code/src/main.rs` 是应用入口。
- `code/src/behaviors.rs` 提供手写注册及模板行为；演示模板还在此显式安装所需 codec 和渲染适配器。
- **New Rust behavior...** 在 `code/src/behaviors/<module>.rs` 建立独立类型，并维护 `code/src/generated_behaviors.rs` 的注册入口。同一类型可创建多个独立实例。
- 打开 `code/Cargo.toml` 即可使用 Rust IDE。编辑器也提供源码查看和编辑入口，具体操作见[行为组件指南](behavior-components.md)。

项目保存的 `rust.manifest`（通常为 `code/Cargo.toml`）相对项目根目录，必须位于项目内。`package` / `bin` 是 Cargo 名称。设置完成后点击 **Save project**。

**Build / refresh behaviors** 构建并导入类型目录，之后可在场景中添加和编辑自定义 Behavior。**Play project** 构建并在独立宿主预览当前已 Apply、可以尚未保存的场景。停止播放、修改 Rust、重新 Build / Play 即可检查新代码，无需重启编辑器。打开或保存项目不会自动运行项目代码。

**Viewport preview** 继续用于编辑器内已注册行为和动画的快速预览，缺失的项目实现会明确提示并跳过。启动项目前决定打开项目时的默认场景；两个预览入口都使用当前编辑场景，尚未实现项目级运行时场景调度。

### 预览 SDK 的归属与旧代码升级

[`myth_preview`](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/crates/preview/README.md) 由编辑器工具链维护，源码位于 `demo_apps/editor/crates/preview`。它供用户 Rust 应用链接，crate 名、`myth_preview::run(...)` 和预览协议保持不变；普通引擎应用无需依赖它。`myth_project` 仍是独立的项目格式与工具库，不依赖编辑器 UI 或 GPU。

旧项目若仍引用已迁走的 `crates/myth_preview`，应修改自己的 `code/Cargo.toml`：

```toml
[dependencies]
myth_preview = { path = "D:/myth-engine/demo_apps/editor/crates/preview" }
```

该示例路径应替换为本机 SDK 位置。编辑器不会静默重写已有源码或依赖；遇到旧路径会提供修复说明。项目清单使用相对路径，并不意味着 Cargo 中的 SDK path 依赖能自动跨机器使用。

## 资源位置与项目迁移

场景清单中的路径相对**项目根目录**，场景里的资源 URI 相对**各自场景文件所在目录**。例如：

```text
项目清单登记：scenes/main.mythscene
场景引用模型：../assets/models/character.glb
场景引用原生动画：main.mythscene.assets/<内容标识>.myth-animation
```

通过 File、素材库或拖放导入外部 GLB、纹理、HDR、PLY 等素材时，统一导入窗口默认复制到项目素材库，也可选择本地共享库；导入本身不放置对象。首次在项目中使用本地库素材时，会复制所选版本及受支持依赖到项目，避免项目依赖另一处本机目录。普通 Save 不重写原始来源文件；手工放入 `assets/` 的文件仍需导入登记，才会被素材库和助手发现。

本地库的注册目录、显示名和可用状态属于用户配置，不存入项目。搬迁项目时需带上 `assets/library/` 中已经采用的副本，无需同时搬迁本地库注册配置。旧场景及手工编写的资源仍可能引用项目外路径，应使用 Dependencies 检查；统一素材导入不会自动迁移所有历史引用。

程序化资源、编辑过的密集动画和原生 Gaussian 等按 Scene IO 规则保存为场景 sidecar；资源详情见[Scene IO 指南](../guide/scene-io.md)。资产浏览器的 Collection 是逻辑分类，调整集合不会移动磁盘文件。

迁移项目时应携带整个项目目录，保持场景和 sidecar 的相对位置，同时携带或修复仍在目录外的源资源。检查 **Project Tools > Dependencies**，必要时通过 **Replace path...** 修复引用，再确认 Cargo 的 SDK 依赖路径。仅复制项目目录不能保证一个原本依赖外部文件的工程可独立运行，也不会生成独立发布包或可执行程序。

## 旧项目兼容

打开目录时采用以下发现规则：

1. 优先使用根目录的 `project.myth-project.json`。
2. 没有标准清单时，允许自动打开唯一的 `*.myth-project.json`。
3. 存在多个旧清单时不猜测项目。将具体清单文件拖入编辑器，或使用命令行指定该文件：

```powershell
cargo run -p myth_editor --release -- "D:/OldProjects/portrait.myth-project.json"
```

显式旧清单路径继续打开对应项目。Save 写回原清单路径，场景、源代码和文件名保持原位。项目清单仍使用 schema 1，场景格式独立演进。当前编辑器会把下一次保存的场景写成 v11。

升级已在旧编辑器中使用的项目时，先复制整个项目、外部源资源和仍需保留的本地恢复快照。打开副本后，在 **Project Tools > Dependencies** 核对源文件，打开实际使用的每个场景再分别保存。关闭后从副本目录重开，核对清单的 SceneId 与启动项，以及保存后的动画、材质和地形绑定。给只支持 v10 或更早场景的编辑器保留升级前的备份。 [Scene IO 升级步骤](../guide/scene-io.md#升级旧场景)

工作目录中的 `.myth-editor/workspace.json` 分别记录资源浏览目录与正式项目目录。旧 `last_manifest` 记录继续可读；显式选择非标准旧清单时保留定位提示，因此多个旧项目共用目录也能恢复正确项目。新标准项目记住目录。`ProjectId` 用于区分最近场景，项目显示名相同也不会混淆记录。

## 生成示例工程

在仓库根目录执行：

```powershell
cargo run -j 1 -p myth_editor --example behavior_project
cargo run -j 1 -p myth_editor --example project_portrait
cargo run -j 1 -p myth_editor --example showcase_projects
```

| 示例 | 默认项目目录 |
| --- | --- |
| Rust Behavior Workshop | `target/behavior-project/` |
| Portrait 三种光照 | `target/m6a-portrait-project/` |
| 六个 Showcase | `target/showcase-demo-projects/<slug>/`，每个 slug 是独立项目 |

新生成项目均使用 `project.myth-project.json`。示例遇到已有可识别项目时打开验证，不覆盖修改；可以通过命令后附加 `-- "D:/MyProjects/Example"` 更换输出位置，其中 `showcase_projects` 将该位置作为六个项目的父目录。

编辑器内 **File > Create demo project** 使用同样标准目录，自动提供场景与 `code/` 宿主。演示资源仍来自仓库中的 GLB/HDR 等源文件，项目生成不自动把它们归档至 `assets/`。效果与参数见[Showcase 对照](showcase-projects.md)和[制作参考](showcase-authoring.md)。
