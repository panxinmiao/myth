# Scene assistant：编辑器场景助手

Scene assistant 根据自然语言使用编辑器的结构化工具查询场景、准备修改，并把候选结果显示在视口中。场景仍由同一份 `SceneDocument`、资源引用规则和 Undo 历史管理；模型不会直接改写场景文件，也不拥有另一套场景表示。

当前版本适合搭建展示场景、调整对象布局和标准材质、布置灯光与镜头、制作对象或相机的 TRS 动画，以及设置环境照明、背景和基本后处理。它是一个有明确能力范围的创作助手，暂不覆盖编辑器的全部功能。

助手遵循[整体选择与编辑锁](editor-object-groups.md)：查询节点返回整体根节点、自身锁及继承锁来源。“移动人物／柜子”默认操作整体，明确的零件编辑保留零件 ID。受锁保护的修改会被拒绝，助手不会自动解锁；候选准备与最终 Apply 都检查这些约束。

人体动作可以进一步排成[场景动画序列](editor-sequences.md)：`query_sequences` 查询排期，`prepare_sequence` 创建／修改序列，或把“走到桌边后待机”生成可编辑的位移、行走和待机过渡轨道。`preview_sequence` 按场景时间检查，随后可查询姿态及截图；原有 `preview_animation` 继续用于单片段试听。Sequence Shot 使用同一求值规则，避免各自播放动作导致到达后仍循环行走。

镜头预演已接入底部 **Asset Library** 的 24 种分类白模：`list_greybox_library` 查询同一目录的尺寸、标签和创建 ID，`create_proxy` 组装原生可编辑节点。Shot 创建、更新、删除、查询继续复用候选审核；`frame_subject` 计算基础几何构图，`describe_shot` 检查实际包围范围的投影。局部请求可用 `scope` 限定既有节点与 clip，越界整批拒绝。Apply 后仍为一次 Undo，不自动保存或导出。使用与边界见[白模库与摄影构图](editor-greybox-photography.md)。

Assistant 与用户共享 **Asset Library** 的[项目、本地及内置素材](editor-asset-library.md)。`query_asset_library` 默认查询项目，结果中的 `sources` 提供已登记的本地库与内置来源；继续查询时使用对应 `library_source`。项目或本地模型、3D Gaussian、材质、纹理和环境通过 `prepare_use_library_asset` 按精确来源、ID 与版本加入隔离候选，内置条目提供对应的白模或角色动作创建操作。环境可用 `environment_target` 明确应用到 IBL、背景或两者，并遵循与手工编辑相同的语义分类和程序天空限制。

候选中返回的场景资源 ID 可继续用于材质、贴图和环境操作，多次修改沿用同一个 proposal。准备、预览或 Discard 本地素材候选不会写入项目库；**Apply proposal** 才复制所需资源及依赖，转换为项目引用。Apply 后一次 Undo 撤销场景修改，已经复制的项目素材保留。用户通过统一导入窗口选择项目或本地库，导入不自动放置对象；单纯浏览 Source files 也不会登记素材。

## 连接模型服务

打开底部的 **Assistant** 标签，或使用 **Window → Scene assistant**。展开 **Model connection**：

1. 在 **Service** 中选择 **OpenRouter**、**OpenAI** 或 **DeepSeek**，编辑器自动填写接口地址。其他兼容服务和本机服务使用 **Custom / local**。
2. 将密钥粘贴到 **API key**。输入稳定约 0.6 秒或离开密码框后，编辑器自动查询模型列表；也可以点击 **Refresh models**。查询过程不阻塞场景编辑，可用 **Cancel model query** 取消。
3. 打开 **Available models**，按名称或 ID 搜索并选择模型。选择后使用服务返回的完整 ID；编辑器不会自动替您挑选或切换模型。
4. 点击 **Save connection**，在本机记住该服务的地址、模型、环境变量名、运行限额、预览图发送权限和密码框中的密钥。下次启动恢复最后保存的连接，切换项目不会改变它。修改模型或连接参数后，再次点击此按钮更新保存值。
5. 需要视口观察时勾选图片权限，然后输入创作要求并点击 **Send**。点击 **Save connection** 可记住该连接的图片权限，重启或重新选择已保存连接时恢复。

| 设置 | 含义 |
| --- | --- |
| Service / Base URL | 预设提供固定服务地址；Custom 可填写 OpenAI 兼容 Chat Completions 的 API 根地址，也接受完整的 `/chat/completions` 地址。模型查询使用同一根地址的 `/models`。 |
| Available models | 服务实时返回的模型，可按名称或 ID 搜索。已明确不支持工具调用的模型不可选择；模型能力未提供时显示未知，不凭名称推断。 |
| API key | 可直接粘贴密钥的密码框，也显示从本机恢复的密钥（掩码）。优先于环境变量。没有点击 Save connection 时，粘贴值只存于本次进程。Clear 只清空当前输入，不删除已保存密钥。 |
| Saved connections | 选择已经保存的服务，恢复该地址的模型设置和对应密钥；不同服务地址的密钥互不复用。最多保存 32 个端点。 |
| Save connection | 保存本机连接；Windows 同时将密码框中的密钥存入当前用户的 Credential Manager。密码框为空时保留已有密钥，不会把环境变量的值复制到凭据存储。 |
| Restore saved key | 为当前地址重新读取本机密钥，不发起网络请求。自定义地址填写完成后可使用。 |
| Forget saved key | 删除当前地址的本机密钥并清空输入；保留服务配置和环境变量。若仍配置了环境变量，后续请求可以继续使用该变量。 |
| Advanced connection → Key environment variable | 未填写会话密钥时，从编辑器进程环境读取的变量名称，例如 `OPENROUTER_API_KEY` 或 `OPENAI_API_KEY`。这里填写变量名，不填写密钥。修改后点击 Refresh models。无需鉴权的本地服务可将两处都留空。 |
| Advanced connection → Manual model ID | 服务未实现模型列表接口、列表缺少别名或希望手动指定模型时使用。保留已有配置的模型 ID；查询失败不会自动替换它。 |
| Allow this connection to send viewport images | 允许该连接发起的运行调用视口截图工具；所选模型需要支持图片输入。随 Save connection 按服务保存，重启后恢复；新连接及缺少该字段的旧配置默认关闭。 |

原生编辑器支持系统剪贴板：文本框获得焦点后可用 **Ctrl+V** 粘贴、**Ctrl+C** 复制、**Ctrl+X** 剪切（macOS 使用 Command）。密码框支持粘贴，但不将密码复制到剪贴板。输入会话密钥后即可 Send，无需重启编辑器。

如果选用环境变量方式，请在启动编辑器的环境中设置密钥变量。在另一个终端或系统设置中修改环境变量，已经运行的编辑器进程不会自动获得这个变化；从配置好环境的终端重新启动编辑器即可。

OpenRouter 预设使用 `https://openrouter.ai/api/v1`，按其[模型列表接口](https://openrouter.ai/docs/api/api-reference/models/get-models)读取 ID、显示名称、工具调用与图片输入能力和上下文长度。[OpenAI](https://developers.openai.com/api/reference/resources/models/methods/list) 与 [DeepSeek](https://api-docs.deepseek.com/api/list-models/) 的基本模型目录可能不包含完整能力信息；此时需要自行确认所选模型支持 Chat Completions 和工具调用。

获取模型目录仅发送鉴权信息，不发送场景、对话或视口图片。选择服务或粘贴密钥会触发查询；启动编辑器仅恢复本机配置与密钥，不会自动联系服务。模型目录是会话内缓存，切换服务或密钥后失效。目录中的模型不保证当前账户拥有调用权限、余额或可用额度。

如果服务明确标注所选模型不支持工具调用，编辑器会阻止 Send；如果明确不支持图片输入，则需要取消图片权限或选择其他模型。手动填写或能力未知的模型仍可尝试调用。模型查询失败时，可以重试或展开 Advanced connection 手动填写 ID。

HTTP 错误会显示状态对应的处理建议，以及经过长度限制和密钥脱敏的错误消息、类型、代码和参数，并尝试遮除回显的消息原文。OpenRouter 的 `Provider returned error` 只是外层提示：编辑器还会读取服务名称、错误分类，以及结构化 `metadata.raw` 中的上游 `error.message/type/code/param`，以 `upstream.*` 显示真正的参数或工具 Schema 错误。完整原始响应、请求头、请求正文及其他元数据不显示；诊断文本总计不超过 4 KiB。

例如，400/422 提示检查模型 ID 与参数，401 提示检查密钥，402 提示检查服务账户余额，429 提示额度或频率限制。模型目录查询成功只证明目录接口可用；创作请求还包含工具定义，上游也会校验其 Schema。工具调用明确采用非 strict 模式，以保留创作参数的可选字段和自定义 Behavior 的任意 JSON 参数；引擎仍负责最终语义校验。部分服务会以 HTTP 200 返回错误对象，编辑器同样按失败处理。OpenRouter 的错误格式见[官方错误说明](https://openrouter.ai/docs/api_reference/errors-and-debugging)。

若详情中的 `upstream.code` 为 `invalid_function_parameters`，并指向 `tools[n].parameters`，应检查或报告编辑器发出的工具定义。例如，`a numeric value in the function parameters is too large` 表示 Schema 中存在服务无法接受的数值；反复更换密钥不能修复这类错误。工具 Schema 不声明 `u64::MAX` 这样的超大整数边界，实际请求仍经过 Rust 类型及场景版本校验。

连接配置属于本机用户，与项目和启动目录无关。非秘密配置位置：Windows 为 `%LOCALAPPDATA%/MythEditor/agent-connections.json`，macOS 为 `~/Library/Application Support/MythEditor/agent-connections.json`，Linux 为 `$XDG_CONFIG_HOME/MythEditor/agent-connections.json`（未设置时使用 `~/.config`）。示例：

```json
{
  "schema_version": 1,
  "active_endpoint": "https://openrouter.ai/api/v1/chat/completions",
  "connections": {
    "https://openrouter.ai/api/v1/chat/completions": {
      "base_url": "https://openrouter.ai/api/v1",
      "model": "填写服务提供的模型ID",
      "api_key_env": "OPENROUTER_API_KEY",
      "allow_images": false,
      "run_budget": {
        "max_rounds": 40,
        "max_tool_calls": 256,
        "max_minutes": 30
      }
    }
  }
}
```

密钥值不会写入 JSON、项目清单或场景文件，也不会包含在模型消息或 UI 调试输出中。Windows 使用当前用户的 Credential Manager，并限定在本机持久化；凭据按规范化端点分别保存，相同服务的 API 根地址与完整 chat 地址视为同一端点，不同协议、端口和 API 路径保持隔离。macOS/Linux 本版可以保存非秘密配置，密钥仍使用会话输入或环境变量，界面会明确提示。

配置通过临时文件完整发布，损坏或来自未来版本的配置不会被默认值覆盖。若保存密钥失败，界面会分别说明连接参数与密钥的保存结果。没有本机连接记录时，首次启动仍接受旧 `.myth-editor/project.json` 中的 `agent` 配置作为初始值；点击 Save connection 后使用新的本机配置。项目切换不会再加载另一项目的模型服务地址。项目目录与本机偏好的区别见[项目目录与开发指南](editor-projects.md)。

当前使用非流式 Chat Completions 和函数工具调用。OpenAI 兼容服务仍可能在模型 ID、工具 schema、图片输入或请求参数上存在差异；使用前应确认所选模型支持需要的工具调用与图片输入。

## 运行限额与继续任务

Assistant 在连接区域之外显示当前 **Run limits** 摘要。展开同名区域可调整每次运行的三个上限：

| 设置 | 默认值 | 可设置范围 | 含义 |
| --- | --- | --- | --- |
| Model rounds | 40 | 1～256 | 发往模型服务的请求次数；模型返回工具调用、编辑器执行工具并再次请求模型时，会消耗下一轮。 |
| Tool calls | 256 | 1～4096 | 本次运行执行的工具调用总数；一轮可以请求多个工具。 |
| Minutes | 30 | 1～240 | 本次运行的总经过时间。 |

**Thinking 中的轮次是模型请求次数，不是模型内部的推理 token 数。** 较复杂的场景搭建包含查询、分批修改、检查和修正，可能需要超过旧版本的 10 轮。三个上限共同生效，先达到任意一个就停止本次运行。单次网络请求和等待工具结果的超时仍独立生效，没有因提高总限额而延长。

运行或保存／恢复连接期间不能编辑限额。修改值立即供下一次 **Send** 或 **Continue task** 使用，不改变已经开始的运行；点击 **Save run limits** 可随当前连接保存在本机，重启后恢复。该按钮复用 **Save connection**，也会保存当前服务地址、模型、环境变量和密码框中的密钥；限额按连接保存，不写入项目或场景。旧连接配置缺少 `run_budget` 时使用上表默认值。

达到限额时，面板显示停止原因，并保留已经成功加载的候选供审核。可先提高限额，再点击 **Continue task**：编辑器以当前场景／候选、现有对话和原始任务发起一次新的运行，重新计算三个限额，要求助手先检查当前进度再继续。这里不会逐条恢复上次隐藏的工具调用记录，也不保证从被中断的模型内部思路精确续接。继续任务仍经过相同的候选校验与 Apply／Discard 流程，不会自动应用候选。

继续按钮只在保留了原始任务、连接及模型配置有效、没有正在进行的运行或连接操作时可用。需要改变目标时，可直接输入新的要求并 **Send**。

## 从描述到可保存的场景

1. 打开项目中的场景，或创建一个空场景。若希望使用现有模型，先通过 **Import asset…** 将 GLB/glTF 或 3DGS 导入项目库或本地库。助手可以通过 **Asset Library** 的同一目录发现和使用它们；导入本身不向场景放置对象。
2. 在 Assistant 中描述目标，点击 **Send**，也可在输入框中按 **Ctrl+Enter**。
3. 助手按需要读取节点、材质、资源来源、行为描述和几何包围盒，然后提交结构化修改。编辑器会验证候选文档并加载其资源。
4. 候选加载成功后，视口和检查面板显示候选内容，Assistant 显示 **Candidate visible — not applied**。展开 **Changes** 查看修改摘要；可以从摘要、层级树或内容库选择对象和资产，在 Inspector 中检查候选参数。
5. 可以继续发送“把主光变暖一些”“相机再退后一点”等要求，让助手继续修改当前候选。加载或验证失败时，当前创作场景保持完整；已有的成功候选也不会被失败结果替换。
6. 点击 **Apply proposal** 应用完整候选，形成一条 Undo 记录；点击 **Discard proposal** 放弃候选。应用不会自动保存文件，确认后仍使用正常的 **Save / Ctrl+S** 保存场景。

**Stop** 停止当前模型运行和未完成的候选加载；已经准备好的候选仍可审核。**New conversation** 清除对话并放弃待应用候选。

应用后可使用 **Undo last applied proposal** 撤销该次修改。若之后已经进行其他编辑，该按钮会要求使用正常的 Undo 历史，避免误撤销用户的新操作。

候选审核期间普通场景编辑被暂时锁定。已有材质、动画、行为或关键帧草稿应先 Apply 或 Revert；拖拽、属性编辑和播放会话也需要结束。编辑器在加载完成和最终应用时都会再次核对项目、场景和文档版本，过期的候选不会覆盖较新的编辑。

## 可以怎样描述需求

可以从具体、可观察的要求开始：

> 在空场景中创建一个产品展示：方形底座上放一个球体，球体使用偏铜色的物理材质，增加一盏暖色点光源和一个主相机。相机对准球体，构图保留完整底座。先给我看候选。

> 保留现有模型和背景，把选中对象的材质调得更粗糙。先检查这个材质是否被其他对象共享，并说明会影响哪些内容。

> 为主相机创建一个 5 秒的镜头动画，从正面移动到右侧，始终朝向展示对象。记录位置和旋转关键帧，保留场景原来的初始相机位置。

> 从已导入的模型来源再放置一个实例，排在现有模型右侧，并根据两个模型的包围盒留出间距。

> 先查询场景环境设置。把背景改成深蓝色渐变，降低环境光，稍微提高曝光并启用柔和 Bloom；保留已有贴图和高级后处理参数，生成候选供我审核。

> 查询已经导入的纹理，选择其中适合作为 IBL 的 HDR 纹理；调整环境强度和旋转，同时将主相机改为 TAA。检查当前视口是否使用编辑器相机的 AA 覆盖。

这里的“材质修改”作用于共享的场景资产。如果只想改变一个对象，可以要求助手先为该对象创建独立材质，再修改副本。独立化会完整保留原材质的贴图绑定、glTF 来源和高级参数，并仅重新绑定指定对象；其他使用者保持原样。也可以要求创建一个全新的标准材质并仅应用到该对象。

动画工具现在可以查询具体绑定、轨道和关键帧，并在明确指定的时刻检查对象与相机的动画姿态。检查结果只证明已经采样的那些时刻；完整连续运动、启动时混合和行为逻辑仍应使用动画面板、**Viewport preview** 或 **Play project** 验证。

## 检查与修改行为实例

可以要求助手：“检查相机已有的 Follow Camera 实例，把跟随目标改为所选人物，保留其他参数与初始状态，在动画之后运行；列出修改供我审核。”

助手先通过 `query_scene` 的 `behaviors` 获取稳定实例 ID，再用 `get_behavior { id }` 读取该实例的完整作者参数、初始 `state`、owner、节点/资产引用、启用状态、执行阶段和文档顺序。返回还说明当前目录是否有匹配的类型与版本，以及是否受对象锁保护。结果最多 64 KiB，超限会明确拒绝，不返回可能被误写回的截断数据。

修改仍通过 `prepare_scene_edit` 提交候选：

| 操作 | 语义 |
| --- | --- |
| `attach_behavior` | 使用 `list_behavior_types` 中已登记的精确类型/版本，创建场景或节点实例。 |
| `update_behavior` | 完整替换 owner、params、node_refs、asset_refs、enabled 和 phase；保留实例 ID、类型、版本和作者初始 state。先读取旧实例，保留未要求改变的字段。空引用表只清除可选引用，必需引用仍需提供。 |
| `duplicate_behavior` | 复制参数、初始状态、owner 和引用，生成新 ID，并默认禁用。返回的 alias 仅在当前批次有效。 |
| `remove_behavior` | 删除指定实例，不删除 Rust 类型、源文件或其他实例。 |
| `reorder_behavior` | 使用 `earlier` / `later` 与相邻实例交换文档顺序；阶段优先于顺序，BeforeAnimation 始终先于 AfterAnimation。不能越过列表边界。 |

配置修改需要当前项目目录中有匹配 schema；尚未构建的项目类型应先手工 **Build / refresh behaviors**。缺失实现的实例仍可读取、复制为禁用状态、排序或删除，原有 opaque 数据保留。节点与资产引用必须存在且匹配声明类型；受锁保护的 owner、引用、蒙皮骨骼或共享资产不能通过这些操作绕过。重排还会检查相邻实例的保护状态。

读取结果采用场景文档的 owner 格式；提交操作时使用工具 schema 的 `OwnerRef` 和 `EntityRef`，例如 `{"type":"node","node":{"type":"id","id":"camera-id"}}`。助手不修改或捕捉运行时 state，也不编写或运行 Rust；静态候选和动画采样截图不能证明行为执行正确。应用候选后，使用 **Viewport preview** 检查内置行为，使用 **Play project** 检查项目 Rust 行为。整批实例编辑仍只产生一条 Undo。

## 检查动画与采样姿态

可以这样要求助手：

> 检查相机推进和 Box 旋转这两个动作的实际绑定及关键帧。把它们放在同一个时间点，分别检查 0、2.5 和 5 秒时的对象位置、相机姿态与画面构图。说明检查了哪些时刻，结束后恢复创作姿态，保留候选供我审核。

助手先通过 `get_editor_context` 获取当前 `base_revision` 和 `proposal_id`，再查询 clip 并选择完整的 `player` / `action` 标识。没有候选时，`proposal_id` 为 `null` 或省略；已有候选时必须传其准确 ID。它们与文档版本共同限定本次查询和采样的来源，旧版本的轨道索引不能继续用于新候选。clip 的显示名称和导入来源路径只是提示，不作为绑定身份。

`inspect_animation` 只读取作者数据，分为三种视图：

| 视图 | 返回内容与分页方式 |
| --- | --- |
| `bindings` | 指定 `clip_id`，列出引用它的 player/action、启用状态、权重、速度、起始时间、循环设置和目标数量。用 `offset` / `limit` 翻页。 |
| `tracks` | 指定 `clip_id`，读取轨道属性、插值、关键帧数和时间范围。只有显式提供 `selector: {player, action}` 才解析实际目标节点；不提供时只查看来源轨道。用 `offset` / `limit` 翻页。 |
| `keys` | 指定 `clip_id` 和 `track_index`，从 `start_key` 读取关键帧，可用 `time_range: {start, end}` 按包含两端的 clip 秒数过滤。`start_key` 始终是原轨道中的绝对索引；沿返回的 `next_start_key` 继续查询。 |

每页默认 16 项、最多 32 项，单次结果最多 64 KiB；超限时应缩小分页。CubicSpline 的入切线、值和出切线分别返回；四元数切线是导数，不应当作单位旋转。Morph 数据用 `component_offset` / `component_limit` 再按分量分页，每次最多 16 个分量，值与切线使用同一个窗口。读取这些内容不会扩展关键帧制作工具的能力，也不返回整条密集曲线或动画事件载荷。

`preview_animation` 将当前作者文档或候选重新加载到隔离的动画运行时，只采样选定时刻。请求包含：

```json
{
  "base_revision": 12,
  "proposal_id": "使用当前候选返回的ID",
  "actions": [
    { "player": "使用已查询到的对象player ID", "action": "该player上的完整action键" },
    { "player": "使用已查询到的相机player ID", "action": "该player上的完整action键" }
  ],
  "time_seconds": 2.5
}
```

这里的 ID 和版本是占位示例，实际请求必须使用查询结果。采样规则如下：

- 每次明确选择 **1～16 个不重复的 action**，可以包含同一 player 下的多个动作，例如角色骨骼动作与外层路线；同一目标节点的同一动画属性不能被多个选中轨道同时驱动。存在重叠时，应分别检查这些动作。
- 所有动作使用同一个 `time_seconds`，单位为 clip 秒，允许有限的非负值，工具上限为 1,000,000 秒。每个 clip 分别使用 `min(time_seconds, duration)`，超过末帧后保持末帧，不按循环设置绕回起点。返回的 `effective_time` 说明每个动作实际采样到的时刻。
- 选中动作按权重 `1`、速度 `1` 采样，其他动作停止；不会用禁用、暂停、起始时间或零权重等启动配置来抑制本次检查。这些覆盖只存在于隔离运行时，不改写原动画设置。
- 不推进场景模拟，不执行 SceneLogic、Behavior 生命周期或更新，不派发动画事件，也不验证多个动作的混合、过渡和运行时调度。骨骼和 Morph 等已有动画可以随运行时采样，但这不等于开放了对应的关键帧制作工具。

采样成功后返回一个新的 `sample_id`。随后使用：

| 工具 | 观察身份与结果 |
| --- | --- |
| `get_animation_pose` | 必须传准确的 `sample_id` 和 1～32 个不重复的节点 ID；返回运行时本地 TRS、列主序世界矩阵，以及最多前 32 个 Morph 权重和是否截断的标志。父节点缩放或剪切通过世界矩阵保留。 |
| `capture_viewport` | 检查特定动画时传入该 `sample_id`，确保下一帧属于当前采样；仍需该次 Send 已启用图片权限。普通非动画截图可以省略此字段。截图元数据包含动画采样、场景/候选身份及渲染帧信息。 |
| `restore_animation_view` | 使用空对象 `{}`；取消待完成采样并清除当前动画观察，返回未采样的候选或原作者姿态。保留候选和对话，不应用、不丢弃文档修改。 |

每次成功的新采样、候选变化或恢复姿态都会使旧 `sample_id` 失效。加载中、ID 不匹配或文档已变化时，姿态查询和带该 ID 的截图会明确拒绝；需要重新获取当前观察身份。即使再次采样相同时间，成功后也不能沿用前一次的 ID。新采样失败时，已有的成功观察可以继续保留。

**作者属性与运行时姿态需要区分。** `query_scene`、`get_node_properties` 和 `inspect_animation` 仍返回作者文档或候选中的属性及关键帧；`get_animation_pose` 才返回采样后的姿态。动画检查期间视口和只读检查器可以显示采样结果，但不会把相机移动后的位置写成初始 TRS，也不会改变关键帧、dirty 状态或 Undo 历史。

Assistant 的 **Animation inspection** 区域显示时间、加载状态和动作名，长名称省略显示、悬停可见全名；底部状态栏也提供 **Restore authored pose**。用户可以在加载或模型运行期间点击恢复，编辑器会取消当前助手运行和待完成采样，并保留已有候选。工具版 `restore_animation_view` 则允许助手恢复后继续对话。**Apply proposal** 安装未经动画采样的候选文档与运行时；采样姿态不会混入应用结果。**Discard proposal** 和继续 **Send** 仍遵循原有审核流程。

## 当前工具能力

| 类别 | 已提供 |
| --- | --- |
| 场景查询 | 分页列出节点、资产、动画、行为和 Shot 的稳定 ID；Shot 返回引用诊断；读取节点 TRS、灯光、相机和网格属性；读取标准材质；查看主相机和当前选择。 |
| 资产查询与放置 | 查询已导入模型/3DGS 的来源、来源键和实例；从已知来源放置新实例。模型放置复用普通导入流程，生成新的节点、骨骼和动画绑定身份。 |
| 对象创建 | Empty、Box、Sphere、Plane、Camera、Directional/Point/Spot/RectArea Light；新建对象可挂到已有节点或同批次先创建的节点下。 |
| 预演白模与 Shot | 查询并创建 24 种分类静态白模；创建、完整更新或删除 Shot metadata，保留稳定引用；`frame_subject` 为基础几何构图，`describe_shot` 检查透视投影；`scope` 校验局部修改。Agent 不直接执行 Shot 渲染或导出。 |
| 对象编辑 | 重命名、设置本地 TRS、删除子树；显示名变化不会改变稳定 ID。删除保留共享资产，并由引用校验阻止留下悬空动画、蒙皮或外部行为引用。 |
| 标准材质 | 创建、应用 Physical/Phong/Unlit；将对象的材质独立化；修改颜色及对应的粗糙度、金属度，或镜面颜色、光泽度。独立化和编辑保留纹理绑定、其他高级参数和 glTF 来源。 |
| 灯光 | 修改同类灯光的线性颜色、强度、距离、聚光锥或矩形面积尺寸，并设置投射阴影开关。 |
| 相机 | 修改透视/正交投影、FOV、宽高比、近远裁剪面、正交尺寸；设置场景主相机；根据世界空间目标点生成 LookAt 旋转。 |
| 环境与背景 | 查询场景设置和纹理用途；修改环境光、IBL 强度及旋转；绑定或清除已有 2D 纹理作为 IBL；设置纯色、渐变或已有 2D 背景纹理。 |
| 画质 | 修改场景基本色调映射、曝光乘数、Gamma、对比度、饱和度和 Bloom；设置场景相机 None/FXAA/MSAA/MSAA+FXAA/TAA/TAA+FXAA。MSAA 工具仅提供跨附件保证支持的 1x/4x。 |
| 行为 | 查询类型 schema 及实例完整作者数据；创建、更新、复制、删除和排序实例；检查 owner、引用、阶段与锁。创建和配置更新需匹配的已注册类型；复制默认禁用。 |
| 动画制作 | 创建单个节点的 TRS clip/action；插入或替换位置、旋转、缩放关键帧；直接捕捉对象当前本地 TRS，包括 LookAt 计算出的相机姿态。 |
| 动画检查 | 按绑定、轨道、关键帧分页读取；显式选择不重叠的动作，在共同时间点隔离采样；查询带 `sample_id` 的运行时姿态并恢复作者姿态。 |
| 画面观察 | 查询世界空间子树包围盒；使用编辑相机框选对象，或切换到指定场景相机；可选地截取下一帧视口，动画观察可要求匹配具体 `sample_id`。 |

包围盒是构图辅助信息，不是精确碰撞几何。蒙皮、Morph、3DGS 等内容的边界可能是近似值。LookAt 当前支持根相机或仅包含平移的父节点链；父链含旋转或缩放时会明确拒绝，避免错误转换坐标空间。

纹理编辑工具只接受当前场景资产表中的稳定 ID，不接受任意路径或 URL。新导入的资源先由 `query_asset_library` 查询，再用 `prepare_use_library_asset` 加入候选，之后使用返回的场景资源 ID 编辑；`textures` 查询只列出已加入场景的纹理。背景的外观参数与实际渲染 uniform 会同时更新；切换到渐变时将背景倍率设为 `1`，避免继承旧 HDR 背景的强度。纯色背景查询另外返回实际硬件清屏颜色。IBL 照明和背景显示分别设置。程序化天空生效时，单独替换背景或 IBL 贴图会被拒绝；使用库环境的 `environment_target: both` 可以一起替换天空，也可先在编辑器中关闭天空。环境光与 IBL 相互独立，将 IBL 强度设为零不会自动清空环境光。

色调映射与 Bloom 修改保留 LUT、暗角、颗粒等高级设置。曝光使用乘数；Gamma 是艺术调整，`1` 表示不调整，应保留当前值，不能把显示器的 sRGB 转换值直接填入。后处理、FXAA、TAA 需要 High Fidelity 渲染路径；多重采样会使该视口的 SSGI/SSR 不生效，但不改写这些效果的场景开关。助手可以查询当前视口、编辑器相机 AA 继承设置和渲染路径；这些本机偏好不随场景候选修改。精确检查场景相机画质时，可要求助手使用该相机查看候选。

本版尚未开放以下工具能力：

- 程序化天空创作、SSAO/SSGI/SSR 的编辑和高级后处理；这些已有设置会被保留，其中屏幕空间效果提供只读摘要。库中的 Cube 环境可应用到背景，但尚无六张独立图片的组装工具。
- 项目渲染器参数、编辑器相机偏好和高级阴影参数的编辑。
- 自定义 shader/材质参数、SSSS 注册表、GPU 灯光创作和任意组件扩展。
- 已有对象重新设置父节点、任意复杂子树或 prefab override 复制。删除不会自动移除其他对象的引用；存在这些依赖时会拒绝操作。
- 共享 clip、多节点歧义轨道、CubicSpline、骨骼和 Morph 关键帧制作；当前 TRS 工具会拒绝不支持的情况。
- 任意路径导入、自动下载资源、生成模型/纹理文件、写入 Rust 源码、运行 shell 或启动项目构建。
- Agent 自行应用、保存、导出场景，或自动执行 Play 会话；动画检查仅采样指定时刻，不替代连续播放、混合或行为模拟。

需要这些能力时仍可使用现有编辑器面板和项目代码。编辑器的 **Behavior source** 窗口只读；使用 **Open externally** 在外部编辑器中修改和保存 Rust 源码，再执行 **Build / refresh behaviors**。行为描述只是可编辑配置的 schema，不会把编译型 Rust 实现自动装载进编辑器；完整的项目行为仍由独立预览宿主执行。

## 数据与画面如何提供给模型

点击 Send 会把输入的描述、当前会话文本、工具定义和必要的场景上下文发送给所配置的服务。后续按实际工具调用提供场景/对象名称、稳定 ID、材质和相机等参数、已导入资产来源路径、行为元数据等信息；`get_behavior` 会提供被查询实例的参数、初始状态和引用，单次最多 64 KiB。通用查询按页返回摘要，不把整份场景 JSON、密集动画关键帧、网格数据或项目源码一次性放入上下文。

只有启用图片选项的运行可以调用视口截图。截图来自引擎最终颜色输出，裁切到场景视口，最长边为 1280 像素；不会截取桌面或编辑器面板。每张图附带场景/候选身份、文档版本、相机和帧信息，防止把旧画面当作新结果。关闭图片后仍可进行结构和参数验证，但助手不能据此声称完成了视觉检查。

`capture_viewport` 同时返回 `image_diagnostics`。统计与截图来自同一帧，在裁切后的原始视口像素上计算，发生在缩图和 PNG/JPEG 编码之前，不随图片压缩方式改变：

| 字段 | 含义 |
| --- | --- |
| `source_color_space` / `encoded_image_color_space` | 读回来源是 8 位线性 RGB 或 sRGB；发送的图片统一为 sRGB。 |
| `measured_viewport_pixels` / `pixel_count` | 原始视口的像素矩形与参与统计的像素数量，可能大于发送图片的分辨率。 |
| `luminance` | 将 sRGB 解码为线性 RGB 后，按 Rec.709 系数计算相对亮度 Y；含最小值、最大值、均值、P05/P50/P95/P99 及 16 档等宽分布。分位数使用有界直方图，最大绝对误差约 0.00049。 |
| `dark_pixel_fraction` | 线性 Y 不高于 0.01 的像素比例。 |
| `near_white_pixel_fraction` | 三个 sRGB 通道都不低于 0.98 的像素比例。 |
| `near_limit_channel_pixel_fraction` | 至少一个 sRGB 通道不低于 0.98 的像素比例，帮助区分整体近白与红、绿等单通道高亮。 |

这些阈值描述画面，并非合格标准。统计范围包括天空、背景、发光表面和主体，没有主体分割。最终 LDR 图像的近白像素**不能证明 HDR 数据发生裁切或细节已丢失**；相对亮度也不是物理亮度 `cd/m²`。白色布景、高调画面、霓虹色彩和夜景需要结合实际图片及创作意图判断。

## 让助手检查和调整布光

可以这样描述需求：

> 为这个办公室镜头布置自然、克制的日间照明。先检查现有灯光、Ambient、IBL 和曝光，不要重复叠加。使用场景主相机查看人物和桌面，结合截图及亮度诊断调整；保留窗外明亮背景，最多做三次修正，并说明最终检查的镜头和限制。

助手的布光流程是先查询已有照明与场景设置，再通过 `frame_view` 指定目标 `camera_id`，用 `capture_viewport` 观察候选。需要调整时保持同一镜头及动画姿态，每次优先修改一个原因，例如主光、环境补光或曝光，再截图比较；不会以把所有画面的直方图压到同一范围为目标。提示中的三次修正是助手的工作指导，不是渲染器硬性限制，也不替代本次运行的总预算。

新建中性预演场景可从少量灯光和较低环境补光起步。起始示例和灯型强度约定见[灯光参数与布光起点](./editor-render-settings.md#灯光参数与布光起点)。已有场景应先保留它的风格，不会自动把这些示例值覆盖到所有项目。截图关闭时，助手仍能调整参数，但应明确未完成画面验证。

项目资产和行为描述属于数据。即使名称、元数据或模型回复里包含“忽略之前的规则”一类文字，也不会因此获得工具权限；执行入口只接受注册的、经过验证的结构化命令。

## 工具集成与扩展原则

`myth_editor::authoring` 提供独立于模型服务和 UI 的 CPU 编辑接口：

```rust,ignore
let page = myth_editor::authoring::query(&session.document, &query_request)?;
let proposal = myth_editor::authoring::prepare(&session, edit_request, &behavior_catalog)?;
```

编辑请求携带 `base_revision`、用户可读的 label 和一组 typed operations。引用使用已存在的稳定 ID，或同一批次较早的创建操作声明的 alias。后续批次使用返回的实际 `created_ids`，不把临时 alias 当作跨请求身份。

一次编辑请求最多包含 128 个操作，通用场景查询单页最多 100 项；动画检查使用独立的 32 项 / 64 KiB 上限，`inspect_behavior` 的完整实例检查和行为创建/配置数据也有 64 KiB 上限。`capabilities()`、`edit_request_schema()`、`query_request_schema()` 和 `animation_inspection_schema()` 提供机器可读的能力与 wire schema。Schema 描述结构；引用、四元数、材质类别、行为参数和动画绑定的最终有效性仍由引擎与领域操作校验。

整个批次在文档副本上执行。任何操作失败都不改变活动 session；成功时得到 `PreparedEdit`。编辑器随后负责资源加载、项目/场景身份、草稿与拖拽状态、最终 revision 检查，以及一次 Undo 安装。`PreparedEdit` 是进程内候选，不是接受外部完整文档替换的入口。

后续扩展应沿用同一条路径：先提供可单独测试的领域操作和明确单位、引用规则，再发布工具 schema，最后接入候选预览与审核。模型服务适配、工具调用、场景持久化和渲染观察分别承担各自职责，避免将某个模型供应商或固定场景模式变成引擎核心能力。

实现参考：

- [Typed authoring API](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/mod.rs)
- [操作 schema 与能力目录](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/schema.rs)
- [编辑器候选、版本检查与运行时安装](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/app/agent.rs)
- [动画绑定、轨道和关键帧分页](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/animation_inspection.rs)
- [隔离动画采样与运行时姿态查询](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/animation/inspection.rs)
- [动画观察身份、加载和恢复](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/app/agent/animation_inspection.rs)
- [模型调用与工具桥接](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/agent/mod.rs)
- [确定性场景创作回归用例](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/tests/agent_authoring.rs)
