# 白模库与摄影构图

编辑器的白模库、Shot、动画和 Assistant 使用同一份场景文档。白模实例是普通节点、材质和几何资产；关闭 Assistant 后仍能继续手动编辑、保存、加载和撤销。

## 在编辑器中使用

打开底部 **Asset Library**，或使用 **Window → Asset Library**，将 **Source** 设为 **Built-in** 后选择白模页。可按类别筛选，用名称、用途或标签搜索，并切换 Grid / List。单击素材在右侧 **Asset Inspector** 查看独立预览、尺寸、描述和标签；拖动预览可环绕，滚轮可缩放，Reset preview camera 恢复取景。预览不改变当前场景。

| 类别 | 当前白模 |
| --- | --- |
| People | 成年人物、儿童人物 |
| Architecture | 门、门框、窗框、墙段、楼梯 |
| Furniture | 书桌、椅子、办公椅、餐桌、边桌、沙发、床、书架、文件柜、白板、长椅、落地灯、冰箱 |
| Props | 显示器、笔记本电脑、书、木箱 |

在 Inspector 选择 **Add to scene**，或将白模卡片拖入场景视口，会创建并选中新实例；当前实例创建在原点，随后移动组根节点即可摆放，展开层级可调整各个部分。一次 Undo 撤销整个创建。目录尺寸来自创建时使用的几何配方；实例后来被缩放、旋转或修改时，应查询该实例的实际世界包围盒。项目自己的可复用模型位于 **Project Resources → Assets**，场景内已有资源位于 **Current scene resources**。

所有实例以局部底部为原点，+Y 向上。显示器等桌面道具需放在承载面上，例如书桌的桌面高度为 0.75 m。目录中的“门框”“窗框”不自动切割墙体，落地灯白模不自动发光，人物只有静态几何组成，没有骨骼或步态动画。它们用于布局、尺度和镜头预演。

## 为主体构图

在 **Previs** 中创建并保存一个 Shot，选定场景透视相机，再展开 **Frame subject**：

1. 选择人物、物体或组根节点。
2. 设置画面占比和观察方向。方向是“主体指向相机”的世界方向，不是相机位置。
3. 点击构图按钮。编辑器按该 Shot 的输出宽高计算相机位置和朝向；只改变该相机的作者姿态，一次 Undo 可撤销。
4. 使用 Shot 的单帧预览检查画面。

求解读取真实 Box、Sphere、Plane 几何及其层级变换，考虑整个主体包围范围、透视视场和近远裁剪面。保留相机已有的镜头参数、AA 和其他设置。占比约束作用于水平、垂直两个方向，较紧的一轴决定距离。它证明包围范围位于视锥内，不证明主体未被其他物体遮挡。

首版自动构图支持静态原生基础几何。外部 glTF/原生二进制几何、3DGS、蒙皮和 Morph 需要经过加载后的专用几何处理，当前不会在缺少完整范围时猜测构图。正交相机、缩放或剪切的相机父链也会明确报错；刚性平移、旋转的相机父链受支持。

**自动构图不写动画关键帧。** 对已经有动画的相机，应在动画编辑器记录所需关键帧；Assistant 可以在同一候选批次中使用 `frame_subject` 和 `record_trs_key`。构图按作者姿态计算，不会隐式取当前动画时间轴的姿态。

## Assistant 的创作接口

| 接口 | 作用 |
| --- | --- |
| `list_greybox_library` | 按类别、搜索词分页发现 24 种配方；返回稳定创建 ID、尺寸、标签和部件数量。 |
| `create_proxy` | 使用目录 ID 创建可编辑实例，可用 alias 在同一批次里继续摆放、绑定动画。 |
| `frame_subject` | 作者操作：按实际基础几何为选定透视相机构图。 |
| `describe_shot` | 只读：按 Shot 的输出画幅投影指定主体的已加载世界包围盒，报告画面占比、裁剪和视锥包含情况。 |
| `create_trs_clip`、`upsert_trs_key`、`record_trs_key` | 创建或局部修改动画，复用现有动画编辑器的数据与 Undo。 |

`describe_shot` 需要当前 `base_revision` 和 `proposal_id`。如果正在使用动画观察，还必须传入相应 `sample_id`；也可以先 `restore_animation_view` 再检查作者姿态。此接口**不会自动播放 Shot 的动作列表**。其结果标明姿态来源与观察时间，静态 glTF 和 Native 几何使用已加载的完整边界；Gaussian、蒙皮、Morph 或缺失几何按主体返回错误，不以残缺包围范围宣称入镜。遮挡和最终可见性仍须检查渲染图像。

`prepare_scene_edit` 继续只生成可检查的候选，用户点击 **Apply proposal** 后才作为一次 Undo 安装；不会自动保存。Agent 不能通过这些工具执行任意代码、访问任意文件或下载资产。

## 明确限制局部修改范围

对于“只修改相机，保留人物和家具”的指令，可以在编辑请求中添加可选 `scope`：

```json
{
  "base_revision": 42,
  "label": "Adjust only the camera",
  "scope": {
    "node_ids": ["camera-node-id"],
    "clip_ids": ["camera-motion-clip-id"]
  },
  "operations": [
    {
      "op": "frame_subject",
      "camera": { "type": "id", "id": "camera-node-id" },
      "subject": { "type": "id", "id": "person-node-id" },
      "settings": {
        "subject_to_camera": [1, 0.2, 2],
        "up": [0, 1, 0],
        "occupancy": 0.8,
        "width": 1280,
        "height": 720
      }
    },
    {
      "op": "record_trs_key",
      "clip": { "type": "id", "id": "camera-motion-clip-id" },
      "node": { "type": "id", "id": "camera-node-id" },
      "time": 8,
      "channels": ["translation", "rotation"]
    }
  ]
}
```

ID 和版本应先通过查询取得，示例字符串不能直接当作真实 ID。`scope` 使用已经存在的 ID，不接受新建 alias。它在全部操作和 rest pose 规范化后检查最终结果：

- 只允许列出的节点记录、其 rest transform 和列出的已有 clip 改变；clip 的所有动作绑定目标必须属于列出的节点。
- 不能创建、删除或重排层级，不能修改共享资产、播放器和绑定、其他 clip、全局设置或 Shot 元数据。
- 超出范围时整批拒绝，作者场景、版本和 Undo 不变。

这是**作者数据范围**。移动一个获准的父节点仍会通过层级影响其子节点的世界姿态；如果需要保护最终画面或世界位置，应进一步检查包围盒、动画采样和图像。范围约束针对本次请求，继续细化候选时应继续提交相应约束。

## 示例：先移动人物，再推进相机

一个 8 秒、24 FPS 的办公镜头可以将人物根节点安排在 0–5 秒从门口移动到桌边，之后停留；相机在 0–6 秒保持，6–8 秒再推进。相机应在第 6 秒有保持关键帧，仅设置第 0 秒和第 8 秒两个位置会使整个镜头期间相机都在移动。

把人物与相机的 action 一起加入 Shot，使用 `[0, 192)` 帧范围。通过 Preview frame 检查起点、人物到达桌边和相机推进后的构图，再 Export 输出视频。当前人物效果是根节点位移，不包含行走步态或骨骼表演。

素材来源、许可和改编说明见[第三方许可文档](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/third_party/blockout/README.md)。
