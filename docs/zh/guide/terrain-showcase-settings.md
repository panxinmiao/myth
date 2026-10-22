# Cedar Crossing 画面设置与帧率观察

`terrain_showcase` 使用引擎原生 egui 覆盖层调整当前运行实例的画面。设置作用于渲染器、活动相机和场景效果，不改写输入的 `.mythscene` 或地图资源。角色相机与飞行相机切换后沿用当前画面设置。

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play --output .local-showcase/graphics
```

`rdg_bench_support` 用于读取可用的 GPU 时间戳；不启用时仍可使用设置面板和原生窗口 FPS。即使启用该 feature，设备不支持时间戳或暂时没有完成的样本时也会显示 `GPU: unavailable`。

## 面板与状态

按 **F1** 打开或关闭画面设置，**Esc** 关闭面板。也可传入 `--graphics-panel` 让面板在启动时打开。打开期间屏蔽角色和飞行控制；重力、动画、渲染与流送仍继续。关闭时不重放面板内的移动或跳跃输入。

左上角 HUD 显示角色状态、滚动 FPS、平均帧时间和独立的 GPU 时间。角色状态使用 `Grounded`、`Airborne`、`Loading`、`Unavailable` 等短文本，不需要每帧改写系统窗口标题。

可调整项目包括：

- 质量预设与抗锯齿：Off、FXAA、TAA、TAA + FXAA、MSAA 4x、MSAA 4x + FXAA。
- TAA 锐化强度；只对使用 TAA 的模式生效。
- 阴影开关与 512、1024、2048、4096 阴影贴图分辨率。
- SSAO 开关与采样数，以及 SSR、SSGI、Bloom、距离雾的独立开关。
- VSync 与全局各向异性过滤级别。

阴影开关控制地图原本会投射阴影的灯光，不会把每一盏灯都改成投影光源。距离雾是示例宿主的 HDR 空气透视 pass；正交相机仍跳过这一效果。VSync 在原生窗口生效；离屏渲染没有显示器呈现同步。

当前 HighFidelity 渲染器的 **MSAA 不支持 SSR 和 SSGI**。选择任一 MSAA 模式时，示例会显式关闭这两项，并禁用对应复选框、显示兼容性说明；SSAO、Bloom、阴影仍可独立开启。切回非 MSAA 后可手动重新开启 SSR/SSGI，或重新选择 High/Ultra 预设。由 High 改为 MSAA 的配置还会失去 SSR，因此它与原 High 的帧率差包含效果变化，不能全部归因于抗锯齿开销。

没有指定预设时，初始值取自已加载地图和渲染器，面板显示 `Custom / authored`。修改单项后也会显示为 `Custom / authored`。预设用于可重复比较：

| 预设 | 抗锯齿 | 阴影 | SSAO | SSR | SSGI | Bloom | 各向异性 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Low | FXAA | 关闭 | 关闭 | 关闭 | 关闭 | 关闭 | 4x |
| Medium | TAA + FXAA | 1024 | 16 样本 | 关闭 | 关闭 | 开启 | 8x |
| High | TAA + FXAA | 2048 | 32 样本 | 开启 | 关闭 | 开启 | 16x |
| Ultra | TAA + FXAA | 4096 | 64 样本 | 开启 | 开启 | 开启 | 16x |

各预设开启距离雾，TAA 锐化强度为 0.2，VSync 保持当前值。预设不修改地形几何精度、碰撞精度、地图内容或流送预算。Ultra 的额外 SSGI 会改变光照外观，不能把它仅视为相同画面的更高采样版本。

## 命令行与可保存配置

可在启动时覆盖预设、抗锯齿或单项效果：

```powershell
# 同一地图、同一机位，关闭 VSync 观察实际呈现帧率。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --camera 0 --quality high --vsync off --graphics-panel --output .local-showcase/graphics-high

# 使用相同机位单独关闭 SSAO，其他 High 设置保持一致。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --camera 0 --quality high --no-ssao --vsync off --output .local-showcase/graphics-no-ssao
```

支持的参数为 `--quality low|medium|high|ultra|custom`、`--aa none|fxaa|taa|taa_fxaa|msaa4|msaa4_fxaa`、`--vsync on|off`，以及 `--no-shadows`、`--no-ssao`、`--no-ssr`、`--no-ssgi`、`--no-bloom`、`--no-haze`。

点击 **Save settings + performance JSON**，在 `--output` 目录保存 `graphics-settings.json` 和 `graphics-performance.json`。设置文件可通过 `--graphics PATH` 重新加载；`--graphics-export PATH` 可在启动时直接导出最终采用的配置。多个选项同时传入时，优先级为配置文件、质量预设、单项命令行覆盖，与参数排列顺序无关。

完整配置示例：

```json
{
  "schema_version": 1,
  "quality": "high",
  "aa": "taa_fxaa",
  "taa_sharpen": 0.2,
  "shadows": true,
  "shadow_map_size": 2048,
  "ssao": true,
  "ssao_samples": 32,
  "ssr": true,
  "ssgi": false,
  "bloom": true,
  "haze": true,
  "vsync": false,
  "anisotropy": 16
}
```

配置文件要求完整 schema，未知字段、非法采样数、过大的阴影分辨率等会报告错误。`quality` 是配置标签；加载配置文件会直接使用各字段，不会依据标签再次覆盖它们。

抗锯齿兼容规则在命令行、JSON 和面板使用同一条路径：若选择 MSAA，则 SSR/SSGI 的生效值与导出值均为 `false`，启动时会说明这一调整，图形快照也会记录能力限制；不会保留“已开启”但实际没有对应渲染 pass 的界面状态。

离屏捕获也接受这些设置，适合使用同一原生相机比较实际图片。每组结果应使用独立输出目录：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --headless --camera 0 --quality high --no-ssao --output .local-showcase/capture-high-no-ssao
```

捕获图片涉及 GPU 回读和等待，不能用该进程的完成时间或模拟帧数计算互动 FPS。

## 比较 FPS 的方法

在同一台机器上使用相同 Release 构建、地图、视口尺寸和机位。先停下移动并等待流送稳定，保持设置面板是否显示这一条件一致。需要观察显卡和渲染器的吞吐量时关闭 VSync；需要观察实际同步呈现体验时开启 VSync，并记录显示器刷新率。

点击 **Measure 10 seconds** 后，程序等待至少 3 秒和 90 个更新帧的预热，再收集 10 秒有效帧间隔。质量、相机或窗口尺寸变化会重新预热；设置变化也会重新开始本次测量。流送未稳定、截图回读、显式 GPU 等待、隐藏窗口及其相邻帧间隔不进入测量。

FPS 取样本帧数除以样本的真实墙钟时长；帧时间来自原生 App 更新之间的 `Instant` 间隔，包含正常渲染、呈现等待与 CPU 工作。它不使用被上限截断的模拟 `dt`，也不使用 GPU 毫秒的倒数。滚动 HUD 保留最近 180 个有效间隔；报告同时提供平均帧时间和 p95 帧时间。

GPU 毫秒来自异步时间戳，覆盖统一命令编码器中的上传前缀和最终活跃渲染 pass；不等于显示器呈现耗时，也不包含统一编码器外的队列上传及其后的可选截图复制。图形诊断快照另提供 GPU 样本帧号、返回延迟与各 pass 耗时，避免把旧样本误认为当前刚呈现的一帧。

自动行走或截图验证能检查功能和画面，但不能替代上述无回读、无人工等待的测量。单一场景和机位的结果也不能代表整张地图或其他 GPU 的性能。

## 本机原生窗口记录（2026-10-18）

本节为 `be47135a` 阶段、Mudeater Traveler 角色的配置测量。当前示例在发现本地准备的 Erika 时会优先使用她，否则尝试加载本机另行准备的 Traveler（准备方法见[地形展示场景](./terrain-showcase)）；后续动作实现与素材准备流程均已变化，旧 Soldier 候选也未通过画面验收。这些数字保留为历史记录，不作为当前源码、修复后 Soldier 或 Erika 的 FPS。Erika 原速阶段的连续动作、额外体验与系统走跑起落记录属于 `e90df260` / `18d0bd5e`；本轮混合树林、提速和 Shift 切换使用实际引擎输入验证及连续录像，尚未重新验证系统键盘操作，也未执行无回读的 FPS 基准。预测查询及新树模型均有额外成本，不能由功能通过推断帧率改善。接入和历史验证边界见 [Erika Archer 角色与连续动作](./terrain-showcase-adventurer)，本轮数据见 [混合树林与走跑调校](./terrain-showcase-forest)。

最终报告为 `E:/3dgs/output/myth-terrain-experience-20261018/native-final/native-experience-validation.json`，运行标识 `1792317907397118000`，`passed: true`。四组设置各 11 项检查、总体 16 项检查通过，覆盖相机与视口一致、设置实际进入活动相机和场景、对应 GPU pass 存在或撤销，以及面板输入阻挡、关闭后恢复行走与跳跃等行为。

可用独立输出目录重跑同一有限原生流程：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --experience-native-capture --output .local-showcase/native-graphics
```

本机为 Windows 原生窗口，使用 NVIDIA GeForce GTX 1080 Ti、Vulkan 后端和 NVIDIA 581.57 驱动，实际渲染尺寸为 **2000 × 1125**。角色在桥心静止，四组使用同一眼点与视角，均关闭 VSync。每组先确认角色、相机和流送连续稳定 30 帧，再执行至少 3 秒和 90 个更新帧的预热，最后收集至少 10 秒有效墙钟帧间隔；本次各组有效时长为 10.005–10.019 秒。测量保留正常 HUD 和轻量状态检查，不执行截图回读、显式 GPU 等待、睡眠或额外模拟更新；截图在各组测量结束后进行。

| 配置 | 墙钟 FPS | 平均帧时间（ms） | p95 帧时间（ms） | GPU 总中位数（ms） | 有效帧间隔 / GPU 样本 |
| --- | ---: | ---: | ---: | ---: | ---: |
| High，TAA + FXAA | 48.41 | 20.66 | 28.98 | 18.742 | 485 / 62 |
| High，仅关闭 SSAO | 47.57 | 21.02 | 28.04 | 17.216 | 476 / 60 |
| Low，FXAA | 94.24 | 10.61 | 14.66 | 5.351 | 943 / 118 |
| High 参数 + MSAA 4x，SSR/SSGI 关闭 | 43.02 | 23.24 | 30.61 | 22.540 | 431 / 54 |

关闭 SSAO 后，`SSAO_Raw` 与 `SSAO_Blur` 从实际 GPU pass 中消失；High 中这两个 pass 的中位数分别约为 0.374 和 0.809 ms，GPU 总中位数从 18.742 降至 17.216 ms。但本次墙钟 FPS 从 48.41 略降到 47.57，没有体现出稳定的帧率收益。单次顺序运行尚未排除 CPU、呈现与调度波动，不能据此得出“关闭 SSAO 更慢”或固定 FPS 提升的结论；判断收益应交换测试顺序并重复采样，GPU 时间也不能替代原生墙钟帧率。

MSAA 行按引擎能力显式关闭 SSR/SSGI，其中 High 原本已经关闭 SSGI。其 SSAO、Bloom 和阴影 pass 仍实际执行，SSR pass 确认没有执行，配置导出和场景状态也均显示关闭。因此这一行包含效果质量变化，不能用它与 High 的差值单独衡量 MSAA 开销。Low 同时改变多项效果和过滤级别，也只代表该整组预设。

该报告的自动 PNG 是引擎最终 LDR 场景图，位于终端 `AfterPostProcess` UI 之前；文件名中的 `settings-panel-scene-only` 不代表截图含有可见面板。本轮另在实际系统窗口中验证 F1 关闭与重开、鼠标关闭 SSAO、点击测量与导出，并核对导出的设置和生效状态均为 SSAO 关闭；证据为同一输出根目录的 `actual-ui-validation.json` 与包含面板的 `actual-settings-*.png`。这些系统窗口截图用于核对 UI，不纳入上述正式 FPS 测量。上述数字仅是本机、同机位的一次有限原生运行，不是整张地图、长期漫游或跨设备性能验收。
