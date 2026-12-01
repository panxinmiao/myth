# Cedar Crossing 的可选角色

`terrain_showcase --play` 可以加载本地准备的 Erika Archer、Traveler 或其他符合约定的 GLB。角色按 `--character PATH`、默认 Erika 路径、默认 Traveler 路径的顺序选择。原始素材和派生角色资源按来源条款在本地准备。 [角色路径和默认动画名称](./terrain-showcase#角色行走与碰撞)

![Erika Archer 在 Cedar Crossing 的引擎画面](/images/terrain-erika-adventurer.png)

<video controls playsinline preload="metadata" src="/videos/terrain-erika-brisk-locomotion.mp4" style="width: 100%"></video>

## 准备 Erika Archer

从 Mixamo 获取同一 Erika Archer 角色的 Idle、Walk 和 Run。若需要完整跳跃，再准备 Jump 和 Falling Idle。下载时选择 With Skin，使准备脚本能核对静止姿态和绑定矩阵。 [Mixamo 角色搜索](https://www.mixamo.com/#/?page=1&query=erika&type=Character) · [Adobe Mixamo 常见问题](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html)

从仓库根目录打印清单模板，创建 `.local-showcase/mixamo-source.json`，填入本地文件、哈希、骨架与动作名，再校验和导出。仅准备站立、行走和跑步时省略 `--six-roles`。

```powershell
python scripts/prepare-terrain-showcase-mixamo.py --example-manifest --six-roles
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-source.json --validate-manifest
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-source.json --blender "<Blender 5.2.1 executable>" --output-dir .local-showcase/characters/erika-archer
```

输出包含 `Mixamo-locomotion.glb`、`character-profile.json`、准备清单和可选 `foot-contact.json`。角色统一为米制、+Y 向上、+Z 朝前。使用不同输出目录准备测试角色，再用 `--character` 指定其 GLB。原始 FBX、纹理及可复用派生 GLB 应保存在本地或仓库忽略的目录，并遵循来源条款。 [Adobe 的许可说明](https://community.adobe.com/questions-696/mixamo-faq-licensing-royalties-ownership-eula-and-tos-589400?lang=en)

## 动作与地表接触

三动作配置需要 `idle`、`walk` 和 `run`。六动作配置再通过 `jump_start`、`airborne`、`land` 表达起跳、空中和落地。Erika 的起跳和落地可分别取自 Jump 的两个区段，空中使用 Falling Idle。原始步态参考速度与步幅保存在 `character-profile.json`，运行目标速度由示例独立设置。 [角色速度](./terrain-showcase-forest#调整角色速度)

地面动画随实际水平速度和步幅更新，起跳与落地按配置的源片段时长播放。角色位置和碰撞由胶囊控制器决定。若有与 GLB 匹配的 `foot-contact.json`，示例可在动画求值后对模型根做有界的竖直视觉修正。坡面上的局部鞋底接触取决于姿态与地形，脚部 IK 需要应用另行接入。

## 可选 Sintel 角色

Sintel 配方使用 Blender Foundation / Durian 团队的模型（CC BY 3.0）、Sintel The Game 的纹理与静止骨架（游戏适配采用 MIT）、Quaternius / Gonzalo Furnier 的动作（CC0）。许可与来源清单随本地导出保留。

```powershell
python scripts/prepare-terrain-showcase-sintel.py --blender "<Blender 5.2.1 executable>" --output-dir .local-showcase/characters/sintel-adventurer
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map .local-showcase/maps/CedarCrossing/CedarCrossing.mythscene --play --character .local-showcase/characters/sintel-adventurer/Sintel-adventurer.glb
```

![Sintel 的角色预览](/images/terrain-sintel-adventurer.png)

![Sintel 在地形场景中的跑步姿态](/images/terrain-sintel-running.png)
