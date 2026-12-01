# Cedar Crossing 地形展示场景

`terrain_showcase` 展示一张 512 × 512 米的杉林河谷，包含多层 PBR 地表、山脊、林道、河床和石桥。地形、树石草蕨和线性几何分别流送。可在原生窗口飞行或以第三人称角色探索，也可导出地图交给 Myth Editor 编辑。

![Cedar Crossing 杉林河谷](/images/terrain-forest-after.png)

## 打开已有原生地图

从仓库根目录运行，将示例路径换成完整地图目录中的 `.mythscene`。已有地图包可以直接打开，所需资源通过相对引用加载。

```powershell
$map = ".local-showcase/maps/CedarCrossing/CedarCrossing.mythscene"
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map
```

右键拖动视角，`W/A/S/D` 飞行，`Q/E` 调整高度，按住 `Shift` 加速。按 `1/2/3` 切换前三个相机。相机按活动相机、其余节点顺序排列，`--camera N` 从零开始选择起始机位。

`--headless` 在离屏模式依次捕获地图相机，`--capture` 同样捕获原生窗口中的相机。通过 `--output` 选择输出目录，捕获结果包括 PNG 和记录相机、地形流送状态的 `showcase.json`。启用 `rdg_bench_support` 可在设备支持时记录 GPU 时间。

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --headless --output .local-showcase/map-captures
```

`--map` 与 `--export-map` 分别用于加载和生成路径，每次选择其一。加载已识别的旧 Cedar Crossing 地图时，示例可能在 `--output/bridge-clearance-cache` 生成桥头净空兼容缓存。输出目录应位于原地图目录之外。要在编辑器中打开带当前桥头几何的地图，可导出一份新地图。

## 角色行走与碰撞

从飞行模式按 `Tab` 切换到角色模式，或以 `--play` 直接进入。用 `W/A/S/D` 移动，`Space` 跳跃，右键拖动控制相机。按一次 `Shift` 切换行走或跑步，按 `R` 返回安全出生点并恢复行走。HUD 显示着地、空中或碰撞加载状态。等待碰撞覆盖时，角色保持最近提交的位置。按 `F1` 打开画面设置。 [画质与帧率](/zh/guide/terrain-showcase-settings)

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --play
```

角色素材需要本地准备。通过 `--character PATH` 指定一个 GLB；省略时，示例先查找 `.local-showcase/characters/erika-archer/Mixamo-locomotion.glb`，再尝试 `examples/assets/characters/mudeater-traveler/Traveler-locomotion.glb`。默认回退的 Traveler 可用 Blender 5.2.1 准备。飞行模式可直接预览地图。

```powershell
python scripts/prepare-terrain-showcase-traveler.py --blender "<Blender 5.2.1 executable>"
```

自定义角色采用米制、+Y 向上、+Z 朝前、站立脚底 Y=0 的约定。`character-profile.json` 可映射动画，或使用默认名称 `Idle`、`Walking_A`、`Running_A`。完整跳跃表现还需成组提供 `Jump_Start`、`Jump_Idle` 和 `Jump_Land`。角色独立于地图加载。 [可选角色与动作配置](./terrain-showcase-adventurer)

角色碰撞使用 LOD0 地表及已注册的独立桥面、桥栏、岩石和树干。第三人称相机遇到障碍时缩短距离，障碍解除后恢复。水面提供视觉效果，角色可接触河床。

## 准备素材

从头构建示例或导出新地图时，先把锁定的素材下载到本地缓存，再运行两个 Blender 准备脚本。目标目录可换成自选的独立缓存目录。

```powershell
$assets = ".local-showcase/terrain-assets"
python scripts/fetch-terrain-showcase-assets.py $assets
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-assets.py -- $assets
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-forest.py -- $assets
```

脚本按锁定清单校验文件，生成运行纹理和 GLB，全部准备成功后更新 `runtime.json`。第二步准备脚本生成四种树形。已完成的 v2 素材清单可用于单幼杉版本，v3 清单用于混合林。 [树木原型与碰撞](./terrain-showcase-forest)

## 程序生成、运行与截图

```powershell
cargo run --release --example terrain_showcase --features terrain -- --assets $assets
cargo run --release --example terrain_showcase --features terrain -- --headless --assets $assets --output .local-showcase/terrain-captures
```

交互模式可飞行与切换相机。离屏模式在输出目录写入规范化地形源、运行资源、PNG 和 `showcase.json`。选择不同的 `--output` 可分别保留不同配置的截图。

## 导出原生地图

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --headless --assets $assets --export-map .local-showcase/maps/CedarCrossing
cargo run --release -p myth_editor -- .local-showcase/maps/CedarCrossing/CedarCrossing.mythscene
```

导出器在资源和流送内容就绪后写出地图。再次导出请选择新目录。也可在编辑器的 **File → Open** 打开 `.mythscene`，从视口相机菜单选择主镜头、沿河镜头和山谷俯瞰镜头。

移动地图时，请携带整个目录。它包含 `.mythscene.assets/` 内的原生几何和图片、`assets/` 内的植被原型，以及 `terrain/` 内的运行包和可编辑源。随包携带 `.myth-terrain-edit.json` 可以在编辑器中继续编辑和构建。

原生场景保留自身相机、灯光、HDR 环境及标准效果。示例对透视相机另外应用空气透视，编辑器打开同一地图时的远山雾感可能有所不同。

## 素材署名

来源页、作者、许可证和逐文件哈希也保存在下载锁定清单中。虽然 CC0 不要求署名，此处保留作者信息与来源，便于审计、替换和继续制作。

| 素材 | 作者 | 用途 |
| --- | --- | --- |
| [Aerial Rocks 02](https://polyhaven.com/a/aerial_rocks_02) | Rob Tuytel | 岩壁地表 |
| [Castle Wall Variation](https://polyhaven.com/a/castle_wall_varriation) | Rob Tuytel | 石桥砌石 |
| [Leafy Grass](https://polyhaven.com/a/leafy_grass) | Charlotte Baglioni | 草地与林下覆盖 |
| [Rocky Gravel](https://polyhaven.com/a/rocky_gravel) | Dario Barresi、Dimitrios Savva | 道路、河岸 |
| [Brown Mud Leaves 01](https://polyhaven.com/a/brown_mud_leaves_01) | Rob Tuytel | 湿土 |
| [Fir Sapling Medium](https://polyhaven.com/a/fir_sapling_medium) | Rob Tuytel、Rico Cilliers | 杉树 |
| [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) | Rob Tuytel、Rico Cilliers | 成熟杉树 B/C 家族 |
| [Tree Small 02](https://polyhaven.com/a/tree_small_02) | Rico Cilliers | 宽冠阔叶家族 |
| [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) | Kless Gyzen | 苔石 |
| [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rob Tuytel、Rico Cilliers | 草丛 |
| [Fern 02](https://polyhaven.com/a/fern_02) | Rob Tuytel、Rico Cilliers | 林下与岸边蕨类 |
| [Kloofendal 48d Partly Cloudy Pure Sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) | Greg Zaal、Jarod Guest | HDR 光照与天空 |
| [Mudeater Animated](https://opengameart.org/content/mudeater-animated) | CDmir、TinyWorlds | 默认旅行者模型、站立与行走；CC0 |
| [Universal Animation Library Standard](https://opengameart.org/content/universal-animation-library) | Quaternius；动作贡献 Gonzalo Furnier | 跑步、起跳、空中与落地动作 |
| [KayKit Adventurers](https://kaylousberg.itch.io/kaykit-adventurers) | Kay Lousberg | 可选骑士模型 |
