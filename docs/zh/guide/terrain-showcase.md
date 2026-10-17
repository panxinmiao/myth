# Cedar Crossing 地形展示场景

`terrain_showcase` 是一张 512 × 512 米的杉林河谷：四层实拍地表、山脊、蜿蜒河床、林间道路、石桥和独立流送的树木、苔石、草丛。它使用真实 Heightfield、P6 内容流送和 P8 线性内容，不是预渲染图片或整张地图的静态网格。

场景以写实地图展示为目标。第三方照片与几何经过离线处理，镜头构图、材质、曝光与轮廓以引擎的实际输出检查；“3A”是美术方向，不是未经人工验收的质量等级。大世界规模、驻留预算和性能结论应查看 [P9 验证记录](../architecture/terrain-p9-validation)。

![Cedar Crossing 实际引擎截图](/images/terrain-cedar-crossing.png)

预览为 Myth 的 Release 构建在 1600 × 900 分辨率下直接输出的原始画面。地表纹理、杉树、苔石、草丛和 HDR 天空来自下列 CC0 素材；地形高度、河道、道路、桥梁几何、内容分布及光照由本示例生成。仓库保留这一张实图，完整源素材由锁定清单下载到独立缓存。

## 准备素材

源素材全部来自 [Poly Haven](https://polyhaven.com/)，遵循其 [CC0 许可](https://polyhaven.com/license)。源码仓库只保存下载脚本和小型锁定清单，不提交约 122 MiB 的上游文件。默认缓存 `.local-showcase/terrain-assets` 已被仓库忽略，也可以使用外部磁盘。

```powershell
python scripts/fetch-terrain-showcase-assets.py .local-showcase/terrain-assets
blender --background --factory-startup --disable-autoexec --python scripts/prepare-terrain-showcase-assets.py -- .local-showcase/terrain-assets
```

下载器默认读取 `examples/terrain_showcase_support/assets.lock.json`，验证官方长度、MD5 和锁定 SHA256；中断后可重跑。`--refresh-metadata` 是显式更新上游版本的入口，更新后应重新审查素材和锁定清单。Blender 以后台模式选取一个模型变体、将基部放回原点、树木选用作者 LOD1 并完整保留所有几何，岩石与草丛先按材质拆分再按部件预算简化，生成独立 GLB。每个树木部件在 P6 中共享相同位置、旋转和尺度，保留原素材材质，不用平面颜色代替扫描内容。

`runtime.json` 记录实际 Blender 版本、源模型三角数、运行几何三角数和每个 GLB 的 SHA256。准备脚本在导入前重新核对锁定清单中每个源文件的实际长度与 SHA256，全部处理成功才原子替换运行清单；校验或导出失败时保留旧运行清单。当前预算为一棵树 19,016 三角（完整枝干 10,300、作者叶簇贴片 8,716）、岩石 3,000 三角、草丛 2,500 三角。树木直接采用官方 `.blend` 中的 `fir_sapling_medium_a_LOD1`，不再对针叶做整体自动减面；保留作者透明叶簇，并以 MASK 0.35 接入深度与阴影。脚本只附加这个指定的数据对象，不开启或执行源文件脚本。当前使用固定作者 LOD，并非按相机距离切换的多档植被 LOD 系统。

## 运行与截图

```powershell
cargo run --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

交互操作：右键拖动视角，`W/A/S/D` 飞行，`Q/E` 降低/抬高，`Shift` 加速，`1/2/3` 返回固定构图。自由飞行用于检查场景与流送，不接管游戏角色碰撞。

```powershell
# 离屏：1600 × 900，三个固定镜头，完成后退出。
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --headless --assets .local-showcase/terrain-assets --output .local-showcase/terrain-captures

# 原生窗口：执行相同固定镜头，再自动退出。
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --capture --assets .local-showcase/terrain-assets --output .local-showcase/terrain-native
```

输出包括可编辑源快照、发布后的 `.myth-terrain` 及 sidecar、三个 PNG、`showcase.json` 中逐镜头的真实驻留和可选 GPU 时间。`--camera 1` 或 `2` 可以从后续镜头开始迭代。启动时会重新生成确定性地图，不修改此前 P0–P8 验收目录。

主镜头使用岸上约 2 米的视高与 44° 视场，近处的草甸、苔石和杉树框出中景石桥。另两个镜头分别检查沿河细节和山谷全貌。草、树与岸石由同一个低频生态分布场形成疏密变化；较大扫描岩体位于坡脚并埋入地表，仍是 P6 内容实例，和地形山脊共同构成背景。

## 场景组成与边界

| 元素 | 实现 |
| --- | --- |
| 512 米地表与山脊 | 2 米采样间距，64 个基础 Tile，多级 Cook 数据 |
| 地表 | Leafy Grass / Aerial Rocks / Rocky Gravel / Brown Mud 四层 PBR；坡度和河岸控制权重 |
| 杉树、苔石、草丛 | P6 独立内容 manifest/page，稳定 authored 身份；各类加载距离独立 |
| 河床与道路 | P8 对源地形高度和权重的可重复烘焙 |
| 不规则泥岸 | P8 的 Road 整形剖面复用于两条岸线：6 米泥质岸坡、4 米过渡肩，跨越多个地形采样点，改变真实高度数据并遮挡较宽水面的边缘 |
| 水面、桥面 | P8 单独几何流送；周期细波纹法线、IOR 1.333 的深水吸收色表面，HF SSR 与 HDR 反射回退；桥面碰撞由线性内容提供 |
| 石桥立面和栏杆 | 连续拱面与普通 Scene 网格构成的装饰，围绕 P8 桥面组合；独立 Castle Wall 砌石 PBR 材质 |
| 光照与天空 | HDR IBL、方向光阴影、SSAO、TAA/FXAA、深度感知空气透视、轻量 Bloom 与 AgX 色调映射 |

桥梁装饰不等同于新的碰撞几何；示例没有船只、水流物理、交互砍树、动态天气或体积雾。水面是不透明的深水近似，借助真实屏幕空间反射呈现桥与岸边，屏幕外由 HDR 环境反射补足；没有水体透射、折射或体积吸收。空气透视是示例自有的 HDR 后处理 pass，使用当前采样深度和固定 0.1 米近裁面重建视距，增强远山的层次；它没有体积散射或光束。树木采用同一模型的尺度和朝向变体；大规模项目仍需更多品种、经过人工检查的 LOD 与按平台制定的植被阴影预算。

## 本次验证

2026-10-18 的 Release 离屏运行（`showcase-art6`）和原生窗口运行（`showcase-native-final`）均完成三个镜头、写出 PNG/JSON 并以退出码 0 结束。每个镜头的 HF、P6、P8 均达到 settled，三条路径的 `last_error` 均为空；驻留包含 64 个 HF 页和 4 个 P8 Region、460 个线性网格。相机切换后确实触发内容卸载，第三镜头的累计卸载计数为树木 1 页、岩石 3 页、草丛 85 页。

离屏回读尺寸为 1600 × 900。原生窗口请求相同逻辑尺寸，但实际回读为 2000 × 1125，比例为 1.25，体现本机窗口 DPI 缩放；两者渲染像素数不同，不能直接把时间差归因于窗口模式。

| 镜头 | P6 提交部件数 / 草丛数 | 离屏 GPU 样本数 / 范围（ms） | 原生 GPU 样本数 / 范围（ms） |
| --- | ---: | ---: | ---: |
| Cedar Crossing | 5,393 / 4,304 | 62 / 15.83–16.75 | 31 / 22.32–22.93 |
| River Walk | 4,998 / 3,889 | 61 / 14.46–15.20 | 31 / 20.82–21.23 |
| Valley Overlook | 2,286 / 1,228 | 32 / 16.94–17.53 | 31 / 25.02–25.58 |

这些是短截图流程中采得的 GPU 时间，包含场景的 SSR、阴影和后处理，不是稳定性能基线、完整帧时间或跨设备帧率承诺。原生自动捕获验证了窗口渲染与正常退出，不替代长期自由漫游和人工交互验收；大世界性能使用独立 P9 矩阵。

Blender 5.2.1 LTS 在导入前重新认证最终 36 项源文件并完成重建，五个运行 GLB 的 SHA256 与已检查版本一致。独立故障注入验证了长度变化、等长内容篡改和越界路径会被拒绝，原有 `runtime.json` 保持不变。

实图复核未发现河岸断裂、悬浮大岩体或桥洞缺失等阻断问题。本次交付是可以继续美术制作的交互展示样例：远景植被的轮廓、材质层次、生态种类和桥梁细节仍有改进空间，单树模型与固定作者 LOD 的限制仍然存在；不代表商业 3A 美术验收通过。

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
| [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) | Kless Gyzen | 苔石 |
| [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rob Tuytel、Rico Cilliers | 草丛 |
| [Kloofendal 48d Partly Cloudy Pure Sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) | Greg Zaal、Jarod Guest | HDR 光照与天空 |
