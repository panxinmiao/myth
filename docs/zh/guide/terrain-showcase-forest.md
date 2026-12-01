# Cedar Crossing 的混合林与树干碰撞

混合林用四种树形形成杉林河谷。每棵树选择一整套原型，树干、枝条和叶片共享枢轴和实例变换。杉树是主要树种，阔叶树和幼杉提供不同冠层，布局为道路和桥头保留通行空间。

![杉林河谷的混合林](/images/terrain-forest-overlook.png)

| 原型家族 | 作者对象 | 用途 |
| --- | --- | --- |
| `fir-sapling-a` | `fir_sapling_medium_a_LOD1` | 幼杉 |
| `fir-mature-b` | `fir_tree_01_b_LOD1` | 较密的成熟杉树冠 |
| `fir-mature-c` | `fir_tree_01_c_LOD1` | 另一种成熟杉树轮廓 |
| `broadleaf-small-a` | `tree_small_02_LOD1` | 低而宽的阔叶树冠 |

素材由 Poly Haven 提供，采用 CC0。 [Fir Sapling Medium](https://polyhaven.com/a/fir_sapling_medium) · [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) · [Tree Small 02](https://polyhaven.com/a/tree_small_02) · [许可证](https://polyhaven.com/license)

## 准备素材与生成地图

先下载锁定素材并运行基础准备脚本，再运行 `prepare-terrain-showcase-forest.py` 生成四树形运行清单。脚本将依赖同一枢轴的部件组合为树形，预合成颜色与覆盖纹理，并输出通过 alpha mask 绘制的 GLB。已有基础运行清单可通过 `--baseline-runtime PATH` 显式指定。 [准备素材](./terrain-showcase#准备素材)

在准备完成的缓存上生成原生地图，再直接打开该地图。

```powershell
$assets = ".local-showcase/terrain-assets"
$mapDir = ".local-showcase/maps/CedarCrossing"
cargo run --release --example terrain_showcase --features terrain,scene-io -- --headless --assets $assets --export-map $mapDir
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "$mapDir/CedarCrossing.mythscene"
```

## 树干碰撞

示例把 `tree-{variant}-trunk` 绑定到相应的木质网格，并使用它的三角形作为角色和相机障碍。树冠叶片保留为视觉几何。需要阻挡角色的分件应显式注册碰撞，不能仅依赖材质、植被原型或导入场景中的显示网格。

树干、LOD0 地表和独立桥面各自流送。角色需要其扫掠范围内的碰撞覆盖，缺页时等待加载。打开原生地图包时会按相对引用读取这些资源。 [地表内容与碰撞](/zh/guide/terrain-content) · [角色查询](/zh/guide/terrain-runtime#角色与查询)

## 调整角色速度

角色默认在 1.75 m/s 行走目标和 6.0 m/s 跑步目标之间切换。可以用 `--walk-speed` 和 `--run-speed` 覆盖，范围为 0.1–12 m/s，跑速须大于走速。地面动画依据实际速度和步幅推进；起跳、空中、落地使用各自的片段时间。

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "$mapDir/CedarCrossing.mythscene" --play --walk-speed 1.75 --run-speed 6
```
