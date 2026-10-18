# 地形 Showcase 真实感修正记录

日期：2026-10-18。比较基线为 `terrain` 分支的 `1c45f364`。场景入口、素材准备和操作见 [Cedar Crossing](./terrain-showcase)，此前 `6f994189` → `1c45f364` 的制作记录保留在 [首轮打磨记录](./terrain-showcase-polish)。

本轮从首轮近景退步开始检查：草团边界过于明确，地表与植被颜色脱节，树冠偏黑，河岸和水波显得规整。检查还发现了两个可独立复现的着色问题。因此先修源颜色与着色，再调整场景分布和地表，逐步保存同机位输出；被拒绝的光照与地形候选没有混入最终画面。

## 同机位实际输出

以下图片左侧为 `1c45f364` 的实际输出，右侧为本轮最终输出。三组使用相同相机位置、目标、44° 视场和 1600 × 900 离屏尺寸。并排预览只缩小并添加标题，原始截图不调色、不补绘；像素差只说明画面发生变化，不作为真实感分数。

### Cedar Crossing

![主镜头：左首轮打磨，右本轮修正](/images/terrain-showcase-realism-compare-0.png)

近景重点是低草基底、较高草与蕨类的衔接，以及树冠能否保留颜色和受光层次。恢复前景岩石的体量与下埋关系，避免所有细节集中在远处桥梁。

### River Walk

![沿河镜头：左首轮打磨，右本轮修正](/images/terrain-showcase-realism-compare-1.png)

这个角度同时暴露草地空隙、桥面与岩石法线、水波规则性和桥台接地。评价依据是这些因素在同一画面里是否协调，不能只以新增细节数量判断改善。

### Valley Overlook

![山谷镜头：左首轮打磨，右本轮修正](/images/terrain-showcase-realism-compare-2.png)

俯视检查完整地形覆盖、植被分布、河道连续性及远处材质。山体的大形仍沿用首轮地形：新的程序地形试验在实际画面中更像连续斜面，已拒绝。

## 分阶段因果检查

| 阶段 | 变化与证据 | 结论 |
| --- | --- | --- |
| A：地被与前景 | 以抖动的连续低草基底代替清晰的椭圆草团，保留较高草与蕨类；恢复主镜头和沿河前景岩石的尺度与下埋关系 | 保留；整图编排 5,000 丛草、537 丛蕨、386 棵树、217 个岩石，不以无限增加实例数量补画面 |
| B：源颜色转换 | 在单张诊断平面和正式树叶 GLB 中，复现了 16-bit sRGB + 独立 Alpha 经 Blender 多图打包后压暗；修复为单张源编码 RGBA 预打包 | 保留；恢复源反射颜色，未用曝光或 tint 抵消导出错误 |
| C：SSAO 采样 | Physical 材质把片元的像素位置误当成裁剪坐标，再换算 UV，接触处没有获得预期 AO；改用完整渲染视口归一化像素坐标 | 保留；两个独立接触点获得局部遮蔽，空地保持不变 |
| D：太阳方向 | 尝试让方向光与 HDR 可见亮区更接近；实际图中桥梁正面变成明显黑面 | 拒绝；保留此前太阳方向与曝光，HDR 与方向光仍未完全校准 |
| E：程序地形 | 尝试分段坡脚、支沟和低堆积扇，CPU 采样确认低地与桥头高程不变；主镜头却出现更平滑的大斜面，第二次捕获在 300 秒内未 settled | 拒绝并恢复原高度函数；没有把未查明的超时归因为某个具体预算，也没有按噪声或坡度统计宣称画面改善 |
| F：地表衔接 | 调整草地和湿土材质因子，使低草、裸地与湿岸颜色更接近；保留源纹理的真实尺度和独立地表权重 | 保留；这属于场景美术取舍，与 B 的源颜色修复区分记录 |
| G：法线坐标架 | 无 authored tangent 的 Physical 材质使用单位视线向量求导，且副切线方向与 glTF 约定不一致；改用未归一化的眼向量，并修正副切线方向，覆盖普通和 clearcoat 法线 | 保留；跨视角、镜像 UV 的派生法线结果与 authored tangent 参考一致 |
| H：水波 | 使用不等幅、不同方向的周期波叠加，并加入二维相位扰动，打断长距离平行条纹 | 保留；实际图中的长平行条纹减弱，仍是静态法线近似，没有引入水体模拟 |

这些阶段没有分别构成严格的全因素消融实验。B、C、G 的结论由独立素材或 GPU fixture 支持；A、F、H 的整体美术效果仍以实际同机位画面和人工检查为准。

## 已定位的问题与修复契约

### 树叶颜色：只解码一次 sRGB

官方树叶漫反射为 16-bit sRGB PNG，透明度来自另一张线性图。Blender 5.2.1 的 glTF 多图通道合并路径从 `image.pixels` 读到场景线性 RGB，再写进临时 byte PNG；即使只使用 RGB 和 Alpha 的简单诊断平面，也复现相同压暗。因此不能把它归因于作者的程序 tint、环境光或引擎曝光。

准备脚本现在以 Non-Color 临时读取原始编码样本，关闭预乘影响，将源 RGB 与源线性覆盖写入一张 16-bit RGBA PNG。正式着色图片仍标记为 sRGB，glTF 导出直接拷贝 PNG 原字节，Alpha 保持线性。运行材质按纹理用途解码一次 sRGB；法线和 ARM/roughness 保持线性用途。`runtime.json` 记录预打包图片、源 RGB/Alpha 路径、编码、位深和 SHA256。

树叶在有效覆盖区域的 RGB 均值从错误导出的 **22.973 / 21.097 / 7.995** 恢复为源图的 **87.670 / 84.562 / 51.057**。六个模型的导出 RGB 对源图逐像素误差为 0；树、草、蕨 Alpha 对源图误差为 0，Normal 对源图误差为 0，ARM/roughness 与此前导出逐像素一致。树的 16 → 8 位 roughness 量化最大误差为 0.498 个 8 位值，没有误用 sRGB 曲线。

六个模型的几何属性和索引 accessor 字节保持一致，完整重复准备后的六个 GLB SHA256 也一致。旧 Alpha 合成的量化与新源样本存在不超过 1/255 的差异，树叶在 MASK 0.28 下的有效像素由 260,956 变为 260,876，约减少 0.031%；这不是扩大叶片覆盖来掩盖压暗。

树叶使用明确的 glTF PBR 子集：源颜色、法线、粗糙度、UV、覆盖和双面设置。作者 Blender 程序 tint、Translucent/Transparent 组合没有被烘焙为新的写实薄叶模型；当前仍缺少真实叶片透射。

### 接触遮蔽：验证局部变化，保留空地

Physical WGSL 的片元 `builtin(position)` 已经是屏幕像素坐标。修复使用完整渲染视口得到 UV，再采样半分辨率 SSAO，避免再次执行裁剪空间换算。

同一个 GPU fixture 在旧代码下，两个接触区域均为 **0 个**像素产生至少 4/255 的变暗；修复后分别为 **341 / 633 个**像素，最大变化 **15 / 22**。空地参考值保持 153，最大变化为 0。该验证证明接触处采样恢复且没有给整张图加暗罩，不代表所有材质、所有场景的 AO 已完成全面验收。

示例提供 `--no-ssao`，可在相同机位、相同资产下诊断接触遮蔽。应单独保存输出，不把不同开关的图误当作最终对比：

```powershell
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --headless --no-ssao --assets .local-showcase/terrain-assets --output .local-showcase/realism-no-ssao
```

### 法线坐标架：跨视角对照 authored tangent

修复前，未带 tangent 的几何会随相机方向得到错误的切线坐标架；这直接影响石桥、水面和其他靠导数构造 tangent 的 Physical 材质。修复没有修改法线照片或提高强度，而是对未归一化眼向量求导，并统一副切线 handedness。clearcoat 分支使用同样约定。

GPU fixture 包含 4 个视角、两种 UV handedness、普通与 clearcoat 两类材质，共 16 种组合，并与同一几何的 authored tangent 版本比较。旧代码的平均通道误差为 **0.5914–47.6795 / 255**，最大 **145 / 255**；修复后平均误差不超过 **0.0005 / 255**，最大 **1 / 255**。本轮相关 renderer multiview 测试共 9 项通过。

此外，`terrain_` 筛选的 11 项 renderer 相关检查通过；示例默认功能配置的 `cargo check` 通过，仍报告既有 `last_timing` 未使用警告。这些结果没有表述为全仓无警告或完整渲染回归通过。

## 最终运行验证

包含缓存版本检查的最终 Release 离屏 `final-headless` 与原生窗口 `final-native` 均完成三个固定镜头，写出 PNG 和 `showcase.json` 并以退出码 0 结束。六张原始截图均已逐张查看；逐镜头报告中 HF、P6、P8 均 settled，`last_error` 为空，SSAO 均开启。每个镜头实际激活并绘制 471 个 P8 网格；第三镜头累计卸载树木 0 页、岩石 3 页、草丛 85 页、蕨类 95 页。

离屏图片为 1600 × 900，原生为 2000 × 1125，后者受本机 1.25 倍 DPI 缩放影响。两种模式的实例提交数相同，但 HF 在相同 2 像素误差下会随更高分辨率进一步细化，不能把时间差单独归因于窗口模式。P6 的 `grass_instances` 同时包含草丛和归入 Grass 类的蕨类。

| 镜头 | HF 活动页：离屏 / 原生 | P6 提交部件 / 草蕨 |
| --- | ---: | ---: |
| Cedar Crossing | 190 / 220 | 6,305 / 4,996 |
| River Walk | 220 / 241 | 5,611 / 4,281 |
| Valley Overlook | 220 / 235 | 2,169 / 888 |

同机 GTX 1080 Ti 的短截图窗口如下。首轮数据来自其实际最终捕获，不用来推断某一修改的单独成本；源色、AO、法线、草密度和水面的最终变化均包含在本轮结果中。

| 镜头 | 首轮离屏 GPU 中位数 ms / 样本 | 本轮离屏中位数 ms / 样本 | 本轮离屏范围 ms | 本轮原生中位数 ms / 样本 | 本轮原生范围 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cedar Crossing | 20.249 / 62 | 21.205 / 61 | 20.662–22.112 | 28.047 / 39 | 27.335–28.744 |
| River Walk | 19.985 / 61 | 19.262 / 62 | 18.943–19.803 | 25.740 / 38 | 25.134–26.542 |
| Valley Overlook | 14.914 / 40 | 15.400 / 62 | 14.989–15.798 | 21.372 / 31 | 21.018–21.979 |

独立分析通过了初始基线、首轮打磨、本轮离屏和本轮原生的 12 个真实已发布 cut：根范围完整覆盖、无重叠、相邻 LOD 满足 2:1、相机位置为 LOD0。对两组历史版本各三个镜头的 6 组比较，核对相同机位、视场与离屏尺寸。最终源内容 manifest/page 的长度、SHA256、实例数量和身份也通过检查，实际编排数量与本文一致。

捕获前记录并在分析时重新核对了 105 项源码、配置与着色器文件，以及运行二进制、资产清单和六个 GLB 身份；捕获期间这些输入保持一致。旧缓存经过真实运行被明确拒绝，使用当前脚本完成真实 Blender 重建后，六个 GLB 内容哈希保持不变，新的 `preparation_version: 2` 清单用于重新执行最终离屏和原生捕获。`final-*-before-cacheguard/` 仅保留过程记录，不混入最终时间表和验证结论。

比较固定以下参数。最终输出由捕获元数据与源码核对；历史报告未记录 target/FOV，因此同时核对历史提交的固定相机源码，而非凭画面近似判断机位：

| 镜头 | 眼点 | 目标点 | 垂直视场 |
| --- | --- | --- | --- |
| Cedar Crossing | `[257, 8.5, 151]` | `[270, 11.8, 233]` | 44° |
| River Walk | `[297, 8.7, 174]` | `[269, 10, 224]` | 44° |
| Valley Overlook | `[176, 72, 147]` | `[270, 20, 280]` | 44° |

源地图为 512 × 512 米、1 米采样，近处按 2 像素误差目标细化；HF 焦点半径仍为加载 180 米 / 卸载 230 米，P6、P8 各自独立流送。实际 cut 检查覆盖根范围完整、无重叠、相邻 2:1 和相机 LOD0，同时核对真实绘制数与卸载计数。

截图中的 GPU 时间是短捕获窗口的实际观测，不是稳定性能基准、完整客户端帧时间或跨设备帧率承诺。原生固定镜头验证窗口渲染与正常退出，不替代长期键鼠自由漫游验收。

## 复现与证据

已拥有完整 43 项锁定源文件的旧缓存只需要用当前准备脚本重建；缺少源文件时先重跑下载脚本。准备会新增按内容哈希命名的文件，并在全部成功后原子更新 `runtime.json`。需要保留历史图片对应的资产身份时，先把旧缓存完整复制到另一个目录，再准备新目录；不要覆盖或清理旧的内容文件。

运行清单增加 `preparation_version: 2`，示例启动时会校验这个版本。旧清单缺少该字段或版本不符时，启动会明确提示重跑准备脚本，防止把“更新了着色器”误当作“更新了缓存中的树叶 GLB”。该检查不要求重新下载已有的锁定源文件，也不会自动修改上游锁定清单。

```powershell
python scripts/fetch-terrain-showcase-assets.py .local-showcase/terrain-assets
blender --background --factory-startup --disable-autoexec --python scripts/prepare-terrain-showcase-assets.py -- .local-showcase/terrain-assets
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --headless --assets .local-showcase/terrain-assets --output .local-showcase/realism-headless
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --capture --assets .local-showcase/terrain-assets --output .local-showcase/realism-native
```

本机证据根目录为 `E:/3dgs/output/myth-terrain-showcase-realism-20261018/`：

- `stage-a-cover/`、`stage-b-source-colors/`、`stage-c-ao/`、`stage-f-ground/`、`stage-g-normal-frame/`、`stage-h-water/`：完成阶段的实际 PNG、`showcase.json` 与发布数据。
- `stage-d-sun/`：完成三个镜头但美术效果被拒绝的太阳方向试验。
- `stage-e-landform/`：只有首张 PNG 和已发布数据，后续未在 300 秒内 settled，没有完整 `showcase.json`；`rejected-landform.rs` 保留被拒绝的外部公式，不进入示例源码。
- `final-headless/`、`final-native/`：包含缓存版本检查的最终二进制运行结果，不能用 `final-*-before-cacheguard/` 代替最终验证。
- `assets/source-color-diagnosis.json`、`assets/blend-source-node-diagnosis.json`：原始导出问题与官方材质节点检查。
- `assets/color-pipeline-validation.json`：六模型源颜色、覆盖、数据纹理、几何和重复准备哈希验证。
- `ssao-original-final-fixture.log`、`ssao-fixed-final-fixture.log`：同一接触遮蔽 fixture 的旧代码失败与修复后通过。
- `tbn-original-test.log`、`tbn-fixed-test.log`：同一 16 组合切线坐标架对照的旧代码失败与修复后通过。
- `multiview-gpu-tests.log`：9 项相关 renderer 测试结果。
- `terrain-related-tests.log`、`default-feature-check.log`：11 项 terrain 相关 renderer 检查与默认功能编译检查。
- `old-cache-rejection.log`、`prepare-v2.log`：旧清单启动拒绝与真实 Blender 重建；重建后的六个 GLB 哈希保持不变。
- `measured-source-final.json`：最终捕获使用的 105 项源码、配置与着色器文件，以及二进制、资产清单身份。
- `comparison/validation.json`：通过的 12 个 cut、6 组同机位比较、源内容实例、GPU 观测和捕获输入身份记录。

## 仍然存在的画面限制

本轮修复了能证明的颜色和着色错误，也重新处理了草与地表的衔接。场景仍有单一树种与固定植被 LOD、程序高度场的大曲面、过于平顺的岸线；方向光与 HDR 亮区尚未完全统一。水面仍是不透明 SSR/IBL 反射近似，静态法线和泡沫不提供浅水透射、折射、体积吸收或流体运动。新的支沟公式没有通过画面检查，继续制作山体时应优先考虑有可信地形结构的源数据与局部岩壁几何。

这些限制影响整体真实感。与初始 `6f994189` 相比，其厚草覆盖在部分前景仍有遮挡平滑裸地的优势，不能宣称本轮所有区域都更好。修复通过与运行通过都不等同于商业 3A 美术验收；本轮只对实际检查过的三个机位和上述诊断范围作结论。
