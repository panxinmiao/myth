# 3D Gaussian Splatting (3DGS) 融合渲染

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本支持分页静态资产、PlayCanvas / SuperSplat Streamed SOG、原生 Myth Gaussian Stream（MGS）、体验 Package、GPU source residency，以及可选的 voxel First Person 碰撞 companion。

## 1. 开启 3DGS

`3dgs` 开启基础数据、PLY 加载和渲染能力。大多数应用可以直接使用包含全部格式、voxel 碰撞及 glTF/meshopt 代理几何能力的 `3dgs-full`：

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

对构建体积敏感的应用可以只启用需要的格式：

| Feature | 用途 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY 加载与渲染管线 |
| `3dgs-full` | NPZ、SPZ、SOG、voxel 碰撞及 glTF/meshopt 代理几何的完整支持 |
| `3dgs-npz` | NPZ Gaussian 资产 |
| `3dgs-spz` | SPZ v4 Gaussian 资产 |
| `3dgs-sog` | 静态 SOG v2 与 Streamed SOG |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 companion |

## 2. 支持格式与加载

| 入口 | Feature | 加载行为 |
| --- | --- | --- |
| `.ply` | `3dgs` | 静态、分页 `GaussianAsset` |
| `.npz` | `3dgs-npz` | 静态、分页 `GaussianAsset` |
| `.spz` | `3dgs-spz` | 静态、分页 `GaussianAsset` |
| `.sog` | `3dgs-sog` | 自包含静态 SOG v2 |
| `meta.json` | `3dgs-sog` | 未打包静态 SOG v2；关联 WebP/PNG 相对解析 |
| `lod-meta.json` | `3dgs-sog` | 按相机需求加载的 Streamed SOG |
| `.myth-gaussian-stream.json` | `3dgs` | Loose、可分页的 Myth Gaussian Stream |
| `.mgs` | `3dgs` | Packed、可通过 HTTP Range 寻址的 Myth Gaussian Stream |
| `.myth-gaussian.json` | `3dgs` | 包含 visual、view、companion、法律元数据与 provenance 的 Gaussian Package |
| `.voxel.json` + `.voxel.bin` | `3dgs-voxel` | voxel 1.1 碰撞 companion |
| `.voxel.zip` | `3dgs-voxel` | 自包含 voxel 1.1 companion |

通过 `AssetServer` 加载会立即返回句柄，解析完成后自动进入资产存储：

```rust
let npz_cloud = engine
    .assets
    .load_gaussian_npz("assets/3dgs/point_cloud.npz");
let spz_cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/scene.spz");
let sog_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/scene.sog");
let streamed_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/city/lod-meta.json");

let node = scene.add_gaussian_asset("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

需要等待可用状态时，可以使用异步入口：

```rust
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

对于 Streamed SOG，loaded 表示 environment 与最粗可绘制 bootstrap 已就绪，而不是全场景已经下载。更细 LOD 会由 renderer 继续请求。

MGS 与 Package 入口使用异步接口，因为使用前必须完成 bootstrap 完整性校验与 companion binding：

```rust
let cloud = engine
    .assets
    .load_myth_gaussian_stream_async("assets/3dgs/city.mgs")
    .await?;
let package = engine
    .assets
    .load_gaussian_package_async("assets/3dgs/city.myth-gaussian.json")
    .await?;
let node = scene.add_gaussian_asset("packaged_city", package.visual());
```

`load_gaussian_package_async` 通过有界读取解析 manifest，只解析 catalog 中声明
的资源，并返回视觉资源与 typed companion binding。Static 与 Loose resource 会在
decode 前验证长度和 SHA-256；Packed MGS 则先认证 container index，再在每项逻辑
payload range 被获取时完成验证，首帧无需预先下载完整 container。

Region/Representation/Page wire contract、Gaussian Package Schema、源数据准备、
cooking 与部署见独立的
[Myth Gaussian 文档](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)。

如果字节已经在内存中，可以直接调用低层 decoder：

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets.add(asset);
```

低层 `load_gaussian_sog` 只解析自包含 `.sog`；未打包 SOG 需要 `AssetServer` 解析关联资源。展开的 CPU reference `GaussianCloud` 不能直接渲染，必须消耗它并调用 `GaussianCloud::try_pack_myth_packed_v1()`。该适配器会分解 covariance 并量化 rotation、scale 与 opacity，因此新的程序化数据生产者应优先使用 `GaussianPackedV1Builder`。

::: warning 使用 HighFidelity 渲染路径
3DGS 依赖高精度深度和正确的后处理合成。初始化 `App` 时应使用 `RenderPath::HighFidelity`。
:::

## 3. 内存与渲染模型

所有格式共享 `GaussianAsset` 的语义和分页接口，但不强求相同的物理内存布局：

- PLY、NPZ 和 SPZ 使用紧凑的 `MythPackedV1`。
- SOG 直接加载为 `CodebookQ16`，保留其量化数据、codebook 与 SH palette；
  MGS 可以直接携带这一 Myth 自有编码。
- 展开的 `GaussianCloud` 仍是 CPU reference/export 表示，必须经过显式 PackedV1 适配后才能进入运行时。

正常加载路径不会先展开成完整 `GaussianCloud`。`GaussianAsset::expand_for_reference()` 会创建高成本的 CPU 展开数据，不应在正常加载或每帧路径中使用。

renderer 在 GPU 上完成 covariance 和外观准备。同一视图中语义兼容的实例共享逐视图工作集、一次全局深度排序和一次 indirect draw。Gaussian pass 使用不透明几何的深度缓冲，并在 Bloom 和 Tone Mapping 之前合成。

资产用 `GaussianAppearanceEncoding::{Gamma22, Linear}` 描述其拟合颜色的编码方式；这与视图选择的混合域是两个独立概念。`RendererSettings::gaussian_compositing_domain` 提供两种模式：

- 默认的 `ReferenceEncoded` 在 gamma-2.2 域完成 Gaussian 层内混合，再把整个层解析为 linear premultiplied HDR。这与经典 3DGS 直接使用 JPEG/PNG 数值训练的外观更一致。
- `LinearLight` 在 preprocess 中逐 splat 转为 scene-linear 后混合，适合 HDR、雾、Relighting 和强调物理一致性的场景。

无论选择哪种模式，所有可见资产都会先转换到同一个视图混合域，因此仍共享一个工作集、一次点级全局排序和一次 indirect draw。

SPZ v4 可以声明 SH degree 4，但当前 Myth shader 最高计算 degree 3。加载器会发出警告并省略 `l=4` band，degree 0–3 数据保持不变。

未声明具体坐标系的 SPZ 默认按官方约定解释为 RUB。如果明确知道文件来自输出无坐标 tag、但保留原始 RDF 数值的 SplatTransform 工作流，可以显式选择兼容策略：

```rust
let options = myth::SpzLoadOptions {
    untagged_source_frame: myth::SpzUntaggedSourceFrame::SplatTransformRawRdf,
};
let cloud = engine
    .assets
    .load_gaussian_spz_with_options("assets/3dgs/raw-rdf.spz", options);
```

这个选项不会自动检测坐标系。文件中的有效 Adobe 坐标系扩展始终优先；矛盾或损坏的扩展元数据会导致加载失败。生产 source policy 的要求见
[Myth Gaussian 制作指南](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/advanced/gaussian-streaming-format)。

## 4. 点数与资源预算

Myth 没有 SOG 特有的 100 万或 50 万 splat 上限。加载点数与单帧工作集是不同边界：大型资产可以成功解析或流式加载，而 renderer 只会在设备和应用预算内选择当前帧的 splats。

静态 SOG 仍有防止恶意或异常输入导致无界分配的 byte safety limits：

- 单个编码流：64 MiB；
- 所有编码流合计：128 MiB；
- 解码图像合计：256 MiB；
- 自包含 archive：Native 256 MiB，WASM 128 MiB。

默认运行时预算如下：

| 目标 | 逐视图 active splats | GPU source soft budget | 每提交帧 upload budget | Streamed SOG CPU cache | MGS CPU cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 4,000,000 | 512 MiB | 64 MiB | 512 MiB | 512 MiB |
| WASM | 2,000,000 | 192 MiB | 16 MiB | 128 MiB | 256 MiB |

这些 GPU/CPU cache 值是运行时 soft budget；当前可见工作集或 bootstrap 数据在保证前进时可能暂时超过它们。最终逐视图容量始终与设备 storage-buffer 和 compute limits 相交。

公开配置入口：

- `RendererSettings::gaussian_workset`：逐视图 splat 上限。
- `RendererSettings::gaussian_residency`：持久 GPU source budget 与逐帧上传预算。
- `RendererSettings::gaussian_lod`：MGS 目标屏幕误差、fallback distance bands、镜头后方 penalty 与场景 splat budget。
- `AssetServer::set_gaussian_streaming_resource_policy()`：统一且整体校验后再应用的资源策略入口，包含明确的 `mgs` 子策略，以及启用时的 `streamed_sog` 子策略。

MGS 与 Streamed SOG 保留各自独立的 cache 计费和淘汰语义；两个子策略
的 budget 是相互独立的 soft limit，并不是同一物理 cache 的份额。
Streamed SOG logical chunk 并发范围为 `1..=32`，默认 2。

公开统计入口：

- `Renderer::gaussian_workset_stats()`；
- `Renderer::gaussian_residency_stats()`；
- `AssetServer::streamed_sog_snapshot(handle)?.stats()`。
- `AssetServer::myth_gaussian_stream_snapshot(handle)?.stats()`。

Streamed SOG 统计中的 source bytes 不包括输入 archive、图像解码峰值、allocator slack 或逐视图 transient workset。MGS 会按下文所述分别报告 decoded-page、packed-metadata 与 packed full-response 的当前 charge。

应用可以用一个入口同时切换这些 Gaussian 预算：

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Performance);
```

`Performance`、`Balanced` 和 `Quality` 是平台感知的起点；它们会同时覆盖
MGS 与已启用的 Streamed SOG 质量和资源预算，但不会修改其他 renderer 设置，
也不会重置 packed-MGS 的完整响应安全选择。需要精细控制时，仍可在应用 preset
后覆盖上述低层配置。

`Performance` 与 `Balanced` 使用
`GaussianBudgetStrategy::PreserveReferenceDensity`：source-level visibility
拒绝某些 Region 后，会保留其 reference share 为空洞，从而让空间分块 MGS 与
静态源格式在相同采样密度下比较。`Quality` 使用 `FillVisible`，有意把释放的容量
重新分配给仍可见的 Region，以额外成本换取细节。格式基准必须固定 camera、preset、
strategy、viewport 与 workset limit；用不同 strategy 比较，测量的是不同渲染采样
密度，而不是 codec 开销。

`GaussianWorksetStats` 通过 `reference_splats()`、`candidate_splats()`、
`preserve_selected_splats()`、`refilled_splats()` 与 `selected_splats()` 暴露完整
漏斗。有效的 MGS 资产应当在局部视角降低 candidate；非零 refill 则说明质量预设
有意再次花掉了这部分容量。

## 5. Streamed SOG 与 Myth Gaussian Stream

对于新的发布管线，MGS 是 Myth 格式无关的原生 streaming contract。Camera planner 只消费 Region 与 Representation，不依赖 SOG 文件组织；Loose/Packed MGS 共用同一逻辑 manifest 与 Page decoder。标准 renderer 会自动提交 non-blocking/coalesced demand，在切换期间保留旧的 ready selection，并与静态及 Streamed SOG 资产共用同一 per-view workset budget。

Schema 0.10 要求每个 Representation 提供完整有限支撑边界。它与空间局部的 Page
结合后，近景镜头可以在 preprocess 与 sort 之前拒绝无关 Representation。MGS 的
额外元数据必须通过选择性工作、LOD、可 Range 寻址传输与有界驻留体现价值；仅把
source-order Page 套进 manifest 并不会自动带来这种性能收益。

Schema 0.10 注册了两种具有严格 context 的 MGS-native 无损 encoding。
`codebook-q16-page-rans-v1`（`CodebookQ16PageRansV1`）只能用于单个 Codebook-Q16
Page geometry Resource；`codebook-q16-table-rans-v1`
（`CodebookQ16TableRansV1`）只能用于 `myth-codebook-q16-v1` SharedTable 所拥有的
coefficient Resource。Loose/Packed loader 会先验证 stored length 与 digest，再仅从
已验证的 owner context 分派：Page rANS 绑定 `splatCount`/`shDegree`，table rANS
绑定 `entryCount`/`shDegree`。Generic 使用或跨 context 使用都会被拒绝。两种
decoder 都会在进入既有 Codebook parser 前精确恢复 canonical bytes，因此 GPU
layout 与稳态渲染路径不变。

Page-rANS v1 只使用已经晋升的 `MGSNPA13` version-13 wire：固定 74-byte header
绑定 Page context，随后在 degree zero 时存储 17 条 stream，否则存储 19 条。
可逆 transform、byte predictor、raw/rANS14 mode 与可选 four-context rANS stream
都保持在一个可独立获取的 Page Resource 内。Decoder 会拒绝所有更早的实验 envelope，
以及任何不能在 manifest-bound context 下精确闭合的 header、stream dependency、model、
payload 或 canonical reconstruction。

Table-rANS v1 使用 header byte 10 作为整表 transform selector：`0` 表示可逆
wrapping-byte RGB chain `[R, G-R, B-G]`，`1` 表示 absolute `[R, G, B]` plane；
byte 11 是 reserved，必须为零。Writer 会构造两套完整 framed stream catalog，在每套
catalog 内逐 plane 独立选择 predictor 与 raw/rANS14 storage，再记录较短的完整
catalog；整表完全同大小时 RGB-chain 获胜。Decoder 会拒绝其他 transform 值，不保留
单独的 legacy 路径。

MGS 仍是仅支持当前 Schema 的预发布格式。Runtime 只接受 Schema 0.10；Schema 0.9
及所有更早资产都会被拒绝，且没有 migration 或 compatibility path，必须使用当前
toolchain 重新 cook。Native Page 与 SharedTable rANS 是针对不同 context 的生产选择，
并非所有 Resource 永久固定的压缩方案。未来 encoding 必须保留 Page/Range 粒度，
并通过相同的 Native/WASM 体积、decode 时间与峰值 memory 门槛。

### 源格式图像等价门禁

空间重排版本在发布前必须通过相对于源资产的图像门禁。启用
`rdg_bench_support` 的 native build 可通过 `MYTH_GAUSSIAN_QUALITY_PROBE`
读取 `myth.gaussian-quality-fixture.v1` manifest，并向
`MYTH_GAUSSIAN_QUALITY_OUTPUT` 写出 linear、premultiplied HDR RGBA16F、EXR
和 JSON sidecar。比较源格式与 MGS 时，两者必须使用同一个完整场景相机和
compositing contract；`frame.max_active_splats` 必须足以容纳完整的最细
Representation，并设置 `frame.require_full_workset: true`。MGS fixture 还必须
用 `asset.mgs_representation_level: 0` 声明预期的精确层级。Probe 会为该 closure
持有 RAII CPU lease，并要求 renderer 的已提交 presentation telemetry 证明每个 Region
确实绘制且 settled 到同一 Representation level；仅 CPU-ready 不能通过门禁。

每个 fixture 都必须显式声明 `gate`：源捕获使用 `{"mode":"capture"}`；MGS 比较
使用 `{"mode":"compare", ...}`，并提供 fixture 目录内的 `.rgba16f` 相对路径、
必填 SHA-256、最大绝对误差与均方根误差上限。未知或缺失字段、逃出 fixture 目录的
reference、摘要不匹配、不完整 workset、非有限数据、尺寸不匹配以及超出阈值都会使
运行失败；sidecar 会记录已验证的 reference 摘要与实测误差。两个阈值均为零时要求
RGBA16F 字节完全一致。这个门禁验证源格式等价性；近景性能矩阵是另一项测试，必须
固定 preset、budget strategy、workset、viewport 与 camera。

### 通过 HTTP 加载 Packed MGS

Packed `.mgs` 面向正确支持 HTTP Range request 的服务器。默认
`MgsResourcePolicy` 使用
`AssetFullResponsePolicy::Reject`：如果服务器忽略精确 Range request，
以 `200 OK` 返回完整对象，加载会直接失败，而不会静默下载整个资产。
这是生产部署契约，可保持有界的 out-of-core 传输行为。

如果开发服务器暂时无法提供 Range response，应用可以显式允许一次有
物理 byte 上限的完整响应。该策略必须在打开 `.mgs` source 之前设置：

```rust
use std::num::NonZeroU64;
use myth::AssetFullResponsePolicy;

let mut resources = engine.assets.gaussian_streaming_resource_policy();
resources.mgs = resources
    .mgs
    .with_packed_full_response_policy(AssetFullResponsePolicy::AcceptBounded {
        max_bytes: NonZeroU64::new(128 * 1024 * 1024).unwrap(),
    });
engine
    .assets
    .set_gaussian_streaming_resource_policy(resources)
    .expect("Gaussian streaming 资源策略有效");
```

`AcceptBounded` 是显式的开发期 fallback，不能替代正确的生产托管：它会
下载并保留完整对象，因此失去 Range streaming 在网络和内存方面的优势；
大于 `max_bytes` 的响应仍会被拒绝。

MGS 子策略的 `cpu_cache_budget_bytes` 是所有 MGS source 之间的共享预算，
同时计入 decoded page/table 数据、必需的 packed metadata，以及任何已接受的
完整响应 cache；它与 Streamed SOG cache 相互独立。
`MythGaussianStreamStats` 通过 `decoded_cache_bytes`、
`packed_metadata_bytes` 和 `full_response_cache_bytes` 分别暴露三项
charge，`cache_bytes` 是三者之和；同一 snapshot 还提供
`full_response_fallbacks` 与 `full_response_evictions`：

```rust
let stats = engine
    .assets
    .myth_gaussian_stream_snapshot(handle)
    .map(|snapshot| snapshot.stats());
```

MGS source policy、空间/LOD 制作、cache 行为、验证与部署由独立的
[Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/advanced/gaussian-streaming-format)
维护。运行时中，无论资产只存储一个层级还是多个层级，都会使用同一套
Region/Representation/Page 选择模型。

SOG v2 语义来自 PlayCanvas
[SOG v2 规范](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)。
MGS 是 Myth 的独立容器，不是 PlayCanvas SOG wire 格式，也不代表 PlayCanvas
的认可或背书。SplatTransform 采用
[MIT 许可证](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE)；
转换后资产自身的 license 与 attribution 仍须随部署独立保留。

`lod-meta.json` 是真正的 out-of-core 入口，而不是“递归下载全部静态 SOG”。Myth 支持正式 v1 manifest，并兼容当前 SuperSplat 预发布 manifest。

运行时行为：

1. 加载 environment 与各叶节点的最粗表示，使顶层 handle 达到可绘制状态。
2. 根据视锥、距离、FOV 和场景预算选择叶 LOD。
3. 在并发和 CPU cache budget 内获取完整 SOG chunks。
4. 新 LOD 的 GPU pages 完整驻留前继续绘制同一叶的旧层级。
5. 删除或替换顶层 handle 时取消并清理对应流式状态。

manifest 中的 `offset/count` 是 chunk 解码后的 splat-index 区间，不是 HTTP byte range。多个叶/LOD 区间可以共享同一个物理 chunk、页面和外观表。

静态 PLY/NPZ/SPZ/SOG 的 CPU 数据会完整驻留。Streamed SOG 与 MGS 都具有 out-of-core 生命周期；MGS 还支持单个 packed range-addressable object 与 per-resource integrity。

所有 Gaussian 场景实例都支持逐实例展示状态；同一资产的不同节点可以分别设置 `GaussianPresentation`。内置的 `GaussianRadialReveal` 由应用提供 `progress`，renderer 不持有播放时钟；默认的 `GaussianReveal::None` 不产生展示效果。Streamed SOG 与 MGS 使用同一组 LOD constraint。默认的 `Progressive` 会让新可见内容从最粗的已制作层级开始，并在每次原子切换时只细化一级；`Adaptive` 跳过分级细化，直接追踪当前相机最优层级；`CoarsestOnly` 是硬锁定：

```rust
let mut reveal = GaussianRadialReveal::new(center, end_radius)?;
reveal.set_progress(progress)?;
let instance = GaussianInstance::with_lod_constraint(
    streamed_cloud,
    GaussianPresentation::new(GaussianReveal::Radial(reveal)),
    GaussianLodConstraint::CoarsestOnly,
);
let node = scene.add_gaussian_instance("streamed_gaussian", instance);

scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Progressive);
```

Streamed SOG 会保留逐实例/逐叶的切换状态。MGS 则按 scene、camera、node 与 Region
持有逻辑 active/target；共享同一 handle 的节点可以采用相互冲突的 constraint，而
共同物理 Page 仍只解码、上传和驻留一次。

MGS 的 transport/decode readiness 与 presentation readiness 有意分离。
`MythGaussianStreamSnapshot` 提供 cache 与 RAII demand 聚合工作量，但不会把 CPU-ready
误报成已绘制。应用应使用 `Renderer::gaussian_streaming_presentation_stats()` 获取提交
事务级 Region 状态，包括 active/desired/中间 Representation、transition CPU/GPU
readiness、首次提交绘制帧，以及 `LoadingInitial`、`UploadingInitial`、`Recovering`、
`Refining`、`SingleLevel`、`PinnedCoarsest` 或 `Settled` phase。首次提交绘制只表示
queue submission 边界，不表示 GPU 已执行完毕或屏幕中一定产生了可见像素。若 active
closure 被回收，`Recovering` 可以通过 `active()` 报告实际提交的完整 resident fallback，
并由 `transition_target()` 指出正在恢复的 closure；不完整 closure 永远不会成为 active。

`gaussian_lod_streaming` 是面向 Streamed SOG 的高质量 coarse-to-fine / radial reveal 示例。Native 可以不传资产直接启动，再通过 UI 选择 Streamed SOG 目录或 `lod-meta.json`：

```powershell
cargo run --release --example gaussian_lod_streaming --features 3dgs-sog
```

命令行目录/`lod-meta.json` 和 `MYTH_GAUSSIAN_ASSET` 仍可用于自动启动。示例会保留当前画面，等新来源完成 coarse bootstrap 后才原子切换；取消选择或加载失败不会清空已显示的资产。

初始相机不会使用完整 AABB 做传统的 mesh-style fit。示例按 Streamed SOG leaf 的 finest-available splat count 计算加权中位中心，以中央 25%–75% 范围决定较近的初始镜头，并保留中央 10%–90% 范围作为 Reveal 的主要尺度，让少量远端 floaters 不再主导构图。Reveal 最后以很短的收尾覆盖完整 bounds，避免恢复默认展示状态时让远端内容突然出现；完整 bounds 同时用于 far plane 和 Orbit 上限。该策略只是缺少作者视角时的 showcase fallback，不会改变通用 `Camera` 行为。

WASM 先构建单个 Gallery 示例，再以 HTTP 托管 `dist/gallery`：

```powershell
cargo xtask build-gallery --release --only gaussian_lod_streaming
```

可以直接打开 `viewer.html?example=gaussian_lod_streaming`，再在 UI 中输入托管后的 `lod-meta.json` URL；`#content=<URL 编码后的 lod-meta.json URL>` 仍可自动加载。浏览器的单文件 picker 无法提供 manifest 引用的 sibling chunks，因此本地 Streamed SOG 目录需要先通过 HTTP 托管。播放时按 `R` 重播，按 `Space` 暂停或继续；鼠标可 Orbit/缩放视图，未交互时可保持自动 Orbit。

## 6. Voxel 与 First Person

`WalkControls`、`FirstPersonConstraint` 和通用 `CharacterCollisionQuery` 是不依赖 3DGS feature 的引擎能力；Free Flight 无需 Gaussian 或 voxel 支持。`3dgs-voxel` 在其上增加官方 voxel 1.1 JSON/BIN 配对文件和只包含唯一同 stem 配对的 `.voxel.zip`。voxel 是独立的碰撞资产，不会根据 Gaussian 文件名隐式加载。

voxel 1.1 位于 PlayCanvas render frame。将它连接到 Gaussian node 时必须应用坐标 adapter：

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("voxel handle 已完成异步加载");

let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// look_enabled 只应在窗口后端确认 cursor capture 后为 true。
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

`TransformedCollision` 当前要求 uniform scale、无 shear，并保持 local Y 与 world Y 平行。角色尺寸、eye height、step、skin 和速度均是应用配置，不属于 voxel 文件格式。

`Camera::screen_ray` 可生成平台无关的 world ray；`WalkTargetNavigator` 将点击目标转换为与键盘相同的 `WalkCommand`。Point-and-Go 使用直线 steering，不包含 navmesh/pathfinding；目标被障碍阻挡时会以 `Blocked` 结束，但仍保持 First Person collision 模式。

First Person 是统一导航模式：没有 voxel 时仍可使用 Free Flight；连接 voxel 后可启用 collision 和 Point-and-Go。`N` 可在 collision 与 No-clip 间切换；从 No-clip 恢复时会在当前位置尝试安全启用 collision，角色 capsule 仍与实体重叠时保持 Free Flight。

应用可以直接创建无需碰撞查询的 Free Flight 控制器：

```rust
let mut first_person = WalkControls::new_free_flight(eye, eye + Vec3::NEG_Z);
first_person.update_free_flight(camera_transform, &engine.input, look_enabled, dt)?;
```

## 7. Viewer 与交互

统一示例可以加载 Gaussian 和可选 voxel companion：

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

先打开或拖入 Gaussian，再按需通过独立按钮选择 `.voxel.json` 或 `.voxel.zip`。JSON 入口要求同路径下存在 sibling `.voxel.bin`。切换 Gaussian 会清除属于旧画面的碰撞资产；如果已经处于 First Person，则降级为 Free Flight，而不是退出导航。

对于 Gaussian Package，Native Viewer 支持选择和拖入
`.myth-gaussian.json`；Web Viewer 支持
`#content=<percent-encoded Package URL>`，包括 signed URL 和从同一逻辑目录
加载的 Loose Package sibling。Viewer 会应用 `content.resourceToPackage`、
`defaultView` 和碰撞 companion transform。
当已加载的 Package 携带 build provenance 时，**Export Current Camera for
Authoring...** 会写出严格的 `.myth-gaussian-view.json` handoff。Viewer
不会打开或回写 Build Recipe；请使用
[Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/advanced/gaussian-packages)
应用该 handoff。

Viewer 的 First Person 交互如下：

- `Tab` 从当前 Orbit 位置进入 First Person，或返回 Orbit；没有可用 voxel 或无法建立安全 collision spawn 时使用 Free Flight。
- collision 可用时，`Choose Walk spawn on surface` 可在 occupied surface 上选择安全 spawn；左键或单指点击设置 Point-and-Go 目标，`WASD` 手动移动并取消自动目标，`Space` 跳跃。
- `N` 从 collision 切到 No-clip；再次按下会尝试在当前位置安全恢复 collision。如果 capsule 与实体重叠，则保持 Free Flight。
- Free Flight 中仅在按住右键进入 Direct 时使用 `WASD` 移动，`Space`/`Q` 上升/下降。
- 按住右键进入 Direct 并捕获 pointer；松开后，collision 模式恢复 Point-and-Go，Free Flight 停止手动导航并恢复画面选择。
- `R` 返回本次 First Person session 的 spawn 及其保存的约束模式；如果该 session 从 collision 进入 No-clip，则返回安全 collision spawn 并恢复 collision。纯 Free Flight session 则返回其 Free Flight spawn。
- `Escape` 可作为兜底释放 Direct pointer capture。

### 场景射线查询

`Scene::raycast` 对 CPU 可访问的静态 triangle mesh 提供场景权威查询：

```rust
let outcome = scene.raycast(
    world_ray,
    &engine.assets,
    SceneRaycastOptions::default(),
);
if let Some(hit) = outcome.hit {
    println!("hit {:?} at {:?}", hit.node, hit.world_position);
}
```

查询使用 Scene 缓存的 world transform；编辑 transform 后应先调用 `scene.update_matrix_world()`。结果会同时返回 `limitations`。skinned、morphed、非 triangle topology 或缺少 CPU 数据的 geometry 不会被静默当作精确 miss；可通过 `allow_bounds` 明确允许 bounds fallback。这个 CPU 查询不覆盖 Gaussian，画面中的 Gaussian 应使用下面的异步拾取。

### 异步画面拾取

启用 `3dgs` 后，可以对后续某个提交画面发起非阻塞拾取。请求按 FIFO 处理，每个合格 view 最多推进一个请求：

```rust
let request = engine.request_visual_pick(
    myth::math::UVec2::new(pixel_x, pixel_y),
    VisualPickOptions::default(),
)?;

match engine.try_resolve_visual_pick(request)? {
    VisualPickStatus::Pending => {}
    VisualPickStatus::Ready(result) => {
        if let Some(hit) = result.hit {
            println!("hit {:?} at {:?}", hit.node, hit.world_position);
        }
    }
    _ => {}
}
```

坐标使用渲染目标的物理像素，原点在左上角；Web UI 需要先按 canvas 的实际 backing-size 将 CSS 坐标换算为物理像素。结果描述已提交画面中的可见位置，不代表该位置可行走；collision 与 Point-and-Go 仍使用 voxel，Free Flight 不执行表面导航。当前 coverage 包含 `VisualPickCoverage::GAUSSIAN`，但不包含 opaque mesh；默认 alpha threshold 为 `0.3`，因此 `hit: None` 既不排除同一像素上的 opaque mesh，也不排除低于阈值但仍可见的 Gaussian。调用方应持续轮询结果，或在放弃请求时调用 `cancel_visual_pick`。

## 8. Relighting

Relighting 使用一个与 Gaussian 场景对齐的普通 glTF/GLB 代理网格，把 Myth 的标准灯光、IBL 和阴影传递到 Gaussian 画面。代理网格不是 SOG/SSOG 的一部分，也不会出现在主画面中；应用应将它与 Gaussian 节点放在同一世界变换下，并为其提供有效法线和不透明 `PhysicalMaterial`。使用线性 0.5 灰、metalness 0、roughness 1 的材质可获得与默认 `brightness = 2` 匹配的中性结果。

```rust
let proxy = scene.instantiate(proxy_prefab.as_ref());
scene.set_gaussian_relighting_proxy_subtree(
    proxy,
    Some(GaussianRelightingProxy::new()),
);

scene.edit_gaussian_relighting_settings(|settings| {
    settings.set_enabled(true);
    settings.set_blend(1.0).unwrap();
    settings.set_brightness(2.0).unwrap();
    settings.set_background(1.0).unwrap();
    settings.set_texture_scale(0.5).unwrap();
});
```

`blend` 控制效果强度，`brightness` 缩放代理照明，`background` 决定代理未覆盖像素的乘数，`texture_scale` 在 `0.1..=1.0` 内控制离屏纹理预算。缺少代理、代理尚未加载或没有合格的不透明 Physical mesh 时，Gaussian 保持原貌；`enabled = false` 或 `blend = 0` 不创建 Relighting pass 和纹理。该功能同时适用于静态 PLY/NPZ/SPZ/SOG 与 Streamed SOG，因为它位于统一 Gaussian 合成阶段。

可运行 `cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf` 查看内置的配对 Gaussian/代理演示；Native 版本也接受一个 SOG（或 `lod-meta.json`）和一个已解压 Draco 的 glTF/GLB 代理路径。

## 9. Web 资产与部署

Web Viewer 可以通过 URL fragment 指定画面与碰撞资产：

```text
#content=<Gaussian 或 lod-meta.json URL>&voxel=<voxel URL>&spz-frame=splat-transform-raw-rdf
```

参数值需要正常 URL 编码。fragment 不会进入托管服务器的 request target 或 Referer，因此应优先用于携带 signed asset URL。旧的 query 入口只适合不带自身 query/fragment 的公开资产。

`spz-frame` 只影响没有具体坐标 tag 的 SPZ，可选值为 `official-rub`（默认）或 `splat-transform-raw-rdf`；Viewer 不会根据数据内容猜测。

浏览器本地选择的 Loose Package JSON 无权读取 sibling 文件；请通过 HTTP 提供
完整目录，并使用 Package URL 启动。只有 asset URL 自身不含 query/fragment 时
才适合 page-query 形式；signed URL 应使用 fragment launch。

部署限制：

- 资产 URL 必须是 HTTP(S)，且不能在 userinfo 中包含 username/password。
- HTTPS 页面拒绝加载 HTTP 资产。
- 浏览器无法在 redirect 前检查目标，因此 Myth 的 HTTPS Fetch 会拒绝所有 redirect；请提供最终直达 HTTPS URL。
- 每个 HTTP 请求具有 30 秒 deadline。发布页面建议发送 `Referrer-Policy: no-referrer`。
- Myth 自有日志会移除 URL userinfo、query 和 fragment。不要在使用 signed URL 时全局启用 `ureq=trace`，第三方 transport 日志可能在 Myth 脱敏前输出完整 URL。
- `AssetReadCancellation` 是单次读取范围的取消 token，不等同于取消可能被多位调用者共享的 `AssetServer` handle。
- 当前 WASM HTTP backend 面向浏览器主线程；Node.js 和 WebWorker 不是当前支持目标。

## 10. 当前限制

- 静态 Gaussian 资产不是 out-of-core；大型静态资产仍会完整占用 CPU source memory。
- `ReferenceEncoded` 保证 Gaussian 层内的训练编码域混合；它在 Bloom/Tone Mapping 前解析为 linear premultiplied 层，不等同于在任意 HDR 背景上执行最终 display-referred gamma 混合。
- SPZ degree 4 的最高 SH band 暂不渲染。
- Point-and-Go 不执行寻路。
- Relighting 当前是逐 Scene/主视图能力；多相机、XR 和代理自动配对尚未包含。画面拾取目前只覆盖 Gaussian，不返回 opaque mesh hit。
- Relighting proxy 是独立的 CPU-direct 补充绘制域；生产配置应使用 `GpuDrivenMode::Auto` 或 `Off`。`Required` 与启用阴影的隐藏 proxy 同时使用时会明确报告 unsupported shadow domain。

## 相关文档

- 制作并验证 MGS 与 Gaussian Package → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)
- 理解资产、驻留与流式边界 → [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
