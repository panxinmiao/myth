# 加载与 Gaussian 流式传输

Myth 将资产源的生命周期与逐视图选中的渲染工作分离。常驻格式在加载后保留完整 CPU source；MGS 和 Streamed SOG 则维护 out-of-core 状态，并随相机需求获取更精细的内容。

新的流式部署应优先使用 MGS。Streamed SOG 是面向现有 `lod-meta.json` 场景的兼容来源，而不是 Runtime 其他部分必须继承的内部模型。

## 加载常驻源资产

同步 `AssetServer` 入口会立即返回 handle，后台加载完成后自动填充 asset storage：

```rust
let ply = engine
    .assets
    .load_gaussian_ply("assets/3dgs/object.ply");
let npz = engine
    .assets
    .load_gaussian_npz("assets/3dgs/object.npz");
let spz = engine
    .assets
    .load_gaussian_spz("assets/3dgs/object.spz");
let sog = engine
    .assets
    .load_gaussian_sog("assets/3dgs/object.sog");

let node = scene.add_gaussian_asset("object", spz);
```

如果后续初始化依赖可用资产，请使用异步入口：

```rust
let cloud = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/object.sog")
    .await?;
```

解包后的 SOG `meta.json` 必须通过 `AssetServer` 加载，因为其图像流需要相对 manifest 解析。内存中已有 self-contained SOG 字节时，可以调用底层 decoder：

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets.add(asset);
```

展开的 `GaussianCloud` 是 CPU reference/export 表示，不是可渲染的 Page 布局。已有 covariance 数据可以显式通过 `GaussianCloud::try_pack_myth_packed_v1()` 适配；新的程序化 producer 应优先使用 `GaussianPackedV1Builder`。

### 未标记的 SPZ 坐标系

没有具体 coordinate-system tag 的 SPZ 默认采用官方 RUB 约定。如果明确知道该资产来自遗漏 tag、但保留原始 RDF 数值的 SplatTransform 工作流，应显式选择对应策略：

```rust
let options = myth::SpzLoadOptions {
    untagged_source_frame: myth::SpzUntaggedSourceFrame::SplatTransformRawRdf,
};
let cloud = engine
    .assets
    .load_gaussian_spz_with_options("assets/3dgs/raw-rdf.spz", options);
```

这个选项不执行基于内容的自动猜测。文件中的有效坐标元数据始终优先，矛盾或格式错误的元数据会导致加载失败。生产管线的源策略应在 [MGS 制作指南](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/author-mgs)中确定。

### SPZ v4 与 SH4

通用 SPZ runtime 会完整保留并渲染 SPZ v4 degree-4 的 25 个 SH 系数。MGS 0.13 则明确遵循 KHR Gaussian Splatting 核心，只接受 SH0–3；因此把 SH4 SPZ Cook 为 MGS 会在语义边界直接失败，而不会静默截断。PLY、NPZ、SOG 和直接 SPZ 加载在 MGS wire contract 之外仍遵守各自的源格式能力边界。

## 加载 MGS 与 Gaussian Package

MGS 和 Package 使用异步入口，因为经过验证的可绘制 bootstrap 与 companion binding 必须先稳定：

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

只要场景仍在使用 Package 的视觉或碰撞绑定，就应在应用状态中保留
`GaussianPackageAsset`。场景节点保存的是句柄。Package 值及其克隆共同持有
匿名视觉资产、体素碰撞资源，并维持 MCS 源代的有效性。切换 Package 时，先等
新 Package 加载成功，再解绑旧资源并完成可能仍在使用它们的工作，最后释放
旧 Package 的最后一个克隆。

Package 加载会执行有界 manifest 读取，并且只解析 catalog 声明的资源。Loose resource 会校验声明长度和摘要；Packed MGS 会先认证 index，再按需获取并验证各个 range，因此首帧不需要下载完整 container。

Runtime 对 Loose 和 Packed 均要求 MGS `0.13`。这是 MGS 1.0 Freeze Candidate 使用的
线格式版本，仍处于预发布阶段。新建 Gaussian Package 使用 `0.17`，可为 MGS 视觉资产
绑定一个 Packed MCS `0.1` 碰撞伴随资源。[Package 指南](/zh/advanced/3dgs-integration)说明了
如何读取旧版 `0.15` 及其适用范围。

旧 MGS 资产应从原始输入重新烘焙，并重新打包引用该产物的 Package，使声明的资源长度和
摘要与新产物一致。固定相互匹配的引擎与 Toolchain 提交，记录源资产摘要和烘焙选项以便复现。
在引擎中加载之前，对新产物运行 `myth-3dgs mgs validate <asset> --decode`。
完整流程见 [Toolchain 制作指南](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/author-mgs)。

## 理解三种源生命周期

### 常驻资产

PLY、NPZ、SPZ 和静态 SOG 在加载后保留完整紧凑 CPU source。其 GPU Page 仍可逐步上传和淘汰，但 source 本身并不是网络或空间流式资产。

### Streamed SOG 兼容路径

`lod-meta.json` 是真正的 out-of-core 入口。Myth 支持正式 v1 manifest 与当前 SuperSplat 预发布 manifest。

兼容 Runtime 会：

1. 加载 environment 与建立可绘制 bootstrap 所需的最粗数据。
2. 根据视锥、距离、FOV 与场景预算选择 leaf LOD。
3. 在并发和 CPU cache budget 内获取完整 SOG chunk。
4. 在替换层级的全部 GPU Page 驻留前继续绘制旧层级。
5. 顶层 handle 被删除或替换时取消并释放 source 状态。

Manifest 的 `offset/count` 表示解码后 chunk 中的 splat 范围，而不是 HTTP byte range。诊断网络流量时必须区分二者。

### 原生 MGS

MGS 是 Myth 格式无关的 out-of-core Runtime 契约。相机 planner 选择 Region 与 Representation 图，而不依赖源文件的组织方式。Loose 与 Packed MGS 具有相同逻辑行为：Loose resource 是独立 immutable object，Packed `.mgs` 则把它们绑定到经过认证的 byte range。

Renderer 发出 non-blocking、合并后的 demand，并在细化期间保留完整旧 selection。只有目标 closure 已完整解码、所需 GPU Page 全部驻留，且切换由成功提交的帧发布后，目标才会成为 active。缺失 Page 不会产生只更新了一部分的 Region。

MGS 的价值不仅来自 transport，也来自选择性工作：空间连贯的 Region 可以在 preprocess 与排序前被拒绝，作者制作的 Representation 则能用细节换取屏幕空间成本。单层 MGS 仍具有分页、空间选择、Range transport 和有界 residency；多层 LOD 是可选的制作策略。

Container 结构、resource encoding、验证和制作策略由 [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/concepts/mgs-model)说明，这里不重复定义。

## 控制展示与 LOD 切换

每个 Gaussian scene instance 拥有自己的 presentation 与 LOD constraint。两个节点可以共享同一物理资产但选择不同逻辑层级；公共 Page 仍只解码、上传和驻留一次。

- `Progressive` 是流式资产的默认值。如果相机期望的完整 closure 已在 CPU 解码并在 GPU 驻留，可以直接将其设为 active；否则冷启动会选择预计误差不超过 `progressive_bootstrap_max_error_pixels` 的最粗已制作层级，而不是无条件从最粗层级开始，随后再通过每次原子切换向 desired 层级细化一个已存储层级。
- `Adaptive` 直接以相机当前最优层级为目标。
- `CoarsestOnly` 将独立 selection 固定在最粗作者层级。

对于包含 authored error 的 Region，`projected_error_hysteresis_ratio` 会在 `target_error_pixels` 两侧加入对称死区（默认 10%）。Renderer 会为每个 view、instance 与 Region 独立记住预算前的 camera+hysteresis 层级：只有超过上阈值才细化，只有低于下阈值才降级。随后 scene budget 会生成供 quota、transition 与 demand 使用的权威 desired 层级。因此更紧的预算仍可立即要求降级，而来自静态内容、always-resident Region 或其他实例的瞬时压力不会写入历史；压力移除后的下一次规划会立即恢复时间层级。Instance LOD constraint、LOD selection policy 或配置的 scene splat budget 发生变化时，旧历史会失效一次并执行无状态规划；active 与 target lease 仍可供正常原子切换使用。使用 distance fallback 的 Region 继续采用无状态距离分段选择。

```rust
let mut reveal = GaussianRadialReveal::new(center, end_radius)?;
reveal.set_progress(progress)?;
// 兼容 setter 会同时设置两个宽度；高级应用可以只调整可见波带，
// 而不改变 covariance 恢复时间。
reveal.set_band_width(1.0)?;
reveal.set_visual_band_width(1.5)?;
reveal.set_shape_band_width(0.5)?;

let instance = GaussianInstance::with_lod_constraint(
    cloud,
    GaussianPresentation::new(GaussianReveal::Radial(reveal)),
    GaussianLodConstraint::CoarsestOnly,
);
let node = scene.add_gaussian_instance("streamed_city", instance);

scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Progressive);
```

Transport readiness 与 presentation readiness 被有意分离。`AssetServer::myth_gaussian_stream_snapshot()` 描述 immutable source/cache 状态和聚合 demand 工作；`Renderer::gaussian_streaming_presentation_stats()` 描述提交帧实际选择的内容，包括 active、desired 与中间 Representation、CPU/GPU readiness、首次提交绘制和规范化切换 phase。

`GaussianRadialReveal` 将 visual band 与 shape band 分开。Visual band 控制 opacity、lift、tint 与 dot front；shape band 控制 covariance 恢复。原有 `set_band_width()` API 保持兼容，并原子地设置两个宽度。应用因此可以维持屏幕上清晰可见的高光，同时限制每个 splat 从 dot 恢复为 source shape 的时间。

对于 delayed-dual-wave MGS presentation，`Renderer::gaussian_radial_view_coverage_stats()` 会返回最近一次成功提交视图的低基数 snapshot。每个 instance aggregate 都由 source、presentation、camera、submitted frame、物理 viewport 与 projection kind 约束，并报告投影物理像素面积、可见径向跨度、每 source unit 的径向像素数、贡献 Region 数与 confidence。估计基于非空 submitted draw 证据和 active Representation 的作者 bounds，覆盖透视/正交投影、near-plane clipping 与非均匀 instance transform；它既不需要 GPU readback，也不会物化公开的逐 Region telemetry。空间覆盖或 confidence 不足时，调用方应保留 scene-relative fallback。

首次提交绘制是 queue-submission 边界，不代表 GPU 已执行完成或屏幕中必然存在可见像素。应用因此可以提供真实的加载和细化 UI，而不阻塞 renderer。

Region 短暂离开视锥时会进入有界的 `visibility_grace_frames` 宽限期。在此期间，renderer 会保留该 Region 的 active 与 target lease，使相机快速转回时不必重新冷启动；但 Region 会立即停止绘制，也不会 touch 或刷新 GPU residency。显式隐藏或删除实例仍会立即释放 view 状态；宽限期只适用于临时的相机可见性变化。

## 配置预算与观察压力

默认 Runtime 预算是起点，而不是资产上限：

| 目标 | 逐视图 active splat | GPU source 软预算 | 每提交帧 upload | Streamed SOG CPU cache | MGS CPU cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 4,000,000 | 512 MiB | 64 MiB | 512 MiB | 512 MiB |
| WASM | 2,000,000 | 192 MiB | 16 MiB | 128 MiB | 256 MiB |

GPU 和 CPU cache 是软预算。可见 workset 或必要 bootstrap 可以为保证前进而暂时超出预算；最终逐视图 workset 仍受设备 storage-buffer 与 compute 限制。

可见的 active MGS Representation 在每个成功提交帧都保留**完整物理页闭包**，
包括配额取整后 selected splat 为零的页。绘制配额不等于驻留租约：如果 budget/TTL
维护回收零配额页，整个原子 Region 就会失效、恢复，并反复触发 `FillVisible`
配额重分配，导致静止相机下的闪烁。租约只覆盖当前可见主视图/阴影 dispatch，
并不常驻所有已加载 LOD 或离屏 Region；离开可见集合后仍按预算/TTL 回收。
非原子来源的零配额页维持原来的跳过行为，点数上限不变。

在 `PreserveReferenceDensity` 下，workset 会先在每个 Region 的 desired post-LOD population domain 中分配配额，再通过稳定、嵌套的 Page 内采样将配额映射到当前 active Representation。因此，一个 Region 的 active 切换不会移动其他 Region 的 reference interval，也不会重排其已选 source index。提高或降低 workset 上限只会扩展或收缩嵌套样本；更低预算应得到较低但时序稳定的密度，而不是整组样本重新洗牌造成的闪烁。

Native 与 WASM 的默认值仍有意保持差异。WASM 较低的 workset、residency、upload 与 cache 预算可能使可见密度低于 Native，或使细化更晚完成，但两个目标遵循相同的稳定选择契约；浏览器预算较低本身不应再导致更剧烈的时序重排。

MGS transport 与 decode 另有一组由所有活跃 MGS source 共享的硬准入上限：

| 目标 | Resource read | Decode stage | 在途 stored bytes | 在途 decoded bytes |
| --- | ---: | ---: | ---: | ---: |
| Native | `clamp(CPU × 2, 4, 16)` | `clamp(CPU − 1, 1, 8)` | 128 MiB | 256 MiB |
| WASM | 4 | 1 | 32 MiB | 64 MiB |

这些上限约束后台工作，而不是 cache residency。若某个 Page 声明的 Resource
closure 本身无法放入显式 byte limit，Runtime 会返回带有 policy 字段的诊断，
而不会临时超用硬上限。这样，同时加载多个场景时，请求数、decode 数和临时内存
压力不会按 source 数量无界放大。

首先应用一套一致的基线：

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Balanced);
```

然后只覆盖应用真正需要的部分：

- `RendererSettings::gaussian_workset`：逐视图 splat 上限。
- `RendererSettings::gaussian_residency`：持久化 GPU source 与逐帧 upload 预算。
- `RendererSettings::gaussian_lod`：目标屏幕误差、fallback distance band、镜头后方 penalty、场景 splat budget、Progressive 冷启动误差上限和可见性宽限期。
- `AssetServer::set_gaussian_streaming_resource_policy()`：MGS 以及启用时的 Streamed SOG cache/transport 策略。

常用只读 snapshot 包括：

- `Renderer::gaussian_workset_stats()`：reference、candidate、selected 与 dropped splat。
- `Renderer::gaussian_residency_stats()`：source residency、upload、defer 与 eviction。
- `AssetServer::myth_gaussian_stream_snapshot(handle)`：MGS cache 与 demand 状态。
- `AssetServer::myth_gaussian_stream_admission_snapshot()`：以无锁快照观察跨
  source 的请求、decode 与在途 byte 压力。
- `AssetServer::streamed_sog_snapshot(handle)`：Streamed SOG fetch/decode/cache 状态。
- `Renderer::gaussian_streaming_presentation_stats()`：已提交的切换状态。
- `Renderer::gaussian_radial_view_coverage_stats()`：无需 GPU readback 的已提交 delayed-dual-wave 屏幕 coverage。

MGS 与 Streamed SOG 具有独立的 CPU cache 与淘汰语义；它们的预算值不是同一物理 cache 的份额。

## 使用 HTTP Range 托管 Packed MGS

Packed `.mgs` 要求服务器正确响应精确 HTTP Range request。默认 `MgsResourcePolicy` 会拒绝服务器对 Range request 返回的 `200 OK` 完整对象，而不是静默下载全部资产，从而保持有界 out-of-core 行为。

用 `Range: bytes=0-63` 之类的小范围检查最终 CDN URL。正常响应应为
`206 Partial Content`，携带 `Content-Range: bytes 0-63/<对象大小>` 和
`Content-Length: 64`，正文为原始字节。请关闭 Packed 路径的压缩和其他内容转换。
Web 跨域加载时，允许 Viewer 的源访问，并向 Fetch 暴露 `Content-Range` 和
`Content-Encoding`。源站和浏览器内都应核对实际看到的响应头。

| 表现 | 排查方法 |
| --- | --- |
| Range 请求返回 `200 OK` | 确认中间层转发 Range 请求并提供原始 Packed 对象。 |
| `206` 校验失败 | 核对返回范围、长度与编码。浏览器中的缺失响应头也可能是 CORS 限制所致。 |
| `416` 或完整性校验失败 | 确认索引与实际返回的字节来自同一份不可变资产版本。 |
| 临时 `503`、`429` 或传输中断 | 从源快照查看重试次数。暂时性的 Range 失败会按有界退避策略重试。 |

Packed MCS 会将碰撞数据的传输错误直接交给调用方。若引导读取失败，保留当前 Package，
等数据源恢复后重新发起替换加载。

如果开发服务器暂时不能返回 Range，应用可以显式允许一次带物理大小上限的完整响应。该策略必须在加载 source 前设置：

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
    .set_gaussian_streaming_resource_policy(resources)?;
```

`AcceptBounded` 是开发 fallback，而不是部署替代方案：它会下载并保留完整对象，放弃 Range streaming 的网络和内存优势。服务器与 CDN 验证见 [MGS 部署指南](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/deploy-mgs)。

## 运行 MGS-first 流式示例

`gaussian_lod_streaming` 是原生 MGS LOD 与 presentation showcase。Streamed SOG 仍在同一 UI 中作为兼容对比：

```powershell
cargo run --release --example gaussian_lod_streaming --features 3dgs-sog
```

Native 版本可以打开 packed `.mgs`、loose `.myth-gaussian-stream.json`，或包含唯一 loose MGS root manifest 的目录；同时也接受 SSOG 目录和 `lod-meta.json`。命令行路径与 `MYTH_GAUSSIAN_ASSET` 可用于自动启动。

示例会保留当前画面，直到替换 source 完成 coarse bootstrap；取消 picker 或加载失败不会清空已有场景。初始相机从 MGS Region 或 SSOG leaf 推导稳健加权 frame，避免少量远端 floater 主导完整 AABB。

构建 WASM Gallery 版本：

```powershell
cargo xtask build-gallery --release --only gaussian_lod_streaming
```

打开 `viewer.html?example=gaussian_lod_streaming`，输入托管的 `.mgs`、loose MGS manifest 或 `lod-meta.json` URL。也可通过 `#content=<URL 编码后的资产 URL>` 自动启动。浏览器 file picker 无法授予 loose manifest 读取 sibling 文件的权限，因此 loose stream 必须通过 HTTP 托管。

## Web 启动与部署检查表

Web Viewer 可以通过 URL fragment 接收视觉和碰撞 source：

```text
#content=<Gaussian 或 Package URL>&voxel=<voxel URL>&spz-frame=splat-transform-raw-rdf
```

每个参数值都应正常进行 URL 编码。Fragment 不进入托管服务器的 request target 或 Referer，因此更适合 signed asset URL。只有当资产 URL 自身不含 query 或 fragment 时，才应使用遗留 page-query 形式。

发布前请确认：

- 资产 URL 使用 HTTP(S)，且 URL userinfo 中不包含 username/password。
- HTTPS 页面不混合加载 HTTP 资产。
- 提供最终直达 HTTPS URL。Myth 的浏览器 fetch 会拒绝 redirect，因为跟随之前无法检查目标。
- 为 Packed MGS 配置正确的 byte range，并对已部署 CDN 发起实际 Range 测试。
- Loose MGS 与 Package manifest 的所有 sibling resource 位于预期相对路径。
- 使用 signed URL 时考虑发送 `Referrer-Policy: no-referrer`。
- 使用 secret 时不要启用第三方 transport trace；Myth 会脱敏自身 URL 日志，但无法清理依赖更早产生的输出。
- 将 `AssetReadCancellation` 理解为单次 read 的取消，而不是取消可能被共享的 `AssetServer` handle。

当前每个 HTTP request 的 deadline 为 30 秒。WASM backend 面向浏览器主线程，Node.js 和 WebWorker 不在支持矩阵内。

## 相关文档

- Runtime 设计与 ownership → [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 相机构图、导航与拾取 → [Viewer 与导航](/zh/advanced/3dgs-viewer-navigation)
- MGS 制作 → [制作 MGS](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/author-mgs)
- MGS 部署 → [部署 MGS](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/deploy-mgs)
- Gaussian Package → [发布 Package](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/publish-package)
- MGS 规范契约 → [MGS 1.0 Freeze Candidate](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/specifications/mgs/1.0-fc)
