# Gaussian Relighting

Gaussian 捕获通常会保留训练时的光照。Myth 的 Relighting 路径无需改变 Gaussian 资产即可加入场景光照：一个对齐的代理网格接收标准 PBR 光照、IBL 与阴影，其屏幕空间结果再调制 Gaussian layer。

这是一种图像空间光照传递技术，并不意味着原始 radiance field 已被物理分解为材质和光照。当代理能准确贴合可见表面，并且目标是艺术可控的交互光照时，它最为有效。

## 代理边界如何工作

Relighting companion 是带有法线和不透明 `PhysicalMaterial` 的普通 glTF/GLB mesh。它独立于 PLY、SPZ、SOG、SSOG 或 MGS 存储，不会成为 Gaussian paging 或 LOD identity 的一部分。

渲染时，Myth 会：

1. 使用 Scene 的标准灯光、IBL 与阴影，将带标记的代理绘制到屏幕对齐的线性 HDR 和 coverage target。
2. 将全局排序后的 Gaussian layer 解析为线性预乘 HDR。
3. 在代理覆盖位置调制 Gaussian 结果，并在其他位置应用配置的 background multiplier。

代理不会出现在主 color pass 中。Relighting 被禁用、blend 为零，或没有合格代理 mesh 时，render graph 不会创建 proxy pass、target 或 relighting composite variant。

## 连接代理

将代理放在与 Gaussian node 相同的 world transform 下。线性 0.5 灰、metalness `0`、roughness `1` 的材质与默认 `brightness = 2` 相匹配：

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

代理与 Gaussian 必须在位置、方向和缩放上一致。Package transform 是跨制作和部署保留这种关系的首选方式。即使代理单独查看时看起来正确，只要 source basis 与视觉资产不同，仍可能产生滑动高光或错误 coverage。

## 调整质量与成本

| 设置 | 含义 |
| --- | --- |
| `enabled` | 为 Scene 启用 Relighting domain；`false` 会移除相关 pass 与纹理。 |
| `blend` | 在原始捕获和 Relighting 结果之间混合；`0` 使用零资源路径。 |
| `brightness` | 调制 Gaussian layer 前缩放代理光照。 |
| `background` | 代理未覆盖位置的乘数；设为 `1` 可在那里保留原始捕获。 |
| `texture_scale` | 在 `0.1..=1.0` 内缩放离屏 proxy target；较低值减少带宽和内存，但会降低边缘与细节分辨率。 |

可以从 `texture_scale = 0.5` 开始，再在目标显示设备上观察细薄 geometry 与轮廓稳定性。提高 scale 主要改善代理的高频 coverage 边界，并不会增加 Gaussian source 自身的细节。

Relighting 位于 Gaussian layer 解析到线性 HDR 之后，因此常驻 PLY/NPZ/SPZ/SOG、Streamed SOG 与 MGS 都通过同一 composite 路径工作。如果周围效果强调物理一致性，应选择 `LinearLight` Gaussian compositing domain；更重视匹配原始训练外观时，`ReferenceEncoded` 仍然适用。

## 运行示例

内置 showcase 自包含运行：

```powershell
cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf
```

按 `L` 比较 Relighting 开关，按 `Space` 暂停移动灯光，拖动鼠标 Orbit。

Native 示例也可以验证一组匹配的 SOG 或 `lod-meta.json` 与 glTF/GLB 代理：

```powershell
cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf -- <scene.sog-or-lod-meta.json> <proxy.glb> [source-x-orientation-degrees]
```

外部示例当前要求代理在加载前已移除 Draco。这是示例输入约束，而不是 Gaussian Relighting 契约。

## Authored Package 准入

Authored Package 的非空 `relighting` 对象选择封闭的
`neutral-proxy-modulation-v1` profile。Runtime 会先对唯一 `relighting-proxy` GLB
执行有界 source 验证，再把 bytes 交给 generic glTF loader，随后复核 decoded Prefab。
每个 reachable primitive instance 都必须形成 indexed 或 non-indexed triangle closure，
只包含有限的 FLOAT VEC3 `POSITION`/`NORMAL`，normal 长度位于 `[0.98,1.02]`，并显式
引用一个 opaque、single-sided Physical material。材质在线性空间中必须精确为
`[0.5,0.5,0.5,1]`、metallic `0`、roughness `1`、emissive `0`（容差 `1e-5`），且无
texture 或 extension payload。Static forest、transform、allocation、accessor 与 transport
预算都会在 decode 前检查。

准入成功后，Package binding 会公开强类型
`GaussianRelightingProxyVerificationReceipt`，记录 primitive instance 与 verified vertex
数量。Receipt 是准入时事实，并不承诺之后可变的 asset storage 从未被修改。即使
`enabled=false`，非空 authored 对象仍必须完成验证，但禁用时不会应用 authored
composite、ambient 或 key light。显式 `relighting:null` 仍可加载 proxy 以供查看，但没有
receipt，并保持 inactive。

`keyLight.directionToLightPackage` 是 package-space 的单位 surface-to-light vector。
规范化使用 `f64` 计算长度：外层 `[0.999,1.001]` shell 内才接受；如果长度与 1 的差不
超过 `f32::EPSILON`，除把 `-0` 改成 `+0` 外保留原 bits；其它值只在 `f64` 中归一化一次
再舍入到 `f32`。因此 canonical Package round trip 在 bit 层面幂等。

## 失败行为与当前范围

- Gaussian Package 输入仅接受当前 schema `0.11`。顶层 `relighting` 字段必需但可为
  `null`：`null` 表示不启用 authored Relighting；对象值则必须满足完整的强类型契约。
  更早的 Package schema 必须重新打包，Runtime 不提供旧版 Reader 或推断式 fallback。
- 代理缺失、仍在加载或为空时，Gaussian 画面保持不变。
- 只有合格的不透明 Physical mesh 会写入 proxy target。
- Relighting 设置当前面向一个 Scene/main view，不会自动推断多相机与 XR 策略。
- 除非 Gaussian Package 提供关联，否则 proxy/visual 配对必须显式设置；Runtime 不会根据文件名猜测。
- Proxy 是独立的 CPU-direct 补充绘制域。生产配置应使用 `GpuDrivenMode::Auto` 或 `Off`。`GpuDrivenMode::Required` 与隐藏的 shadow-casting proxy 同时使用时会明确报告 unsupported shadow domain，而不是静默丢弃。

## 相关文档

- Gaussian 合成与 source 加载 → [Myth 中的 3D Gaussian Splatting](/zh/advanced/3dgs-integration)
- Package companion 与 transform → [发布 Gaussian Package](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/publish-package)
- Render pass 位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
