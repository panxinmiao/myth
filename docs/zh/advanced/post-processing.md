# 后处理与屏幕空间特效

Myth 的 `HighFidelity` 渲染路径内置了一整套现代后处理与屏幕空间特效。启用的特效会向 Render Graph 添加 Pass；未启用的特效通常在建图时直接省略。DPE 还会移除既无法到达 terminal output、也没有显式 side effect 的已声明分支。

大部分后处理特效都挂在 `scene` 上，可在初始化或运行时随时配置。

::: warning 前提
除选中描边外，本页后处理特效依赖 `RenderPath::HighFidelity`。请确保在创建 `App` 时已选择高保真渲染路径，详见 [渲染路径与帧合成](/zh/architecture/rendering-pipeline)。
:::

## 1. Bloom（泛光）

Bloom 提取画面中的高亮区域并向四周扩散，营造发光感。配合自发光 PBR 材质效果最佳：

```rust
scene.bloom.set_enabled(true);
scene.bloom.set_strength(0.04);        // 强度
scene.bloom.set_radius(0.005);         // 扩散半径
scene.bloom.set_karis_average(true);   // Karis 平均，抑制萤火虫噪点
```

Bloom 采用经典的多级降采样 / 升采样金字塔结构（见 [Render Graph](/zh/architecture/render-graph) 中的拓扑图），在质量与性能之间取得平衡。

## 2. SSAO（屏幕空间环境光遮蔽）

SSAO 为几何缝隙、接触区域增加柔和的暗部，显著提升画面的体积感与真实感：

```rust
scene.ssao.enabled = true;
```

SSAO 复用 Pre Pass 产生的深度与法线缓冲，并在使用前进行模糊处理以消除噪点。

## 3. SSR（屏幕空间反射）

SSR 在屏幕空间内追踪光线，为湿滑地面、抛光金属等表面提供实时反射。反射率来自 PBR 材质实际的 F0/F90，支持纯金属、IOR 和 specular 贴图。合成时只替换基础层环境高光，保留直接光、清漆和 sheen；找不到同一表面的有效反射样本时保留原有照明：

```rust
scene.ssr.set_enabled(true);
scene.ssr.set_quality(SsrQuality::Ultra); // Low / Medium / High / Ultra
scene.ssr.set_thickness(0.01);            // 厚度阈值，影响相交判定
```

::: tip 质量与性能
SSR 提供多档质量预设。`Ultra` 追求最高视觉品质，`Low` 则在移动端等受限平台上保持流畅。可在运行时动态切换。
:::

## 4. SSGI（屏幕空间全局光照）

SSGI 在屏幕空间近似计算间接光照，让物体间产生颜色渗透。它结合历史光照与时域、空间降噪来提高稳定性；画面之外的物体无法直接参与屏幕空间追踪，效果会随视角和可见内容变化：

```rust
scene.ssgi.set_enabled(true);
scene.ssgi.set_quality(SsgiQuality::Ultra);
```

## 5. SSSS（屏幕空间次表面散射）

SSSS 模拟光线在皮肤、蜡、大理石等半透明材质内部的散射，对人物皮肤渲染尤为关键。它依赖 Pre Pass 的法线与 Feature ID，在不透明着色后进行水平 / 垂直两遍模糊。

```rust
scene.ssss.set_enabled(true);
```

## 6. 抗锯齿：TAA / FXAA / MSAA

引擎提供多种抗锯齿方案：

| 方案 | 特点 |
| :--- | :--- |
| **TAA**（时域抗锯齿） | 利用历史帧 + 速度缓冲，质量最高，同时抑制高频闪烁；配合 CAS 锐化恢复清晰度 |
| **FXAA**（快速近似） | 单帧后处理，开销极低，作为最终边缘平滑 |
| **MSAA**（多重采样） | 硬件级几何边缘抗锯齿 |

TAA 是高保真路径的推荐方案，它在解析阶段读写历史颜色 / 深度缓冲，并通过速度缓冲做重投影。

TAA 参数属于相机：

```rust
camera.aa_mode = AntiAliasingMode::TAA(TaaSettings {
    feedback_weight: 0.90,
    sharpen_intensity: 0.0,
});
```

排查闪烁时先将 `sharpen_intensity` 设为 `0.0`，观察时域结果，再单独恢复 CAS 锐化。`feedback_weight` 控制有效历史的占比；遮挡、无效运动和相机切换会单独拒绝历史。运动达到 10 像素/帧时，有效历史权重平滑降至 `min(feedback_weight, 0.8)`，保留移动边缘的多帧采样。

历史颜色保持线性 HDR。Resolve 在 HDR 空间完成历史重建并抑制 Catmull-Rom 过冲，再进行压缩、YCoCg 方差裁剪和混合；输出限制在 `Rgba16Float` 的有限范围。深度判断使用同一运动候选预测的上一帧深度，且单独补偿原始深度纹理的相机 jitter。它支持透视和正交相机，也使用上一帧的骨骼、Morph 和物体变换。

世界空间天空使用排除相机平移的旋转重投影；平面背景保留屏幕坐标。正交相机下的世界天空暂时使用当前帧，避免套用透视方向投影产生无效历史。透明材质、Gaussian 和世界标记在 TAA 之后绘制；它们使用额外无抖动深度预遍历的结果做遮挡判断，自身的颜色不进入 TAA 累计。

这些处理增加了历史深度读取，并将运动纹理由 `Rg16Float` 扩为 `Rgba16Float`，携带预测深度和有效标志。仅在透明物体、Gaussian、标记、场景深度辅助对象或自定义深度消费者需要时，才生成无抖动深度；它需要一张深度纹理和一次不透明几何深度绘制。空透明 Pass 在单采样路径中跳过；启用 CAS 时省掉一次 TAA 颜色隔离拷贝，由 CAS 输出提供隔离。GPU 驱动路径复用可见实例与间接绘制数据。实际耗时取决于分辨率和几何复杂度，不能仅凭 Resolve 的耗时判断完整 TAA 成本。

## 7. HDR、色调映射与色彩分级

整条管线运行在 **HDR 线性色彩空间**中。在最终输出前，Tone Mapping 阶段将高动态范围压缩到显示器可呈现的范围，并应用色彩分级。这保证了 Bloom、自发光、透射等高动态范围效果能够物理正确地融合。

## 8. 选中描边（Outline）

Outline 在 `HighFidelity` 和 `BasicForward` 两条路径上均可使用。默认关闭；应用提供设备根节点，引擎将其可见子网格合并为同一组外轮廓，无需替换设备材质。

```rust
scene.outline.enabled = true;
scene.outline.targets = vec![device_root]; // NodeHandle，可包含多个子树
scene.outline.color = [1.0, 0.35, 0.025, 1.0]; // 线性 LDR RGBA
scene.outline.width = 3.0; // 物理输出像素，支持 1～6

// 取消选择；也可以将 enabled 设为 false。
scene.outline.targets.clear();
```

渲染图先将选中网格绘制到无抖动、单采样的 `Outline_Selected_Depth`，再由 `Outline_Composite` 对完整遮罩生成外轮廓，并用同一像素网格的场景深度处理遮挡。高保真路径在 ToneMapping 后、FXAA 前合成；BasicForward 在 Present 前合成。描边不写入 TAA 历史，也不参与 Bloom，Marker 和界面随后绘制。

遮罩复用深度预通道的物体变换、骨骼、Morph 和 alpha-test。第一版支持不透明及 alpha-cutout 网格，采用可见轮廓模式；透明混合、透射材质、Gaussian 和自定义程序化几何不在该遮罩范围内。多个目标合并成一个轮廓组，使用同一种颜色，不绘制组内相接网格的接缝。`depth_bias` 是 reverse-Z 设备深度比较容差，默认 `0.00001`。

关闭或没有可绘制的选中网格时，不声明描边 Pass 和临时纹理。启用时至少增加一次选中几何深度绘制和一次颜色合成；TAA 或 BasicForward 可能还需要匹配输出网格的场景深度。已缓存的管线和 transient pool backing 遵循渲染器自身生命周期。性能需要按目标设备和分辨率测量。

## 性能哲学

得益于 SSA Render Graph，这些特效**按需付费**：

- 关闭某个特效 → composer 通常直接省略其 Pass；DPE 还会移除只服务于不可达分支且没有显式 side effect 的已声明工作。
- descriptor 兼容且生命周期不重叠的 transient texture 可以复用 pool backing，从而降低 transient 显存峰值。

被禁用 feature 的 Pass 不会进入 transient materialization、prepare 或 command recording。共享的帧设置仍然存在；已初始化的 pipeline 可能在 renderer 生命周期内保持缓存，pool allocation 与 temporal resource 则遵循各自的 retention window。禁用特效并不等同于立即回收内存。详见 [Render Graph 渲染图](/zh/architecture/render-graph)。

## 下一步

- 想插入完全自定义的后处理？ → [自定义 Shader 与后处理](/zh/advanced/custom-shader)
- 配置发光材质 → [PBR 物理材质](/zh/advanced/pbr-materials)
