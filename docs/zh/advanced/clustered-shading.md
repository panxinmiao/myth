# GPU-Driven 与聚类光照

在复杂的 3D 场景中，随着动态光源数量的增加，传统的前向渲染（Forward Rendering）会导致性能急剧下降，而延迟渲染（Deferred Rendering）又在处理透明物体和多重采样抗锯齿（MSAA）时面临诸多限制。

Myth 同时支持 GPU compute 驱动的**聚类前向光照 (Clustered Forward Lighting)** 与 classic forward local-light loop。renderer 通过 `ClusteredShadingMode` 逐帧选择 effective path，默认值为 `Auto { threshold: 32 }`。

## 1. 原理与优势

聚类光照将相机视锥体划分为多个 3D Cluster。当有效模式启用 clustered shading 时，引擎调度 compute work，记录影响各 Cluster 的局部光源；`ForceOn` 同样支持纯 GPU 光源和空列表。

- **有界的逐像素灯光循环：** clustered 路径中，每个像素只遍历所属 Cluster 的紧凑 light list，而不是全部 local light；收益取决于场景空间分布与 Cluster 占用率。
- **容量受控的剔除：** 保守 bounds 可减少遗漏相交，但 per-cluster 与全局 index capacity 仍是有限的。极端密集场景可能耗尽紧凑 index budget，因此该路径不承诺所有工作负载都无视觉瑕疵。

## 2. 混合光源注入体系

Myth 场景通常将 CPU 驱动的分析光源与完全由 GPU 生成的光源混合使用：

```rust
// 1. 常规的 CPU 驱动光源
scene.add_light(Light::new_point(Vec3::new(1.0, 0.8, 0.6), 100.0, 0.0));

```

对于极端的特效需求（例如 GPU 粒子爆炸产生的大量点光源），你可以通过 Render Graph 的 `FrameComposer` 直接在底层注入 GPU 局部光源轨道：

```rust
// 2. 注入 GPU 驱动的粒子光源
composer.inject_gpu_local_lights(move |ctx| {
    Some(ctx.graph.add_pass("GpuSwarmLights", |builder| {
        // 创建并绑定 GPU 生成的光源 Buffer
        // ...
    }))
});

```

引擎会自动路由这些输入。纯 CPU 或纯 GPU 输入会绕过 merge Pass；两者同时存在时，图会显式添加 merge Pass 与 transient buffer，再送入当帧选定的 classic 或 clustered forward-lighting 路径。`Auto` 在注入之前根据 CPU 提取的局部光源计数决定路径；纯 GPU 光源请使用 `ClusteredShadingMode::ForceOn`。

Point、Spot 和[矩形区域光](/zh/advanced/area-lights)共用该局部光源列表。区域光的包围体包含变换后的面板尺寸和有限作用距离。GPU 生成器应使用自动生成的 WGSL 光源结构与 `size_of::<GpuLightStorage>()`，不要硬编码 stride；记录现在还包含两条世界空间面积半轴。

纯 GPU 灯阵还应显式设置覆盖接收物体的有限相机远平面。无限远相机的 cluster 深度估计只读取 CPU 光源，否则使用有限默认区间，不会读取注入的 GPU 缓冲来推断范围。

## 下一步

- 为场景添加天空与阴影 → [程序化天空与大气](/zh/advanced/procedural-sky)
- 注入自定义 GPU Pass → [自定义 Shader 与后处理](/zh/advanced/custom-shader)
