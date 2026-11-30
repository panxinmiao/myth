# 材质混合、深度与透明排序

从 0.3.0 升级时，完整的 `MaterialSettings` 字面量需要补 `blend_state: None`，或用 `..Default::default()` 补齐其余字段。`None` 按 `alpha_mode` 使用内置混合状态。`AlphaMode::Blend` 和 `AlphaMode::BlendMask` 选择透明队列。用 `blend_state` 设置混合方程，用 `depth_write` 控制深度写入。

```rust,ignore
{
    let mut settings = material.settings_mut();
    settings.alpha_mode = AlphaMode::Blend;
    settings.blend_state = Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING);
    settings.depth_write = false;
}
{
    let mut overrides = material.pipeline_overrides_mut();
    overrides.depth_compare = Some(wgpu::CompareFunction::GreaterEqual);
    overrides.transparent_sort_bias = Some(-32.0);
}
```

`#[myth_material]` 生成的 `pipeline_overrides_mut()` 受材质发布锁保护。修改完成后先释放 guard，再操作同一材质或开始渲染。已经发布的帧按捕获时的比较和排序策略执行。手写 `RenderableMaterialTrait` 需要在同一个发布边界内提供和更新这组状态。 [材质系统](/zh/architecture/material-system)

## 反向 Z 与不透明预通道

主视图使用反向 Z。清屏深度为零，写到远平面零深度的片元用默认 `Greater` 会失败。需要该情况时可选择 `GreaterEqual`，同时核对材质自己的深度写入设置。显式深度比较会退出普通的 `Greater` 预通道与 `Equal` 主通道配对优化。阴影视图使用独立深度策略。

HighFidelity 的 `RendererSettings::opaque_depth` 默认为 `OpaqueDepthMode::Auto`。只有当依赖和接受的材质允许时，深度才在不透明颜色通道写出。需要对照时可选择 `ForcePrepass`。需法线或速度的效果、MSAA、预先读取完整深度的自定义 pass，或缺少等价保证的材质，都可能让 Auto 保留预通道。应在固定画质和场景下比较两种模式。

## 透明顺序与存档范围

`transparent_sort_bias` 对该网格原点的视空间 Z 加偏移，仅影响排序。没有覆盖的透明绘制继续使用默认距离排序，两类绘制进入同一队列。该字段、`depth_compare` 和其他 `pipeline_overrides()` 由应用在运行时设置，Scene IO 重载后应重新应用。独立的 `MaterialSettings::blend_state` 由 Scene IO 的 `MaterialBlendStateDocument` 表示。 [场景保存与重载](/zh/guide/scene-io#场景文件与运行时检查点)
