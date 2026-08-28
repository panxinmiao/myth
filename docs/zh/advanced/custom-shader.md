# 自定义 Shader 与后处理

Myth 为高级用户提供自定义扩展机制。自定义 Pass 与内建工作进入同一张 SSA Render Graph，因此其声明的资源依赖与返回的 output cursor 会参与正常的校验、调度和生命周期分析。自定义节点可以有意执行 CPU、GPU 或 post-submit side effect；无法通过 terminal resource 表达的可观察工作必须使用 `mark_side_effect` 声明。

## 1. 自定义网格材质 (`#[myth_material]`)

想要编写一个保留在标准几何管线内的自定义网格材质，首选高层 API `#[myth_material]`。它通过宏自动生成对齐的 Uniform 结构、版本追踪以及 WGSL 绑定。

以下是一个极简的全息 (Hologram) 材质实现，我们使用 `shader_src` 注入逻辑主体（Body 模式），引擎会自动为你补全光照结构体和顶点前导块：

```rust
use myth::prelude::*;
use myth::resources::myth_material;

const HOLO_SHADER: &str = r#"
@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = u_model.world_matrix * vec4<f32>(in.position.xyz, 1.0);
    out.position = u_render_state.view_projection * world_pos;
    out.world_position = world_pos.xyz / world_pos.w;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> FragmentOutput {
    let pulse = 0.5 + 0.5 * sin(u_render_state.time * u_material.speed);
    let color = u_material.base_color.rgb * (0.4 + pulse * 0.6);
    return pack_fragment_output(vec4<f32>(color, u_material.opacity));
}
"#;

#[myth_material(shader = "examples/holo", shader_src = HOLO_SHADER)]
pub struct HoloMaterial {
    #[uniform(default = "Vec4::new(0.1, 0.8, 1.2, 1.0)")]
    pub base_color: Vec4,
    #[uniform(default = "1.0")]
    pub opacity: f32,
    #[uniform(default = "2.0")]
    pub speed: f32,
}

```

::: tip 宏生成的动态 Define
如果你在结构体中添加了 `#[texture]` 字段，宏会自动在 WGSL 中生成对应的绑定声明、`u_material.xxx_transform` 以及 `HAS_MAP` 等预编译宏。
:::

## 2. 模板通道 (Template Pass) 系统

对于那些“不自然属于物体材质”的工作（如全屏后处理、屏幕空间特效或 GPU 数据生成），请使用 **Template Pass** 系统。

该系统分为两个阶段以实现最大化的解耦与复用：

**阶段 1：Builder 阶段 (声明静态布局)**

```rust
let post_pass = RenderPassBuilder::fullscreen("Custom Post FX")
    .inline_shader_template(SHADER_NAME, SHADER_WGSL)
    .bind_texture_2d(0, 0, wgpu::ShaderStages::FRAGMENT, true) // 声明绑定槽
    .bind_sampler(
        0,
        1,
        wgpu::ShaderStages::FRAGMENT,
        wgpu::SamplerBindingType::Filtering,
    )
    .color_target(...)
    .build(&mut engine.renderer);

```

应将返回的 `TemplateFullscreenPass` 保存在长生命周期的应用或 feature 状态中。
图节点会借用已经准备好的模板，因此不能把模板本身移动进一次性钩子。

**阶段 2：Graph 阶段 (注入动态图资源)**

通过 `FrameComposer::add_custom_pass` 在每帧插入模板。钩子是建图回调：它接收
当前 `GraphBlackboard`、添加 Pass，并且必须返回最新的 SSA cursor。下面的
HighFidelity 示例创建独立的 HDR 输出，因为全屏后处理不能同时采样和写入同一
物理纹理：

```rust
let post_pass = &self.post_pass;
let post_output_desc = TextureDesc::new_2d(
    width,
    height,
    HDR_TEXTURE_FORMAT,
    wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
);

composer
    .add_custom_pass(HookStage::BeforePostProcess, move |rdg, blackboard| {
        let Some(scene_color) = blackboard.scene_color else {
            return blackboard;
        };

        let new_color = rdg.add_pass("Custom_Post_FX", |builder| {
            builder.read_texture(scene_color);
            let out = builder.create_texture("Scene_Color_CustomPost", post_output_desc);
            let node = post_pass.build_node(
                builder,
                "Custom Post FX Pass",
                out,
                RenderTargetOps::DontCare,
                Some("CustomPostFX BindGroup"),
                |bindings| {
                    bindings.bind_texture(0, 0, scene_color);
                    bindings.bind_common_sampler(0, 1, CommonSampler::LinearClamp);
                },
            );
            (node, out)
        });

        GraphBlackboard { scene_color: Some(new_color), ..blackboard }
    })
    .render();

```

上例限定用于 HighFidelity，其 `BeforePostProcess.scene_color` 是 HDR。
BasicForward 此时已经是 surface-format LDR，并且初始不发布 depth 或 Hi-Z。
跨路径实现必须同时选择颜色目标格式与当前路径匹配的
`TemplateFullscreenPass`，以及与之匹配的输出 `TextureDesc`；仅切换 descriptor
并不充分。最终 UI / overlay 应注册在 `AfterPostProcess` 并返回更新后的
`surface_out`；这类 After Pass 位于可选的一次性帧捕获分支之后。

`GraphBlackboard` 表示完整的当前资源游标，而不是增量补丁：可选 slot 返回
`None` 会使该资源对后续钩子和阶段不可用；要保留资源，应通过 `..blackboard`
传回原值。完整的 Before 钩子链最终仍必须发布 `scene_color`，因为内建颜色管线
需要消费它。若钩子替换或清空 `scene_depth`，也必须替换或清空与其配对的
`scene_hiz`；合成器会防御性地丢弃明显继承自旧 depth 的过期 Hi-Z。

## 下一步

- 理解钩子插入的帧合成顺序 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 理解底层资源调度 → [Render Graph 渲染图](/zh/architecture/render-graph)
