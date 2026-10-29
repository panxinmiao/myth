# Custom Shaders & Post FX

Myth provides an extension mechanism for advanced users. Custom passes join the same SSA Render Graph as built-in work, so their declared resource dependencies and returned output cursors participate in normal validation, scheduling, and lifetime analysis. A custom node may intentionally perform CPU, GPU, or post-submit side effects; observable work that is not represented by a terminal resource must be declared with `mark_side_effect`.

For one CPU-published storage payload shared by several custom materials, see [Shared material storage buffers](shared-material-buffers.md). This path initializes the resource before material binding construction and retains immutable payload owners across recipe capture.

## 1. Custom Mesh Materials (`#[myth_material]`)

To write a custom mesh material that stays within the standard geometry pipeline, the high-level `#[myth_material]` API is the first choice. Via a macro it automatically generates an aligned uniform struct, version tracking, and WGSL bindings.

Below is a minimal Hologram material. We inject the logic body via `shader_src` (Body mode), and the engine automatically fills in the lighting structs and vertex preamble for you:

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

::: tip Macro-Generated Dynamic Defines
If you add a `#[texture]` field to the struct, the macro automatically generates the corresponding binding declaration in WGSL, the `u_material.xxx_transform`, and precompiler defines like `HAS_MAP`.
:::

## 2. The Template Pass System

For work that "doesn't naturally belong to an object's material" (full-screen post-processing, screen-space effects, or GPU data generation), use the **Template Pass** system.

The system splits into two stages for maximum decoupling and reuse:

**Stage 1: Builder stage (declare the static layout)**

```rust
let post_pass = RenderPassBuilder::fullscreen("Custom Post FX")
    .inline_shader_template(SHADER_NAME, SHADER_WGSL)
    .bind_texture_2d(0, 0, wgpu::ShaderStages::FRAGMENT, true) // declare binding slot
    .bind_sampler(
        0,
        1,
        wgpu::ShaderStages::FRAGMENT,
        wgpu::SamplerBindingType::Filtering,
    )
    .color_target(...)
    .build(&mut engine.renderer);
```

Store the returned `TemplateFullscreenPass` in long-lived application or
feature state. Its graph node borrows the prepared template, so the template
must not be moved into the one-shot hook.

**Stage 2: Graph stage (inject dynamic graph resources)**

Use `FrameComposer::add_custom_pass` to insert the template each frame. A hook
is a graph-building callback: it receives the current `GraphBlackboard`, adds a
pass, and must return the newest SSA cursor. This HighFidelity example creates
a separate HDR output because sampling and rendering to one physical texture
at the same time is not a valid fullscreen-post-effect pattern:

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

The example above is for HighFidelity, where
`BeforePostProcess.scene_color` is HDR. On BasicForward it is already
surface-format LDR, and that path starts with no published depth or Hi-Z. A
cross-path implementation must select both a `TemplateFullscreenPass` whose
pipeline colour-target format matches the path and a matching output
`TextureDesc`; changing only the descriptor is insufficient. For a final
UI/overlay pass, register at `AfterPostProcess` and return an updated
`surface_out` instead. Those After passes are downstream of the optional
one-shot frame-capture branch.

`GraphBlackboard` is the complete current-resource cursor, not a patch:
returning `None` from an optional slot makes that resource unavailable to
subsequent hooks and stages. Preserve a slot with `..blackboard`. The complete
Before hook chain must still publish `scene_color`, because the built-in colour
pipeline consumes it. If a hook replaces or clears `scene_depth`, it must also
replace or clear the paired `scene_hiz`; the composer defensively drops an
obviously inherited stale Hi-Z.

## Next Steps

- Understand the frame composition order for hooks → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand the underlying resource scheduling → [Render Graph](/architecture/render-graph)
