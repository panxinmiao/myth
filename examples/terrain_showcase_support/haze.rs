//! Example-owned aerial perspective. Depth fog is deliberately distinguished
//! from participating-media volumetrics: it is a single HDR composition pass.
use myth::prelude::*;
use myth::renderer::graph::core::{
    GraphBlackboard, HookStage, RenderPassBuilder, RenderTargetOps, TemplateFullscreenPass,
    TextureDesc,
};
use myth::renderer::{
    HDR_TEXTURE_FORMAT, core::gpu::CommonSampler, pipeline::ShaderCompilationOptions,
};

const SHADER: &str = r#"
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> };
@group(0) @binding(0) var color_map: texture_2d<f32>;
@group(0) @binding(1) var color_sampler: sampler;
@group(0) @binding(2) var depth_map: texture_depth_2d;
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let position = array<vec2<f32>, 3>(vec2<f32>(-1., -3.), vec2<f32>(-1., 1.), vec2<f32>(3., 1.));
    let uv = array<vec2<f32>, 3>(vec2<f32>(0., 2.), vec2<f32>(0., 0.), vec2<f32>(2., 0.));
    var out: VertexOut; out.position = vec4<f32>(position[index], 0., 1.); out.uv = uv[index]; return out;
}
@fragment fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(color_map, color_sampler, in.uv);
    let size = textureDimensions(depth_map);
    let pixel = clamp(vec2<i32>(in.uv * vec2<f32>(size)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let reverse_depth = textureLoad(depth_map, pixel, 0);
    if reverse_depth <= 0.0000001 { return color; }
    // The host supplies the active perspective camera's near plane for Myth's
    // infinite reverse-Z projection. Sky retains its HDR panorama unchanged.
    let distance = {{ camera_near }} / reverse_depth;
    let haze = 1. - exp(-max(distance - 120., 0.) * 0.0008);
    let atmosphere = vec3<f32>(0.27, 0.36, 0.44);
    return vec4<f32>(mix(color.rgb, atmosphere, haze), color.a);
}
"#;

/// Create a perspective haze pass for a finite, positive camera near plane.
/// Orthographic cameras must bypass this example-owned depth effect.
pub fn create(engine: &mut Engine, near: f32) -> TemplateFullscreenPass {
    assert!(
        near.is_finite() && near > 0.,
        "invalid haze camera near plane"
    );
    let mut shader_options = ShaderCompilationOptions::default();
    // Debug formatting round-trips f32, including small values, and emits a
    // WGSL float literal for whole numbers. The template options participate
    // in the shader cache key, so distinct near planes cannot reuse old code.
    shader_options.inject_code("camera_near", format!("{near:?}"));
    RenderPassBuilder::fullscreen("Cedar Crossing aerial perspective")
        .inline_shader_template("examples/terrain_showcase/haze", SHADER)
        .shader_options(shader_options)
        .bind_texture_2d(0, 0, wgpu::ShaderStages::FRAGMENT, true)
        .bind_sampler(
            0,
            1,
            wgpu::ShaderStages::FRAGMENT,
            wgpu::SamplerBindingType::Filtering,
        )
        .bind_depth_texture_2d(0, 2, wgpu::ShaderStages::FRAGMENT)
        .color_target(wgpu::ColorTargetState {
            format: HDR_TEXTURE_FORMAT,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        })
        .build(&mut engine.renderer)
}

pub fn render(engine: &mut Engine, pass: &TemplateFullscreenPass) {
    let (width, height) = engine.renderer.size();
    let desc = TextureDesc::new_2d(
        width.max(1),
        height.max(1),
        HDR_TEXTURE_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    engine
        .compose_frame()
        .expect("showcase frame composer")
        .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
            let color = blackboard.scene_color.expect("HF scene color");
            let depth = blackboard
                .scene_depth
                .expect("HF sampleable reverse-Z depth");
            let output = graph.add_pass("Cedar_Crossing_Haze", |builder| {
                builder.read_texture(color);
                builder.read_texture(depth);
                let output = builder.create_texture("Cedar_Haze_HDR", desc);
                let node = pass.build_node(
                    builder,
                    "Cedar aerial perspective",
                    output,
                    RenderTargetOps::DontCare,
                    Some("Cedar haze bindings"),
                    |bindings| {
                        bindings.bind_texture(0, 0, color);
                        bindings.bind_common_sampler(0, 1, CommonSampler::LinearClamp);
                        bindings.bind_texture(0, 2, depth);
                    },
                );
                (node, output)
            });
            GraphBlackboard {
                scene_color: Some(output),
                ..blackboard
            }
        })
        .render();
}
