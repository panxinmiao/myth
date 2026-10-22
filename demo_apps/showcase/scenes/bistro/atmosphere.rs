//! Scene-owned height haze with bounded, unshadowed local-light scattering.
//! This is a single-scattering approximation, not a volumetric-shadow system.
use super::lighting::FogSettings;
use super::ui::BistroUi;
use myth::prelude::*;
use myth::renderer::HDR_TEXTURE_FORMAT;
use myth::renderer::core::gpu::{CommonSampler, Tracked};
use myth::renderer::graph::core::{
    GraphBlackboard, HookDepthRequirement, HookStage, RenderPassBuilder, RenderTargetOps,
    TemplateFullscreenPass, TextureDesc,
};

const MAX_LIGHTS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    camera_world: [f32; 16],
    projection: [f32; 4],
    atmosphere: [f32; 4],
    height: [f32; 4],
    counts: [u32; 4],
    positions: [[f32; 4]; MAX_LIGHTS],
    radiance: [[f32; 4]; MAX_LIGHTS],
}

const SHADER: &str = r#"
struct Uniforms {
    camera_world: mat4x4<f32>,
    projection: vec4<f32>,
    atmosphere: vec4<f32>,
    height: vec4<f32>,
    counts: vec4<u32>,
    positions: array<vec4<f32>, 8>,
    radiance: array<vec4<f32>, 8>,
};
struct VertexOut { @builtin(position) position: vec4<f32>, @location(0) uv: vec2<f32> };
@group(0) @binding(0) var color_map: texture_2d<f32>;
@group(0) @binding(1) var color_sampler: sampler;
@group(0) @binding(2) var depth_map: texture_depth_2d;
@group(0) @binding(3) var<uniform> fog: Uniforms;
@vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let position = array<vec2<f32>, 3>(vec2<f32>(-1., -3.), vec2<f32>(-1., 1.), vec2<f32>(3., 1.));
    let uv = array<vec2<f32>, 3>(vec2<f32>(0., 2.), vec2<f32>(0., 0.), vec2<f32>(2., 0.));
    var out: VertexOut; out.position = vec4<f32>(position[index], 0., 1.); out.uv = uv[index]; return out;
}
@fragment fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let color = textureSample(color_map, color_sampler, in.uv);
    let size = textureDimensions(depth_map);
    let pixel = clamp(vec2<i32>(in.uv * vec2<f32>(size)), vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
    let depth = textureLoad(depth_map, pixel, 0);
    if depth <= 0.0000001 { return color; }
    let ray_view = vec3<f32>((in.uv.x * 2. - 1.) * fog.projection.x * fog.projection.y,
        (1. - in.uv.y * 2.) * fog.projection.x, -1.);
    let distance = min(fog.projection.z / max(depth, 0.000001) * length(ray_view), 70.);
    let origin = fog.camera_world[3].xyz;
    let direction = normalize((fog.camera_world * vec4<f32>(ray_view, 0.)).xyz);
    var transmittance = 1.;
    var scattering = vec3<f32>(0.);
    for (var i = 0u; i < 16u; i += 1u) {
        let t0 = f32(i) / 16.;
        let t1 = f32(i + 1u) / 16.;
        let start = distance * t0 * t0;
        let end = distance * t1 * t1;
        let step_size = end - start;
        let ray_mid = (start + end) * 0.5;
        let p = origin + direction * (start + end) * 0.5;
        var density = fog.atmosphere.w * exp(-max(p.y - fog.projection.w, 0.) * fog.height.x);
        if fog.height.y > 0. {
            density *= smoothstep(fog.height.y, fog.height.y + 8., ray_mid);
        }
        let segment = 1. - exp(-density * step_size);
        var illumination = fog.atmosphere.xyz;
        for (var j = 0u; j < min(fog.counts.x, 8u); j += 1u) {
            let offset = fog.positions[j].xyz - p;
            let distance_sq = dot(offset, offset);
            let range = max(fog.positions[j].w, 0.01);
            let window = max(1. - distance_sq / (range * range), 0.);
            illumination += fog.radiance[j].rgb * window * window / max(distance_sq, 0.7);
        }
        scattering += transmittance * segment * illumination;
        transmittance *= 1. - segment;
    }
    return vec4<f32>(color.rgb * transmittance + scattering, color.a);
}
"#;

pub struct Atmosphere {
    pass: TemplateFullscreenPass,
    uniforms: Tracked<wgpu::Buffer>,
}

impl Atmosphere {
    pub fn new(engine: &mut Engine) -> Self {
        let uniforms = Tracked::new(engine.renderer.device().expect("Bistro GPU").create_buffer(
            &wgpu::BufferDescriptor {
                label: Some("Bistro haze camera and local lights"),
                size: std::mem::size_of::<Uniforms>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            },
        ));
        let pass = RenderPassBuilder::fullscreen("Bistro height haze")
            .inline_shader_template("showcase/bistro/height_haze", SHADER)
            .bind_texture_2d(0, 0, wgpu::ShaderStages::FRAGMENT, true)
            .bind_sampler(
                0,
                1,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            )
            .bind_depth_texture_2d(0, 2, wgpu::ShaderStages::FRAGMENT)
            .bind_uniform_buffer(0, 3, wgpu::ShaderStages::FRAGMENT)
            .color_target(wgpu::ColorTargetState {
                format: HDR_TEXTURE_FORMAT,
                blend: Some(wgpu::BlendState::REPLACE),
                write_mask: wgpu::ColorWrites::ALL,
            })
            .build(&mut engine.renderer);
        Self { pass, uniforms }
    }

    /// Lights carry position/range and scattering RGB already multiplied by
    /// the active lighting scheme's scattering_scale.
    /// The clear projection builds soft rays without consuming camera history.
    pub fn render(
        &self,
        engine: &mut Engine,
        camera_handle: NodeHandle,
        lights: &[(Vec3, f32, Vec3)],
        fog: &FogSettings,
        ui: Option<&mut BistroUi>,
    ) {
        if fog.density <= 0. {
            if let Some(composer) = engine.compose_frame() {
                if let Some(ui) = ui {
                    ui.render(composer);
                } else {
                    composer.render();
                }
            }
            return;
        }
        let scene = engine.scene_manager.active_scene().expect("Bistro scene");
        let camera = scene.camera(camera_handle).expect("Bistro camera");
        let camera_world = Mat4::from(
            *scene
                .node(camera_handle)
                .expect("Bistro camera node")
                .world_matrix(),
        );
        let mut params = Uniforms {
            camera_world: camera_world.to_cols_array(),
            projection: [
                (camera.fov() * 0.5).tan(),
                camera.aspect(),
                camera.near(),
                fog.ground,
            ],
            atmosphere: [fog.ambient[0], fog.ambient[1], fog.ambient[2], fog.density],
            height: [fog.height_falloff, fog.start_distance, 0.0, 0.0],
            counts: [
                lights.len().min(fog.max_lights).min(MAX_LIGHTS) as u32,
                0,
                0,
                0,
            ],
            positions: [[0.; 4]; MAX_LIGHTS],
            radiance: [[0.; 4]; MAX_LIGHTS],
        };
        for (index, (position, range, radiance)) in lights
            .iter()
            .take(fog.max_lights.min(MAX_LIGHTS))
            .enumerate()
        {
            params.positions[index] = [position.x, position.y, position.z, *range];
            params.radiance[index] = [radiance.x, radiance.y, radiance.z, 0.];
        }
        engine.renderer.queue().expect("Bistro queue").write_buffer(
            &self.uniforms,
            0,
            bytemuck::bytes_of(&params),
        );
        let (width, height) = engine.size();
        let Some(composer) = engine.compose_frame() else {
            return;
        };
        let pass = &self.pass;
        let uniforms = &self.uniforms;
        let composer = composer.add_custom_pass_with_depth(
            HookStage::BeforePostProcess,
            HookDepthRequirement::OutputGrid,
            move |graph, blackboard| {
                let color = blackboard.scene_color.expect("Bistro HDR");
                let Some(depth) = blackboard.scene_depth else {
                    return blackboard;
                };
                let desc = TextureDesc::new_2d(
                    width.max(1),
                    height.max(1),
                    HDR_TEXTURE_FORMAT,
                    wgpu::TextureUsages::RENDER_ATTACHMENT
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | wgpu::TextureUsages::COPY_SRC,
                );
                let out = graph.add_pass("Bistro_Height_Haze", |builder| {
                    builder.read_texture(color);
                    builder.read_texture(depth);
                    let out = builder.create_texture("Bistro_Haze_HDR", desc);
                    let node = pass.build_node(
                        builder,
                        "Bistro height haze",
                        out,
                        RenderTargetOps::DontCare,
                        Some("Bistro haze bindings"),
                        |bindings| {
                            bindings.bind_texture(0, 0, color);
                            bindings.bind_common_sampler(0, 1, CommonSampler::LinearClamp);
                            bindings.bind_texture(0, 2, depth);
                            bindings.bind_tracked_buffer(0, 3, uniforms);
                        },
                    );
                    (node, out)
                });
                GraphBlackboard {
                    scene_color: Some(out),
                    ..blackboard
                }
            },
        );
        if let Some(ui) = ui {
            ui.render(composer);
        } else {
            composer.render();
        }
    }
}
