//! Compile the actual material and depth/shadow entry points, including UV1-only
//! geometry: coverage must not accidentally require an unused UV0 attribute.

use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use std::fmt::Write as _;
use myth_resources::uniforms::{
    DynamicModelUniforms, EnvironmentUniforms, PhongUniforms, PhysicalUniforms,
    RenderStateUniforms, UnlitUniforms, WgslStruct, scene_lighting_structs_wgsl,
};

fn coverage_options(
    material: &str,
    uv_channel: Option<u32>,
    vertex_color: bool,
) -> ShaderCompilationOptions {
    let mut options = ShaderCompilationOptions::default();
    options.add_define("ALPHA_MODE", "MASK");
    options.add_define("HAS_NORMAL", "1");
    let mut attributes =
        String::from("@location(0) position: vec3<f32>, @location(1) normal: vec3<f32>,");
    if vertex_color {
        options.add_define("HAS_COLOR", "1");
        attributes.push_str("@location(2) color: vec4<f32>,");
    }
    if let Some(channel) = uv_channel {
        options.add_define("HAS_MAP", "1");
        let suffix = if channel == 0 {
            String::new()
        } else {
            channel.to_string()
        };
        options.add_define("MAP_UV", &suffix);
        if channel == 0 {
            options.add_define("HAS_UV", "1");
        } else {
            options.add_define("HAS_UV1", "1");
        }
        write!(attributes, "@location(3) uv{suffix}: vec2<f32>,").unwrap();
    }
    options.inject_code(
        "vertex_input_code",
        format!("struct VertexInput {{ {attributes} }};"),
    );
    let material_struct = match material {
        "physical" => PhysicalUniforms::wgsl_struct_def("CoverageMaterial"),
        "phong" => PhongUniforms::wgsl_struct_def("CoverageMaterial"),
        "unlit" => UnlitUniforms::wgsl_struct_def("CoverageMaterial"),
        _ => unreachable!(),
    };
    options.inject_code(
        "binding_code",
        format!(
            "{}\n{}\n{}\n{}\n{}",
            RenderStateUniforms::wgsl_struct_def("CoverageRenderState"),
            EnvironmentUniforms::wgsl_struct_def("CoverageEnvironment"),
            DynamicModelUniforms::wgsl_struct_def("CoverageModel"),
            material_struct,
            r"
struct CoverageShadow { view_projection: mat4x4<f32> };
@group(0) @binding(0) var<uniform> u_render_state: CoverageRenderState;
@group(0) @binding(1) var<uniform> u_environment: CoverageEnvironment;
@group(0) @binding(2) var<storage, read> st_directional_lights: array<Struct_lights>;
@group(0) @binding(3) var<uniform> u_shadow_light: CoverageShadow;
@group(1) @binding(0) var<uniform> u_material: CoverageMaterial;
@group(1) @binding(1) var t_map: texture_2d<f32>;
@group(1) @binding(2) var s_map: sampler;
@group(2) @binding(0) var<uniform> u_model: CoverageModel;
",
        ),
    );
    options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
    options
}

#[test]
fn material_coverage_shader_variants_validate_without_a_gpu() {
    for material in ["physical", "phong", "unlit"] {
        for uv_channel in [None, Some(0), Some(1)] {
            for vertex_color in [false, true] {
                for pass in [
                    "main",
                    "main_a2c",
                    "depth",
                    "velocity",
                    "normal_velocity",
                    "shadow",
                ] {
                    let mut options = coverage_options(material, uv_channel, vertex_color);
                    let template = match pass {
                        "main" | "main_a2c" => {
                            if pass == "main_a2c" {
                                options.add_define("ALPHA_TO_COVERAGE", "1");
                            }
                            format!("entry/main/{material}")
                        }
                        "shadow" => {
                            options.add_define("SHADOW_PASS", "1");
                            "entry/utility/depth_prepass".to_owned()
                        }
                        _ => {
                            options.add_define("IS_PREPASS", "1");
                            if pass != "depth" {
                                options.add_define("HAS_VELOCITY_TARGET", "1");
                            }
                            if pass == "normal_velocity" {
                                options.add_define("OUTPUT_NORMAL", "1");
                            }
                            "entry/utility/depth_prepass".to_owned()
                        }
                    };
                    let label =
                        format!("{material}, {pass}, UV={uv_channel:?}, color={vertex_color}");
                    let source = ShaderGenerator::generate_shader(&template, &options);
                    let module =
                        wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
                            panic!("{label}: {}", error.emit_to_string(&source))
                        });
                    wgpu::naga::valid::Validator::new(
                        wgpu::naga::valid::ValidationFlags::all(),
                        wgpu::naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|error| panic!("{label}: {}", error.emit_to_string(&source)));
                }
            }
        }
    }
}

#[test]
fn unlit_non_mask_shader_variants_validate_without_a_gpu() {
    for alpha_mode in ["OPAQUE", "BLEND"] {
        for uv_channel in [None, Some(0), Some(1)] {
            for vertex_color in [false, true] {
                let mut options = coverage_options("unlit", uv_channel, vertex_color);
                options.add_define("ALPHA_MODE", alpha_mode);
                let source = ShaderGenerator::generate_shader("entry/main/unlit", &options);
                let module = wgpu::naga::front::wgsl::parse_str(&source)
                    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            }
        }
    }
}

#[test]
fn ssr_material_outputs_validate_for_base_and_layered_materials() {
    for material in ["physical", "phong", "unlit"] {
        for layered in [false, true] {
            let mut options = coverage_options(material, None, false);
            for name in [
                "HDR",
                "HAS_MRT_SPECULAR_DATA",
                "HAS_MRT_MATERIAL_DATA",
                "HAS_MRT_REFLECTION_DATA",
            ] {
                options.add_define(name, "1");
            }
            if layered && material == "physical" {
                for name in ["USE_SHEEN", "USE_CLEARCOAT", "USE_IOR", "USE_SPECULAR"] {
                    options.add_define(name, "1");
                }
            }
            let source =
                ShaderGenerator::generate_shader(&format!("entry/main/{material}"), &options);
            let module = wgpu::naga::front::wgsl::parse_str(&source)
                .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
            wgpu::naga::valid::Validator::new(
                wgpu::naga::valid::ValidationFlags::all(),
                wgpu::naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(&source)));
        }
    }
}
