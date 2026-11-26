//! Validate the actual terrain PBR, normal/velocity and shadow shader variants.
use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use myth_resources::{
    material::TerrainPbrUniforms,
    uniforms::{
        DynamicModelUniforms, EnvironmentUniforms, RenderStateUniforms, WgslStruct,
        scene_lighting_structs_wgsl,
    },
};

#[test]
fn terrain_pbr_prepass_shadow_and_morph_variants_validate() {
    for hdr in [false, true] {
        for (morph, vertex_blend) in [(false, false), (true, false), (true, true)] {
            for pass in ["main", "normal_velocity", "depth", "shadow"] {
                let mut options = ShaderCompilationOptions::new();
                for name in [
                    "HAS_NORMAL",
                    "HAS_UV",
                    "USE_TERRAIN_MATERIAL",
                    "USE_IBL",
                    "OPAQUE",
                ] {
                    options.add_define(name, "1");
                }
                options.add_define("ALPHA_MODE", "OPAQUE");
                if hdr {
                    options.add_define("HDR", "1");
                }
                if pass == "normal_velocity" {
                    for name in [
                        "OUTPUT_NORMAL",
                        "OUTPUT_FEATURE_ID",
                        "HAS_VELOCITY_TARGET",
                        "IS_PREPASS",
                    ] {
                        options.add_define(name, "1");
                    }
                } else if pass == "depth" {
                    options.add_define("IS_PREPASS", "1");
                } else if pass == "shadow" {
                    options.add_define("SHADOW_PASS", "1");
                }
                let mut attributes = String::from(
                    "@location(0) position:vec3f, @location(1) normal:vec3f, @location(2) uv:vec2f,",
                );
                if morph {
                    options.add_define("HAS_TERRAIN_MORPH_POSITION", "1");
                    options.add_define("HAS_TERRAIN_MORPH_NORMAL", "1");
                    attributes.push_str("@location(3) terrain_morph_position:vec3f, @location(4) terrain_morph_normal:vec3f,");
                }
                if vertex_blend {
                    options.add_define("HAS_TERRAIN_MORPH_BLEND", "1");
                    attributes.push_str("@location(5) terrain_morph_blend:vec2f,");
                }
                options.inject_code(
                    "vertex_input_code",
                    format!("struct VertexInput {{ {attributes} }};"),
                );
                options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
                options.inject_code(
                    "binding_code",
                    format!(
                        "{}\n{}\n{}\n{}\n{}",
                        RenderStateUniforms::wgsl_struct_def("TerrainTestRenderState"),
                        EnvironmentUniforms::wgsl_struct_def("TerrainTestEnvironment"),
                        DynamicModelUniforms::wgsl_struct_def("TerrainTestModel"),
                        TerrainPbrUniforms::wgsl_struct_def("TerrainTestMaterial"),
                        r"
struct TerrainTestShadow { view_projection:mat4x4f };
@group(0) @binding(0) var<uniform> u_render_state:TerrainTestRenderState;
@group(0) @binding(1) var<uniform> u_environment:TerrainTestEnvironment;
@group(0) @binding(2) var<storage,read> st_directional_lights:array<Struct_lights>;
@group(0) @binding(3) var<uniform> u_shadow_light:TerrainTestShadow;
@group(0) @binding(4) var t_pmrem_map:texture_cube<f32>;
@group(0) @binding(5) var s_pmrem_map:sampler;
@group(1) @binding(0) var<uniform> u_material:TerrainTestMaterial;
@group(1) @binding(1) var t_terrain_weights:texture_2d_array<f32>;
@group(1) @binding(2) var s_terrain_weights:sampler;
@group(1) @binding(3) var t_terrain_albedo:texture_2d_array<f32>;
@group(1) @binding(4) var s_terrain_albedo:sampler;
@group(1) @binding(5) var t_terrain_normal_pbr:texture_2d_array<f32>;
@group(1) @binding(6) var s_terrain_normal_pbr:sampler;
@group(2) @binding(0) var<uniform> u_model:TerrainTestModel;
"
                    ),
                );
                let template = if pass == "main" {
                    "entry/main/physical"
                } else {
                    "entry/utility/depth_prepass"
                };
                let source = ShaderGenerator::generate_shader(template, &options);
                let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| {
                    panic!(
                        "{pass} HDR={hdr} morph={morph}: {}",
                        e.emit_to_string(&source)
                    )
                });
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|e| {
                    panic!(
                        "{pass} HDR={hdr} morph={morph}: {}",
                        e.emit_to_string(&source)
                    )
                });
            }
        }
    }
}
