use myth::prelude::*;
use myth::resources::{RenderableMaterialTrait, ShaderDefines};
use myth::scene_io::{MaterialCodec as _, SceneRegistries};

use crate::*;

#[test]
fn material_and_behavior_validation_reject_unsafe_shader_values() {
    let mut registries = SceneRegistries::default();
    register(&mut registries).unwrap();
    registries.behaviors.catalog().validate().unwrap();
    let material = emitter_material(&Parameters::default()).unwrap();
    let valid = registries
        .materials
        .capture(&material, &mut |_| panic!("no textures"))
        .unwrap();
    for (field, component, value) in [
        ("controls", 0, 12.0),
        ("controls", 1, 0.0),
        ("controls", 1, 4096.0),
        ("controls", 1, 1.25),
        ("controls", 2, 2.0),
        ("controls", 3, -0.5),
        ("dimensions", 0, 0.0),
        ("dimensions", 3, 1.0),
        ("illumination", 0, -1.0),
        ("illumination", 1, 0.0),
        ("illumination", 3, 2.0),
        ("color_start", 0, 4.0),
        ("color_end", 3, 1.0),
    ] {
        let mut candidate = valid.clone();
        candidate.parameters["uniforms"][field][component] = serde_json::json!(value);
        assert!(
            registries.materials.validate_document(&candidate).is_err(),
            "admitted {field}[{component}]={value}"
        );
        assert!(
            MaterialCodec
                .decode(1, &candidate.parameters, &mut |_| panic!("no textures"))
                .is_err()
        );
    }
    for count in [1, 7, 64, MAX_LIGHTS] {
        Parameters {
            count,
            ..Parameters::default()
        }
        .validate()
        .unwrap();
    }
    for parameters in [
        Parameters {
            count: 0,
            ..Parameters::default()
        },
        Parameters {
            count: MAX_LIGHTS + 1,
            ..Parameters::default()
        },
        Parameters {
            speed: f32::INFINITY,
            ..Parameters::default()
        },
        Parameters {
            time: f32::NAN,
            ..Parameters::default()
        },
        Parameters {
            extent: [-1.0, 1.0, 1.0],
            ..Parameters::default()
        },
    ] {
        assert!(parameters.validate().is_err());
    }
}

#[test]
fn shared_sampler_and_emitter_shader_validate_with_and_without_marker_geometry() {
    use myth::renderer::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
    use myth::renderer::pipeline::vertex::generate_vertex_layout;

    let material = EmitterMaterial::default();
    for (geometry, has_id) in [
        (emitter_geometry(), true),
        (Geometry::new_box(1.0, 1.0, 1.0), false),
    ] {
        for mrt in [false, true] {
            let mut options = ShaderCompilationOptions::from_merged(
                &material.shader_defines(),
                geometry.shader_defines(),
                &ShaderDefines::new(),
                &ShaderDefines::new(),
            );
            if mrt {
                options.add_define("HAS_MRT_SPECULAR_DATA", "1");
                options.add_define("HAS_MRT_MATERIAL_DATA", "1");
            }
            options.inject_code(
                "vertex_input_code",
                generate_vertex_layout(&geometry).vertex_input_code,
            );
            options.inject_code(
                "scene_lighting_structs",
                myth::resources::uniforms::scene_lighting_structs_wgsl(),
            );
            options.inject_code("binding_code", r"
                struct RenderState { unjittered_view_projection: mat4x4<f32> };
                struct Model { world_matrix: mat4x4<f32> };
                struct Emitter { controls: vec4<f32>, dimensions: vec4<f32>, illumination: vec4<f32>, color_start: vec4<f32>, color_end: vec4<f32> };
                @group(0) @binding(0) var<uniform> u_render_state: RenderState;
                @group(0) @binding(1) var<uniform> u_model: Model;
                @group(0) @binding(2) var<uniform> u_material: Emitter;
            ");
            let shader = ShaderGenerator::generate_custom_shader(
                "GPU-field-contract",
                material.shader_template().unwrap(),
                &options,
            );
            assert_eq!(shader.contains("in.gpu_light_id"), has_id);
            validate_shader(&shader);
        }
    }
    let compute = include_str!("compute.wgsl")
        .replace(
            "{{ scene_lighting_structs }}",
            &myth::resources::uniforms::scene_lighting_structs_wgsl(),
        )
        .replace("{{ field_sample_code }}", include_str!("field.wgsl"));
    validate_shader(&compute);
}

fn validate_shader(source: &str) {
    let module = wgpu::naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
    wgpu::naga::valid::Validator::new(
        wgpu::naga::valid::ValidationFlags::all(),
        wgpu::naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|error| panic!("{}", error.emit_to_string(source)));
}
