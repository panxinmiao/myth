//! Direct-light shader validation and independent area-integration checks.
//! Only the explicitly named GPU numerical test opens a graphics device.

use crate::pipeline::shader_gen::{ShaderCompilationOptions, ShaderGenerator};
use myth_resources::uniforms::{
    EnvironmentUniforms, RenderStateUniforms, WgslStruct, clustered_lighting_structs_wgsl,
    scene_lighting_structs_wgsl,
};

const DIRECT_TEST_TEMPLATE: &str = r"
{{ scene_lighting_structs }}
{{ clustered_lighting_structs }}
struct TestRenderState { view_matrix: mat4x4<f32> };
struct TestEnvironment { directional_light_count: u32 };
@group(0) @binding(0) var<uniform> u_render_state: TestRenderState;
@group(0) @binding(1) var<uniform> u_environment: TestEnvironment;
@group(0) @binding(2) var<storage, read> st_directional_lights: array<Struct_lights>;
@group(3) @binding(1) var s_screen_sampler: sampler;
@group(3) @binding(3) var t_shadow_map_2d_array: texture_depth_2d_array;
@group(3) @binding(4) var t_shadow_map_cube_array: texture_depth_cube_array;
@group(3) @binding(5) var s_shadow_map_compare: sampler_comparison;
@group(3) @binding(6) var<uniform> u_local_light_buffer_metadata: LightBufferMetadata;
@group(3) @binding(7) var<storage, read> st_local_lights: array<Struct_lights>;
@group(3) @binding(8) var<uniform> u_clustered_lighting: ClusteredLightingParams;
@group(3) @binding(9) var<storage, read> st_cluster_records: array<ClusterRecord>;
@group(3) @binding(10) var<storage, read> st_cluster_light_indices: array<u32>;
{$ include 'core/common' $}
{$ include 'modules/lighting/direct' $}
$$ if TEST_PHONG is defined
{$ include 'modules/bsdf/phong' $}
$$ else
{$ include 'modules/bsdf/physical' $}
$$ endif
@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    var geometry: GeometricContext;
    geometry.normal = vec3<f32>(0.0, 0.0, 1.0);
    geometry.view_dir = geometry.normal;
    var material: SurfaceContext;
    var reflected: ReflectedLight;
    evaluate_direct_lights(geometry, material, &reflected, frag, true);
    return vec4<f32>(reflected.direct_diffuse + reflected.direct_specular, 1.0);
}
";

#[test]
fn rect_area_direct_shader_variants_validate_without_a_gpu() {
    for model in ["physical", "physical_extensions", "phong"] {
        for clustered in [false, true] {
            for shadows in [false, true] {
                let mut options = ShaderCompilationOptions::default();
                options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
                options.inject_code(
                    "clustered_lighting_structs",
                    clustered_lighting_structs_wgsl(),
                );
                if model == "phong" {
                    options.add_define("TEST_PHONG", "1");
                }
                if model == "physical_extensions" {
                    for extension in [
                        "USE_CLEARCOAT",
                        "USE_ANISOTROPY",
                        "USE_IRIDESCENCE",
                        "USE_SHEEN",
                        "USE_TRANSMISSION",
                    ] {
                        options.add_define(extension, "1");
                    }
                }
                if clustered {
                    options.add_define("USE_CLUSTERED_SHADING", "1");
                }
                if shadows {
                    options.add_define("HAS_SHADOWS", "1");
                    options.add_define("RECEIVE_SHADOWS", "1");
                }
                let source = ShaderGenerator::generate_custom_shader(
                    "rect_area_direct_test",
                    DIRECT_TEST_TEMPLATE,
                    &options,
                );
                let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
                    panic!(
                        "{model}, clustered={clustered}, shadows={shadows}: {}",
                        error.emit_to_string(&source)
                    )
                });
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|error| {
                    panic!(
                        "{model}, clustered={clustered}, shadows={shadows}: {}",
                        error.emit_to_string(&source)
                    )
                });
                // LTC is available even with no CPU-derived material/light define.
                assert!(module.global_variables.iter().any(|(_, variable)| {
                    variable.space == wgpu::naga::AddressSpace::Uniform
                        && variable
                            .binding
                            .as_ref()
                            .is_some_and(|resource| resource.group == 3 && resource.binding == 15)
                }));
            }
        }
    }
}

#[test]
fn native_gaussian_rect_area_direct_shader_validates_without_a_gpu() {
    let globals = format!(
        "{}\n{}\n{}",
        RenderStateUniforms::wgsl_struct_def("NativeTestRenderState"),
        EnvironmentUniforms::wgsl_struct_def("NativeTestEnvironment"),
        r"
@group(0) @binding(0) var<uniform> u_render_state: NativeTestRenderState;
@group(0) @binding(1) var<uniform> u_environment: NativeTestEnvironment;
@group(0) @binding(2) var<storage, read> st_directional_lights: array<Struct_lights>;
@group(0) @binding(3) var t_pmrem_map: texture_cube<f32>;
@group(0) @binding(4) var s_pmrem_map: sampler;
",
    );
    for clustered in [false, true] {
        for ibl in [false, true] {
            for shadows in [false, true] {
                let mut options = ShaderCompilationOptions::default();
                options.inject_code("binding_code", &globals);
                options.inject_code("scene_lighting_structs", scene_lighting_structs_wgsl());
                options.inject_code(
                    "clustered_lighting_structs",
                    clustered_lighting_structs_wgsl(),
                );
                for (enabled, define) in [
                    (clustered, "USE_CLUSTERED_SHADING"),
                    (ibl, "USE_IBL"),
                    (shadows, "HAS_SHADOWS"),
                    (shadows, "RECEIVE_SHADOWS"),
                ] {
                    if enabled {
                        options.add_define(define, "1");
                    }
                }
                let source = ShaderGenerator::generate_shader(
                    "entry/utility/3dgs/gaussian_native_deferred",
                    &options,
                );
                let module = wgpu::naga::front::wgsl::parse_str(&source).unwrap_or_else(|error| {
                    panic!(
                        "Gaussian clustered={clustered}, ibl={ibl}, shadows={shadows}: {}",
                        error.emit_to_string(&source)
                    )
                });
                wgpu::naga::valid::Validator::new(
                    wgpu::naga::valid::ValidationFlags::all(),
                    wgpu::naga::valid::Capabilities::all(),
                )
                .validate(&module)
                .unwrap_or_else(|error| {
                    panic!(
                        "Gaussian clustered={clustered}, ibl={ibl}, shadows={shadows}: {}",
                        error.emit_to_string(&source)
                    )
                });
                assert!(module.functions.iter().any(|(_, function)| {
                    function.name.as_deref() == Some("evaluate_rect_area_light")
                }));
            }
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct IntegralCase {
    center: [f32; 4],
    half_width: [f32; 4],
    half_height: [f32; 4],
    normal: [f32; 4],
    view: [f32; 4],
    position: [f32; 4],
}

impl IntegralCase {
    fn new(center: glam::Vec3, half_width: glam::Vec3, half_height: glam::Vec3) -> Self {
        Self {
            center: center.extend(0.0).to_array(),
            half_width: half_width.extend(0.0).to_array(),
            half_height: half_height.extend(0.0).to_array(),
            normal: glam::Vec3::Z.extend(0.0).to_array(),
            view: glam::Vec3::Z.extend(0.0).to_array(),
            position: [0.0; 4],
        }
    }

    fn rotated(mut self, rotation: glam::Quat) -> Self {
        for value in [
            &mut self.center,
            &mut self.half_width,
            &mut self.half_height,
            &mut self.normal,
            &mut self.view,
            &mut self.position,
        ] {
            let vector = glam::Vec3::new(value[0], value[1], value[2]);
            *value = (rotation * vector).extend(0.0).to_array();
        }
        self
    }
}

// Independent reference: integrate the Lambert rendering equation over the
// panel's 2D physical area. This uses no polygon edges, spherical clipping,
// view-dependent frame, or LTC mathematics from the production shader.
fn lambert_panel_quadrature(case: IntegralCase, resolution: u32) -> f64 {
    let vector = |value: [f32; 4]| {
        glam::DVec3::new(
            f64::from(value[0]),
            f64::from(value[1]),
            f64::from(value[2]),
        )
    };
    let center = vector(case.center);
    let u = vector(case.half_width);
    let v = vector(case.half_height);
    let position = vector(case.position);
    let normal = vector(case.normal).normalize();
    let cross_axes = u.cross(v);
    let jacobian = cross_axes.length();
    let emitting_normal = -cross_axes.normalize();
    let step = 2.0 / f64::from(resolution);
    let mut integral = 0.0;
    for row in 0..resolution {
        let y = (f64::from(row) + 0.5) * step - 1.0;
        for column in 0..resolution {
            let x = (f64::from(column) + 0.5) * step - 1.0;
            let to_light = center + x * u + y * v - position;
            let distance_squared = to_light.length_squared();
            let receiver_projection = normal.dot(to_light).max(0.0);
            let emitter_projection = emitting_normal.dot(-to_light).max(0.0);
            integral += receiver_projection * emitter_projection
                / (std::f64::consts::PI * distance_squared * distance_squared);
        }
    }
    integral * jacobian * step * step
}

#[test]
fn rect_area_lambert_gpu_integral_matches_independent_area_quadrature() {
    use glam::{Quat, Vec3};

    let parallel = IntegralCase::new(Vec3::new(0.0, 0.0, 2.0), Vec3::X, Vec3::Y);
    let sheared = IntegralCase::new(Vec3::new(0.3, 0.2, 2.0), Vec3::X, Vec3::new(0.6, 1.0, 0.0));
    let cases = [
        ("normal incidence", parallel),
        (
            "horizon crossing",
            IntegralCase::new(Vec3::new(1.0, 0.0, 0.2), Vec3::Y, Vec3::Z),
        ),
        (
            "below horizon",
            IntegralCase::new(Vec3::new(1.0, 0.0, -2.0), Vec3::Y, Vec3::Z),
        ),
        ("sheared axes", sheared),
        (
            "near panel",
            IntegralCase::new(Vec3::new(0.0, 0.0, 0.08), Vec3::X, Vec3::Y),
        ),
        (
            "rolled frame",
            sheared.rotated(Quat::from_euler(glam::EulerRot::XYZ, 0.4, 0.6, 0.9)),
        ),
        (
            "nonparallel view",
            IntegralCase {
                view: [0.6, 0.0, 0.8, 0.0],
                ..parallel
            },
        ),
        (
            "back of emitter",
            IntegralCase::new(Vec3::new(0.0, 0.0, 2.0), -Vec3::X, Vec3::Y),
        ),
    ];
    let payload: Vec<_> = cases.iter().map(|(_, case)| *case).collect();
    let source = ShaderGenerator::generate_custom_shader(
        "ltc_math_compute_test",
        r"
const RECIPROCAL_PI: f32 = 0.3183098861837907;
{$ include 'modules/lighting/ltc' $}
struct IntegralCase {
    center: vec4<f32>, half_width: vec4<f32>, half_height: vec4<f32>,
    normal: vec4<f32>, view: vec4<f32>, position: vec4<f32>,
};
@group(0) @binding(0) var<storage, read> cases: array<IntegralCase>;
@group(0) @binding(1) var<storage, read_write> integrals: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&cases)) { return; }
    let fixture = cases[id.x];
    let center = fixture.center.xyz;
    let u = fixture.half_width.xyz;
    let v = fixture.half_height.xyz;
    let corners = array<vec3<f32>, 4>(center-u-v, center+u-v, center+u+v, center-u+v);
    let identity = mat3x3<f32>(vec3<f32>(1.0,0.0,0.0), vec3<f32>(0.0,1.0,0.0), vec3<f32>(0.0,0.0,1.0));
    integrals[id.x] = ltc_polygon_integral(
        fixture.normal.xyz, fixture.view.xyz, fixture.position.xyz, identity, corners,
    );
}
",
        &ShaderCompilationOptions::default(),
    );
    let actual = run_ltc_compute(
        source,
        bytemuck::cast_slice(&payload),
        cases.len() as u32,
        1,
        false,
    );
    for ((name, fixture), actual) in cases.into_iter().zip(&actual) {
        let expected = lambert_panel_quadrature(fixture, 512);
        assert!(actual.is_finite(), "{name}: nonfinite integral");
        assert!(
            (f64::from(*actual) - expected).abs() < 1e-3,
            "{name}: GPU={actual}, independent area quadrature={expected}",
        );
    }
}

fn run_ltc_compute(
    source: String,
    payload: &[u8],
    case_count: u32,
    components: usize,
    with_table: bool,
) -> Vec<f32> {
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext;
    use wgpu::util::DeviceExt;
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .expect("headless device for LTC numerical contract");
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("LTC polygon numerical contract"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let pipeline = gpu
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("LTC polygon numerical contract"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    let input = gpu
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("LTC integral fixtures"),
            contents: payload,
            usage: wgpu::BufferUsages::STORAGE,
        });
    let byte_size = (case_count as usize * components * std::mem::size_of::<f32>()) as u64;
    let output = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("LTC integral output"),
        size: byte_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("LTC integral readback"),
        size: byte_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bindings = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("LTC integral inputs"),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: input.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
        ],
    });
    let system = with_table.then(|| crate::core::gpu::SystemTextures::new(&gpu.device, &gpu.queue));
    let mut table_bindings = Vec::new();
    if let Some(system) = &system {
        for index in 1..=3 {
            let entries = if index == 3 {
                vec![wgpu::BindGroupEntry {
                    binding: 15,
                    resource: system.ltc_table.as_entire_binding(),
                }]
            } else {
                Vec::new()
            };
            let group = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("LTC test table or empty layout"),
                layout: &pipeline.get_bind_group_layout(index),
                entries: &entries,
            });
            table_bindings.push((index, group));
        }
    }
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        for (index, group) in &table_bindings {
            pass.set_bind_group(*index, group, &[]);
        }
        pass.dispatch_workgroups(case_count, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, byte_size);
    gpu.queue.submit([encoder.finish()]);
    let (sender, receiver) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).unwrap();
        });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receiver.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    bytemuck::cast_slice::<u8, f32>(&mapped).to_vec()
}

#[test]
fn ltc_packed_gpu_lookup_matches_original_dds_bilinear_samples() {
    // Noninteger texel positions, both domain endpoints, and grazing angles.
    let coordinates: [[f32; 4]; 6] = [
        [0.0, 1.0, 0.0, 0.0],
        [0.173, 1.0, 0.0, 0.0],
        [0.327, 0.581, 0.0, 0.0],
        [0.943, 0.207, 0.0, 0.0],
        [0.619, 0.003, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ];
    let source = ShaderGenerator::generate_custom_shader(
        "ltc_packed_lookup_compute_test",
        r"
const RECIPROCAL_PI: f32 = 0.3183098861837907;
{$ include 'modules/lighting/ltc' $}
@group(0) @binding(0) var<storage, read> coordinates: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> results: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= arrayLength(&coordinates)) { return; }
    let query = coordinates[id.x];
    let view = vec3<f32>(sqrt(1.0 - query.y * query.y), 0.0, query.y);
    let sample = ltc_coefficients(vec3<f32>(0.0, 0.0, 1.0), view, query.x);
    let base = id.x * 6u;
    results[base + 0u] = sample.inverse_transform[0].x;
    results[base + 1u] = sample.inverse_transform[0].z;
    results[base + 2u] = sample.inverse_transform[2].x;
    results[base + 3u] = sample.inverse_transform[2].z;
    results[base + 4u] = sample.amplitude.x;
    results[base + 5u] = sample.amplitude.y;
}
",
        &ShaderCompilationOptions::default(),
    );
    let actual = run_ltc_compute(
        source,
        bytemuck::cast_slice(&coordinates),
        coordinates.len() as u32,
        6,
        true,
    );
    // Decode the two source DDS images separately; deliberately do not use
    // SystemTextures' interleaver or the shader's packed u32 representation.
    let tables: [&[u8]; 2] = [
        include_bytes!("../../assets/ltc/ltc_1.dds"),
        include_bytes!("../../assets/ltc/ltc_2.dds"),
    ];
    for (case_index, query) in coordinates.iter().enumerate() {
        let x = f64::from(query[0]) * 63.0;
        let y = (1.0 - f64::from(query[1])).sqrt() * 63.0;
        let x0 = x.floor() as usize;
        let y0 = y.floor() as usize;
        let x1 = (x0 + 1).min(63);
        let y1 = (y0 + 1).min(63);
        for channel in 0..6 {
            let table = tables[usize::from(channel >= 4)];
            let component = if channel < 4 { channel } else { channel - 4 };
            let texel = |column: usize, row: usize| {
                let offset = 128 + (row * 64 + column) * 8 + component * 2;
                let bits = u16::from_le_bytes([table[offset], table[offset + 1]]);
                half::f16::from_bits(bits).to_f64()
            };
            let fx = x.fract();
            let fy = y.fract();
            let expected = texel(x0, y0) * (1.0 - fx) * (1.0 - fy)
                + texel(x1, y0) * fx * (1.0 - fy)
                + texel(x0, y1) * (1.0 - fx) * fy
                + texel(x1, y1) * fx * fy;
            let measured = f64::from(actual[case_index * 6 + channel]);
            assert!(measured.is_finite());
            assert!(
                (measured - expected).abs() <= 2e-5 * expected.abs().max(1.0),
                "roughness={}, NdotV={}, channel={channel}: GPU={measured}, DDS reference={expected}",
                query[0],
                query[1],
            );
        }
    }
}
