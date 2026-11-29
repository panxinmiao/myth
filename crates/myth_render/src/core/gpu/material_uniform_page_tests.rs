use super::*;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use slotmap::KeyData;

fn prepare(
    resources: &mut ResourceManager,
    material: &Material,
    handle: MaterialHandle,
    owner: u64,
) {
    let version = material.data.version();
    let cached = resources.exact_material_recipe_cache(handle, 7, owner, version, &[]);
    let (pipeline, stamp) =
        cached.map_or((None, None), |(pipeline, stamp)| (Some(pipeline), stamp));
    let mut recipe = PlannedMaterialRecipe::new();
    recipe
        .capture(material, version, &[], pipeline, stamp, None)
        .unwrap();
    let mut candidates = PlannedMaterialCandidateBatch::new();
    let candidate = resources.prepare_planned_material_candidate(
        &mut candidates,
        handle,
        7,
        owner,
        version,
        (&recipe, recipe.captured_storage()),
        &[],
    );
    resources.publish_planned_material_candidates(&mut candidates, &[true]);
    assert!(candidates.result(candidate));
}

fn mapped_bytes(resources: &ResourceManager, buffer: &wgpu::Buffer, size: usize) -> Vec<u8> {
    let (send, receive) = std::sync::mpsc::channel();
    buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap();
        });
    resources
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receive.recv().unwrap().unwrap();
    let mapped = buffer.slice(..).get_mapped_range();
    mapped[..size].to_vec()
}

fn region_bytes(resources: &ResourceManager, region: &MaterialUniformRegion) -> Vec<u8> {
    let readback = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("material-uniform-region-readback"),
        size: region.size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(region.buffer(), region.offset, &readback, 0, region.size);
    resources.queue.submit([encoder.finish()]);
    mapped_bytes(resources, &readback, region.size as usize)
}

pub(super) fn draw_primary(resources: &ResourceManager, material: &GpuMaterial) -> [u8; 4] {
    let shader = resources
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("material-uniform-binding-contract"),
            source: wgpu::ShaderSource::Wgsl(
                r"
struct Primary { color: vec4<f32> }
@group(0) @binding(0) var<uniform> primary: Primary;
@vertex fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let positions = array<vec2<f32>, 3>(vec2(-1., -1.), vec2(3., -1.), vec2(-1., 3.));
    return vec4(positions[index], 0., 1.);
}
@fragment fn fs() -> @location(0) vec4<f32> { return primary.color; }
"
                .into(),
            ),
        });
    let layout = resources
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&material.layout)],
            immediate_size: 0,
        });
    let pipeline = resources
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
    let size = wgpu::Extent3d {
        width: 1,
        height: 1,
        depth_or_array_layers: 1,
    };
    let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());
    let readback = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: None,
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &material.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(1),
            },
        },
        size,
    );
    resources.queue.submit([encoder.finish()]);
    mapped_bytes(resources, &readback, 4).try_into().unwrap()
}

#[test]
fn material_uniform_pages_preserve_binding_ranges_updates_and_retained_owners() {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    let mut resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);
    let handle_a = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 941));
    let handle_b = MaterialHandle::from(KeyData::from_ffi((1u64 << 32) | 942));
    let first = Material::new_unlit(glam::Vec4::new(1., 0., 0., 1.));
    let second = Material::new_unlit(glam::Vec4::new(0., 1., 0., 1.));
    prepare(&mut resources, &first, handle_a, 11);
    prepare(&mut resources, &second, handle_b, 12);
    let region_a = resources
        .get_material(handle_a)
        .unwrap()
        .uniform_page
        .clone()
        .unwrap();
    let region_b = resources
        .get_material(handle_b)
        .unwrap()
        .uniform_page
        .clone()
        .unwrap();
    assert_eq!(region_a.physical_id(), region_b.physical_id());
    assert_ne!(region_a.offset, region_b.offset);
    assert_eq!(
        region_b.offset
            % u64::from(
                resources
                    .device
                    .limits()
                    .min_uniform_buffer_offset_alignment
            ),
        0
    );
    for material in [&first, &second] {
        assert!(
            resources
                .get_gpu_buffer_by_cpu_id(material.data.uniform_buffer().id)
                .is_none()
        );
    }
    assert_eq!(
        draw_primary(&resources, resources.get_material(handle_a).unwrap()),
        [255, 0, 0, 255]
    );
    assert_eq!(
        draw_primary(&resources, resources.get_material(handle_b).unwrap()),
        [0, 255, 0, 255]
    );
    let group = resources.get_material(handle_a).unwrap().bind_group_id;
    first
        .as_unlit()
        .unwrap()
        .set_color(glam::Vec4::new(0., 0., 1., 1.));
    prepare(&mut resources, &first, handle_a, 11);
    let resident = resources.get_material(handle_a).unwrap();
    assert_eq!(resident.bind_group_id, group);
    assert!(
        resident
            .uniform_page
            .as_ref()
            .unwrap()
            .same_allocation(&region_a)
    );
    assert_eq!(draw_primary(&resources, resident), [0, 0, 255, 255]);
    assert_eq!(
        draw_primary(&resources, resources.get_material(handle_b).unwrap()),
        [0, 255, 0, 255]
    );
    let stamp = first.data.canonical_binding_stamp().unwrap().uniform;
    assert!(resources.material_uniform_pages.is_exact(
        11,
        stamp,
        &region_a,
        region_a.physical_id()
    ));
    assert!(!resources.material_uniform_pages.is_exact(
        11,
        stamp,
        &region_b,
        region_a.physical_id()
    ));
    let before_resize = region_bytes(&resources, &region_a);
    let resized = CpuBufferStamp {
        size: stamp.size + 16,
        version: stamp.version + 1,
        ..stamp
    };
    let resized_bytes = vec![0x5A; resized.size];
    let new_region = resources
        .material_uniform_pages
        .prepare(
            &resources.device,
            &resources.queue,
            11,
            resized,
            UniformUpload::ForwardOnly(&resized_bytes),
            false,
        )
        .unwrap()
        .unwrap();
    assert!(!new_region.same_allocation(&region_a));
    assert_eq!(new_region.physical_id(), region_a.physical_id());
    assert_eq!(region_bytes(&resources, &new_region), resized_bytes);
    assert_eq!(region_bytes(&resources, &region_a), before_resize);
    assert!(!resources.material_uniform_is_exact(
        resources.get_material(handle_a).unwrap(),
        stamp,
        region_a.physical_id()
    ));
    assert!(
        resources
            .material_uniform_pages
            .prepare(
                &resources.device,
                &resources.queue,
                11,
                stamp,
                UniformUpload::ForwardOnly(&before_resize),
                false,
            )
            .is_err()
    );
    let replacement_bytes = vec![0xA5; resized.size];
    let replacement = resources
        .material_uniform_pages
        .prepare(
            &resources.device,
            &resources.queue,
            91,
            resized,
            UniformUpload::ForwardOnly(&replacement_bytes),
            false,
        )
        .unwrap()
        .unwrap();
    assert!(!replacement.same_allocation(&new_region));
    assert_eq!(region_bytes(&resources, &replacement), replacement_bytes);
    assert_eq!(region_bytes(&resources, &new_region), resized_bytes);
    assert!(!resources.material_uniform_pages.is_exact(
        91,
        resized,
        &new_region,
        new_region.physical_id()
    ));
}

#[test]
fn production_uniform_and_skin_palette_bytes_are_decoded_by_wgsl() {
    use glam::{Mat4, Vec2, Vec3, Vec4};
    use myth_resources::uniforms::{
        DynamicModelUniforms, Mat3Padded, RenderStateUniforms, WgslStruct,
    };
    use wgpu::util::DeviceExt;

    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        1,
        1,
        None,
    ))
    .expect("headless GPU context required");
    let resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);
    let mut model = DynamicModelUniforms::default();
    model.world_matrix = Mat4::from_cols_array(&[
        1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15., 16.,
    ]);
    model.world_matrix_inverse = Mat4::from_cols_array(&[
        17., 18., 19., 20., 21., 22., 23., 24., 25., 26., 27., 28., 29., 30., 31., 32.,
    ]);
    model.normal_matrix = Mat3Padded::new(
        Vec3::new(41., 42., 43.),
        Vec3::new(44., 45., 46.),
        Vec3::new(47., 48., 49.),
    );
    model.previous_world_matrix = Mat4::from_cols_array(&[
        50., 51., 52., 53., 54., 55., 56., 57., 58., 59., 60., 61., 62., 63., 64., 65.,
    ]);
    model.instance_tint = Vec4::new(66., 67., 68., 69.);
    let mut state = RenderStateUniforms::default();
    state.camera_position = Vec3::new(71., 72., 73.);
    state.camera_near = 74.;
    state.viewport = Vec2::new(75., 76.);
    let palette = [
        model.world_matrix,
        Mat4::from_cols_array(&[
            101., 102., 103., 104., 105., 106., 107., 108., 109., 110., 111., 112., 113., 114.,
            115., 116.,
        ]),
    ];

    // Decode production payload bytes with the generated shader declarations.
    // Exact integer sentinels make the expected answer independent of host layout
    // introspection, matrix implementation, and floating-point rounding policy.
    let shader = resources
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("production-uniform-and-palette-abi"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}\n{}",
                    DynamicModelUniforms::wgsl_struct_def("ModelAbi"),
                    RenderStateUniforms::wgsl_struct_def("StateAbi"),
                    r"
@group(0) @binding(0) var<uniform> model: ModelAbi;
@group(0) @binding(1) var<uniform> globals: StateAbi;
@group(0) @binding(2) var<storage, read> palette: array<mat4x4<f32>>;
@group(0) @binding(3) var<storage, read_write> decoded: array<f32, 16>;

@compute @workgroup_size(1)
fn main() {
    decoded[0] = model.world_matrix[0][1];
    decoded[1] = model.world_matrix_inverse[3][2];
    decoded[2] = model.normal_matrix[0][2];
    decoded[3] = model.normal_matrix[1][0];
    decoded[4] = model.normal_matrix[2][1];
    decoded[5] = model.previous_world_matrix[2][3];
    decoded[6] = model.instance_tint.z;
    decoded[7] = globals.camera_position.x;
    decoded[8] = globals.camera_near;
    decoded[9] = globals.viewport.y;
    decoded[10] = palette[0][1][2];
    decoded[11] = palette[1][3][1];
    decoded[12] = (palette[0] * vec4<f32>(1., 0., 0., 0.)).z;
    decoded[13] = (model.normal_matrix * vec3<f32>(0., 1., 0.)).z;
    decoded[14] = (model.world_matrix * vec4<f32>(0., 0., 0., 1.)).y;
    decoded[15] = globals.camera_position.z + globals.camera_near;
}
"
                )
                .into(),
            ),
        });
    let pipeline = resources
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("production-uniform-and-palette-abi"),
            layout: None,
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
    let model_buffer = resources
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("abi-model-uniform"),
            contents: bytemuck::bytes_of(&model),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let state_buffer = resources
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("abi-state-uniform"),
            contents: bytemuck::bytes_of(&state),
            usage: wgpu::BufferUsages::UNIFORM,
        });
    let palette_buffer = resources
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("abi-skin-palette"),
            contents: bytemuck::cast_slice(&palette),
            usage: wgpu::BufferUsages::STORAGE,
        });
    let output = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("abi-decoded-output"),
        size: 64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("abi-decoded-readback"),
        size: 64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let bindings = resources
        .device
        .create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("abi-payload-bindings"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: model_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: state_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: palette_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: output.as_entire_binding(),
                },
            ],
        });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bindings, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, 64);
    resources.queue.submit([encoder.finish()]);
    let bytes = mapped_bytes(&resources, &readback, 64);
    let actual: Vec<f32> = bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes(word.try_into().unwrap()))
        .collect();
    assert_eq!(
        actual,
        [
            2., 31., 43., 44., 48., 61., 68., 71., 74., 76., 7., 114., 3., 46., 14., 147.
        ],
        "GPU must decode model uniforms, padded normal columns, packed camera scalars, and consecutive skin matrices"
    );

    if let Some(directory) = std::env::var_os("MYTH_GPU_ABI_EVIDENCE") {
        use std::io::Write;
        use std::mem::{align_of, offset_of, size_of};

        assert!(!directory.is_empty(), "evidence directory must be explicit");
        std::fs::create_dir_all(&directory).unwrap();
        let layout = format!(
            r#""model":{{"size":{},"alignment":{},"world":{},"inverse":{},"normal":{},"previous":{},"tint":{}}},"state":{{"size":{},"alignment":{},"camera_position":{},"camera_near":{},"viewport":{}}},"normal":{{"size":{},"alignment":{},"col0":{},"col1":{},"col2":{}}},"mat4":{{"size":{},"alignment":{}}}"#,
            size_of::<DynamicModelUniforms>(),
            align_of::<DynamicModelUniforms>(),
            offset_of!(DynamicModelUniforms, world_matrix),
            offset_of!(DynamicModelUniforms, world_matrix_inverse),
            offset_of!(DynamicModelUniforms, normal_matrix),
            offset_of!(DynamicModelUniforms, previous_world_matrix),
            offset_of!(DynamicModelUniforms, instance_tint),
            size_of::<RenderStateUniforms>(),
            align_of::<RenderStateUniforms>(),
            offset_of!(RenderStateUniforms, camera_position),
            offset_of!(RenderStateUniforms, camera_near),
            offset_of!(RenderStateUniforms, viewport),
            size_of::<Mat3Padded>(),
            align_of::<Mat3Padded>(),
            offset_of!(Mat3Padded, col0),
            offset_of!(Mat3Padded, col1),
            offset_of!(Mat3Padded, col2),
            size_of::<Mat4>(),
            align_of::<Mat4>(),
        );
        let hex = |payload: &[u8]| {
            payload
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<Vec<_>>()
                .join("")
        };
        let evidence = format!(
            "{{\n  \"schema\":1,\n  \"probe\":\"production_uniform_and_skin_palette_bytes_are_decoded_by_wgsl\",\n  \"host_layout\":{{{layout}}},\n  \"decoded\":{actual:?},\n  \"readback_hex\":\"{}\",\n  \"model_hex\":\"{}\",\n  \"state_hex\":\"{}\",\n  \"palette_hex\":\"{}\"\n}}\n",
            hex(&bytes),
            hex(bytemuck::bytes_of(&model)),
            hex(bytemuck::bytes_of(&state)),
            hex(bytemuck::cast_slice(&palette)),
        );
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(std::path::Path::new(&directory).join("production-uniform-wgsl-sentinel.json"))
            .unwrap();
        file.write_all(evidence.as_bytes()).unwrap();
    }
}
