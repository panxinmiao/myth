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
        &recipe,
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

fn draw_primary(resources: &ResourceManager, material: &GpuMaterial) -> [u8; 4] {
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
            &resized_bytes,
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
                &before_resize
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
            &replacement_bytes,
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
