use super::ResourceManager;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_assets::GeometryHandle;
use myth_resources::geometry::{Attribute, Geometry};
use slotmap::KeyData;
use std::ops::Range;

struct FrozenVertex {
    buffer: wgpu::Buffer,
    range: Range<u64>,
    physical_id: u64,
}

fn freeze(resources: &ResourceManager, slot: u32) -> FrozenVertex {
    let handle = GeometryHandle::from(KeyData::from_ffi((1u64 << 32) | u64::from(slot)));
    let gpu = resources.get_geometry(handle).expect("prepared geometry");
    assert_eq!(gpu.vertex_buffers.len(), 1);
    FrozenVertex {
        buffer: gpu.vertex_buffers[0].clone(),
        range: gpu.vertex_buffer_ranges[0].clone(),
        physical_id: gpu.vertex_buffer_ids[0],
    }
}

fn prepare(resources: &mut ResourceManager, slot: u32, geometry: &Geometry, identity: u64) {
    let handle = GeometryHandle::from(KeyData::from_ffi((1u64 << 32) | u64::from(slot)));
    assert!(resources.prepare_geometry_exact(handle, geometry, 7, identity, false));
}

fn triangle(z: f32, shared: bool) -> Geometry {
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[[-1.0f32, -1.0, z], [3.0, -1.0, z], [-1.0, 3.0, z]],
            wgpu::VertexFormat::Float32x3,
        ),
    );
    geometry.set_static_vertex_streams(shared);
    geometry
}

fn map_bytes(resources: &ResourceManager, buffer: &wgpu::Buffer) -> Vec<u8> {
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
    buffer.slice(..).get_mapped_range().to_vec()
}

fn copied_vertex_bytes(resources: &ResourceManager, vertices: &[&FrozenVertex]) -> Vec<u8> {
    let size = vertices.iter().map(|v| v.range.end - v.range.start).sum();
    let readback = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("vertex page retained contents"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    let mut offset = 0;
    for vertex in vertices {
        let length = vertex.range.end - vertex.range.start;
        encoder.copy_buffer_to_buffer(
            &vertex.buffer,
            vertex.range.start,
            &readback,
            offset,
            length,
        );
        offset += length;
    }
    resources.queue.submit([encoder.finish()]);
    map_bytes(resources, &readback)
}

fn draw_slice_with_local_vertex_ids(resources: &ResourceManager, vertex: &FrozenVertex) -> Vec<u8> {
    let module = resources
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("local vertex ID from nonzero vertex slice"),
            source: wgpu::ShaderSource::Wgsl(
                r"
@vertex
fn vs(@location(0) position: vec3<f32>, @builtin(vertex_index) id: u32)
    -> @builtin(position) vec4<f32> {
    // A page-relative/base-vertex ID would move this triangle offscreen.
    if (id >= 3u) { return vec4<f32>(8.0, 8.0, 0.0, 1.0); }
    return vec4<f32>(position, 1.0);
}
@fragment
fn fs() -> @location(0) vec4<f32> {
    return vec4<f32>(64.0, 128.0, 192.0, 255.0) / 255.0;
}
"
                .into(),
            ),
        });
    let pipeline = resources
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("local vertex ID fixture"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                }],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });
    let size = wgpu::Extent3d {
        width: 8,
        height: 8,
        depth_or_array_layers: 1,
    };
    let texture = resources.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("local vertex ID pixels"),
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
        label: Some("local vertex ID pixel readback"),
        size: 256 * 8,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("nonzero vertex slice draw"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.set_vertex_buffer(0, vertex.buffer.slice(vertex.range.clone()));
        pass.draw(0..3, 0..1);
    }
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(256),
                rows_per_image: Some(8),
            },
        },
        size,
    );
    resources.queue.submit([encoder.finish()]);
    map_bytes(resources, &readback)
}

#[test]
fn immutable_draw_streams_keep_the_same_residency_across_view_types() {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    let mut resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);
    let handle = GeometryHandle::from(KeyData::from_ffi((1u64 << 32) | 1));

    for extra_usage in [false, true] {
        let mut geometry = triangle(0.25, false);
        geometry.set_indices(&[0, 2, 1]);
        if extra_usage {
            geometry.get_attribute_mut("position").unwrap().buffer.usage |=
                wgpu::BufferUsages::STORAGE;
            geometry
                .index_attribute_mut()
                .as_mut()
                .unwrap()
                .buffer
                .usage |= wgpu::BufferUsages::STORAGE;
        }
        let identity = if extra_usage { 12 } else { 11 };
        assert!(!resources.has_immutable_geometry(handle, 7, identity));
        assert!(resources.prepare_immutable_geometry(handle, &geometry, 7, identity));
        assert!(resources.has_immutable_geometry(handle, 7, identity));
        assert!(!resources.has_immutable_geometry(handle, 8, identity));
        assert!(!resources.has_immutable_geometry(handle, 7, identity + 1));
        // Three vec3 vertices and three u16 indices (padded from six to eight bytes).
        // The first owner pays only for its streams, even on a fresh renderer.
        assert_eq!(resources.geometry_cache_stats(), (1, 36 + 8));
        let original = resources.get_geometry(handle).unwrap();
        let layout = original.layout_info.clone();
        let vertices = freeze(&resources, 1);
        let indices = original.index_buffer.as_ref().unwrap().3;
        let first_index = original.index_first;

        for extracted in [true, false, true] {
            assert!(resources.prepare_geometry_exact(handle, &geometry, 7, identity, extracted));
            assert_eq!(resources.geometry_cache_stats(), (1, 36 + 8));
            let gpu = resources.get_geometry(handle).unwrap();
            assert!(std::sync::Arc::ptr_eq(&gpu.layout_info, &layout));
            assert_eq!(gpu.vertex_buffer_ids, [vertices.physical_id]);
            assert_eq!(gpu.vertex_buffer_ranges[0], vertices.range);
            assert_eq!(gpu.index_buffer.as_ref().unwrap().3, indices);
            assert_eq!(gpu.index_first, first_index);
        }

        let expected = geometry
            .get_attribute("position")
            .unwrap()
            .data
            .clone()
            .unwrap();
        geometry.update_attribute_region("position", 0, &[[-1.0f32, -1.0, 0.75]]);
        assert!(resources.prepare_geometry_exact(handle, &geometry, 8, identity, false));
        assert!(!resources.has_immutable_geometry(handle, 8, identity));
        assert!(!resources.has_immutable_geometry(handle, 7, identity));
        assert_ne!(freeze(&resources, 1).physical_id, vertices.physical_id);
        assert_eq!(copied_vertex_bytes(&resources, &[&vertices]), *expected);
    }

    // A fully holed surface still publishes its vertices and an empty index list.
    let mut empty = triangle(0.25, false);
    empty.set_indices_u32(&[]);
    assert!(resources.prepare_immutable_geometry(handle, &empty, 9, 13));
    for extracted in [false, true] {
        assert!(resources.prepare_geometry_exact(handle, &empty, 9, 13, extracted));
        let gpu = resources.get_geometry(handle).unwrap();
        assert!(gpu.index_buffer.is_none());
        assert_eq!(gpu.draw_range, 0..0);
        assert_eq!(resources.geometry_cache_stats(), (1, 36));
    }
}

#[test]
fn extracted_interleaved_streams_validate_one_payload_and_preserve_live_buffer_identity() {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    let mut resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);
    let mut geometry = triangle(0.0, false);
    let mut normal = geometry.get_attribute("position").unwrap().clone();
    let original = normal.data.as_ref().unwrap().as_ref().clone();
    normal.data = Some(std::sync::Arc::new(original));
    geometry.set_attribute("normal", normal);
    let handle = GeometryHandle::from(KeyData::from_ffi((1u64 << 32) | 1));

    assert!(resources.prepare_geometry_exact(handle, &geometry, 7, 11, false));
    let public = freeze(&resources, 1);
    assert!(resources.prepare_geometry_exact(handle, &geometry, 7, 11, true));
    assert_ne!(freeze(&resources, 1).physical_id, public.physical_id);
    assert!(resources.prepare_geometry_exact(handle, &geometry, 7, 11, false));
    assert_eq!(freeze(&resources, 1).physical_id, public.physical_id);

    geometry.update_attribute_region("normal", 0, &[[0.0f32, 1.0, 0.0]]);
    assert!(!resources.prepare_geometry_exact(handle, &geometry, 8, 12, true));
}

#[test]
fn static_vertex_pages_preserve_contents_retained_slices_and_local_vertex_ids() {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    let mut resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);
    let mut first = triangle(0.0, true);
    let first_original = first
        .get_attribute("position")
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .as_ref()
        .clone();
    let second = triangle(0.25, true);
    prepare(&mut resources, 1, &first, 11);
    prepare(&mut resources, 2, &second, 12);
    let old = freeze(&resources, 1);
    let other = freeze(&resources, 2);
    assert_eq!(old.physical_id, other.physical_id);
    assert!(other.range.start >= old.range.end);
    assert!(other.range.start > 0);

    first.update_attribute_region("position", 0, &[[-1.0f32, -1.0, 0.5]]);
    prepare(&mut resources, 1, &first, 11);
    let edited = freeze(&resources, 1);
    assert_eq!(edited.physical_id, old.physical_id);
    assert!(edited.range.start >= other.range.end);

    let mut replacement = triangle(0.75, true);
    replacement.update_attribute_region("position", 0, &[[-1.0f32, -1.0, 0.75]]);
    assert_eq!(first.structure_version(), replacement.structure_version());
    assert_eq!(first.data_version(), replacement.data_version());
    prepare(&mut resources, 1, &replacement, 21);
    let replaced = freeze(&resources, 1);
    assert_eq!(replaced.physical_id, old.physical_id);
    assert!(replaced.range.start >= edited.range.end);

    let private = triangle(0.0, false);
    prepare(&mut resources, 3, &private, 13);
    let private = freeze(&resources, 3);
    assert_ne!(private.physical_id, old.physical_id);
    assert_eq!(private.range, 0..private.buffer.size());

    let expected = [
        first_original,
        second
            .get_attribute("position")
            .unwrap()
            .data
            .as_ref()
            .unwrap()
            .as_ref()
            .clone(),
        first
            .get_attribute("position")
            .unwrap()
            .data
            .as_ref()
            .unwrap()
            .as_ref()
            .clone(),
        replacement
            .get_attribute("position")
            .unwrap()
            .data
            .as_ref()
            .unwrap()
            .as_ref()
            .clone(),
    ]
    .concat();
    assert_eq!(
        copied_vertex_bytes(&resources, &[&old, &other, &edited, &replaced]),
        expected
    );
    let pixels = draw_slice_with_local_vertex_ids(&resources, &other);
    assert_eq!(
        &pixels[4 * 256 + 4 * 4..4 * 256 + 4 * 4 + 4],
        &[64, 128, 192, 255]
    );
}
