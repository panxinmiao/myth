use super::ResourceManager;
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;
use myth_assets::GeometryHandle;
use myth_resources::geometry::{Attribute, Geometry};
use slotmap::KeyData;
use std::sync::Arc;

struct FrozenIndex {
    buffer: wgpu::Buffer,
    format: wgpu::IndexFormat,
    count: u32,
    first: u32,
    physical_id: u64,
}

fn freeze_index(resources: &ResourceManager, handle: GeometryHandle) -> FrozenIndex {
    let geometry = resources.get_geometry(handle).expect("prepared geometry");
    let (buffer, format, count, physical_id) =
        geometry.index_buffer.as_ref().expect("indexed geometry");
    FrozenIndex {
        buffer: buffer.clone(),
        format: *format,
        count: *count,
        first: geometry.index_first,
        physical_id: *physical_id,
    }
}

fn index_bytes(resources: &ResourceManager, index: &FrozenIndex) -> Vec<u8> {
    let stride = match index.format {
        wgpu::IndexFormat::Uint16 => 2,
        wgpu::IndexFormat::Uint32 => 4,
    };
    let size = u64::from(index.count) * stride;
    let aligned_size = size.div_ceil(wgpu::COPY_BUFFER_ALIGNMENT) * wgpu::COPY_BUFFER_ALIGNMENT;
    let readback = resources.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("index-page-contract-readback"),
        size: aligned_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = resources.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(
        &index.buffer,
        u64::from(index.first) * stride,
        &readback,
        0,
        aligned_size,
    );
    resources.queue.submit([encoder.finish()]);
    let (send, receive) = std::sync::mpsc::channel();
    readback
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            send.send(result).unwrap()
        });
    resources
        .device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    receive.recv().unwrap().unwrap();
    let mapped = readback.slice(..).get_mapped_range();
    mapped[..size as usize].to_vec()
}

fn triangle() -> Geometry {
    let mut geometry = Geometry::new();
    geometry.set_attribute(
        "position",
        Attribute::new_planar(
            &[[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            wgpu::VertexFormat::Float32x3,
        ),
    );
    geometry
}

fn handle(index: u32, generation: u32) -> GeometryHandle {
    GeometryHandle::from(KeyData::from_ffi(
        (u64::from(generation) << 32) | u64::from(index),
    ))
}

#[test]
fn shared_index_pages_preserve_format_addressing_and_retained_owner_contents() {
    let context = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU context required");
    let mut resources = ResourceManager::new(context.device.clone(), context.queue.clone(), 1);

    let mut first = triangle();
    first.set_indices(&[0, 2, 1]);
    let retained_owner = Arc::new(first);
    let mut second = triangle();
    second.set_indices(&[2, 1, 0]);
    assert!(resources.prepare_geometry_exact(handle(1, 1), &retained_owner, 7, 11, false));
    let old = freeze_index(&resources, handle(1, 1));
    assert!(resources.prepare_geometry_exact(handle(2, 1), &second, 7, 12, false));
    let other = freeze_index(&resources, handle(2, 1));
    assert_eq!(old.physical_id, other.physical_id);
    assert_eq!(old.format, wgpu::IndexFormat::Uint16);
    // The next index stream cannot begin inside the odd-count U16 copy padding.
    assert!(other.first >= old.first + old.count);
    assert_eq!(u64::from(other.first) * 2 % wgpu::COPY_BUFFER_ALIGNMENT, 0);

    // A second geometry can share the exact CPU index payload while owning
    // independent vertices. Updating those vertices must keep its index region.
    let mut shared = triangle();
    *shared.index_attribute_mut() = retained_owner.index_attribute().cloned();
    assert!(resources.prepare_geometry_exact(handle(5, 1), &shared, 7, 15, false));
    let shared_before = freeze_index(&resources, handle(5, 1));
    assert_eq!(shared_before.physical_id, old.physical_id);
    assert_eq!(shared_before.first, old.first);
    shared.set_attribute(
        "position",
        Attribute::new_planar(
            &[[0.0f32, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0]],
            wgpu::VertexFormat::Float32x3,
        ),
    );
    assert!(resources.prepare_geometry_exact(handle(5, 1), &shared, 7, 15, false));
    let shared_after = freeze_index(&resources, handle(5, 1));
    assert_eq!(shared_after.physical_id, shared_before.physical_id);
    assert_eq!(shared_after.first, shared_before.first);

    let mut large_first = triangle();
    large_first.set_indices_u32(&[0, 1, 2]);
    let mut large_second = triangle();
    large_second.set_indices_u32(&[2, 0, 1]);
    assert!(resources.prepare_geometry_exact(handle(3, 1), &large_first, 7, 13, false));
    assert!(resources.prepare_geometry_exact(handle(4, 1), &large_second, 7, 14, false));
    let large_a = freeze_index(&resources, handle(3, 1));
    let large_b = freeze_index(&resources, handle(4, 1));
    assert_eq!(large_a.physical_id, large_b.physical_id);
    assert_ne!(large_a.physical_id, old.physical_id);
    assert_eq!(large_b.format, wgpu::IndexFormat::Uint32);
    assert!(large_b.first >= large_a.first + large_a.count);

    // Equal public/structure/data versions do not equate two asset allocations.
    let mut replacement = triangle();
    replacement.set_indices(&[1, 0, 2]);
    assert_eq!(
        retained_owner.structure_version(),
        replacement.structure_version()
    );
    assert_eq!(retained_owner.data_version(), replacement.data_version());
    assert!(resources.prepare_geometry_exact(handle(1, 1), &replacement, 7, 21, false));
    let replaced = freeze_index(&resources, handle(1, 1));
    assert_eq!(replaced.physical_id, old.physical_id);
    assert!(replaced.first >= other.first + other.count);

    // Reusing the arena slot with a new generation still cannot overwrite the
    // older region held by an already prepared frame's cloned buffer owner.
    let mut next_generation = triangle();
    next_generation.set_indices(&[1, 2, 0]);
    assert!(resources.prepare_geometry_exact(handle(1, 2), &next_generation, 7, 31, false));
    let next = freeze_index(&resources, handle(1, 2));
    assert_eq!(next.physical_id, old.physical_id);
    assert!(next.first >= replaced.first + replaced.count);

    assert_eq!(
        index_bytes(&resources, &old),
        bytemuck::cast_slice::<u16, u8>(&[0, 2, 1])
    );
    assert_eq!(
        index_bytes(&resources, &other),
        bytemuck::cast_slice::<u16, u8>(&[2, 1, 0])
    );
    assert_eq!(
        index_bytes(&resources, &shared_after),
        bytemuck::cast_slice::<u16, u8>(&[0, 2, 1])
    );
    assert_eq!(
        index_bytes(&resources, &large_a),
        bytemuck::cast_slice::<u32, u8>(&[0, 1, 2])
    );
    assert_eq!(
        index_bytes(&resources, &large_b),
        bytemuck::cast_slice::<u32, u8>(&[2, 0, 1])
    );
    assert_eq!(
        index_bytes(&resources, &replaced),
        bytemuck::cast_slice::<u16, u8>(&[1, 0, 2])
    );
    assert_eq!(
        index_bytes(&resources, &next),
        bytemuck::cast_slice::<u16, u8>(&[1, 2, 0])
    );
}
