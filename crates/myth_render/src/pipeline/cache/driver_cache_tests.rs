use super::{ComputePipelineKey, PipelineCache, Tracked};

fn create_compute(cache: &mut PipelineCache, device: &wgpu::Device, key: u128) {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
    });
    let bind_layout = Tracked::new(device.create_bind_group_layout(
        &wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[],
        },
    ));
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&bind_layout)],
        immediate_size: 0,
    });
    let id = cache.get_or_create_compute(
        device,
        &shader,
        &layout,
        &ComputePipelineKey::new(key),
        &Default::default(),
        "driver cache test",
    );
    cache.register_compute_layouts(id, smallvec::smallvec![bind_layout]);
    assert!(pollster::block_on(scope.pop()).is_none());
}

#[test]
#[ignore = "requires a Vulkan adapter supporting PIPELINE_CACHE"]
fn driver_cache_follows_device_lifetime() {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapter = pollster::block_on(instance.request_adapter(&Default::default())).unwrap();
    let cache_feature = wgpu::Features::PIPELINE_CACHE;
    assert!(adapter.features().contains(cache_feature));
    let mut cache = PipelineCache::new();
    for (label, required_features) in [
        ("A", cache_feature),
        ("B", cache_feature),
        ("C", wgpu::Features::empty()),
    ] {
        let (device, _queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                label: Some(label),
                required_features,
                ..Default::default()
            }))
            .unwrap();
        create_compute(&mut cache, &device, 1);
        create_compute(&mut cache, &device, 2);
        assert_eq!(cache.compute_pipeline_count(), 2);
        assert_eq!(cache.driver_cache.is_some(), !required_features.is_empty());
        #[allow(deprecated)]
        cache.clear();
        assert!(cache.driver_cache.is_none());
        assert!(cache.render_layouts.is_empty());
        assert!(cache.compute_layouts.is_empty());
    }
}
