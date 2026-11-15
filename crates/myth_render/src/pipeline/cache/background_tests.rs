use super::*;
use crate::core::{ReadbackStream, WgpuContext};
use crate::settings::{RendererInitConfig, RendererSettings};
use crate::test_support::SharedTestContext;

fn geometry(
    gpu: &WgpuContext,
) -> (
    wgpu::ShaderModule,
    wgpu::PipelineLayout,
    SimpleGeometryPipelineKey,
) {
    let source = r#"
@vertex fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    var p = array<vec2<f32>, 3>(vec2(-0.8, -0.8), vec2(0.8, -0.8), vec2(0.0, 0.8));
    return vec4(p[i], 0.5, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4(1.0, 0.0, 0.0, 1.0); }
"#;
    let module = gpu
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("background pipeline cache contract"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
    let layout = gpu
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("background pipeline cache contract"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
    let key = SimpleGeometryPipelineKey {
        shader_hash: xxhash_rust::xxh3::xxh3_128(source.as_bytes()),
        vertex_layout_id: 0,
        bind_group_layout_ids: [0; 3],
        color_targets: smallvec::smallvec![
            wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }
            .into()
        ],
        depth_stencil: wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }
        .into(),
        topology: wgpu::PrimitiveTopology::TriangleList,
        cull_mode: None,
        front_face: wgpu::FrontFace::Ccw,
        sample_count: 1,
    };
    (module, layout, key)
}

#[test]
#[allow(deprecated)]
fn background_geometry_cache_deduplicates_sync_joins_and_discards_cleared_jobs() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        None,
    ))
    .expect("headless GPU required for background pipeline cache contract");
    let (module, layout, mut key) = geometry(&gpu);
    let mut cache = PipelineCache::new();
    cache.set_compilation_mode(PipelineCompilationMode::Background);
    for _ in 0..8 {
        assert_eq!(
            cache.request_simple_geometry(
                &gpu.device,
                &module,
                &layout,
                &key,
                "background cache duplicate",
                &[],
            ),
            None
        );
        assert_eq!(cache.compilation_status().pending, 1);
        assert_eq!(cache.render_pipeline_count(), 0);
    }
    // The explicit blocking API must join the original queued PSO rather
    // than compile and later publish a duplicate for its exact key.
    let first = cache.get_or_create_simple_geometry(
        &gpu.device,
        &module,
        &layout,
        &key,
        "background cache sync join",
        &[],
    );
    assert_eq!(first.index(), 0);
    assert_eq!(cache.render_pipeline_count(), 1);
    assert_eq!(cache.compilation_status().completed, 1);
    assert!(cache.compilation_status().all_ready());

    key.cull_mode = Some(wgpu::Face::Back);
    assert_eq!(
        cache.request_simple_geometry(
            &gpu.device,
            &module,
            &layout,
            &key,
            "background cache old generation",
            &[],
        ),
        None
    );
    cache.clear();
    assert!(cache.compilation_status().all_ready());
    assert_eq!(cache.render_pipeline_count(), 0);
    assert_eq!(
        cache.request_simple_geometry(
            &gpu.device,
            &module,
            &layout,
            &key,
            "background cache new generation",
            &[],
        ),
        None
    );

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let current = loop {
        cache.begin_frame();
        assert_eq!(cache.compilation_status().failed, 0);
        if let Some(id) = cache.request_simple_geometry(
            &gpu.device,
            &module,
            &layout,
            &key,
            "background cache ready",
            &[],
        ) {
            break id;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "background compiler did not finish"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    };
    assert_eq!(current.index(), 0);
    assert_eq!(cache.render_pipeline_count(), 1);
    assert_eq!(cache.compilation_status().completed, 2);
    assert!(cache.compilation_status().create_ns > 0);
    assert!(cache.compilation_status().all_ready());
    // The cleared request had its receiver dropped and cannot publish
    // through the new request's private one-shot receiver.
    cache.begin_frame();
    assert_eq!(cache.render_pipeline_count(), 1);
    assert_eq!(cache.compilation_status().completed, 2);
}

fn wait_for_worker(cache: &mut PipelineCache) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while cache.compilation_status().pending > 0 {
        cache.begin_frame();
        assert!(
            std::time::Instant::now() < deadline,
            "background compiler timed out"
        );
        std::thread::yield_now();
    }
}

fn assert_red_triangle(gpu: &WgpuContext, pipeline: &wgpu::RenderPipeline) {
    let color = gpu.headless_texture.as_ref().unwrap();
    let view = color.create_view(&Default::default());
    let depth =
        WgpuContext::create_depth_texture(&gpu.device, 8, 8, wgpu::TextureFormat::Depth32Float);
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(pipeline);
        pass.draw(0..3, 0..1);
    }
    gpu.queue.submit([encoder.finish()]);
    let mut readback = ReadbackStream::new(&gpu.device, 8, 8, color.format(), 1, 1).unwrap();
    readback.try_submit(&gpu.device, &gpu.queue, color).unwrap();
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let pixels = readback.try_recv().unwrap().unwrap().pixels;
    let center = (4 * 8 + 4) * 4;
    assert_eq!(&pixels[center..center + 4], &[255, 0, 0, 255]);
    assert_eq!(&pixels[0..4], &[0, 0, 0, 255]);
}

#[test]
fn background_rejects_invalid_pipeline_with_nonpanicking_error_handler() {
    // The uncaptured handler belongs to the entire device. Use a private test
    // device so unrelated tests using the shared context keep their handler.
    let gpu = pollster::block_on(WgpuContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        Some(wgpu::TextureFormat::Rgba8Unorm),
    ))
    .unwrap();
    let uncaptured = Arc::new(AtomicU64::new(0));
    let observed = Arc::clone(&uncaptured);
    gpu.device.on_uncaptured_error(Arc::new(move |_| {
        observed.fetch_add(1, Ordering::Relaxed);
    }));
    let (module, layout, good) = geometry(&gpu);
    let mut bad = good.clone();
    // The fragment shader returns floating point, incompatible with a uint target.
    bad.color_targets[0].format = wgpu::TextureFormat::Rgba8Uint;
    let mut cache = PipelineCache::new();
    cache.set_compilation_mode(PipelineCompilationMode::Background);
    assert!(
        cache
            .request_simple_geometry(&gpu.device, &module, &layout, &bad, "invalid target", &[])
            .is_none()
    );
    wait_for_worker(&mut cache);
    assert_eq!(cache.compilation_status().failed, 1);
    assert_eq!(cache.compilation_status().completed, 0);
    assert_eq!(cache.render_pipeline_count(), 0);
    assert!(
        cache
            .request_simple_geometry(&gpu.device, &module, &layout, &good, "valid target", &[])
            .is_none()
    );
    wait_for_worker(&mut cache);
    let id = cache
        .request_simple_geometry(&gpu.device, &module, &layout, &good, "published", &[])
        .unwrap();
    assert_eq!(cache.compilation_status().completed, 1);
    assert_red_triangle(&gpu, cache.get_render_pipeline(id));
    assert_eq!(uncaptured.load(Ordering::Relaxed), 0);
}

#[test]
fn disconnected_worker_allows_explicit_synchronous_recovery() {
    let gpu = pollster::block_on(SharedTestContext::new_headless(
        &RendererInitConfig::default(),
        &RendererSettings::default(),
        8,
        8,
        Some(wgpu::TextureFormat::Rgba8Unorm),
    ))
    .unwrap();
    let (module, layout, key) = geometry(&gpu);
    let mut cache = PipelineCache::new();
    cache.set_compilation_mode(PipelineCompilationMode::Background);
    // A private channel allows us to deterministically lose a real queued
    // descriptor, without disconnecting other renderers' process-wide worker.
    let (jobs, requests) = flume::bounded(1);
    cache.background = Some(BackgroundCompiler { jobs });
    assert!(
        cache
            .request_simple_geometry(&gpu.device, &module, &layout, &key, "queued", &[])
            .is_none()
    );
    drop(requests.recv().unwrap());
    drop(requests);
    cache.begin_frame();
    assert_eq!(cache.compilation_status().pending, 0);
    assert_eq!(cache.compilation_status().failed, 1);
    cache.set_compilation_mode(PipelineCompilationMode::Synchronous);
    let id = cache
        .request_simple_geometry(
            &gpu.device,
            &module,
            &layout,
            &key,
            "same key after disconnect",
            &[],
        )
        .unwrap();
    assert!(cache.compilation_status().all_ready());
    assert_eq!(cache.render_pipeline_count(), 1);
    assert_red_triangle(&gpu, cache.get_render_pipeline(id));
}
