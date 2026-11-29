//! Observe world sample time and published assets through the public compositor's pixels.
use glam::{Affine3A, Vec3, Vec4};
use myth_assets::{AssetServer, SceneExt};
use myth_render::renderer::FrameTime;
use myth_render::{
    GpuDrivenMode, OwnedViewExtractor, RenderPath, Renderer, RendererSettings, ViewInstance,
};
use myth_resources::{
    AntiAliasingMode, Image, ImageDimension, Material, PixelFormat, Texture, UnlitMaterial,
};
use myth_scene::{Camera, Scene};

#[cfg(target_arch = "wasm32")]
wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

const CLOCK_SHADER: &str = r"
{{ vertex_input_code }}
{{ binding_code }}
{{ scene_lighting_structs }}
{$ include 'core/fragment_output' $}

@vertex fn vs_main(in: VertexInput) -> @builtin(position) vec4<f32> {
    return u_render_state.view_projection * u_model.world_matrix * vec4<f32>(in.position.xyz, 1.0);
}
@fragment fn fs_main() -> FragmentOutput {
    // Red and green independently witness the two sample fields. Blue observes
    // the previous camera matrix actually bound to this draw.
    return pack_fragment_output(vec4<f32>(
        select(0.0, u_material.on_value, u_render_state.time == 0.25),
        select(0.0, u_material.on_value, u_render_state.delta_time == 0.125),
        select(0.0, u_material.on_value, abs(u_render_state.prev_view_projection[3].x) > 0.1),
        1.0));
}";

#[myth_resources::myth_material(
    shader = "test/published_world_clock",
    shader_template_src = CLOCK_SHADER,
    extracted_rendering
)]
struct ClockMaterial {
    #[uniform(default = "1.0")]
    on_value: f32,
}

async fn renderer() -> Renderer {
    let mut renderer = Renderer::new(
        Default::default(),
        RendererSettings {
            path: RenderPath::BasicForward,
            gpu_driven: GpuDrivenMode::Off,
            ..Default::default()
        },
    );
    renderer
        .init_headless(64, 64, Some(PixelFormat::Rgba8Unorm))
        .await
        .unwrap();
    renderer
}

async fn center_rgb(renderer: &Renderer, tick: u64) -> [u8; 3] {
    let diagnostics = renderer.latest_rdg_diagnostics().unwrap();
    assert!(diagnostics.queue_submitted());
    assert_eq!(diagnostics.renderer_frame(), Some(tick));

    let device = renderer.device().unwrap();
    let result = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("published world pixel"),
        size: 4,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    let mut texel = renderer.headless_texture().unwrap().as_image_copy();
    texel.origin = wgpu::Origin3d { x: 32, y: 32, z: 0 };
    encoder.copy_texture_to_buffer(
        texel,
        wgpu::TexelCopyBufferInfo {
            buffer: &result,
            layout: Default::default(),
        },
        wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
    );
    renderer.queue().unwrap().submit([encoder.finish()]);
    let (tx, rx) = flume::bounded(1);
    result
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |s| tx.send(s).unwrap());
    #[cfg(not(target_arch = "wasm32"))]
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv_async().await.unwrap().unwrap();
    let pixel = result.slice(..).get_mapped_range();
    [pixel[0], pixel[1], pixel[2]]
}

async fn sample(renderer: &Renderer, tick: u64) -> [bool; 3] {
    center_rgb(renderer, tick).await.map(|channel| channel > 64)
}

const WORLD: FrameTime = FrameTime {
    time: 0.25,
    delta_time: 0.125,
    frame_count: 7,
};
fn request(tick: u64) -> FrameTime {
    FrameTime {
        time: 600.0,
        delta_time: 0.5,
        frame_count: tick,
    }
}
const AT_ORIGIN: [bool; 3] = [true, true, false];

async fn check_world_clock() {
    let mut local = renderer().await;
    let assets = AssetServer::new();
    let mut scene = Scene::new();
    scene.spawn_box(
        8.0,
        8.0,
        0.2,
        Material::new_custom(ClockMaterial::default()),
        &assets,
    );
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_viewport_size(64.0, 64.0);
    camera.set_aa_mode(AntiAliasingMode::None);
    let eye = |x| {
        camera
            .sample_for_world(&Affine3A::from_translation(Vec3::new(x, 0.0, 5.0)))
            .unwrap()
    };
    let center = eye(0.0);
    let moved = eye(0.5);
    let mut view = ViewInstance::new();
    let mut extractor = OwnedViewExtractor::default();
    let frame = scene.publish_frame();
    let world = extractor.extract_world(&frame, &assets, WORLD).unwrap();

    local
        .begin_view(&frame, &mut view, &center, &assets, WORLD)
        .unwrap()
        .render();
    assert_eq!(
        sample(&local, 7).await,
        AT_ORIGIN,
        "ordinary first extraction"
    );
    local
        .begin_view(&frame, &mut view, &center, &assets, request(40))
        .unwrap()
        .render();
    assert_eq!(sample(&local, 40).await, AT_ORIGIN, "ordinary cache hit");
    local
        .begin_view(&world, &mut view, &center, &assets, request(41))
        .unwrap()
        .render();
    assert_eq!(sample(&local, 41).await, AT_ORIGIN, "explicit world");
    local
        .extract_view(&frame, &mut view, &center, &assets, request(42))
        .unwrap()
        .render();
    assert_eq!(sample(&local, 42).await, AT_ORIGIN, "detached view");
    let packet = extractor
        .capture(&frame, &center, &assets, request(43))
        .unwrap();
    local
        .begin_snapshot_view(&mut view, packet)
        .unwrap()
        .render();
    assert_eq!(sample(&local, 43).await, AT_ORIGIN, "cached packet");

    let submitted = view.submission_serial();
    let resources = local.resource_manager().unwrap().frame_index();
    drop(
        local
            .begin_view(&world, &mut view, &moved, &assets, request(44))
            .unwrap(),
    );
    assert_eq!(view.submission_serial(), submitted);
    assert_eq!(
        local.resource_manager().unwrap().frame_index(),
        resources + 1
    );
    local
        .begin_view(&world, &mut view, &moved, &assets, request(46))
        .unwrap()
        .render();
    assert_eq!(
        sample(&local, 46).await,
        AT_ORIGIN,
        "previous camera survived cancellation"
    );
    local
        .begin_view(&world, &mut view, &moved, &assets, request(47))
        .unwrap()
        .render();
    assert_eq!(
        sample(&local, 47).await,
        [true, true, true],
        "previous camera advanced on submit"
    );
    assert_eq!(view.submission_serial(), submitted + 2);

    #[cfg(not(target_arch = "wasm32"))]
    let worker_packet = extractor
        .capture(&frame, &center, &assets, request(48))
        .unwrap();
    drop(frame);
    let frame = scene.publish_frame();
    // Only delta has changed. Both time channels must respond independently.
    let paused = FrameTime {
        time: WORLD.time,
        delta_time: 0.0,
        frame_count: 50,
    };
    let next = extractor.extract_world(&frame, &assets, paused).unwrap();
    local
        .begin_view(&next, &mut view, &center, &assets, request(51))
        .unwrap()
        .render();
    assert_eq!(sample(&local, 51).await, [true, false, true]);
    drop(frame);
    let later = extractor
        .extract_world(&scene.publish_frame(), &assets, request(52))
        .unwrap();
    local
        .begin_view(&later, &mut view, &center, &assets, WORLD)
        .unwrap()
        .render();
    assert_eq!(sample(&local, 7).await, [false, false, false]);
    let resources = local.resource_manager().unwrap().frame_index();
    local
        .begin_snapshot_view(&mut ViewInstance::new(), world.view(&center))
        .unwrap()
        .render();
    assert_eq!(
        sample(&local, 7).await,
        AT_ORIGIN,
        "old world on a fresh receiving view"
    );
    assert_eq!(
        local.resource_manager().unwrap().frame_index(),
        resources + 1
    );

    #[cfg(not(target_arch = "wasm32"))]
    {
        use myth_render::{OwnedViewSnapshot, native_pipeline::NativeRenderWorker};
        let worker = NativeRenderWorker::spawn(
            || Ok((pollster::block_on(renderer()), ViewInstance::new())),
            |(renderer, view), (packet, tick): (OwnedViewSnapshot, u64)| {
                renderer.begin_snapshot_view(view, packet)?.render();
                Ok(pollster::block_on(sample(renderer, tick)))
            },
        )
        .unwrap();
        for (packet, tick, expected) in [
            (worker_packet, 48, AT_ORIGIN),
            (next.view(&center), 50, [true, false, false]),
            (later.view(&center), 52, [false, false, false]),
        ] {
            assert_eq!(
                worker.submit((packet, tick)).unwrap().wait().unwrap(),
                expected,
                "worker tick {tick}"
            );
        }
        worker.finish().unwrap();
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a native GPU adapter"]
fn publication_owns_shader_time_across_views_and_worker() {
    pollster::block_on(check_world_clock());
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen_test::wasm_bindgen_test]
async fn publication_owns_shader_time_across_views() {
    check_world_clock().await;
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
async fn same_scene_frame_keeps_each_publishers_assets() {
    let mut receiver = renderer().await;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let adapter = receiver.wgpu_ctx().unwrap().adapter_info().unwrap();
        eprintln!(
            "Publication replay on {} ({:?})",
            adapter.name, adapter.backend
        );
    }
    let assets = AssetServer::new();
    let texture_for = |rgba: [u8; 4]| {
        let image = assets.images.add(Image::new(
            1,
            1,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(rgba.to_vec()),
        ));
        Texture::new_2d(None, image)
    };
    let texture = assets.textures.add(texture_for([255, 255, 0, 255]));
    let tint = UnlitMaterial::new(Vec4::new(1.0, 0.0, 1.0, 1.0));
    tint.set_map(Some(texture));
    let material = assets.materials.add(tint);
    let mut scene = Scene::new();
    scene.spawn_box(2.0, 2.0, 0.2, material, &assets);
    let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
    camera.set_viewport_size(64.0, 64.0);
    camera.set_aa_mode(AntiAliasingMode::None);
    let eye = camera
        .sample_for_world(&Affine3A::from_translation(Vec3::Z * 5.0))
        .unwrap();
    let frame = scene.publish_frame();
    let tick = FrameTime::default();
    let mut producer_a = OwnedViewExtractor::default();
    let red = producer_a.extract_world(&frame, &assets, tick).unwrap();

    // Magenta × yellow is red. Change just the tint to cyan to produce green,
    // then replace just the yellow texture at the same handle to produce blue.
    assets
        .materials
        .get(material)
        .unwrap()
        .as_unlit()
        .unwrap()
        .set_color(Vec4::new(0.0, 1.0, 1.0, 1.0));
    let green = OwnedViewExtractor::default()
        .extract_world(&frame, &assets, tick)
        .unwrap();
    assets
        .textures
        .insert_ready(texture, texture_for([255, 0, 255, 255]));
    let blue = OwnedViewExtractor::default()
        .extract_world(&frame, &assets, tick)
        .unwrap();
    let cached_red = producer_a.extract_world(&frame, &assets, tick).unwrap();

    let mut view = ViewInstance::new();
    for (label, world, expected) in [
        ("A", &red, [255, 0, 0]),
        ("B", &green, [0, 255, 0]),
        ("A cache hit", &cached_red, [255, 0, 0]),
        ("C", &blue, [0, 0, 255]),
        ("B replay", &green, [0, 255, 0]),
        ("original A replay", &red, [255, 0, 0]),
    ] {
        assert_eq!(world.frame_id(), frame.id());
        let output = receiver
            .begin_view(world, &mut view, &eye, &assets, tick)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(output.scene_frame, frame.id());
        assert_eq!(
            center_rgb(&receiver, tick.frame_count).await,
            expected,
            "{label}"
        );
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
#[ignore = "requires a native GPU adapter"]
fn same_scene_frame_keeps_each_publishers_assets_native() {
    pollster::block_on(same_scene_frame_keeps_each_publishers_assets());
}
