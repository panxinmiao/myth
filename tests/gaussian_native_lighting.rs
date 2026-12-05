//! Deterministic native Gaussian lighting integration coverage.
//!
//! Fixtures include procedural fully-resident MythPackedV1 pages built in
//! memory, the checked-in MGS conformance stream, and a loose Streamed SOG
//! assembled from the checked-in PlayCanvas SOG oracle. These tests deliberately
//! exercise public scene/renderer contracts and framebuffer readback rather
//! than private Gaussian pass helpers.

#![cfg(all(
    not(target_arch = "wasm32"),
    feature = "3dgs",
    feature = "rdg_bench_support"
))]

use std::sync::{Arc, Mutex};

#[cfg(feature = "3dgs-sog")]
use std::io::Read;
#[cfg(feature = "3dgs-sog")]
use std::path::{Path, PathBuf};
#[cfg(feature = "3dgs-sog")]
use std::sync::atomic::{AtomicU64, Ordering};

use half::f16;
use myth::prelude::*;
use myth::renderer::core::gpu::Tracked;
use myth::renderer::graph::RdgAttemptOutcome;
use myth::renderer::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, HookStage, PassNode, TextureNodeId,
};
use myth::resources::{
    ColorSpace, GaussianAsset, GaussianAssetSettings, GaussianColorSpace, GaussianPackedV1Page,
    GaussianPackedV1Splat, GaussianPage, GaussianPageEncoding, GaussianPageId, GaussianShTable,
    GaussianSourceBasis, Image, ImageDimension, PixelFormat, Texture,
};

const WIDTH: u32 = 128;
const HEIGHT: u32 = 128;
const WARMUP_FRAMES: usize = 3;
const SH_C0: f32 = 0.282_094_8;
const GRID_HALF_WIDTH: i32 = 22;
const GRID_SPACING: f32 = 0.07;
const BASE_COLOR: Vec3 = Vec3::new(0.24, 0.32, 0.42);

fn srgb_oetf_component(linear: f32) -> f32 {
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055 * linear.powf(1.0 / 2.4) - 0.055
    }
}

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(feature = "3dgs-sog")]
static NEXT_STREAMED_SOG_FIXTURE: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "3dgs-sog")]
struct CheckedInStreamedSogFixture {
    root: PathBuf,
}

#[cfg(feature = "3dgs-sog")]
impl CheckedInStreamedSogFixture {
    fn new() -> Self {
        const EXPECTED_FILES: [&str; 6] = [
            "means_l.webp",
            "means_u.webp",
            "quats.webp",
            "scales.webp",
            "sh0.webp",
            "meta.json",
        ];
        const MAX_ENTRY_BYTES: u64 = 1 << 20;

        let serial = NEXT_STREAMED_SOG_FIXTURE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "myth-native-lighting-ssog-{}-{serial}",
            std::process::id()
        ));
        assert!(
            !root.exists(),
            "Streamed SOG integration fixture path unexpectedly exists: {}",
            root.display()
        );
        for tier in ["fine", "coarse"] {
            std::fs::create_dir_all(root.join("chunks").join(tier))
                .expect("Streamed SOG fixture directories must be creatable");
        }

        // Keep the same structural oracle as myth_assets within this package.
        let archive_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/sog-v2/playcanvas_3_1_4_minimal.sog");
        let archive_file = std::fs::File::open(&archive_path)
            .unwrap_or_else(|error| panic!("failed to open {}: {error}", archive_path.display()));
        let mut archive = zip::ZipArchive::new(archive_file)
            .expect("checked-in minimal SOG must remain a valid ZIP archive");
        let mut extracted = std::collections::BTreeSet::new();
        for index in 0..archive.len() {
            let mut entry = archive
                .by_index(index)
                .expect("checked-in minimal SOG entry must be readable");
            let relative = entry.enclosed_name().unwrap_or_else(|| {
                panic!(
                    "checked-in minimal SOG contains an unsafe path: {}",
                    entry.name()
                )
            });
            assert_eq!(
                relative.components().count(),
                1,
                "checked-in minimal SOG entry escaped its flat archive contract: {}",
                relative.display()
            );
            let name = relative
                .to_str()
                .expect("checked-in minimal SOG filename must be UTF-8");
            assert!(
                EXPECTED_FILES.contains(&name),
                "unexpected checked-in minimal SOG entry: {name}"
            );
            assert!(
                extracted.insert(name.to_owned()),
                "duplicate checked-in minimal SOG entry: {name}"
            );
            assert!(!entry.is_dir(), "minimal SOG fixture entries must be files");
            assert!(
                entry.size() <= MAX_ENTRY_BYTES,
                "minimal SOG fixture entry is unexpectedly large: {name}"
            );
            let mut bytes = Vec::with_capacity(entry.size() as usize);
            entry
                .read_to_end(&mut bytes)
                .expect("minimal SOG fixture entry must decompress");
            for tier in ["fine", "coarse"] {
                std::fs::write(root.join("chunks").join(tier).join(name), &bytes)
                    .expect("minimal SOG fixture entry must be writable");
            }
        }
        assert_eq!(
            extracted,
            EXPECTED_FILES.into_iter().map(str::to_owned).collect(),
            "checked-in minimal SOG archive membership changed"
        );

        // The same immutable PlayCanvas payload backs both tiers. Coarse is
        // the startup closure; Adaptive shadow selection explicitly demands
        // fine so this fixture exposes a deterministic asynchronous target.
        let manifest = r#"{
            "version": 1,
            "asset": { "generator": "myth-native-lighting-integration" },
            "count": 32,
            "counts": [16, 16],
            "lodLevels": 2,
            "filenames": [
                "chunks/fine/meta.json",
                "chunks/coarse/meta.json"
            ],
            "tree": {
                "bound": { "min": [-1, 0, -2], "max": [2, 0, 1] },
                "lods": {
                    "0": { "file": 0, "offset": 0, "count": 16 },
                    "1": { "file": 1, "offset": 0, "count": 16 }
                }
            }
        }"#;
        std::fs::write(root.join("lod-meta.json"), manifest)
            .expect("Streamed SOG integration manifest must be writable");
        Self { root }
    }

    fn manifest_path(&self) -> PathBuf {
        self.root.join("lod-meta.json")
    }
}

#[cfg(feature = "3dgs-sog")]
impl Drop for CheckedInStreamedSogFixture {
    fn drop(&mut self) {
        let expected_parent = std::env::temp_dir();
        let safe_name = self
            .root
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with("myth-native-lighting-ssog-"));
        if self.root.parent() == Some(expected_parent.as_path()) && safe_name {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
}

#[derive(Debug)]
struct Capture {
    pixels: Vec<u8>,
    pass_names: Vec<&'static str>,
    shadow_cache_view_count: u32,
    shadow_cache_hit_views: u32,
    shadow_cache_projected_views: u32,
}

#[derive(Debug)]
struct HdrCapture {
    pixels: Vec<[f32; 4]>,
    pass_names: Vec<&'static str>,
}

struct HdrReadbackTarget {
    buffer: Tracked<wgpu::Buffer>,
    buffer_size: u64,
    padded_bytes_per_row: u32,
}

struct HdrReadbackPass {
    source: TextureNodeId,
    target: BufferNodeId,
    padded_bytes_per_row: u32,
}

impl PassNode<'_> for HdrReadbackPass {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let source = ctx.get_texture(self.source);
        assert_eq!(source.format(), wgpu::TextureFormat::Rgba16Float);
        assert_eq!((source.width(), source.height()), (WIDTH, HEIGHT));
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: source,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: ctx.get_buffer(self.target),
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(self.padded_bytes_per_row),
                    rows_per_image: Some(HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: WIDTH,
                height: HEIGHT,
                depth_or_array_layers: 1,
            },
        );
    }
}

impl HdrReadbackTarget {
    fn new(device: &wgpu::Device) -> Self {
        const BYTES_PER_PIXEL: u32 = 8;
        let unpadded_bytes_per_row = WIDTH
            .checked_mul(BYTES_PER_PIXEL)
            .expect("HDR probe row byte size overflowed u32");
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row.div_ceil(alignment) * alignment;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(HEIGHT))
            .expect("HDR probe buffer size overflowed u64");
        assert!(buffer_size <= device.limits().max_buffer_size);
        Self {
            buffer: Tracked::new(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Gaussian Native Pre-Tone HDR Readback"),
                size: buffer_size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })),
            buffer_size,
            padded_bytes_per_row,
        }
    }

    fn read(&self, device: &wgpu::Device) -> Vec<[f32; 4]> {
        const BYTES_PER_PIXEL: usize = 8;
        let slice = self.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            sender.send(result).ok();
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("pre-tone HDR readback GPU poll failed");
        receiver
            .recv()
            .expect("pre-tone HDR readback callback vanished")
            .expect("pre-tone HDR buffer mapping failed");

        let mapped = slice.get_mapped_range();
        let unpadded_bytes_per_row = WIDTH as usize * BYTES_PER_PIXEL;
        let mut pixels = Vec::with_capacity((WIDTH * HEIGHT) as usize);
        for row in 0..HEIGHT as usize {
            let start = row * self.padded_bytes_per_row as usize;
            let end = start + unpadded_bytes_per_row;
            for pixel in mapped[start..end].chunks_exact(BYTES_PER_PIXEL) {
                pixels.push([
                    f16::from_bits(u16::from_le_bytes([pixel[0], pixel[1]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([pixel[2], pixel[3]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([pixel[4], pixel[5]])).to_f32(),
                    f16::from_bits(u16::from_le_bytes([pixel[6], pixel[7]])).to_f32(),
                ]);
            }
        }
        drop(mapped);
        self.buffer.unmap();
        assert_eq!(pixels.len(), (WIDTH * HEIGHT) as usize);
        pixels
    }
}

#[derive(Debug, Clone, Copy)]
struct DeltaStats {
    mae: f64,
    changed_pixels: usize,
    max_channel_delta: u8,
}

#[derive(Debug, Clone, Copy)]
struct DirectFixture {
    gaussian: NodeHandle,
    directional: NodeHandle,
    point: NodeHandle,
    spot: NodeHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpectedShadowPass {
    None,
    D2,
    Cube,
}

fn pack_f16_pair(low: f32, high: f32) -> u32 {
    u32::from(f16::from_f32(low).to_bits()) | (u32::from(f16::from_f32(high).to_bits()) << 16)
}

fn sh0_record(color: Vec3) -> [u32; 2] {
    let coefficient = (color - Vec3::splat(0.5)) / SH_C0;
    [
        pack_f16_pair(coefficient.x, coefficient.y),
        pack_f16_pair(coefficient.z, 0.0),
    ]
}

fn deterministic_hdr_cube(size: u32) -> Image {
    // Cube layers follow +X, -X, +Y, -Y, +Z, -Z. Distinct HDR face colors
    // make a Y rotation observable without relying on a file decoder or I/O.
    let face_colors = [
        [7.0, 0.04, 0.02, 1.0],
        [0.03, 5.5, 0.06, 1.0],
        [2.0, 2.0, 2.0, 1.0],
        [0.02, 0.02, 0.02, 1.0],
        [0.04, 0.12, 5.0, 1.0],
        [4.5, 2.2, 0.04, 1.0],
    ];
    let mut data = Vec::with_capacity((size * size * 6 * 8) as usize);
    for color in face_colors {
        for _ in 0..size * size {
            for channel in color {
                data.extend_from_slice(&f16::from_f32(channel).to_bits().to_le_bytes());
            }
        }
    }
    Image::new(
        size,
        size,
        6,
        ImageDimension::D2,
        PixelFormat::Rgba16Float,
        Some(data),
    )
}

fn planar_gaussian_asset_with_appearance(
    source_color: Vec3,
    color_space: GaussianColorSpace,
) -> GaussianAsset {
    let side = (GRID_HALF_WIDTH * 2 + 1) as usize;
    let mut splats = Vec::with_capacity(side * side);
    for y in -GRID_HALF_WIDTH..=GRID_HALF_WIDTH {
        for x in -GRID_HALF_WIDTH..=GRID_HALF_WIDTH {
            let position = [x as f32 * GRID_SPACING, y as f32 * GRID_SPACING, 0.0];
            splats.push(
                GaussianPackedV1Splat::try_from_components(
                    position,
                    [1.0, 0.0, 0.0, 0.0],
                    [GRID_SPACING * 0.78, GRID_SPACING * 0.78, 0.006],
                    0.96,
                )
                .expect("procedural Gaussian splat must be valid"),
            );
        }
    }

    let sh_table = Arc::new(
        GaussianShTable::new(0, sh0_record(source_color).to_vec())
            .expect("single SH0 record must be valid"),
    );
    let sh_indices = vec![0; splats.len()];
    let packed = GaussianPackedV1Page::new(splats, sh_table, Some(sh_indices))
        .expect("fully-resident packed page must be valid");
    let half_extent = GRID_HALF_WIDTH as f32 * GRID_SPACING;
    let page = GaussianPage::new(
        GaussianPageId::new(0),
        0,
        Vec3::new(-half_extent, -half_extent, -0.01),
        Vec3::new(half_extent, half_extent, 0.01),
        0,
        GaussianPageEncoding::MythPackedV1(packed),
    )
    .expect("fully-resident Gaussian page must be valid");
    GaussianAsset::new(
        vec![page],
        GaussianSourceBasis::IDENTITY,
        GaussianAssetSettings {
            mip_splatting: true,
            kernel_size: 0.3,
            color_space,
        },
    )
    .expect("procedural Gaussian asset must be valid")
}

fn planar_gaussian_asset() -> GaussianAsset {
    planar_gaussian_asset_with_appearance(BASE_COLOR, GaussianColorSpace::LinRec709Display)
}

fn new_headless_engine() -> Engine {
    let mut engine = Engine::new(
        RendererInitConfig::default(),
        RendererSettings {
            path: RenderPath::HighFidelity,
            vsync: false,
            clustered_shading: ClusteredShadingMode::ForceOff,
            ..RendererSettings::default()
        },
    );
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))
        .expect("native Gaussian headless renderer must initialize");
    engine
}

fn add_camera(scene: &mut Scene) {
    let mut camera = Camera::new_perspective(44.0, WIDTH as f32 / HEIGHT as f32, 0.1);
    camera.set_aa_mode(AntiAliasingMode::None);
    let camera = scene.add_camera(camera);
    scene
        .edit_node(camera)
        .set_position(0.0, 0.0, 4.5)
        .look_at(Vec3::ZERO);
    scene.active_camera = Some(camera);
}

fn configure_common_scene(scene: &mut Scene) {
    scene
        .background
        .set_mode(BackgroundMode::color(0.0, 0.0, 0.0));
    scene.environment.set_intensity(0.0);
    scene.environment.set_ambient_light(Vec3::ZERO);
    scene.tone_mapping.set_exposure(1.0);
    add_camera(scene);
}

fn native_settings(
    baked_strength: f32,
    direct_strength: f32,
    receive_shadows: bool,
) -> GaussianNativeSurfaceSettings {
    let mut settings = GaussianNativeSurfaceSettings::max_density_plane();
    settings
        .set_alpha_cutoff(0.2)
        .expect("fixture alpha cutoff is valid");
    let material = settings.material_mut();
    material
        .set_roughness(0.72)
        .expect("fixture roughness is valid");
    material
        .set_metalness(0.0)
        .expect("fixture metalness is valid");
    material
        .set_baked_radiance_strength(baked_strength)
        .expect("fixture baked strength is valid");
    material
        .set_direct_strength(direct_strength)
        .expect("fixture direct strength is valid");
    material
        .set_ibl_strength(0.0)
        .expect("fixture IBL strength is valid");
    material
        .set_ambient_strength(0.0)
        .expect("fixture ambient strength is valid");
    material.set_receive_shadows(receive_shadows);
    settings
}

fn capture(engine: &mut Engine, label: &str) -> Capture {
    for frame in 0..=WARMUP_FRAMES {
        engine.update(1.0 / 60.0);
        assert!(
            engine.render_active_scene(),
            "{label}: frame {frame} was not rendered"
        );
    }
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .unwrap_or_else(|| panic!("{label}: RDG diagnostics missing"));
    assert_eq!(
        diagnostics.outcome(),
        RdgAttemptOutcome::Submitted,
        "{label}"
    );
    assert!(
        diagnostics.queue_submitted(),
        "{label}: queue not submitted"
    );

    let pixels = engine
        .readback_pixels()
        .unwrap_or_else(|error| panic!("{label}: readback failed: {error}"));
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize, "{label}");
    let visible_pixels = pixels
        .chunks_exact(4)
        .filter(|pixel| pixel[0].max(pixel[1]).max(pixel[2]) >= 4)
        .count();
    assert!(
        visible_pixels >= 256,
        "{label}: Gaussian fixture is not visibly resident ({visible_pixels} pixels)"
    );
    let pass_names = engine
        .renderer
        .latest_rdg_execution_pass_names()
        .unwrap_or_else(|| panic!("{label}: RDG execution queue names missing"));
    let shadow_cache = engine
        .renderer
        .gaussian_shadow_projection_cache_stats()
        .unwrap_or_else(|| panic!("{label}: Gaussian shadow cache telemetry missing"));
    eprintln!("{label}: live_passes={pass_names:?}");
    Capture {
        pixels,
        pass_names,
        shadow_cache_view_count: shadow_cache.view_count,
        shadow_cache_hit_views: shadow_cache.hit_views,
        shadow_cache_projected_views: shadow_cache.projected_views,
    }
}

fn capture_one_frame(engine: &mut Engine, label: &str) -> Capture {
    engine.update(1.0 / 60.0);
    assert!(
        engine.render_active_scene(),
        "{label}: frame was not rendered"
    );
    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .unwrap_or_else(|| panic!("{label}: RDG diagnostics missing"));
    assert_eq!(
        diagnostics.outcome(),
        RdgAttemptOutcome::Submitted,
        "{label}"
    );
    assert!(
        diagnostics.queue_submitted(),
        "{label}: queue not submitted"
    );
    let pixels = engine
        .readback_pixels()
        .unwrap_or_else(|error| panic!("{label}: readback failed: {error}"));
    assert_eq!(pixels.len(), (WIDTH * HEIGHT * 4) as usize, "{label}");
    let pass_names = engine
        .renderer
        .latest_rdg_execution_pass_names()
        .unwrap_or_else(|| panic!("{label}: RDG execution queue names missing"));
    let shadow_cache = engine
        .renderer
        .gaussian_shadow_projection_cache_stats()
        .unwrap_or_else(|| panic!("{label}: Gaussian shadow cache telemetry missing"));
    eprintln!("{label}: live_passes={pass_names:?}");
    Capture {
        pixels,
        pass_names,
        shadow_cache_view_count: shadow_cache.view_count,
        shadow_cache_hit_views: shadow_cache.hit_views,
        shadow_cache_projected_views: shadow_cache.projected_views,
    }
}

fn capture_pre_tone_hdr(engine: &mut Engine, label: &str) -> HdrCapture {
    for frame in 0..WARMUP_FRAMES {
        engine.update(1.0 / 60.0);
        assert!(
            engine.render_active_scene(),
            "{label}: HDR warmup frame {frame} was not rendered"
        );
    }
    engine.update(1.0 / 60.0);

    let target = HdrReadbackTarget::new(
        engine
            .renderer
            .device()
            .expect("pre-tone HDR renderer is not initialized"),
    );
    let pass_target = &target;
    engine
        .compose_frame()
        .unwrap_or_else(|| panic!("{label}: active scene has no renderable camera"))
        .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
            let source = blackboard
                .scene_color
                .expect("HighFidelity native Gaussian capture requires scene HDR");
            let desc = graph.texture_desc(source);
            assert_eq!(desc.format, wgpu::TextureFormat::Rgba16Float);
            assert!(desc.usage.contains(wgpu::TextureUsages::COPY_SRC));
            graph.add_pass("GS_PreTone_HDR_Probe", |builder| {
                builder.read_texture(source);
                builder.mark_side_effect();
                let target = builder.write_external_buffer(
                    "GS_PreTone_HDR_Readback_Buffer",
                    BufferDesc::new(
                        pass_target.buffer_size,
                        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    ),
                    &pass_target.buffer,
                );
                (
                    HdrReadbackPass {
                        source,
                        target,
                        padded_bytes_per_row: pass_target.padded_bytes_per_row,
                    },
                    (),
                )
            });
            blackboard
        })
        .render();

    let diagnostics = engine
        .renderer
        .latest_rdg_diagnostics()
        .unwrap_or_else(|| panic!("{label}: RDG diagnostics missing"));
    assert_eq!(
        diagnostics.outcome(),
        RdgAttemptOutcome::Submitted,
        "{label}"
    );
    assert!(
        diagnostics.queue_submitted(),
        "{label}: queue not submitted"
    );
    let pass_names = engine
        .renderer
        .latest_rdg_execution_pass_names()
        .unwrap_or_else(|| panic!("{label}: RDG execution queue names missing"));
    let pixels = target.read(
        engine
            .renderer
            .device()
            .expect("pre-tone HDR renderer disappeared after submission"),
    );
    assert!(
        pixels.iter().flatten().all(|channel| channel.is_finite()),
        "{label}: non-finite pre-tone HDR output"
    );
    let visible_pixels = pixels
        .iter()
        .filter(|pixel| pixel[0].max(pixel[1]).max(pixel[2]) > 0.01)
        .count();
    assert!(
        visible_pixels >= 256,
        "{label}: pre-tone Gaussian fixture is not visibly resident ({visible_pixels} pixels)"
    );
    let max_rgb = pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .fold(0.0_f32, f32::max);
    eprintln!("{label}: pre-tone max_rgb={max_rgb:.6}, live_passes={pass_names:?}");
    HdrCapture { pixels, pass_names }
}

fn assert_pre_tone_probe_order(capture: &HdrCapture, label: &str, native: bool) {
    let position = |name: &str| {
        capture
            .pass_names
            .iter()
            .position(|candidate| *candidate == name)
            .unwrap_or_else(|| panic!("{label}: missing {name}: {:?}", capture.pass_names))
    };
    let composite = position("GS_Composite");
    let probe = position("GS_PreTone_HDR_Probe");
    let tone_map = position("ToneMap_Pass");
    assert!(composite < probe && probe < tone_map, "{label}");
    assert_eq!(
        capture.pass_names.contains(&"GS_NativeDeferred"),
        native,
        "{label}: {:?}",
        capture.pass_names
    );
    if native {
        assert!(position("GS_NativeDeferred") < composite, "{label}");
    }
}

fn hdr_rgb_delta(left: &HdrCapture, right: &HdrCapture, label: &str) -> (f64, f32, usize) {
    assert_eq!(left.pixels.len(), right.pixels.len());
    let mut total = 0.0_f64;
    let mut max_delta = 0.0_f32;
    let mut channels = 0_u64;
    let mut visible_pixels = 0_usize;
    for (lhs, rhs) in left.pixels.iter().zip(&right.pixels) {
        let visible = lhs[0..3]
            .iter()
            .chain(&rhs[0..3])
            .copied()
            .fold(0.0_f32, f32::max)
            > 0.01;
        if !visible {
            continue;
        }
        visible_pixels += 1;
        for channel in 0..3 {
            let delta = (lhs[channel] - rhs[channel]).abs();
            total += f64::from(delta);
            max_delta = max_delta.max(delta);
            channels += 1;
        }
    }
    assert!(channels > 0, "{label}: no visible HDR channels");
    let mean = total / channels as f64;
    eprintln!(
        "{label}: HDR mean_abs={mean:.8}, max_abs={max_delta:.8}, visible_pixels={visible_pixels}"
    );
    (mean, max_delta, visible_pixels)
}

fn assert_pass_contract(capture: &Capture, label: &str, native: bool, shadow: ExpectedShadowPass) {
    let has = |name| capture.pass_names.contains(&name);
    assert_eq!(
        has("GS_NativeDeferred"),
        native,
        "{label}: {:#?}",
        capture.pass_names
    );
    assert_eq!(
        has("Shadow_2D_Pass"),
        shadow == ExpectedShadowPass::D2,
        "{label}: {:#?}",
        capture.pass_names
    );
    assert_eq!(
        has("Shadow_Cube_Pass"),
        shadow == ExpectedShadowPass::Cube,
        "{label}: {:#?}",
        capture.pass_names
    );
}

fn delta_stats(left: &[u8], right: &[u8]) -> DeltaStats {
    assert_eq!(left.len(), right.len());
    let mut total = 0_u64;
    let mut channel_count = 0_u64;
    let mut changed_pixels = 0_usize;
    let mut max_channel_delta = 0_u8;
    for (lhs, rhs) in left.chunks_exact(4).zip(right.chunks_exact(4)) {
        let deltas = [
            lhs[0].abs_diff(rhs[0]),
            lhs[1].abs_diff(rhs[1]),
            lhs[2].abs_diff(rhs[2]),
        ];
        total += deltas.iter().map(|delta| u64::from(*delta)).sum::<u64>();
        channel_count += 3;
        max_channel_delta = max_channel_delta.max(*deltas.iter().max().unwrap());
        changed_pixels += usize::from(deltas.iter().any(|delta| *delta >= 2));
    }
    DeltaStats {
        mae: total as f64 / channel_count as f64,
        changed_pixels,
        max_channel_delta,
    }
}

fn assert_finite_nonzero_delta(
    baseline: &[u8],
    changed: &[u8],
    label: &str,
    minimum_changed_pixels: usize,
) -> DeltaStats {
    let stats = delta_stats(baseline, changed);
    eprintln!(
        "{label}: MAE={:.6}, changed_pixels={}, max_channel_delta={}",
        stats.mae, stats.changed_pixels, stats.max_channel_delta
    );
    assert!(stats.mae.is_finite(), "{label}: non-finite MAE");
    assert!(stats.mae > 0.005, "{label}: pixel MAE was zero/noise-level");
    assert!(
        stats.changed_pixels >= minimum_changed_pixels,
        "{label}: only {} robustly changed pixels",
        stats.changed_pixels
    );
    assert!(
        stats.max_channel_delta >= 2,
        "{label}: no robust channel delta"
    );
    stats
}

fn assert_finite_nonblack_capture(capture: &Capture, label: &str) -> f64 {
    let rgb_sum = capture
        .pixels
        .chunks_exact(4)
        .map(|pixel| u64::from(pixel[0]) + u64::from(pixel[1]) + u64::from(pixel[2]))
        .sum::<u64>();
    let mean_rgb = rgb_sum as f64 / (f64::from(WIDTH) * f64::from(HEIGHT) * 3.0);
    eprintln!("{label}: mean_rgb={mean_rgb:.6}");
    assert!(mean_rgb.is_finite(), "{label}: non-finite mean RGB");
    assert!(mean_rgb > 0.05, "{label}: capture is effectively black");
    mean_rgb
}

fn create_direct_fixture(engine: &mut Engine) -> DirectFixture {
    create_direct_fixture_with_asset(engine, planar_gaussian_asset())
}

fn create_direct_fixture_with_asset(engine: &mut Engine, asset: GaussianAsset) -> DirectFixture {
    let asset = engine.assets.gaussian_assets.add(asset);
    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    let gaussian = scene.add_gaussian_asset("native-lighting-plane", asset);

    let directional = scene.add_light(Light::new_directional(Vec3::new(1.0, 0.78, 0.58), 0.0));
    scene
        .edit_node(directional)
        .set_position(3.0, 4.0, 5.0)
        .look_at(Vec3::ZERO);

    let point = scene.add_light(Light::new_point(Vec3::new(0.52, 0.72, 1.0), 0.0, 9.0));
    scene.edit_node(point).set_position(1.1, 0.8, 2.6);

    let spot = scene.add_light(Light::new_spot(
        Vec3::new(1.0, 0.42, 0.25),
        0.0,
        10.0,
        0.24,
        0.68,
    ));
    scene
        .edit_node(spot)
        .set_position(-1.6, 1.8, 3.0)
        .look_at(Vec3::ZERO);

    DirectFixture {
        gaussian,
        directional,
        point,
        spot,
    }
}

fn set_light_intensities(engine: &mut Engine, fixture: DirectFixture, values: [f32; 3]) {
    let scene = engine
        .scene_manager
        .active_scene_mut()
        .expect("direct fixture scene missing");
    for (handle, intensity) in [
        (fixture.directional, values[0]),
        (fixture.point, values[1]),
        (fixture.spot, values[2]),
    ] {
        scene
            .light_mut(handle)
            .expect("direct fixture light missing")
            .intensity = intensity;
    }
}

#[test]
fn radiance_native_unlit_and_each_direct_light_produce_deterministic_pixels() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let fixture = create_direct_fixture(&mut engine);

    let radiance = capture(&mut engine, "radiance-field compatibility");
    assert_pass_contract(
        &radiance,
        "radiance-field compatibility",
        false,
        ExpectedShadowPass::None,
    );

    let unlit_settings = native_settings(1.0, 0.0, false);
    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(fixture.gaussian, unlit_settings)
    );
    let native_unlit = capture(&mut engine, "native unlit");
    assert_pass_contract(
        &native_unlit,
        "native unlit",
        true,
        ExpectedShadowPass::None,
    );
    let compatibility = delta_stats(&radiance.pixels, &native_unlit.pixels);
    eprintln!(
        "radiance/native-unlit compatibility: MAE={:.6}, changed_pixels={}, max_channel_delta={}",
        compatibility.mae, compatibility.changed_pixels, compatibility.max_channel_delta
    );
    assert!(compatibility.mae.is_finite());
    assert!(
        compatibility.mae <= 3.0,
        "native unlit no longer preserves trained radiance: {compatibility:?}"
    );

    let direct_settings = native_settings(0.30, 2.4, false);
    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(fixture.gaussian, direct_settings)
    );
    set_light_intensities(&mut engine, fixture, [0.0, 0.0, 0.0]);
    let direct_baseline = capture(&mut engine, "native direct baseline");
    assert_pass_contract(
        &direct_baseline,
        "native direct baseline",
        true,
        ExpectedShadowPass::None,
    );

    for (label, intensities) in [
        ("directional direct", [2.4, 0.0, 0.0]),
        ("point direct", [0.0, 12.0, 0.0]),
        ("spot direct", [0.0, 0.0, 22.0]),
    ] {
        set_light_intensities(&mut engine, fixture, intensities);
        let lit = capture(&mut engine, label);
        assert_pass_contract(&lit, label, true, ExpectedShadowPass::None);
        assert_finite_nonzero_delta(&direct_baseline.pixels, &lit.pixels, label, 64);
    }
}

#[test]
fn pre_tone_hdr_reference_resolve_is_exactly_once_and_preserves_headroom() {
    const COMBINED_ENVIRONMENT_INTENSITY: f32 = 0.85;
    const COMBINED_AMBIENT_COLOR: Vec3 = Vec3::new(0.16, 0.11, 0.07);
    const COMBINED_IBL_STRENGTH: f32 = 0.7;
    const COMBINED_AMBIENT_STRENGTH: f32 = 1.15;

    fn assert_light_inputs_bit_equivalent(left: &Light, right: &Light) {
        assert_eq!(left.flags, right.flags);
        for (left, right) in left
            .color
            .to_array()
            .into_iter()
            .zip(right.color.to_array())
        {
            assert_eq!(left.to_bits(), right.to_bits());
        }
        assert_eq!(left.intensity.to_bits(), right.intensity.to_bits());
        assert_eq!(left.cast_shadows, right.cast_shadows);
        match (&left.kind, &right.kind) {
            (LightKind::Directional(_), LightKind::Directional(_)) => {}
            (LightKind::Point(left), LightKind::Point(right)) => {
                assert_eq!(left.range.to_bits(), right.range.to_bits());
            }
            (LightKind::Spot(left), LightKind::Spot(right)) => {
                for (left, right) in [
                    (left.range, right.range),
                    (left.inner_cone, right.inner_cone),
                    (left.outer_cone, right.outer_cone),
                ] {
                    assert_eq!(left.to_bits(), right.to_bits());
                }
            }
            _ => panic!("paired HDR fixtures changed the light kind"),
        }
        match (&left.shadow, &right.shadow) {
            (Some(left), Some(right)) => {
                for (left, right) in [
                    (left.bias, right.bias),
                    (left.normal_bias, right.normal_bias),
                    (left.cascade_split_lambda, right.cascade_split_lambda),
                    (left.max_shadow_distance, right.max_shadow_distance),
                ] {
                    assert_eq!(left.to_bits(), right.to_bits());
                }
                assert_eq!(left.map_size, right.map_size);
                assert_eq!(left.cascade_count, right.cascade_count);
            }
            (None, None) => {}
            _ => panic!("paired HDR fixtures changed the shadow configuration"),
        }
    }

    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let encoded_color = BASE_COLOR.map(srgb_oetf_component);
    let mut reference_engine = new_headless_engine();
    assert_eq!(
        reference_engine
            .renderer
            .settings()
            .gaussian_compositing_domain,
        GaussianCompositingDomain::ReferenceEncoded
    );
    let reference_fixture = create_direct_fixture_with_asset(
        &mut reference_engine,
        planar_gaussian_asset_with_appearance(encoded_color, GaussianColorSpace::SrgbRec709Display),
    );

    let mut linear_engine = new_headless_engine();
    let mut linear_renderer_settings = linear_engine.renderer.settings().clone();
    linear_renderer_settings.gaussian_compositing_domain = GaussianCompositingDomain::LinearLight;
    linear_engine
        .renderer
        .update_settings(linear_renderer_settings);
    let mut normalized_reference_renderer_settings = reference_engine.renderer.settings().clone();
    normalized_reference_renderer_settings.gaussian_compositing_domain =
        GaussianCompositingDomain::LinearLight;
    assert_eq!(
        normalized_reference_renderer_settings,
        *linear_engine.renderer.settings(),
        "paired HDR renderer inputs differ by more than the compositing domain"
    );
    let linear_fixture = create_direct_fixture_with_asset(
        &mut linear_engine,
        planar_gaussian_asset_with_appearance(BASE_COLOR, GaussianColorSpace::LinRec709Display),
    );

    let reference_radiance =
        capture_pre_tone_hdr(&mut reference_engine, "pre-tone reference radiance");
    assert_pre_tone_probe_order(&reference_radiance, "pre-tone reference radiance", false);
    let linear_radiance = capture_pre_tone_hdr(&mut linear_engine, "pre-tone linear radiance");
    assert_pre_tone_probe_order(&linear_radiance, "pre-tone linear radiance", false);

    assert!(
        reference_engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(
                reference_fixture.gaussian,
                native_settings(1.0, 0.0, false),
            )
    );
    assert!(
        linear_engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(
                linear_fixture.gaussian,
                native_settings(1.0, 0.0, false),
            )
    );
    let reference_unlit =
        capture_pre_tone_hdr(&mut reference_engine, "pre-tone reference native unlit");
    assert_pre_tone_probe_order(&reference_unlit, "pre-tone reference native unlit", true);
    let linear_unlit = capture_pre_tone_hdr(&mut linear_engine, "pre-tone linear native unlit");
    assert_pre_tone_probe_order(&linear_unlit, "pre-tone linear native unlit", true);
    let (reference_mean, reference_max, visible_pixels) = hdr_rgb_delta(
        &reference_radiance,
        &reference_unlit,
        "pre-tone reference radiance/native-unlit compatibility",
    );
    assert!(visible_pixels >= 256);
    assert!(
        reference_mean <= 0.002 && reference_max <= 0.02,
        "ReferenceEncoded was not resolved exactly once before linear composition: mean={reference_mean}, max={reference_max}"
    );
    let (linear_mean, linear_max, _) = hdr_rgb_delta(
        &linear_radiance,
        &linear_unlit,
        "pre-tone linear radiance/native-unlit compatibility",
    );
    assert!(linear_mean <= 0.002 && linear_max <= 0.02);
    let (unlit_domain_mean, unlit_domain_max, _) = hdr_rgb_delta(
        &reference_unlit,
        &linear_unlit,
        "pre-tone paired reference/linear native-unlit migration",
    );
    assert!(
        unlit_domain_mean <= 0.003 && unlit_domain_max <= 0.03,
        "paired source encodings did not migrate to one scene-linear result: mean={unlit_domain_mean}, max={unlit_domain_max}"
    );

    let reference_cube = deterministic_hdr_cube(16);
    let linear_cube = deterministic_hdr_cube(16);
    assert_eq!(reference_cube.width, linear_cube.width);
    assert_eq!(reference_cube.height, linear_cube.height);
    assert_eq!(reference_cube.depth, linear_cube.depth);
    assert_eq!(reference_cube.dimension, linear_cube.dimension);
    assert_eq!(reference_cube.format, linear_cube.format);
    assert!(
        reference_cube
            .with_data(|reference_bytes| {
                linear_cube.with_data(|linear_bytes| reference_bytes == linear_bytes)
            })
            .flatten()
            .expect("paired HDR cubes must retain their deterministic in-memory pixels"),
        "paired HDR cube pixels are not bit-equivalent"
    );
    let reference_cube_image = reference_engine.assets.images.add(reference_cube);
    let linear_cube_image = linear_engine.assets.images.add(linear_cube);
    let mut reference_cube_texture =
        Texture::new_cube(Some("paired-pre-tone-combined-ibl"), reference_cube_image);
    reference_cube_texture.color_space = ColorSpace::Linear;
    let mut linear_cube_texture =
        Texture::new_cube(Some("paired-pre-tone-combined-ibl"), linear_cube_image);
    linear_cube_texture.color_space = ColorSpace::Linear;
    assert_eq!(
        reference_cube_texture.color_space,
        linear_cube_texture.color_space
    );
    assert_eq!(
        reference_cube_texture.view_dimension,
        linear_cube_texture.view_dimension
    );
    assert_eq!(reference_cube_texture.sampler, linear_cube_texture.sampler);
    let reference_cube_texture = reference_engine.assets.textures.add(reference_cube_texture);
    let linear_cube_texture = linear_engine.assets.textures.add(linear_cube_texture);

    let direct_only_settings = native_settings(0.15, 4.0, false);
    let reference_scene_id = {
        let scene = reference_engine.scene_manager.active_scene_mut().unwrap();
        scene.environment.set_env_map(Some(reference_cube_texture));
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(16);
        scene
            .environment
            .set_intensity(COMBINED_ENVIRONMENT_INTENSITY);
        scene.environment.set_ambient_light(COMBINED_AMBIENT_COLOR);
        assert!(
            scene.set_gaussian_native_surface(reference_fixture.gaussian, direct_only_settings,)
        );
        scene.id()
    };
    let linear_scene_id = {
        let scene = linear_engine.scene_manager.active_scene_mut().unwrap();
        scene.environment.set_env_map(Some(linear_cube_texture));
        scene.environment.set_base_cube_size(16);
        scene.environment.set_pmrem_size(16);
        scene
            .environment
            .set_intensity(COMBINED_ENVIRONMENT_INTENSITY);
        scene.environment.set_ambient_light(COMBINED_AMBIENT_COLOR);
        assert!(scene.set_gaussian_native_surface(linear_fixture.gaussian, direct_only_settings));
        scene.id()
    };
    set_light_intensities(&mut reference_engine, reference_fixture, [10.0, 0.0, 0.0]);
    set_light_intensities(&mut linear_engine, linear_fixture, [10.0, 0.0, 0.0]);

    {
        let reference_scene = reference_engine.scene_manager.active_scene().unwrap();
        let linear_scene = linear_engine.scene_manager.active_scene().unwrap();
        assert_eq!(
            reference_scene.environment.map_config(),
            linear_scene.environment.map_config()
        );
        for (reference, linear) in [
            (
                reference_scene.environment.intensity,
                linear_scene.environment.intensity,
            ),
            (
                reference_scene.environment.rotation,
                linear_scene.environment.rotation,
            ),
        ] {
            assert_eq!(reference.to_bits(), linear.to_bits());
        }
        for (reference, linear) in reference_scene
            .environment
            .ambient
            .to_array()
            .into_iter()
            .zip(linear_scene.environment.ambient.to_array())
        {
            assert_eq!(reference.to_bits(), linear.to_bits());
        }
        assert!(reference_scene.environment.has_env_map());
        assert!(linear_scene.environment.has_env_map());
        assert_eq!(
            reference_scene.gaussian_native_surface(reference_fixture.gaussian),
            linear_scene.gaussian_native_surface(linear_fixture.gaussian),
            "paired HDR material inputs are not bit-equivalent"
        );
        for (reference, linear) in [
            (reference_fixture.directional, linear_fixture.directional),
            (reference_fixture.point, linear_fixture.point),
            (reference_fixture.spot, linear_fixture.spot),
        ] {
            assert_light_inputs_bit_equivalent(
                reference_scene.light(reference).unwrap(),
                linear_scene.light(linear).unwrap(),
            );
            let reference_transform = &reference_scene.node(reference).unwrap().transform;
            let linear_transform = &linear_scene.node(linear).unwrap().transform;
            for (reference, linear) in reference_transform
                .position
                .to_array()
                .into_iter()
                .chain(reference_transform.rotation.to_array())
                .chain(reference_transform.scale.to_array())
                .zip(
                    linear_transform
                        .position
                        .to_array()
                        .into_iter()
                        .chain(linear_transform.rotation.to_array())
                        .chain(linear_transform.scale.to_array()),
                )
            {
                assert_eq!(reference.to_bits(), linear.to_bits());
            }
        }
    }
    let reference_lit =
        capture_pre_tone_hdr(&mut reference_engine, "pre-tone reference native direct");
    assert_pre_tone_probe_order(&reference_lit, "pre-tone reference native direct", true);
    let reference_peak = reference_lit
        .pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .fold(0.0_f32, f32::max);
    assert!(
        reference_peak > 1.05,
        "native direct lighting lost HDR headroom before tone mapping: {reference_peak}"
    );

    let linear_lit = capture_pre_tone_hdr(&mut linear_engine, "pre-tone linear native direct");
    assert_pre_tone_probe_order(&linear_lit, "pre-tone linear native direct", true);
    let linear_peak = linear_lit
        .pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .fold(0.0_f32, f32::max);
    assert!(linear_peak > 1.05);
    let (domain_mean, domain_max, _) = hdr_rgb_delta(
        &reference_lit,
        &linear_lit,
        "pre-tone reference/linear native-direct equivalence",
    );
    assert!(
        domain_mean <= 0.006 && domain_max <= 0.03,
        "paired source encodings diverged after native direct lighting: mean={domain_mean}, max={domain_max}"
    );

    let reference_max_mip = reference_engine
        .renderer
        .published_environment_max_mip_level(reference_scene_id)
        .expect("reference HDR fixture did not publish its deterministic PMREM");
    let linear_max_mip = linear_engine
        .renderer
        .published_environment_max_mip_level(linear_scene_id)
        .expect("linear HDR fixture did not publish its deterministic PMREM");
    assert!(reference_max_mip.is_finite() && reference_max_mip >= 1.0);
    assert_eq!(reference_max_mip.to_bits(), linear_max_mip.to_bits());

    let mut combined_settings = direct_only_settings;
    combined_settings
        .material_mut()
        .set_ibl_strength(COMBINED_IBL_STRENGTH)
        .expect("combined HDR IBL strength is valid");
    combined_settings
        .material_mut()
        .set_ambient_strength(COMBINED_AMBIENT_STRENGTH)
        .expect("combined HDR ambient strength is valid");
    assert!(
        combined_settings.material().direct_strength() > 0.0
            && combined_settings.material().ibl_strength() > 0.0
            && combined_settings.material().ambient_strength() > 0.0
            && COMBINED_ENVIRONMENT_INTENSITY > 0.0
            && COMBINED_AMBIENT_COLOR.min_element() > 0.0
    );
    assert!(
        reference_engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(reference_fixture.gaussian, combined_settings)
    );
    assert!(
        linear_engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(linear_fixture.gaussian, combined_settings)
    );
    assert_eq!(
        reference_engine
            .scene_manager
            .active_scene()
            .unwrap()
            .gaussian_native_surface(reference_fixture.gaussian),
        linear_engine
            .scene_manager
            .active_scene()
            .unwrap()
            .gaussian_native_surface(linear_fixture.gaussian),
        "paired combined material inputs are not bit-equivalent"
    );

    let reference_combined = capture_pre_tone_hdr(
        &mut reference_engine,
        "pre-tone reference native direct + PMREM IBL + ambient",
    );
    assert_pre_tone_probe_order(
        &reference_combined,
        "pre-tone reference native direct + PMREM IBL + ambient",
        true,
    );
    let linear_combined = capture_pre_tone_hdr(
        &mut linear_engine,
        "pre-tone linear native direct + PMREM IBL + ambient",
    );
    assert_pre_tone_probe_order(
        &linear_combined,
        "pre-tone linear native direct + PMREM IBL + ambient",
        true,
    );
    let reference_combined_peak = reference_combined
        .pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .fold(0.0_f32, f32::max);
    let linear_combined_peak = linear_combined
        .pixels
        .iter()
        .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
        .fold(0.0_f32, f32::max);
    assert!(
        reference_combined_peak > 1.05 && linear_combined_peak > 1.05,
        "combined native lighting lost pre-tone HDR headroom: reference={reference_combined_peak}, linear={linear_combined_peak}"
    );
    let (combined_domain_mean, combined_domain_max, combined_visible_pixels) = hdr_rgb_delta(
        &reference_combined,
        &linear_combined,
        "pre-tone reference/linear combined native-lighting equivalence",
    );
    assert!(combined_visible_pixels >= 256);
    assert!(
        combined_domain_mean <= 0.006 && combined_domain_max <= 0.03,
        "paired source encodings diverged under simultaneous direct + PMREM IBL + ambient: mean={combined_domain_mean}, max={combined_domain_max}"
    );

    // The pre-tone buffer proves that IBL plus ambient contributes beyond the
    // direct-only baseline. No additive identity is asserted: BRDF terms,
    // coverage and half-float quantization make such a relation brittle.
    for (label, direct, combined) in [
        (
            "reference combined/direct-only HDR contribution",
            &reference_lit,
            &reference_combined,
        ),
        (
            "linear combined/direct-only HDR contribution",
            &linear_lit,
            &linear_combined,
        ),
    ] {
        let (mean, max_delta, visible_pixels) = hdr_rgb_delta(direct, combined, label);
        assert!(visible_pixels >= 256, "{label}");
        assert!(
            mean > 0.001 && max_delta > 0.01,
            "{label} was zero/noise-level: mean={mean}, max={max_delta}"
        );
    }
}

fn assert_same_shadow_lighting_baseline(
    unshadowed: GaussianNativeSurfaceSettings,
    shadowed: GaussianNativeSurfaceSettings,
) {
    assert_eq!(unshadowed.mode(), shadowed.mode());
    assert_eq!(
        unshadowed.alpha_cutoff().to_bits(),
        shadowed.alpha_cutoff().to_bits()
    );
    let left = unshadowed.material();
    let right = shadowed.material();
    for (left, right) in [
        (left.roughness(), right.roughness()),
        (left.metalness(), right.metalness()),
        (
            left.baked_radiance_strength(),
            right.baked_radiance_strength(),
        ),
        (left.direct_strength(), right.direct_strength()),
        (left.ibl_strength(), right.ibl_strength()),
        (left.ambient_strength(), right.ambient_strength()),
    ] {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert!(!left.receive_shadows());
    assert!(right.receive_shadows());
}

#[derive(Debug, Clone, Copy)]
enum ShadowLightCase {
    Directional,
    Spot,
    Point,
}

impl ShadowLightCase {
    fn label(self) -> &'static str {
        match self {
            Self::Directional => "directional 2D",
            Self::Spot => "spot 2D",
            Self::Point => "point cube",
        }
    }

    fn expected_pass(self) -> ExpectedShadowPass {
        match self {
            Self::Directional | Self::Spot => ExpectedShadowPass::D2,
            Self::Point => ExpectedShadowPass::Cube,
        }
    }

    fn light(self) -> Light {
        let mut light = match self {
            Self::Directional => Light::new_directional(Vec3::new(1.0, 0.88, 0.72), 3.0),
            Self::Spot => Light::new_spot(Vec3::new(1.0, 0.88, 0.72), 42.0, 10.0, 0.24, 0.68),
            Self::Point => Light::new_point(Vec3::new(1.0, 0.88, 0.72), 36.0, 10.0),
        };
        light.cast_shadows = false;
        if let Some(shadow) = light.shadow.as_mut() {
            shadow.map_size = 512;
            shadow.cascade_count = 1;
            shadow.max_shadow_distance = 16.0;
            shadow.bias = 0.001;
            shadow.normal_bias = 0.008;
        }
        light
    }
}

fn assert_same_light_baseline(unshadowed: &Light, shadowed: &Light) {
    assert_eq!(unshadowed.flags, shadowed.flags);
    for (left, right) in unshadowed
        .color
        .to_array()
        .into_iter()
        .zip(shadowed.color.to_array())
    {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert_eq!(unshadowed.intensity.to_bits(), shadowed.intensity.to_bits());
    match (&unshadowed.kind, &shadowed.kind) {
        (LightKind::Directional(_), LightKind::Directional(_)) => {}
        (LightKind::Point(left), LightKind::Point(right)) => {
            assert_eq!(left.range.to_bits(), right.range.to_bits());
        }
        (LightKind::Spot(left), LightKind::Spot(right)) => {
            for (left, right) in [
                (left.range, right.range),
                (left.inner_cone, right.inner_cone),
                (left.outer_cone, right.outer_cone),
            ] {
                assert_eq!(left.to_bits(), right.to_bits());
            }
        }
        _ => panic!("shadow A/B changed the light kind"),
    }
    let left = unshadowed.shadow.as_ref().expect("shadow config missing");
    let right = shadowed.shadow.as_ref().expect("shadow config missing");
    for (left, right) in [
        (left.bias, right.bias),
        (left.normal_bias, right.normal_bias),
        (left.cascade_split_lambda, right.cascade_split_lambda),
        (left.max_shadow_distance, right.max_shadow_distance),
    ] {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert_eq!(left.map_size, right.map_size);
    assert_eq!(left.cascade_count, right.cascade_count);
    assert!(!unshadowed.cast_shadows);
    assert!(shadowed.cast_shadows);
}

fn run_mesh_to_gaussian_shadow_case(case: ShadowLightCase) {
    let mut engine = new_headless_engine();
    let asset = engine.assets.gaussian_assets.add(planar_gaussian_asset());
    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    let gaussian = scene.add_gaussian_asset("mesh-shadow-receiver", asset);

    let unshadowed_settings = native_settings(0.25, 2.6, false);
    assert!(scene.set_gaussian_native_surface(gaussian, unshadowed_settings));

    let occluder = scene.spawn_box(
        0.62,
        0.62,
        0.62,
        PhysicalMaterial::new(Vec4::new(0.62, 0.18, 0.08, 1.0))
            .with_roughness(0.65)
            .with_metalness(0.0),
        &engine.assets,
    );
    scene
        .edit_node(occluder)
        .set_position(0.62, 0.82, 1.03)
        .set_shadows(false, false);

    let light = scene.add_light(case.light());
    scene
        .edit_node(light)
        .set_position(3.0, 4.0, 5.0)
        .look_at(Vec3::ZERO);

    let off_label = format!("mesh-to-Gaussian {} shadow off", case.label());
    let unshadowed = capture(&mut engine, &off_label);
    assert_pass_contract(&unshadowed, &off_label, true, ExpectedShadowPass::None);
    let unshadowed_light = engine
        .scene_manager
        .active_scene()
        .unwrap()
        .light(light)
        .unwrap()
        .clone();

    let mut shadowed_settings = unshadowed_settings;
    shadowed_settings.material_mut().set_receive_shadows(true);
    assert_same_shadow_lighting_baseline(unshadowed_settings, shadowed_settings);
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.light_mut(light).unwrap().cast_shadows = true;
        scene.edit_node(occluder).set_cast_shadows(true);
        assert!(scene.set_gaussian_native_surface(gaussian, shadowed_settings));
    }
    let shadowed_light = engine
        .scene_manager
        .active_scene()
        .unwrap()
        .light(light)
        .unwrap()
        .clone();
    assert_same_light_baseline(&unshadowed_light, &shadowed_light);

    let on_label = format!("mesh-to-Gaussian {} shadow on", case.label());
    let shadowed = capture(&mut engine, &on_label);
    assert_pass_contract(&shadowed, &on_label, true, case.expected_pass());
    let stats = assert_finite_nonzero_delta(
        &unshadowed.pixels,
        &shadowed.pixels,
        &format!("mesh-to-Gaussian {} shadow A/B", case.label()),
        32,
    );
    let (darkened, brightened) = unshadowed
        .pixels
        .chunks_exact(4)
        .zip(shadowed.pixels.chunks_exact(4))
        .fold((0_usize, 0_usize), |(darkened, brightened), (off, on)| {
            let off_rgb = u16::from(off[0]) + u16::from(off[1]) + u16::from(off[2]);
            let on_rgb = u16::from(on[0]) + u16::from(on[1]) + u16::from(on[2]);
            (
                darkened + usize::from(off_rgb >= on_rgb.saturating_add(4)),
                brightened + usize::from(on_rgb >= off_rgb.saturating_add(4)),
            )
        });
    eprintln!(
        "mesh-to-Gaussian {} shadow: darkened_pixels={darkened}, brightened_pixels={brightened}, {stats:?}",
        case.label()
    );
    assert!(
        darkened >= 24,
        "{} shadow did not robustly darken the Gaussian receiver",
        case.label()
    );
    assert!(
        darkened > brightened,
        "{} shadow A/B changed mostly toward brighter pixels",
        case.label()
    );
}

#[test]
fn mesh_to_gaussian_directional_spot_and_point_shadow_ab_changes_pixels() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for case in [
        ShadowLightCase::Directional,
        ShadowLightCase::Spot,
        ShadowLightCase::Point,
    ] {
        run_mesh_to_gaussian_shadow_case(case);
    }
}

fn assert_gaussian_to_mesh_shadow_pass_contract(
    capture: &Capture,
    label: &str,
    expected: ExpectedShadowPass,
) {
    assert_pass_contract(capture, label, true, expected);
    let has = |name| capture.pass_names.contains(&name);
    let enabled = expected != ExpectedShadowPass::None;
    assert_eq!(
        has("GS_Shadow_Projection"),
        capture.shadow_cache_projected_views != 0,
        "{label}: Gaussian shadow projection liveness disagrees with cache telemetry: passes={:?}, views={}, hits={}, projected={}",
        capture.pass_names,
        capture.shadow_cache_view_count,
        capture.shadow_cache_hit_views,
        capture.shadow_cache_projected_views,
    );
    assert_eq!(capture.shadow_cache_view_count != 0, enabled, "{label}");
    assert_eq!(
        capture.shadow_cache_hit_views + capture.shadow_cache_projected_views,
        capture.shadow_cache_view_count,
        "{label}: every Gaussian shadow view must be either a cache hit or projected"
    );
    assert_eq!(
        has("GS_Shadow_2D_Raster"),
        expected == ExpectedShadowPass::D2,
        "{label}: 2D Gaussian raster liveness drifted: {:?}",
        capture.pass_names
    );
    assert_eq!(
        has("GS_Shadow_Cube_Raster"),
        expected == ExpectedShadowPass::Cube,
        "{label}: cube Gaussian raster liveness drifted: {:?}",
        capture.pass_names
    );
}

fn assert_authored_camera_baseline(left: &Camera, right: &Camera) {
    assert_eq!(left.uuid(), right.uuid());
    assert_eq!(left.projection_type(), right.projection_type());
    for (left, right) in [
        (left.fov(), right.fov()),
        (left.aspect(), right.aspect()),
        (left.near(), right.near()),
        (left.far(), right.far()),
        (left.ortho_size(), right.ortho_size()),
    ] {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert!(matches!(left.aa_mode, AntiAliasingMode::None));
    assert!(matches!(right.aa_mode, AntiAliasingMode::None));
}

fn assert_authored_transform_baseline(left: &Transform, right: &Transform) {
    for (left, right) in left
        .position
        .to_array()
        .into_iter()
        .chain(left.rotation.to_array())
        .chain(left.scale.to_array())
        .zip(
            right
                .position
                .to_array()
                .into_iter()
                .chain(right.rotation.to_array())
                .chain(right.scale.to_array()),
        )
    {
        assert_eq!(left.to_bits(), right.to_bits());
    }
}

fn run_gaussian_to_mesh_shadow_case(case: ShadowLightCase) {
    let mut engine = new_headless_engine();
    let asset = engine.assets.gaussian_assets.add(planar_gaussian_asset());
    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);

    // A thin, non-casting receiver fills most of the camera view. The small
    // Gaussian plane lies on the light-to-receiver segment but is offset in
    // image space, so its shadow is observable without relying on a hidden
    // caster or changing the main-view Gaussian contribution.
    let receiver = scene.spawn_box(
        3.2,
        3.2,
        0.12,
        PhysicalMaterial::new(Vec4::new(0.58, 0.54, 0.48, 1.0))
            .with_roughness(0.78)
            .with_metalness(0.0),
        &engine.assets,
    );
    scene
        .edit_node(receiver)
        .set_position(0.0, 0.0, -0.20)
        .set_shadows(false, true);
    let gaussian = scene.add_gaussian_asset("Gaussian-shadow-caster", asset);
    scene
        .edit_node(gaussian)
        .set_position(0.42, 0.63, 0.72)
        .set_scale(0.80);
    let caster_native = native_settings(1.0, 0.0, false);
    assert!(scene.set_gaussian_native_surface(gaussian, caster_native));
    assert!(!caster_native.material().receive_shadows());
    assert_eq!(
        caster_native.material().direct_strength().to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(
        caster_native.material().ibl_strength().to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(
        caster_native.material().ambient_strength().to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(scene.gaussian_cast_shadows(gaussian), Some(false));

    let light = scene.add_light(case.light());
    scene
        .edit_node(light)
        .set_position(2.0, 3.0, 4.0)
        .look_at(Vec3::new(0.0, 0.0, -0.20));

    let off_label = format!("Gaussian-to-mesh {} shadow off", case.label());
    let unshadowed = capture(&mut engine, &off_label);
    assert_gaussian_to_mesh_shadow_pass_contract(&unshadowed, &off_label, ExpectedShadowPass::None);

    if matches!(case, ShadowLightCase::Directional) {
        assert!(
            engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .set_gaussian_cast_shadows(gaussian, true)
        );
        let caster_without_atlas = capture(&mut engine, "native Gaussian caster without atlas");
        assert_gaussian_to_mesh_shadow_pass_contract(
            &caster_without_atlas,
            "native Gaussian caster without atlas",
            ExpectedShadowPass::None,
        );
        let no_atlas_delta = delta_stats(&unshadowed.pixels, &caster_without_atlas.pixels);
        assert_eq!(
            no_atlas_delta.changed_pixels, 0,
            "cast=true without a light atlas changed robust pixels: {no_atlas_delta:?}"
        );
        assert!(
            no_atlas_delta.max_channel_delta <= 1,
            "cast=true without a light atlas changed main-view pixels: {no_atlas_delta:?}"
        );
        assert!(
            engine
                .scene_manager
                .active_scene_mut()
                .unwrap()
                .set_gaussian_cast_shadows(gaussian, false)
        );
    }

    let (
        light_before,
        receiver_before,
        gaussian_settings_before,
        gaussian_transform_before,
        receiver_transform_before,
        camera_handle,
        camera_before,
        camera_transform_before,
    ) = {
        let scene = engine.scene_manager.active_scene().unwrap();
        let camera_handle = scene.active_camera.expect("fixture camera missing");
        (
            scene.light(light).unwrap().clone(),
            scene.mesh(receiver).unwrap().clone(),
            *scene.gaussian_native_surface(gaussian).unwrap(),
            scene.node(gaussian).unwrap().transform,
            scene.node(receiver).unwrap().transform,
            camera_handle,
            scene.camera(camera_handle).unwrap().clone(),
            scene.node(camera_handle).unwrap().transform,
        )
    };

    // Strict A/B mutation: only allocate the light's shadow map and enable
    // the Gaussian caster. The mesh receiver remains receive=true/cast=false;
    // all authored light, material, transform, and camera facts stay fixed.
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.light_mut(light).unwrap().cast_shadows = true;
        assert!(scene.set_gaussian_cast_shadows(gaussian, true));
    }
    let scene = engine.scene_manager.active_scene().unwrap();
    let light_after = scene.light(light).unwrap();
    assert_same_light_baseline(&light_before, light_after);
    let receiver_after = scene.mesh(receiver).unwrap();
    assert_eq!(receiver_before.uuid(), receiver_after.uuid());
    assert_eq!(receiver_before.geometry, receiver_after.geometry);
    assert_eq!(receiver_before.material, receiver_after.material);
    assert_eq!(receiver_before.visible, receiver_after.visible);
    assert!(!receiver_after.cast_shadows);
    assert!(receiver_after.receive_shadows);
    assert_eq!(receiver_before.cast_shadows, receiver_after.cast_shadows);
    assert_eq!(
        receiver_before.receive_shadows,
        receiver_after.receive_shadows
    );
    assert_eq!(receiver_before.render_order, receiver_after.render_order);
    assert_eq!(
        *scene.gaussian_native_surface(gaussian).unwrap(),
        gaussian_settings_before
    );
    assert_eq!(scene.gaussian_cast_shadows(gaussian), Some(true));
    assert_authored_transform_baseline(
        &gaussian_transform_before,
        &scene.node(gaussian).unwrap().transform,
    );
    assert_authored_transform_baseline(
        &receiver_transform_before,
        &scene.node(receiver).unwrap().transform,
    );
    assert_authored_camera_baseline(&camera_before, scene.camera(camera_handle).unwrap());
    assert_authored_transform_baseline(
        &camera_transform_before,
        &scene.node(camera_handle).unwrap().transform,
    );

    let on_label = format!("Gaussian-to-mesh {} shadow on", case.label());
    let shadowed = capture(&mut engine, &on_label);
    assert_gaussian_to_mesh_shadow_pass_contract(&shadowed, &on_label, case.expected_pass());
    let stats = assert_finite_nonzero_delta(
        &unshadowed.pixels,
        &shadowed.pixels,
        &format!("Gaussian-to-mesh {} shadow A/B", case.label()),
        24,
    );
    let (darkened, brightened, off_luma, on_luma) = unshadowed
        .pixels
        .chunks_exact(4)
        .zip(shadowed.pixels.chunks_exact(4))
        .fold(
            (0_usize, 0_usize, 0_u64, 0_u64),
            |(darkened, brightened, off_total, on_total), (off, on)| {
                let off_rgb = u16::from(off[0]) + u16::from(off[1]) + u16::from(off[2]);
                let on_rgb = u16::from(on[0]) + u16::from(on[1]) + u16::from(on[2]);
                (
                    darkened + usize::from(off_rgb >= on_rgb.saturating_add(6)),
                    brightened + usize::from(on_rgb >= off_rgb.saturating_add(6)),
                    off_total + u64::from(off_rgb),
                    on_total + u64::from(on_rgb),
                )
            },
        );
    eprintln!(
        "Gaussian-to-mesh {} shadow: darkened_pixels={darkened}, brightened_pixels={brightened}, off_luma={off_luma}, on_luma={on_luma}, {stats:?}",
        case.label()
    );
    assert!(
        darkened >= 16,
        "{} Gaussian shadow did not robustly darken the mesh receiver",
        case.label()
    );
    assert!(
        darkened > brightened,
        "{} Gaussian shadow A/B changed mostly toward brighter pixels",
        case.label()
    );
    assert!(
        on_luma < off_luma,
        "{} Gaussian shadow did not reduce framebuffer luminance",
        case.label()
    );
}

#[test]
fn gaussian_to_mesh_directional_spot_and_point_shadow_ab_is_native_and_darkens() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for case in [
        ShadowLightCase::Directional,
        ShadowLightCase::Spot,
        ShadowLightCase::Point,
    ] {
        run_gaussian_to_mesh_shadow_case(case);
    }
}

#[test]
fn off_main_frustum_native_gaussian_casts_directional_shadow_on_visible_mesh() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let asset = engine.assets.gaussian_assets.add(planar_gaussian_asset());
    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);

    let receiver = scene.spawn_box(
        3.2,
        3.2,
        0.12,
        PhysicalMaterial::new(Vec4::new(0.58, 0.54, 0.48, 1.0))
            .with_roughness(0.78)
            .with_metalness(0.0),
        &engine.assets,
    );
    scene
        .edit_node(receiver)
        .set_position(0.0, 0.0, -0.20)
        .set_shadows(false, true);
    let gaussian = scene.add_gaussian_asset("off-main-frustum-Gaussian-caster", asset);
    scene
        .edit_node(gaussian)
        .set_position(5.0, 0.0, 1.90)
        .set_scale(0.80);
    assert!(scene.set_gaussian_native_surface(gaussian, native_settings(1.0, 0.0, false)));
    assert_eq!(scene.gaussian_cast_shadows(gaussian), Some(false));

    // Lock the off-main premise with the fixture's exact camera/AABB math,
    // not its descriptive node name. The closest x face of the transformed
    // Gaussian AABB remains to the right of the perspective frustum edge at
    // the closest z face, so every source point is outside the 128x128 view.
    let gaussian_half_width = GRID_HALF_WIDTH as f32 * GRID_SPACING * 0.80;
    let splat_support = GRID_SPACING * 0.78 * 0.80 * 3.0;
    let closest_x = 5.0 - gaussian_half_width - splat_support;
    let farthest_depth = 4.5 - (1.90 - 0.01 * 0.80 - 0.006 * 0.80 * 3.0);
    let camera_half_width = farthest_depth * (44.0_f32.to_radians() * 0.5).tan();
    let nearest_projected_pixel = WIDTH as f32 * 0.5 * (1.0 + closest_x / camera_half_width);
    assert!(
        nearest_projected_pixel > WIDTH as f32,
        "Gaussian support entered the main viewport: nearest_pixel={nearest_projected_pixel}"
    );

    let mut directional = Light::new_directional(Vec3::new(1.0, 0.88, 0.72), 3.0);
    directional.cast_shadows = true;
    if let Some(shadow) = directional.shadow.as_mut() {
        shadow.map_size = 512;
        shadow.cascade_count = 1;
        shadow.max_shadow_distance = 16.0;
        shadow.bias = 0.001;
        shadow.normal_bias = 0.008;
    }
    let light = scene.add_light(directional);
    scene
        .edit_node(light)
        .set_position(10.0, 0.0, 4.0)
        .look_at(Vec3::new(0.0, 0.0, -0.20));
    let light_receiver_midpoint = (Vec3::new(10.0, 0.0, 4.0) + Vec3::new(0.0, 0.0, -0.20)) * 0.5;
    assert_eq!(
        scene.node(gaussian).unwrap().transform.position,
        light_receiver_midpoint,
        "off-main caster must remain on the directional light-to-receiver segment"
    );

    let without_caster = capture(&mut engine, "off-frustum Gaussian cast=false");
    assert_pass_contract(
        &without_caster,
        "off-frustum Gaussian cast=false",
        true,
        ExpectedShadowPass::D2,
    );
    assert!(!without_caster.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(!without_caster.pass_names.contains(&"GS_Shadow_2D_Raster"));

    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_cast_shadows(gaussian, true)
    );
    let with_caster = capture(&mut engine, "off-frustum Gaussian cast=true");
    assert_pass_contract(
        &with_caster,
        "off-frustum Gaussian cast=true",
        true,
        ExpectedShadowPass::D2,
    );
    assert_eq!(
        with_caster.pass_names.contains(&"GS_Shadow_Projection"),
        with_caster.shadow_cache_projected_views != 0,
        "off-main cache telemetry must explain projection-pass liveness"
    );
    assert_eq!(
        with_caster.shadow_cache_hit_views + with_caster.shadow_cache_projected_views,
        with_caster.shadow_cache_view_count
    );
    assert_ne!(with_caster.shadow_cache_view_count, 0);
    assert!(with_caster.pass_names.contains(&"GS_Shadow_2D_Raster"));
    assert!(!with_caster.pass_names.contains(&"GS_Shadow_Cube_Raster"));

    let stats = assert_finite_nonzero_delta(
        &without_caster.pixels,
        &with_caster.pixels,
        "off-main-frustum Gaussian directional shadow",
        24,
    );
    let darkened = without_caster
        .pixels
        .chunks_exact(4)
        .zip(with_caster.pixels.chunks_exact(4))
        .filter(|(off, on)| {
            let off_rgb = u16::from(off[0]) + u16::from(off[1]) + u16::from(off[2]);
            let on_rgb = u16::from(on[0]) + u16::from(on[1]) + u16::from(on[2]);
            off_rgb >= on_rgb.saturating_add(6)
        })
        .count();
    eprintln!("off-main-frustum Gaussian shadow: darkened_pixels={darkened}, {stats:?}");
    assert!(
        darkened >= 16,
        "off-main-frustum Gaussian did not darken the visible mesh"
    );
}

#[test]
fn off_main_mgs_cold_target_commits_before_active_directional_shadow_casts() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/mgs-1.0-fc/scene.mgs");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("MGS integration test runtime must initialize");
    let asset = runtime
        .block_on(engine.assets.load_myth_gaussian_stream_async(fixture))
        .expect("checked-in MGS fixture must load");

    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    let receiver = scene.spawn_box(
        3.2,
        3.2,
        0.12,
        PhysicalMaterial::new(Vec4::new(0.58, 0.54, 0.48, 1.0))
            .with_roughness(0.78)
            .with_metalness(0.0),
        &engine.assets,
    );
    scene
        .edit_node(receiver)
        .set_position(0.0, 0.0, -0.20)
        .set_shadows(false, true);
    let gaussian = scene.add_gaussian_asset("off-main-MGS-shadow-caster", asset);
    scene
        .edit_node(gaussian)
        .set_position(4.5, 0.0, 1.90)
        .set_scale(0.50);
    assert!(scene.set_gaussian_lod_constraint(gaussian, GaussianLodConstraint::Adaptive));
    let mut caster_native = native_settings(1.0, 0.0, false);
    caster_native
        .set_alpha_cutoff(0.01)
        .expect("MGS shadow alpha cutoff is valid");
    assert!(scene.set_gaussian_native_surface(gaussian, caster_native));
    assert_eq!(scene.gaussian_cast_shadows(gaussian), Some(false));

    // The checked-in fixture support is x=[-4,4], z=[-2,2]. After this
    // transform its closest x remains beyond the camera frustum even at the
    // farthest support depth. No main-view Gaussian work can mask the shadow.
    let closest_x = 4.5 - 4.0 * 0.50;
    let farthest_depth = 4.5 - (1.90 - 2.0 * 0.50);
    let camera_half_width = farthest_depth * (44.0_f32.to_radians() * 0.5).tan();
    let nearest_projected_pixel = WIDTH as f32 * 0.5 * (1.0 + closest_x / camera_half_width);
    assert!(
        nearest_projected_pixel > WIDTH as f32,
        "MGS support entered the main viewport: nearest_pixel={nearest_projected_pixel}"
    );

    let mut directional = Light::new_directional(Vec3::new(1.0, 0.88, 0.72), 3.0);
    directional.cast_shadows = true;
    if let Some(shadow) = directional.shadow.as_mut() {
        shadow.map_size = 512;
        shadow.cascade_count = 1;
        shadow.max_shadow_distance = 16.0;
        shadow.bias = 0.001;
        shadow.normal_bias = 0.008;
    }
    let light = scene.add_light(directional);
    scene
        .edit_node(light)
        .set_position(10.0, 0.0, 4.0)
        .look_at(Vec3::new(0.0, 0.0, -0.20));

    let baseline = capture_one_frame(&mut engine, "off-main MGS cast=false baseline");
    assert_pass_contract(
        &baseline,
        "off-main MGS cast=false baseline",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(!baseline.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(!baseline.pass_names.contains(&"GS_Shadow_2D_Raster"));

    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_cast_shadows(gaussian, true)
    );
    // The first cast-enabled frame discovers the renderer-owned adaptive
    // demand. Its always-resident bootstrap may already project, but the
    // adaptive target is still CPU-pending and cannot be cast or committed.
    let discovery = capture_one_frame(&mut engine, "off-main MGS demand discovery frame");
    assert_pass_contract(
        &discovery,
        "off-main MGS demand discovery frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(discovery.pass_names.contains(&"GS_Frame_Residency"));
    assert!(discovery.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(discovery.pass_names.contains(&"GS_Shadow_2D_Raster"));
    let discovery_residency = engine
        .renderer
        .gaussian_residency_stats()
        .expect("MGS demand-discovery residency stats missing");
    assert!(
        discovery_residency.uploaded_units() >= 1,
        "MGS discovery frame did not upload its always-resident bootstrap: {discovery_residency:?}"
    );

    let target_cpu_ready = runtime.block_on(async {
        for _ in 0..2_500 {
            let snapshot = engine
                .assets
                .myth_gaussian_stream_snapshot(asset)
                .expect("MGS target source disappeared");
            if snapshot.live_demands() != 0
                && snapshot.cpu_ready_demands() == snapshot.live_demands()
            {
                return true;
            }
            if snapshot.failed_demands() != 0 {
                return false;
            }
            tokio::time::sleep(std::time::Duration::from_millis(2)).await;
        }
        false
    });
    assert!(
        target_cpu_ready,
        "renderer-owned off-main MGS target did not become CPU-ready"
    );

    // CPU is now ready but the adaptive physical page is still GPU-cold. This
    // submitted frame uploads the complete target closure; publication happens
    // only after queue acceptance, so raster still sees the prior active set.
    let cold = capture_one_frame(&mut engine, "off-main MGS GPU-cold target frame");
    assert_pass_contract(
        &cold,
        "off-main MGS GPU-cold target frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(cold.pass_names.contains(&"GS_Frame_Residency"));
    assert!(cold.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(cold.pass_names.contains(&"GS_Shadow_2D_Raster"));
    let cold_residency = engine
        .renderer
        .gaussian_residency_stats()
        .expect("GPU-cold MGS target residency stats missing");
    assert!(
        cold_residency.uploaded_units() >= 1,
        "GPU-cold MGS target closure was not uploaded: {cold_residency:?}"
    );
    assert!(
        cold_residency.requested_units() > cold_residency.uploaded_units(),
        "warm bootstrap and cold target did not share one deduplicated residency transaction: {cold_residency:?}"
    );

    let active = capture_one_frame(&mut engine, "off-main MGS active shadow frame");
    assert_pass_contract(
        &active,
        "off-main MGS active shadow frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(active.pass_names.contains(&"GS_Frame_Residency"));
    assert!(active.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(active.pass_names.contains(&"GS_Shadow_2D_Raster"));
    let active_residency = engine
        .renderer
        .gaussian_residency_stats()
        .expect("active MGS residency stats missing");
    assert_eq!(
        active_residency.uploaded_units(),
        0,
        "committed MGS active closure re-uploaded on the next frame: {active_residency:?}"
    );
    assert_eq!(
        active_residency.requested_units(),
        cold_residency.requested_units(),
        "MGS target and next-frame active closures disagreed on their physical-page union"
    );

    let transition = assert_finite_nonzero_delta(
        &cold.pixels,
        &active.pixels,
        "off-main MGS cold-target to next-frame active-shadow transition",
        8,
    );
    let active_shadow = assert_finite_nonzero_delta(
        &baseline.pixels,
        &active.pixels,
        "off-main MGS active directional shadow",
        8,
    );
    let darkened = baseline
        .pixels
        .chunks_exact(4)
        .zip(active.pixels.chunks_exact(4))
        .filter(|(off, on)| {
            let off_rgb = u16::from(off[0]) + u16::from(off[1]) + u16::from(off[2]);
            let on_rgb = u16::from(on[0]) + u16::from(on[1]) + u16::from(on[2]);
            off_rgb >= on_rgb.saturating_add(6)
        })
        .count();
    eprintln!(
        "off-main MGS shadow: darkened_pixels={darkened}, transition={transition:?}, active={active_shadow:?}, discovery_residency={discovery_residency:?}, cold_residency={cold_residency:?}, active_residency={active_residency:?}"
    );
    assert!(
        darkened >= 8,
        "off-main MGS active closure did not darken the visible mesh"
    );
}

#[cfg(feature = "3dgs-sog")]
#[test]
fn ssog_publication_keeps_ready_chunks_after_replacing_the_source() {
    use myth::render::{FrameTime, OwnedViewExtractor};
    use myth::renderer::ViewInstance;
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = CheckedInStreamedSogFixture::new();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let mut reference = new_headless_engine();
    let assets = reference.assets.clone();
    let handle = runtime
        .block_on(assets.load_gaussian_sog_async(fixture.manifest_path()))
        .unwrap();
    let boot = assets.streamed_sog_snapshot(handle).unwrap();
    let fine = boot.manifest().leaves()[0].lod(0).unwrap().id();
    assert!(boot.ready_range(fine).is_none());
    let mut scene = Scene::new();
    let cloud = scene.add_gaussian_asset("published SOG", handle);
    scene
        .edit_node(cloud)
        .set_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2));
    assert!(scene.set_gaussian_lod_constraint(cloud, GaussianLodConstraint::Adaptive));
    let mut camera = Camera::new_perspective(44.0, 1.0, 0.1);
    camera.set_aa_mode(AntiAliasingMode::None);
    camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 4.5)));
    let eye = camera.sample();
    let region = |engine: &Engine| {
        engine
            .renderer
            .gaussian_streaming_presentation_stats()
            .unwrap()
            .regions()
            .iter()
            .find(|region| region.authored_representation_count() > 1)
            .copied()
            .unwrap()
    };
    let mut producer = OwnedViewExtractor::default();
    producer.enable_scene_stream();
    let mut view = ViewInstance::new();
    let cold = {
        let frame = scene.publish_frame();
        let time = FrameTime::default();
        let packet = producer.capture(&frame, &eye, &assets, time).unwrap();
        // One cold submission starts loading the fine chunk and matches the replay history.
        reference
            .renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap()
            .render_with_output()
            .unwrap();
        packet
    };
    assert!(!region(&reference).desired_cpu_ready());

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    loop {
        assets.process_loading_events();
        if assets
            .streamed_sog_snapshot(handle)
            .unwrap()
            .ready_range(fine)
            .is_some()
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "fine SOG chunk did not become CPU-ready after the cold submission"
        );
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let mut held = Vec::new();
    // A fresh publication captures the new ready set. Each packet and its
    // reference submission use the same publication and advance together.
    for tick in 1..=4 {
        let frame = scene.publish_frame();
        let time = FrameTime {
            frame_count: tick,
            ..Default::default()
        };
        held.push(producer.capture(&frame, &eye, &assets, time).unwrap());
        reference
            .renderer
            .begin_view(&frame, &mut view, &eye, &assets, time)
            .unwrap()
            .render_with_output()
            .unwrap();
    }
    let reference_region = region(&reference);
    assert!(
        reference_region.desired_cpu_ready() && reference_region.draw_submitted(),
        "reference: {reference_region:?}"
    );
    let expected = reference.readback_pixels().unwrap();
    assert!(expected.chunks_exact(4).any(|p| p != &expected[..4]));
    assets
        .gaussian_assets
        .update(handle, planar_gaussian_asset())
        .unwrap();
    assets.process_loading_events();
    let mut receiving = new_headless_engine();
    let mut view = ViewInstance::new();
    receiving
        .renderer
        .begin_snapshot_view(&mut view, cold)
        .unwrap()
        .render_with_output()
        .unwrap();
    assert!(!region(&receiving).desired_cpu_ready());
    for packet in held {
        receiving
            .renderer
            .begin_snapshot_view(&mut view, packet)
            .unwrap()
            .render_with_output()
            .unwrap();
    }
    let final_region = region(&receiving);
    assert!(
        final_region.desired_cpu_ready() && final_region.draw_submitted(),
        "{final_region:?}"
    );
    assert_eq!(receiving.readback_pixels().unwrap(), expected);
    eprintln!(
        "SOG published coarse and fine packets replayed after source replacement; submitted {} splats",
        final_region.submitted_selected_splats()
    );
}

#[test]
fn published_gaussian_layers_sort_back_to_front_for_each_camera() {
    use myth::render::{FrameTime, OwnedViewExtractor};
    use myth::renderer::ViewInstance;
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let assets = engine.assets.clone();
    let mut scene = Scene::new();
    for (color, z) in [
        (Vec3::new(1.0, 0.01, 0.01), 0.45),
        (Vec3::new(0.01, 0.01, 1.0), -0.45),
    ] {
        let asset =
            planar_gaussian_asset_with_appearance(color, GaussianColorSpace::LinRec709Display);
        let node = scene.add_gaussian_asset("layer", assets.gaussian_assets.add(asset));
        scene.edit_node(node).set_position(0.0, 0.0, z);
    }
    let eyes = [
        (4.5, Quat::IDENTITY),
        (-4.5, Quat::from_rotation_y(std::f32::consts::PI)),
    ]
    .map(|(z, rot)| {
        let mut camera = Camera::new_perspective(44.0, 1.0, 0.1);
        camera.set_aa_mode(AntiAliasingMode::None);
        camera.update_view_projection(&Affine3A::from_rotation_translation(
            rot,
            Vec3::new(0.0, 0.0, z),
        ));
        camera.sample()
    });
    let frame = scene.publish_frame();
    let time = FrameTime::default();
    let mut producer = OwnedViewExtractor::default();
    producer.enable_scene_stream();
    let packets = eyes
        .each_ref()
        .map(|eye| producer.capture(&frame, eye, &assets, time).unwrap());
    let mut views = [ViewInstance::new(), ViewInstance::new()];
    let refs = std::array::from_fn::<_, 2, _>(|i| {
        engine
            .renderer
            .begin_view(&frame, &mut views[i], &eyes[i], &assets, time)
            .unwrap()
            .render();
        engine.readback_pixels().unwrap()
    });
    drop(frame);
    let center = ((HEIGHT / 2 * WIDTH + WIDTH / 2) * 4) as usize;
    let colors = refs
        .each_ref()
        .map(|pixels| [pixels[center], pixels[center + 1], pixels[center + 2]]);
    assert!(
        colors[0][0] > colors[0][2] && colors[1][0] < colors[1][2],
        "{colors:?}"
    );
    for (i, packet) in packets.into_iter().enumerate().rev() {
        engine
            .renderer
            .begin_snapshot_view(&mut views[i], packet)
            .unwrap()
            .render_with_output()
            .unwrap();
        assert_eq!(
            delta_stats(&engine.readback_pixels().unwrap(), &refs[i]).changed_pixels,
            0
        );
    }
    eprintln!("Opposite Gaussian sort directions, center RGB {colors:?}");
}

#[cfg(feature = "3dgs-sog")]
#[test]
fn off_main_ssog_cold_target_commits_before_active_directional_shadow_casts() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let fixture = CheckedInStreamedSogFixture::new();
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("Streamed SOG integration test runtime must initialize");

    // Deliberately make the main-view policy too small for this 16-splat
    // source. A shadow-only instance must be owned by the shadow domain and
    // remain independent of the main-view application cap.
    let mut renderer_settings = RendererSettings {
        path: RenderPath::HighFidelity,
        vsync: false,
        clustered_shading: ClusteredShadingMode::ForceOff,
        ..RendererSettings::default()
    };
    renderer_settings.gaussian_workset.max_active_splats = 1;
    let mut engine = Engine::new(RendererInitConfig::default(), renderer_settings);
    pollster::block_on(engine.init_headless(WIDTH, HEIGHT, None))
        .expect("Streamed SOG shadow renderer must initialize");
    let asset = runtime
        .block_on(
            engine
                .assets
                .load_gaussian_sog_async(fixture.manifest_path()),
        )
        .expect("checked-in Streamed SOG fixture must load through AssetServer");
    let bootstrap = engine
        .assets
        .streamed_sog_snapshot(asset)
        .expect("loaded fixture must retain its Streamed SOG runtime snapshot");
    assert!(bootstrap.coarse_ready());
    assert_eq!(bootstrap.manifest().counts(), [16, 16]);
    assert_eq!(bootstrap.manifest().lod_levels(), 2);
    let bootstrap_stats = bootstrap.stats();
    assert_eq!(bootstrap_stats.requested, 1, "{bootstrap_stats:?}");
    assert_eq!(bootstrap_stats.ready, 1, "{bootstrap_stats:?}");
    assert_eq!(bootstrap_stats.queued, 0, "{bootstrap_stats:?}");
    assert_eq!(bootstrap_stats.loading, 0, "{bootstrap_stats:?}");
    assert_eq!(bootstrap_stats.failed, 0, "{bootstrap_stats:?}");
    let fine = bootstrap.manifest().leaves()[0]
        .lod(0)
        .expect("fixture fine range must exist")
        .id();
    assert!(
        bootstrap.ready_range(fine).is_none(),
        "fine target must remain absent until the renderer discovers demand"
    );
    drop(bootstrap);

    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    let receiver = scene.spawn_box(
        3.2,
        3.2,
        0.12,
        PhysicalMaterial::new(Vec4::new(0.58, 0.54, 0.48, 1.0))
            .with_roughness(0.78)
            .with_metalness(0.0),
        &engine.assets,
    );
    scene
        .edit_node(receiver)
        .set_position(0.0, 0.0, -0.20)
        .set_shadows(false, true);
    let gaussian = scene.add_gaussian_asset("off-main-SSOG-shadow-caster", asset);
    scene
        .edit_node(gaussian)
        .set_position(4.6, 0.4, 1.90)
        .set_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2))
        .set_scale(0.80);
    assert!(scene.set_gaussian_lod_constraint(gaussian, GaussianLodConstraint::Adaptive));
    let mut caster_native = native_settings(1.0, 0.0, false);
    caster_native
        .set_alpha_cutoff(0.01)
        .expect("Streamed SOG shadow alpha cutoff is valid");
    assert!(scene.set_gaussian_native_surface(gaussian, caster_native));
    assert_eq!(scene.gaussian_cast_shadows(gaussian), Some(false));

    // SOG uses PLY/RDF source coordinates. After the loader's (X,-Y,-Z)
    // basis, +90-degree X rotation and this translation, its x/z support is
    // completely to the right of the main camera while its center is exactly
    // on the directional-light-to-receiver segment.
    let splat_support = 0.1 * 0.80 * 3.0;
    let closest_x = 4.6 - 0.80 - splat_support;
    let farthest_depth = 4.5 - (1.90 - splat_support);
    let camera_half_width = farthest_depth * (44.0_f32.to_radians() * 0.5).tan();
    let nearest_projected_pixel = WIDTH as f32 * 0.5 * (1.0 + closest_x / camera_half_width);
    assert!(
        nearest_projected_pixel > WIDTH as f32,
        "Streamed SOG support entered the main viewport: nearest_pixel={nearest_projected_pixel}"
    );
    let source_center = Vec3::new(0.5, 0.0, -0.5);
    let render_center =
        GaussianSourceBasis::PLY_RDF_TO_RENDER_LOCAL.transform_point3(source_center);
    let caster_center = Vec3::new(4.6, 0.4, 1.90)
        + Quat::from_rotation_x(std::f32::consts::FRAC_PI_2) * (render_center * 0.80);

    let mut directional = Light::new_directional(Vec3::new(1.0, 0.88, 0.72), 3.0);
    directional.cast_shadows = true;
    if let Some(shadow) = directional.shadow.as_mut() {
        shadow.map_size = 512;
        shadow.cascade_count = 1;
        shadow.max_shadow_distance = 16.0;
        shadow.bias = 0.001;
        shadow.normal_bias = 0.008;
    }
    let light = scene.add_light(directional);
    scene
        .edit_node(light)
        .set_position(10.0, 0.0, 4.0)
        .look_at(Vec3::new(0.0, 0.0, -0.20));
    let light_receiver_midpoint = (Vec3::new(10.0, 0.0, 4.0) + Vec3::new(0.0, 0.0, -0.20)) * 0.5;
    assert!(
        caster_center.abs_diff_eq(light_receiver_midpoint, 1e-5),
        "Streamed SOG center left the light-to-receiver segment: {caster_center:?}"
    );

    let ssog_region = |engine: &Engine| {
        let presentation = engine
            .renderer
            .gaussian_streaming_presentation_stats()
            .expect("Streamed SOG presentation stats missing");
        let source = presentation
            .sources()
            .iter()
            .copied()
            .find(|source| source.handle() == asset)
            .expect("Streamed SOG source presentation stats missing");
        assert_eq!(source.kind(), GaussianStreamingSourceKind::StreamedSog);
        let region = presentation
            .regions()
            .iter()
            .copied()
            .find(|region| {
                region.instance() == gaussian
                    && region.region() == GaussianStreamingRegionKey::Spatial(0)
            })
            .expect("Streamed SOG spatial Region presentation stats missing");
        (source, region)
    };

    let baseline = capture_one_frame(&mut engine, "off-main SSOG cast=false baseline");
    assert_pass_contract(
        &baseline,
        "off-main SSOG cast=false baseline",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(!baseline.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(!baseline.pass_names.contains(&"GS_Shadow_2D_Raster"));
    assert!(!baseline.pass_names.contains(&"GS_Shadow_Cube_Raster"));
    let baseline_stream = engine
        .assets
        .streamed_sog_snapshot(asset)
        .expect("baseline Streamed SOG snapshot missing")
        .stats();
    assert_eq!(baseline_stream, bootstrap_stats);

    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_cast_shadows(gaussian, true)
    );
    let discovery = capture_one_frame(&mut engine, "off-main SSOG demand discovery frame");
    assert_pass_contract(
        &discovery,
        "off-main SSOG demand discovery frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(!discovery.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(!discovery.pass_names.contains(&"GS_Shadow_2D_Raster"));
    let discovery_stream = engine
        .assets
        .streamed_sog_snapshot(asset)
        .expect("demand-discovery Streamed SOG snapshot missing")
        .stats();
    assert_eq!(
        discovery_stream.requested,
        bootstrap_stats.requested + 1,
        "cast-enabled shadow view did not discover its fine chunk: {discovery_stream:?}"
    );
    assert_eq!(discovery_stream.ready, bootstrap_stats.ready);
    assert_eq!(discovery_stream.failed, 0, "{discovery_stream:?}");
    let (discovery_source, discovery_region) = ssog_region(&engine);
    assert_eq!(discovery_source.demanded_region_instances(), 1);
    assert_eq!(discovery_source.cpu_ready_region_instances(), 0);
    assert_eq!(discovery_source.gpu_resident_region_instances(), 0);
    assert_eq!(discovery_source.draw_submitted_region_instances(), 0);
    assert_eq!(
        discovery_region.phase(),
        GaussianStreamingRegionPhase::LoadingInitial
    );
    assert_eq!(discovery_region.active(), None);
    assert_eq!(
        discovery_region
            .desired()
            .map(myth::GaussianStreamingRepresentationKey::level),
        Some(0)
    );
    assert_eq!(
        discovery_region
            .transition_target()
            .map(myth::GaussianStreamingRepresentationKey::level),
        Some(0)
    );
    assert!(!discovery_region.transition_cpu_ready());
    assert!(!discovery_region.transition_gpu_resident());
    assert!(!discovery_region.draw_submitted());

    let mut cpu_ready_stream = None;
    for _ in 0..2_500 {
        engine.assets.process_loading_events();
        let stats = engine
            .assets
            .streamed_sog_snapshot(asset)
            .expect("demanded Streamed SOG source disappeared")
            .stats();
        assert_eq!(
            stats.failed, 0,
            "Streamed SOG target load failed: {stats:?}"
        );
        if stats.requested == discovery_stream.requested && stats.ready == stats.requested {
            cpu_ready_stream = Some(stats);
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    let cpu_ready_stream = cpu_ready_stream
        .expect("renderer-owned off-main Streamed SOG target did not become CPU-ready");
    assert_eq!(cpu_ready_stream.queued, 0, "{cpu_ready_stream:?}");
    assert_eq!(cpu_ready_stream.loading, 0, "{cpu_ready_stream:?}");

    // The complete fine closure is now CPU-ready but GPU-cold. This frame may
    // upload the target, yet it must not publish or raster any subset of it.
    let cold = capture_one_frame(&mut engine, "off-main SSOG GPU-cold target frame");
    assert_pass_contract(
        &cold,
        "off-main SSOG GPU-cold target frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(cold.pass_names.contains(&"GS_Frame_Residency"));
    assert!(!cold.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(!cold.pass_names.contains(&"GS_Shadow_2D_Raster"));
    let cold_residency = engine
        .renderer
        .gaussian_residency_stats()
        .expect("GPU-cold Streamed SOG target residency stats missing");
    assert_eq!(cold_residency.requested_units(), 1, "{cold_residency:?}");
    assert_eq!(cold_residency.uploaded_units(), 1, "{cold_residency:?}");
    assert_eq!(cold_residency.deferred_units(), 0, "{cold_residency:?}");
    let (cold_source, cold_region) = ssog_region(&engine);
    assert_eq!(cold_source.draw_submitted_region_instances(), 0);
    assert_eq!(cold_region.active(), None);
    assert_eq!(
        cold_region.phase(),
        GaussianStreamingRegionPhase::UploadingInitial
    );
    assert!(cold_region.transition_cpu_ready());
    assert!(cold_region.transition_gpu_resident());
    assert!(!cold_region.draw_submitted());
    let cold_delta = delta_stats(&baseline.pixels, &cold.pixels);
    assert!(
        cold_delta.changed_pixels <= 2 && cold_delta.max_channel_delta <= 1,
        "GPU-cold Streamed SOG target leaked a partial shadow: {cold_delta:?}"
    );

    let active = capture_one_frame(&mut engine, "off-main SSOG active shadow frame");
    assert_pass_contract(
        &active,
        "off-main SSOG active shadow frame",
        false,
        ExpectedShadowPass::D2,
    );
    assert!(active.pass_names.contains(&"GS_Frame_Residency"));
    assert!(active.pass_names.contains(&"GS_Shadow_Projection"));
    assert!(active.pass_names.contains(&"GS_Shadow_2D_Raster"));
    assert!(!active.pass_names.contains(&"GS_Shadow_Cube_Raster"));
    let active_residency = engine
        .renderer
        .gaussian_residency_stats()
        .expect("active Streamed SOG residency stats missing");
    assert_eq!(
        active_residency.requested_units(),
        1,
        "{active_residency:?}"
    );
    assert_eq!(
        active_residency.uploaded_units(),
        0,
        "committed Streamed SOG active closure re-uploaded: {active_residency:?}"
    );
    assert_eq!(active_residency.deferred_units(), 0, "{active_residency:?}");
    let (active_source, active_region) = ssog_region(&engine);
    assert_eq!(active_source.demanded_region_instances(), 1);
    assert_eq!(active_source.cpu_ready_region_instances(), 1);
    assert_eq!(active_source.gpu_resident_region_instances(), 1);
    assert_eq!(
        active_region
            .active()
            .map(myth::GaussianStreamingRepresentationKey::level),
        Some(0)
    );
    assert_eq!(active_region.transition_target(), None);
    assert!(active_region.active_gpu_resident());
    assert_eq!(active_region.phase(), GaussianStreamingRegionPhase::Settled);

    let transition = assert_finite_nonzero_delta(
        &cold.pixels,
        &active.pixels,
        "off-main SSOG cold-target to next-frame active-shadow transition",
        8,
    );
    let active_shadow = assert_finite_nonzero_delta(
        &baseline.pixels,
        &active.pixels,
        "off-main SSOG active directional shadow",
        8,
    );
    let (darkened, brightened, baseline_luma, active_luma) = baseline
        .pixels
        .chunks_exact(4)
        .zip(active.pixels.chunks_exact(4))
        .fold(
            (0_usize, 0_usize, 0_u64, 0_u64),
            |(darkened, brightened, baseline_total, active_total), (off, on)| {
                let off_rgb = u16::from(off[0]) + u16::from(off[1]) + u16::from(off[2]);
                let on_rgb = u16::from(on[0]) + u16::from(on[1]) + u16::from(on[2]);
                (
                    darkened + usize::from(off_rgb >= on_rgb.saturating_add(6)),
                    brightened + usize::from(on_rgb >= off_rgb.saturating_add(6)),
                    baseline_total + u64::from(off_rgb),
                    active_total + u64::from(on_rgb),
                )
            },
        );
    eprintln!(
        "off-main SSOG shadow: darkened_pixels={darkened}, brightened_pixels={brightened}, baseline_luma={baseline_luma}, active_luma={active_luma}, transition={transition:?}, active={active_shadow:?}, bootstrap_stream={bootstrap_stats:?}, discovery_stream={discovery_stream:?}, cpu_ready_stream={cpu_ready_stream:?}, cold_residency={cold_residency:?}, active_residency={active_residency:?}"
    );
    assert!(
        darkened >= 8,
        "off-main Streamed SOG active closure did not robustly darken the mesh"
    );
    assert!(
        darkened > brightened,
        "off-main Streamed SOG shadow changed mostly toward brighter pixels"
    );
    assert!(
        active_luma < baseline_luma,
        "off-main Streamed SOG shadow did not reduce framebuffer luminance"
    );
}

#[test]
fn in_memory_cube_pmrem_lights_gaussians_and_rotation_changes_pixels() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let gaussian_asset = engine.assets.gaussian_assets.add(planar_gaussian_asset());
    let cube_image = engine.assets.images.add(deterministic_hdr_cube(16));
    let mut cube_texture = Texture::new_cube(Some("deterministic-native-ibl"), cube_image);
    cube_texture.color_space = ColorSpace::Linear;
    let cube_texture = engine.assets.textures.add(cube_texture);

    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    scene.environment.set_env_map(Some(cube_texture));
    scene.environment.set_base_cube_size(16);
    scene.environment.set_pmrem_size(16);
    scene.environment.set_intensity(1.0);
    let scene_id = scene.id();
    let gaussian = scene.add_gaussian_asset("in-memory-ibl-receiver", gaussian_asset);

    let mut ibl_off_settings = native_settings(0.12, 0.0, false);
    ibl_off_settings
        .material_mut()
        .set_roughness(0.38)
        .expect("fixture roughness is valid");
    assert!(scene.set_gaussian_native_surface(gaussian, ibl_off_settings));
    let ibl_off = capture(&mut engine, "in-memory IBL off");
    assert_pass_contract(
        &ibl_off,
        "in-memory IBL off",
        true,
        ExpectedShadowPass::None,
    );
    let max_mip = engine
        .renderer
        .published_environment_max_mip_level(scene_id)
        .expect("the in-memory cubemap must publish a PMREM before pixel comparison");
    eprintln!("in-memory IBL PMREM: published_max_mip={max_mip}");
    assert!(max_mip.is_finite() && max_mip >= 1.0, "max_mip={max_mip}");

    let mut ibl_on_settings = ibl_off_settings;
    ibl_on_settings
        .material_mut()
        .set_ibl_strength(2.4)
        .expect("fixture IBL strength is valid");
    assert!(
        engine
            .scene_manager
            .active_scene_mut()
            .unwrap()
            .set_gaussian_native_surface(gaussian, ibl_on_settings)
    );
    let ibl_unrotated = capture(&mut engine, "in-memory IBL unrotated");
    assert_pass_contract(
        &ibl_unrotated,
        "in-memory IBL unrotated",
        true,
        ExpectedShadowPass::None,
    );
    assert_finite_nonzero_delta(
        &ibl_off.pixels,
        &ibl_unrotated.pixels,
        "in-memory IBL contribution",
        64,
    );

    engine
        .scene_manager
        .active_scene_mut()
        .unwrap()
        .environment
        .rotation = std::f32::consts::FRAC_PI_2;
    let ibl_rotated = capture(&mut engine, "in-memory IBL rotated 90 degrees");
    assert_pass_contract(
        &ibl_rotated,
        "in-memory IBL rotated 90 degrees",
        true,
        ExpectedShadowPass::None,
    );
    assert_finite_nonzero_delta(
        &ibl_unrotated.pixels,
        &ibl_rotated.pixels,
        "in-memory IBL rotation",
        64,
    );
}

fn assert_strict_ambient_transition(
    off: GaussianNativeSurfaceSettings,
    on: GaussianNativeSurfaceSettings,
    expected_strength: f32,
) {
    assert_eq!(off.mode(), on.mode());
    assert_eq!(off.alpha_cutoff().to_bits(), on.alpha_cutoff().to_bits());
    let left = off.material();
    let right = on.material();
    for (left, right) in [
        (left.roughness(), right.roughness()),
        (left.metalness(), right.metalness()),
        (
            left.baked_radiance_strength(),
            right.baked_radiance_strength(),
        ),
        (left.direct_strength(), right.direct_strength()),
        (left.ibl_strength(), right.ibl_strength()),
    ] {
        assert_eq!(left.to_bits(), right.to_bits());
    }
    assert_eq!(left.ambient_strength().to_bits(), 0.0_f32.to_bits());
    assert_eq!(
        right.ambient_strength().to_bits(),
        expected_strength.to_bits()
    );
    assert_eq!(left.receive_shadows(), right.receive_shadows());
}

#[test]
fn ambient_only_ab_and_combined_native_lighting_produce_distinct_pixels() {
    const AMBIENT_COLOR: Vec3 = Vec3::new(0.18, 0.12, 0.08);
    const AMBIENT_STRENGTH: f32 = 1.35;
    const DIRECT_STRENGTH: f32 = 1.4;
    const DIRECT_INTENSITY: f32 = 0.75;
    const IBL_STRENGTH: f32 = 0.45;
    const ENVIRONMENT_INTENSITY: f32 = 1.0;

    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut engine = new_headless_engine();
    let gaussian_asset = engine.assets.gaussian_assets.add(planar_gaussian_asset());
    let cube_image = engine.assets.images.add(deterministic_hdr_cube(16));
    let mut cube_texture = Texture::new_cube(Some("combined-native-lighting-ibl"), cube_image);
    cube_texture.color_space = ColorSpace::Linear;
    let cube_texture = engine.assets.textures.add(cube_texture);

    let scene = engine.scene_manager.create_active();
    configure_common_scene(scene);
    scene.environment.set_env_map(Some(cube_texture));
    scene.environment.set_base_cube_size(16);
    scene.environment.set_pmrem_size(16);
    scene.environment.set_intensity(0.0);
    scene.environment.set_ambient_light(Vec3::ZERO);
    let scene_id = scene.id();
    let gaussian = scene.add_gaussian_asset("combined-native-lighting-plane", gaussian_asset);
    let light = scene.add_light(Light::new_directional(Vec3::new(1.0, 0.82, 0.64), 0.0));
    scene
        .edit_node(light)
        .set_position(3.0, 4.0, 5.0)
        .look_at(Vec3::ZERO);

    // The strict ambient A/B starts with both ambient inputs zero. Direct is
    // disabled at the light and material, while IBL is disabled at the
    // environment and material; the trained-radiance baseline remains fixed.
    let ambient_off_settings = native_settings(0.12, 0.0, false);
    assert!(scene.set_gaussian_native_surface(gaussian, ambient_off_settings));
    assert_eq!(
        scene.light(light).unwrap().intensity.to_bits(),
        0.0_f32.to_bits()
    );
    assert_eq!(scene.environment.intensity.to_bits(), 0.0_f32.to_bits());
    assert_eq!(scene.environment.ambient, Vec3::ZERO);
    let all_lighting_off = capture(&mut engine, "combined fixture lighting off");
    assert_pass_contract(
        &all_lighting_off,
        "combined fixture lighting off",
        true,
        ExpectedShadowPass::None,
    );

    let mut ambient_only_settings = ambient_off_settings;
    ambient_only_settings
        .material_mut()
        .set_ambient_strength(AMBIENT_STRENGTH)
        .expect("fixture ambient strength is valid");
    assert_strict_ambient_transition(
        ambient_off_settings,
        ambient_only_settings,
        AMBIENT_STRENGTH,
    );
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.environment.set_ambient_light(AMBIENT_COLOR);
        assert!(scene.set_gaussian_native_surface(gaussian, ambient_only_settings));
        assert_eq!(
            scene.light(light).unwrap().intensity.to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(scene.environment.intensity.to_bits(), 0.0_f32.to_bits());
        assert_eq!(scene.environment.ambient, AMBIENT_COLOR);
    }
    let ambient_only = capture(&mut engine, "ambient-only strict A/B on");
    assert_pass_contract(
        &ambient_only,
        "ambient-only strict A/B on",
        true,
        ExpectedShadowPass::None,
    );
    assert_finite_nonzero_delta(
        &all_lighting_off.pixels,
        &ambient_only.pixels,
        "ambient-only strict A/B",
        64,
    );

    let mut direct_only_settings = ambient_off_settings;
    direct_only_settings
        .material_mut()
        .set_direct_strength(DIRECT_STRENGTH)
        .expect("fixture direct strength is valid");
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.environment.set_ambient_light(Vec3::ZERO);
        scene.environment.set_intensity(0.0);
        scene.light_mut(light).unwrap().intensity = DIRECT_INTENSITY;
        assert!(scene.set_gaussian_native_surface(gaussian, direct_only_settings));
    }
    let direct_only = capture(&mut engine, "combined fixture direct-only");
    assert_pass_contract(
        &direct_only,
        "combined fixture direct-only",
        true,
        ExpectedShadowPass::None,
    );

    let mut ibl_only_settings = ambient_off_settings;
    ibl_only_settings
        .material_mut()
        .set_ibl_strength(IBL_STRENGTH)
        .expect("fixture IBL strength is valid");
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.light_mut(light).unwrap().intensity = 0.0;
        scene.environment.set_intensity(ENVIRONMENT_INTENSITY);
        assert!(scene.set_gaussian_native_surface(gaussian, ibl_only_settings));
    }
    let ibl_only = capture(&mut engine, "combined fixture IBL-only");
    assert_pass_contract(
        &ibl_only,
        "combined fixture IBL-only",
        true,
        ExpectedShadowPass::None,
    );
    assert!(
        engine
            .renderer
            .published_environment_max_mip_level(scene_id)
            .is_some(),
        "combined fixture PMREM was not published"
    );

    let mut combined_settings = ambient_off_settings;
    combined_settings
        .material_mut()
        .set_direct_strength(DIRECT_STRENGTH)
        .expect("fixture direct strength is valid");
    combined_settings
        .material_mut()
        .set_ibl_strength(IBL_STRENGTH)
        .expect("fixture IBL strength is valid");
    combined_settings
        .material_mut()
        .set_ambient_strength(AMBIENT_STRENGTH)
        .expect("fixture ambient strength is valid");
    {
        let scene = engine.scene_manager.active_scene_mut().unwrap();
        scene.light_mut(light).unwrap().intensity = DIRECT_INTENSITY;
        scene.environment.set_intensity(ENVIRONMENT_INTENSITY);
        scene.environment.set_ambient_light(AMBIENT_COLOR);
        assert!(scene.set_gaussian_native_surface(gaussian, combined_settings));
    }
    let combined = capture(&mut engine, "combined direct + IBL + ambient");
    assert_pass_contract(
        &combined,
        "combined direct + IBL + ambient",
        true,
        ExpectedShadowPass::None,
    );
    assert_finite_nonblack_capture(&combined, "combined direct + IBL + ambient");

    // These are image-distinctness gates only. Tone-mapped readback is not a
    // linear lighting buffer, so no additive relation is asserted.
    for (label, single) in [
        ("combined vs ambient-only", &ambient_only),
        ("combined vs direct-only", &direct_only),
        ("combined vs IBL-only", &ibl_only),
    ] {
        assert_finite_nonzero_delta(&single.pixels, &combined.pixels, label, 64);
    }
}
