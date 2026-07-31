//! Explicit, release-gated Gaussian image-quality capture.
//!
//! This module is compiled only for native `rdg_bench_support` builds. It
//! captures the linear HDR scene color directly from the RDG before Bloom,
//! tone mapping, or FXAA and therefore has no cost in the normal viewer or
//! shipping renderer.

use std::collections::BTreeSet;
use std::fs;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime};

use half::f16;
use image::ImageFormat;
use myth::gaussian::stream::GaussianRegionSelection;
use myth::prelude::*;
use myth::renderer::core::gpu::Tracked;
use myth::renderer::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, HookStage, PassNode, RdgAttemptOutcome, TextureNodeId,
};
use myth::{
    GaussianAppearanceEncoding, GaussianAsset, GaussianCompositingDomain, GaussianPageEncoding,
    GaussianRegionId, GaussianRepresentationId, GaussianStreamPageId, MgsRegionDemand,
    MythGaussianStreamSnapshot,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{
    DEFAULT_PROBE_TIMEOUT_SECS, PROBE_TIMEOUT_SECS_ENV, ProbeTelemetry,
    load_requested_gaussian_asset, read_probe_u64, wait_for_probe_settle,
};

const QUALITY_MANIFEST_ENV: &str = "MYTH_GAUSSIAN_QUALITY_PROBE";
const QUALITY_OUTPUT_ENV: &str = "MYTH_GAUSSIAN_QUALITY_OUTPUT";
const QUALITY_SCHEMA: &str = "myth.gaussian-quality-fixture.v1";
const QUALITY_STAGE: &str = "post-gaussian-composite-pre-post-process";
const QUALITY_PIXEL_FORMAT: &str = "rgba16float-le";
const QUALITY_COLOR_SPACE: &str = "linear";
const QUALITY_ALPHA: &str = "premultiplied";
const QUALITY_ROW_ORDER: &str = "top-to-bottom";
const QUALITY_SOURCE_TO_NODE_PLY_RDF: &str = "myth-gaussian-source-to-render-local-v1";
const QUALITY_SOURCE_TO_NODE_SPZ_RUB: &str = "spz-rub-to-myth-render-local-v1";
const QUALITY_EXR_PIXEL_FORMAT: &str = "rgba32float";
const BYTES_PER_PIXEL: u32 = 8;

#[derive(Debug, Deserialize)]
struct QualityFixture {
    schema: String,
    id: String,
    asset: QualityAsset,
    frame: QualityFrame,
    camera: QualityCamera,
    node: QualityNode,
    contract: QualityContract,
}

#[derive(Debug, Deserialize)]
struct QualityAsset {
    path: PathBuf,
    sha256: String,
    #[serde(default)]
    spz_untagged_source_frame: Option<QualitySpzUntaggedSourceFrame>,
    #[serde(default)]
    mgs_representation_level: Option<u32>,
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum QualitySpzUntaggedSourceFrame {
    OfficialRub,
    SplatTransformRawRdf,
}

impl QualitySpzUntaggedSourceFrame {
    const fn label(self) -> &'static str {
        match self {
            Self::OfficialRub => "official_rub",
            Self::SplatTransformRawRdf => "splat_transform_raw_rdf",
        }
    }
}

#[derive(Debug, Deserialize)]
struct QualityFrame {
    width: u32,
    height: u32,
    warmup_frames: usize,
}

#[derive(Debug, Deserialize)]
struct QualityCamera {
    projection: QualityProjection,
    position: [f32; 3],
    target: [f32; 3],
    up: [f32; 3],
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
enum QualityProjection {
    Perspective {
        vertical_fov_degrees: f32,
        near: f32,
    },
    Orthographic {
        height: f32,
        near: f32,
        far: f32,
    },
}

#[derive(Debug, Deserialize)]
struct QualityNode {
    position: [f32; 3],
    rotation_euler_radians: [f32; 3],
    scale: [f32; 3],
}

#[derive(Debug, Deserialize)]
struct QualityContract {
    stage: String,
    pixel_format: String,
    color_space: String,
    alpha: String,
    row_order: String,
    source_to_node: String,
    gaussian_compositing: QualityGaussianCompositing,
    background: [f32; 4],
}

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum QualityGaussianCompositing {
    ReferenceEncoded,
    LinearLight,
}

impl QualityGaussianCompositing {
    const fn label(self) -> &'static str {
        match self {
            Self::ReferenceEncoded => "reference_encoded",
            Self::LinearLight => "linear_light",
        }
    }

    const fn renderer_domain(self) -> GaussianCompositingDomain {
        match self {
            Self::ReferenceEncoded => GaussianCompositingDomain::ReferenceEncoded,
            Self::LinearLight => GaussianCompositingDomain::LinearLight,
        }
    }
}

#[derive(Debug, Serialize)]
struct QualityCaptureSidecar<'a> {
    schema: &'static str,
    fixture: &'a serde_json::Value,
    source_manifest: String,
    source_asset: String,
    source_asset_sha256: String,
    source_to_node: &'a str,
    gaussian_compositing: &'a str,
    myth_revision: Option<String>,
    myth_worktree_dirty: Option<bool>,
    captured_unix_ms: u128,
    adapter: Option<QualityAdapter>,
    artifact: QualityArtifact,
    observations: QualityObservations,
}

#[derive(Debug, Serialize)]
struct QualityAdapter {
    name: String,
    vendor: u32,
    device: u32,
    device_type: String,
    driver: String,
    driver_info: String,
    backend: String,
}

#[derive(Debug, Serialize)]
struct QualityArtifact {
    width: u32,
    height: u32,
    color_space: &'static str,
    alpha: &'static str,
    stage: &'static str,
    raw: QualityRawArtifact,
    exr: QualityExrArtifact,
}

#[derive(Debug, Serialize)]
struct QualityRawArtifact {
    file: String,
    sha256: String,
    pixel_format: &'static str,
    row_order: &'static str,
}

#[derive(Debug, Serialize)]
struct QualityExrArtifact {
    file: String,
    sha256: String,
    container: &'static str,
    pixel_format: &'static str,
    row_order: &'static str,
}

#[derive(Debug, Serialize)]
struct QualityObservations {
    splats: usize,
    nonzero_alpha_pixels: usize,
    min_rgba: [f32; 4],
    max_rgba: [f32; 4],
    asset: QualityAssetObservations,
    runtime: QualityRuntimeObservations,
}

#[derive(Debug, Serialize)]
struct QualityAssetObservations {
    format: &'static str,
    spz_untagged_source_frame: Option<&'static str>,
    source_basis: QualitySourceBasisObservation,
    appearance_encoding: &'static str,
    streaming_metadata: bool,
    page_count: usize,
    page_encodings: Vec<&'static str>,
}

#[derive(Debug, Serialize)]
struct QualitySourceBasisObservation {
    signed_axes: [i8; 3],
}

#[derive(Debug, Serialize)]
struct QualityRuntimeObservations {
    workset: QualityWorksetObservations,
    #[serde(skip_serializing_if = "Option::is_none")]
    mgs: Option<QualityMgsObservations>,
}

#[derive(Debug, Serialize)]
struct QualityWorksetObservations {
    count: u32,
    candidate_splats: u64,
    selected_splats: u64,
    capacity_splats: u64,
    dropped_splats: u64,
}

#[derive(Debug, Serialize)]
struct QualityMgsObservations {
    requested_representation_level: u32,
    adaptive_selections: Vec<QualityMgsAdaptiveSelection>,
    always_resident_representation_ids: Vec<u32>,
    selected_representation_ids: Vec<u32>,
    selected_page_ids: Vec<u32>,
    logical_splats: u64,
    demand_epoch: u64,
    cache_revision: u64,
}

#[derive(Clone, Copy, Debug, Serialize)]
struct QualityMgsAdaptiveSelection {
    region_id: u32,
    representation_id: u32,
}

struct QualityMgsSelection {
    requested_representation_level: u32,
    demands: Vec<MgsRegionDemand>,
    adaptive_selections: Vec<QualityMgsAdaptiveSelection>,
    always_resident_representations: Vec<GaussianRepresentationId>,
    selected_representation_ids: Vec<u32>,
    selected_page_ids: Vec<u32>,
    logical_splats: u64,
}

struct HdrReadbackTarget {
    buffer: Tracked<wgpu::Buffer>,
    buffer_size: u64,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
}

impl HdrReadbackTarget {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> myth::Result<Self> {
        let unpadded_bytes_per_row = width
            .checked_mul(BYTES_PER_PIXEL)
            .ok_or_else(|| quality_error("quality capture row byte size overflowed u32"))?;
        let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_bytes_per_row = unpadded_bytes_per_row
            .checked_add(alignment - 1)
            .map(|bytes| bytes / alignment * alignment)
            .ok_or_else(|| quality_error("quality capture row alignment overflowed u32"))?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .ok_or_else(|| quality_error("quality capture buffer size overflowed u64"))?;
        if buffer_size == 0 || buffer_size > device.limits().max_buffer_size {
            return Err(quality_error(format!(
                "quality capture buffer size {buffer_size} is not supported by the selected device"
            )));
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Gaussian Quality HDR Readback"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Ok(Self {
            buffer: Tracked::new(buffer),
            buffer_size,
            width,
            height,
            padded_bytes_per_row,
        })
    }

    fn read_tightly_packed(
        &self,
        device: &wgpu::Device,
        timeout: Duration,
    ) -> myth::Result<Vec<u8>> {
        let slice = self.buffer.slice(..);
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(timeout),
            })
            .map_err(|error| quality_error(format!("quality capture GPU poll failed: {error}")))?;
        receiver
            .recv_timeout(timeout)
            .map_err(|error| quality_error(format!("quality capture callback failed: {error}")))?
            .map_err(|error| quality_error(format!("quality capture map failed: {error}")))?;

        let mapped = slice.get_mapped_range();
        let unpadded_bytes_per_row = self.width * BYTES_PER_PIXEL;
        let capacity = usize::try_from(u64::from(unpadded_bytes_per_row) * u64::from(self.height))
            .map_err(|_| quality_error("quality capture output exceeds host usize"))?;
        let mut pixels = Vec::with_capacity(capacity);
        for row in 0..self.height {
            let start = usize::try_from(u64::from(row) * u64::from(self.padded_bytes_per_row))
                .map_err(|_| quality_error("quality capture row offset exceeds host usize"))?;
            let end = start + unpadded_bytes_per_row as usize;
            pixels.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        self.buffer.unmap();
        Ok(pixels)
    }
}

struct HdrReadbackPass {
    source: TextureNodeId,
    target: BufferNodeId,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
}

impl PassNode<'_> for HdrReadbackPass {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let source = ctx.get_texture(self.source);
        debug_assert_eq!(source.format(), wgpu::TextureFormat::Rgba16Float);
        debug_assert_eq!(source.width(), self.width);
        debug_assert_eq!(source.height(), self.height);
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
                    rows_per_image: Some(self.height),
                },
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }
}

pub(super) fn is_enabled() -> bool {
    std::env::var_os(QUALITY_MANIFEST_ENV).is_some()
}

pub(super) fn run() -> myth::Result<()> {
    let manifest_path = PathBuf::from(std::env::var_os(QUALITY_MANIFEST_ENV).ok_or_else(|| {
        quality_error(format!(
            "{QUALITY_MANIFEST_ENV} must name a fixture manifest"
        ))
    })?);
    let output_dir = PathBuf::from(std::env::var_os(QUALITY_OUTPUT_ENV).ok_or_else(|| {
        quality_error(format!(
            "{QUALITY_OUTPUT_ENV} must name an artifact directory"
        ))
    })?);
    let manifest_bytes = fs::read(&manifest_path).map_err(|error| {
        quality_error(format!(
            "failed to read quality fixture '{}': {error}",
            manifest_path.display()
        ))
    })?;
    let manifest_value: serde_json::Value =
        serde_json::from_slice(&manifest_bytes).map_err(|error| {
            quality_error(format!(
                "failed to parse quality fixture '{}': {error}",
                manifest_path.display()
            ))
        })?;
    let fixture: QualityFixture =
        serde_json::from_value(manifest_value.clone()).map_err(|error| {
            quality_error(format!(
                "invalid quality fixture '{}': {error}",
                manifest_path.display()
            ))
        })?;
    validate_fixture(&fixture)?;

    let asset_path = resolve_asset_path(&manifest_path, &fixture.asset.path)?;
    let asset_format = validate_quality_asset_path(&asset_path)?;
    validate_quality_asset_contract(&fixture, asset_format)?;
    let asset_sha256 = sha256_file(&asset_path)?;
    if !asset_sha256.eq_ignore_ascii_case(&fixture.asset.sha256) {
        return Err(quality_error(format!(
            "quality asset digest mismatch for '{}': expected {}, got {asset_sha256}",
            asset_path.display(),
            fixture.asset.sha256
        )));
    }

    let renderer_settings = RendererSettings {
        path: RenderPath::HighFidelity,
        vsync: false,
        gaussian_compositing_domain: fixture.contract.gaussian_compositing.renderer_domain(),
        ..Default::default()
    };
    let mut engine = Engine::new(RendererInitConfig::default(), renderer_settings);
    pollster::block_on(engine.init_headless(fixture.frame.width, fixture.frame.height, None))?;
    let _ = engine.renderer.set_rdg_gpu_timing_sample_interval(0);

    let mgs_runtime = (asset_format == "mgs")
        .then(tokio::runtime::Runtime::new)
        .transpose()
        .map_err(|error| {
            quality_error(format!(
                "failed to create the MGS quality I/O runtime: {error}"
            ))
        })?;
    let handle = load_quality_asset(
        &engine.assets,
        &asset_path,
        &fixture.asset,
        asset_format,
        mgs_runtime.as_ref(),
    )?;
    let (camera, camera_position, camera_target, cloud_node) = {
        let scene = engine.scene_manager.create_active();
        scene.background.set_mode(BackgroundMode::color_with_alpha(
            fixture.contract.background[0],
            fixture.contract.background[1],
            fixture.contract.background[2],
            fixture.contract.background[3],
        ));
        let cloud_node = scene.add_gaussian_asset("quality_fixture", handle);
        scene
            .edit_node(cloud_node)
            .set_position(
                fixture.node.position[0],
                fixture.node.position[1],
                fixture.node.position[2],
            )
            .set_rotation_euler(
                fixture.node.rotation_euler_radians[0],
                fixture.node.rotation_euler_radians[1],
                fixture.node.rotation_euler_radians[2],
            )
            .set_scale_xyz(
                fixture.node.scale[0],
                fixture.node.scale[1],
                fixture.node.scale[2],
            );
        let aspect = fixture.frame.width as f32 / fixture.frame.height as f32;
        let mut camera = match fixture.camera.projection {
            QualityProjection::Perspective {
                vertical_fov_degrees,
                near,
            } => Camera::new_perspective(vertical_fov_degrees, aspect, near),
            QualityProjection::Orthographic { height, near, far } => {
                // Fixture `height` is the full vertical span. Myth's camera
                // constructor names the same quantity `half_height`.
                Camera::new_orthographic(height * 0.5, aspect, near, far)
            }
        };
        camera.set_aa_mode(AntiAliasingMode::None);
        let camera = scene.add_camera(camera);
        let position = Vec3::from_array(fixture.camera.position);
        let target = Vec3::from_array(fixture.camera.target);
        scene
            .edit_node(camera)
            .set_position(position.x, position.y, position.z)
            .look_at(target);
        scene.active_camera = Some(camera);
        (camera, position, target, cloud_node)
    };

    let timeout = Duration::from_secs(read_probe_u64(
        PROBE_TIMEOUT_SECS_ENV,
        DEFAULT_PROBE_TIMEOUT_SECS,
        false,
    ));
    let load_started = Instant::now();
    while engine.assets.gaussian_assets.get(handle).is_none() {
        engine.update(1.0 / 60.0);
        if let Some(error) = engine.assets.gaussian_assets.get_error(handle) {
            return Err(quality_error(format!(
                "quality asset load failed for '{}': {error}",
                asset_path.display()
            )));
        }
        if load_started.elapsed() >= timeout {
            return Err(quality_error(format!(
                "quality asset did not load within {:.1}s",
                timeout.as_secs_f64()
            )));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    let loaded_asset = engine
        .assets
        .gaussian_assets
        .get(handle)
        .ok_or_else(|| quality_error("quality asset disappeared after loading"))?;
    let splats = loaded_asset.num_points();
    if splats == 0 {
        return Err(quality_error("quality asset contains no splats"));
    }
    validate_asset_source_contract(
        &loaded_asset,
        asset_format,
        &fixture.contract.source_to_node,
    )?;
    let asset_observations = inspect_asset(&loaded_asset, asset_format, &fixture.asset);
    let mgs_selection = fixture
        .asset
        .mgs_representation_level
        .map(|level| {
            let snapshot = engine
                .assets
                .myth_gaussian_stream_snapshot(handle)
                .ok_or_else(|| {
                    quality_error(
                        "MGS quality fixture loaded without a Myth Gaussian Stream snapshot",
                    )
                })?;
            prepare_mgs_selection(&snapshot, level)
        })
        .transpose()?;

    let mut telemetry = ProbeTelemetry::default();
    if let Some(selection) = &mgs_selection {
        pin_mgs_selection(
            &engine.assets,
            handle,
            selection,
            mgs_runtime
                .as_ref()
                .expect("MGS selection requires its I/O runtime"),
            timeout,
        )?;
    } else {
        wait_for_probe_settle(
            &mut engine,
            handle,
            camera,
            camera_position,
            camera_target,
            timeout,
            1,
            &mut telemetry,
        )?;
    }
    for _ in 0..fixture.frame.warmup_frames {
        if let Some(selection) = &mgs_selection {
            pin_mgs_selection(
                &engine.assets,
                handle,
                selection,
                mgs_runtime
                    .as_ref()
                    .expect("MGS selection requires its I/O runtime"),
                timeout,
            )?;
        }
        super::drive_probe_frame(&mut engine, camera, camera_position, camera_target)?;
    }

    // Reassert the fixture node transform after any scene update callbacks.
    if let Some(scene) = engine.scene_manager.active_scene_mut() {
        scene
            .edit_node(cloud_node)
            .set_position(
                fixture.node.position[0],
                fixture.node.position[1],
                fixture.node.position[2],
            )
            .set_rotation_euler(
                fixture.node.rotation_euler_radians[0],
                fixture.node.rotation_euler_radians[1],
                fixture.node.rotation_euler_radians[2],
            )
            .set_scale_xyz(
                fixture.node.scale[0],
                fixture.node.scale[1],
                fixture.node.scale[2],
            );
    }
    engine.update(1.0 / 60.0);
    let capture_mgs_snapshot = if let Some(selection) = &mgs_selection {
        Some(pin_mgs_selection(
            &engine.assets,
            handle,
            selection,
            mgs_runtime
                .as_ref()
                .expect("MGS selection requires its I/O runtime"),
            timeout,
        )?)
    } else {
        None
    };

    let device = engine
        .renderer
        .device()
        .ok_or_else(|| quality_error("quality renderer is not initialized"))?;
    let target = HdrReadbackTarget::new(device, fixture.frame.width, fixture.frame.height)?;
    let pass_target = &target;
    let composer = engine
        .compose_frame()
        .ok_or_else(|| quality_error("quality fixture has no renderable active camera"))?;
    composer
        .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
            let source = blackboard
                .scene_color
                .expect("HighFidelity quality capture requires linear HDR scene color");
            graph.add_pass("Gaussian_Quality_HDR_Readback", |builder| {
                builder.read_texture(source);
                builder.mark_side_effect();
                let target = builder.write_external_buffer(
                    "Gaussian_Quality_HDR_Readback_Buffer",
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
                        width: pass_target.width,
                        height: pass_target.height,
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
        .ok_or_else(|| quality_error("quality frame produced no RDG diagnostics"))?;
    if diagnostics.outcome() != RdgAttemptOutcome::Submitted || !diagnostics.queue_submitted() {
        return Err(quality_error(format!(
            "quality frame was not submitted: {:?}",
            diagnostics.outcome()
        )));
    }
    let device = engine
        .renderer
        .device()
        .ok_or_else(|| quality_error("quality renderer disappeared after submission"))?;
    let pixels = target.read_tightly_packed(device, timeout)?;
    let mgs_observations = mgs_selection
        .as_ref()
        .map(|selection| {
            // The normal renderer is still allowed to issue its camera-driven
            // next demand while composing the benchmark frame. The composer
            // captured the explicitly pinned snapshot above; repin afterward
            // so the recorded terminal state is exact and settled as well.
            pin_mgs_selection(
                &engine.assets,
                handle,
                selection,
                mgs_runtime
                    .as_ref()
                    .expect("MGS selection requires its I/O runtime"),
                timeout,
            )?;
            let captured = capture_mgs_snapshot.as_ref().ok_or_else(|| {
                quality_error("MGS capture lost its explicitly pinned stream snapshot")
            })?;
            Ok::<_, myth::errors::Error>(mgs_observations(selection, captured))
        })
        .transpose()?;
    let workset = engine
        .renderer
        .gaussian_workset_stats()
        .ok_or_else(|| quality_error("quality frame produced no Gaussian workset diagnostics"))?;
    if let Some(selection) = &mgs_selection {
        validate_mgs_workset(
            selection,
            workset.candidate_splats(),
            workset.selected_splats(),
            workset.dropped_splats(),
        )?;
    }
    let runtime_observations = QualityRuntimeObservations {
        workset: QualityWorksetObservations {
            count: workset.workset_count(),
            candidate_splats: workset.candidate_splats(),
            selected_splats: workset.selected_splats(),
            capacity_splats: workset.capacity_splats(),
            dropped_splats: workset.dropped_splats(),
        },
        mgs: mgs_observations,
    };
    let observations = inspect_pixels(
        &pixels,
        fixture.frame.width,
        fixture.frame.height,
        splats,
        asset_observations,
        runtime_observations,
    )?;

    if output_dir.exists()
        && (output_dir.join(format!("{}.rgba16f", fixture.id)).exists()
            || output_dir.join(format!("{}.exr", fixture.id)).exists()
            || output_dir.join(format!("{}.json", fixture.id)).exists())
    {
        return Err(quality_error(format!(
            "quality output for '{}' already exists in '{}'; use a fresh artifact directory",
            fixture.id,
            output_dir.display()
        )));
    }
    fs::create_dir_all(&output_dir).map_err(|error| {
        quality_error(format!(
            "failed to create quality output '{}': {error}",
            output_dir.display()
        ))
    })?;
    let raw_name = format!("{}.rgba16f", fixture.id);
    let exr_name = format!("{}.exr", fixture.id);
    let sidecar_name = format!("{}.json", fixture.id);
    let raw_path = output_dir.join(&raw_name);
    let exr_path = output_dir.join(&exr_name);
    fs::write(&raw_path, &pixels)
        .map_err(|error| quality_error(format!("failed to write quality raw artifact: {error}")))?;
    write_exr(
        &exr_path,
        &pixels,
        fixture.frame.width,
        fixture.frame.height,
    )?;

    let adapter = engine
        .renderer
        .wgpu_ctx()
        .and_then(|context| context.adapter_info())
        .map(|info| QualityAdapter {
            name: info.name.clone(),
            vendor: info.vendor,
            device: info.device,
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            backend: format!("{:?}", info.backend),
        });
    let sidecar = QualityCaptureSidecar {
        schema: "myth.gaussian-quality-capture.v1",
        fixture: &manifest_value,
        source_manifest: display_absolute(&manifest_path),
        source_asset: display_absolute(&asset_path),
        source_asset_sha256: asset_sha256,
        source_to_node: &fixture.contract.source_to_node,
        gaussian_compositing: fixture.contract.gaussian_compositing.label(),
        myth_revision: git_output(["rev-parse", "HEAD"]),
        myth_worktree_dirty: git_output(["status", "--porcelain"]).map(|status| !status.is_empty()),
        captured_unix_ms: SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis(),
        adapter,
        artifact: QualityArtifact {
            width: fixture.frame.width,
            height: fixture.frame.height,
            color_space: QUALITY_COLOR_SPACE,
            alpha: QUALITY_ALPHA,
            stage: QUALITY_STAGE,
            raw: QualityRawArtifact {
                file: raw_name,
                sha256: sha256_hex(&pixels),
                pixel_format: QUALITY_PIXEL_FORMAT,
                row_order: QUALITY_ROW_ORDER,
            },
            exr: QualityExrArtifact {
                file: exr_name,
                sha256: sha256_file(&exr_path)?,
                container: "openexr",
                pixel_format: QUALITY_EXR_PIXEL_FORMAT,
                row_order: QUALITY_ROW_ORDER,
            },
        },
        observations,
    };
    let sidecar_json = serde_json::to_vec_pretty(&sidecar)
        .map_err(|error| quality_error(format!("failed to encode quality sidecar: {error}")))?;
    fs::write(output_dir.join(&sidecar_name), sidecar_json)
        .map_err(|error| quality_error(format!("failed to write quality sidecar: {error}")))?;

    println!(
        "GAUSSIAN_QUALITY_CAPTURE version=1 fixture={:?} gaussian_compositing={} splats={} width={} height={} nonzero_alpha_pixels={} raw={:?} exr={:?} sidecar={:?}",
        fixture.id,
        fixture.contract.gaussian_compositing.label(),
        splats,
        fixture.frame.width,
        fixture.frame.height,
        sidecar.observations.nonzero_alpha_pixels,
        output_dir
            .join(&sidecar.artifact.raw.file)
            .display()
            .to_string(),
        output_dir
            .join(&sidecar.artifact.exr.file)
            .display()
            .to_string(),
        output_dir.join(sidecar_name).display().to_string(),
    );
    Ok(())
}

fn validate_fixture(fixture: &QualityFixture) -> myth::Result<()> {
    if fixture.schema != QUALITY_SCHEMA {
        return Err(quality_error(format!(
            "unsupported quality fixture schema {:?}",
            fixture.schema
        )));
    }
    if fixture.id.is_empty()
        || !fixture
            .id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(quality_error(
            "quality fixture id must contain only ASCII letters, digits, '-' or '_'",
        ));
    }
    if fixture.frame.width == 0
        || fixture.frame.height == 0
        || fixture.frame.width > 4096
        || fixture.frame.height > 4096
    {
        return Err(quality_error(
            "quality fixture dimensions must be within 1..=4096",
        ));
    }
    if fixture.frame.warmup_frames > 120 {
        return Err(quality_error(
            "quality fixture warmup_frames must not exceed 120",
        ));
    }
    if fixture.contract.stage != QUALITY_STAGE
        || fixture.contract.pixel_format != QUALITY_PIXEL_FORMAT
        || fixture.contract.color_space != QUALITY_COLOR_SPACE
        || fixture.contract.alpha != QUALITY_ALPHA
        || fixture.contract.row_order != QUALITY_ROW_ORDER
        || !matches!(
            fixture.contract.source_to_node.as_str(),
            QUALITY_SOURCE_TO_NODE_PLY_RDF | QUALITY_SOURCE_TO_NODE_SPZ_RUB
        )
    {
        return Err(quality_error(
            "quality fixture contract does not match Myth's Gaussian source basis and linear premultiplied pre-tone RGBA16F capture",
        ));
    }
    if fixture
        .contract
        .background
        .iter()
        .any(|channel| channel.to_bits() != 0.0f32.to_bits())
    {
        return Err(quality_error(
            "primary Gaussian quality fixtures require a transparent-black background",
        ));
    }
    let finite_vectors = [
        fixture.camera.position,
        fixture.camera.target,
        fixture.camera.up,
        fixture.node.position,
        fixture.node.rotation_euler_radians,
        fixture.node.scale,
    ];
    if !finite_vectors.into_iter().flatten().all(f32::is_finite) {
        return Err(quality_error(
            "quality fixture contains a non-finite camera or node value",
        ));
    }
    if fixture.camera.up.map(f32::to_bits) != [0.0f32.to_bits(), 1.0f32.to_bits(), 0.0f32.to_bits()]
    {
        return Err(quality_error(
            "the current quality runner requires the canonical +Y camera up vector",
        ));
    }
    if Vec3::from_array(fixture.camera.position)
        .distance_squared(Vec3::from_array(fixture.camera.target))
        <= 1e-8
    {
        return Err(quality_error(
            "quality fixture camera position and target must differ",
        ));
    }
    if !fixture.node.scale.into_iter().all(|scale| scale > 0.0) {
        return Err(quality_error(
            "quality fixture node scale must be strictly positive",
        ));
    }
    match fixture.camera.projection {
        QualityProjection::Perspective {
            vertical_fov_degrees,
            near,
        } if vertical_fov_degrees > 0.0 && vertical_fov_degrees < 180.0 && near > 0.0 => {}
        QualityProjection::Orthographic { height, near, far }
            if height > 0.0 && near > 0.0 && far > near => {}
        _ => {
            return Err(quality_error(
                "quality fixture contains invalid projection parameters",
            ));
        }
    }
    Ok(())
}

fn resolve_asset_path(manifest: &Path, relative: &Path) -> myth::Result<PathBuf> {
    let parent = manifest.parent().ok_or_else(|| {
        quality_error(format!(
            "quality manifest '{}' has no parent directory",
            manifest.display()
        ))
    })?;
    parent.join(relative).canonicalize().map_err(|error| {
        quality_error(format!(
            "failed to resolve quality asset '{}' relative to '{}': {error}",
            relative.display(),
            manifest.display()
        ))
    })
}

fn validate_quality_asset_path(path: &Path) -> myth::Result<&'static str> {
    let extension = path
        .extension()
        .and_then(|extension| extension.to_str())
        .ok_or_else(|| {
            quality_error(format!(
                "quality asset '{}' must have a .sog, .ply, .spz, or .mgs extension",
                path.display()
            ))
        })?;
    if extension.eq_ignore_ascii_case("sog") {
        Ok("sog")
    } else if extension.eq_ignore_ascii_case("ply") {
        Ok("ply")
    } else if extension.eq_ignore_ascii_case("spz") {
        Ok("spz")
    } else if extension.eq_ignore_ascii_case("mgs") {
        Ok("mgs")
    } else {
        Err(quality_error(format!(
            "unsupported quality asset extension '.{extension}' for '{}'; expected .sog, .ply, .spz, or .mgs",
            path.display()
        )))
    }
}

fn validate_quality_asset_contract(fixture: &QualityFixture, format: &str) -> myth::Result<()> {
    match (format, fixture.asset.mgs_representation_level) {
        ("mgs", None) => {
            return Err(quality_error(
                ".mgs quality fixtures require asset.mgs_representation_level",
            ));
        }
        ("mgs", Some(_)) | (_, None) => {}
        (_, Some(_)) => {
            return Err(quality_error(
                "asset.mgs_representation_level is only valid for .mgs fixtures",
            ));
        }
    }
    let spz_policy = fixture.asset.spz_untagged_source_frame;
    let source_contract = fixture.contract.source_to_node.as_str();
    match (format, spz_policy, source_contract) {
        ("sog" | "ply" | "mgs", None, QUALITY_SOURCE_TO_NODE_PLY_RDF)
        | (
            "spz",
            None | Some(QualitySpzUntaggedSourceFrame::OfficialRub),
            QUALITY_SOURCE_TO_NODE_SPZ_RUB,
        )
        | (
            "spz",
            Some(QualitySpzUntaggedSourceFrame::SplatTransformRawRdf),
            QUALITY_SOURCE_TO_NODE_PLY_RDF,
        ) => Ok(()),
        ("sog" | "ply" | "mgs", Some(_), _) => Err(quality_error(
            "asset.spz_untagged_source_frame is only valid for .spz fixtures",
        )),
        ("spz", Some(QualitySpzUntaggedSourceFrame::SplatTransformRawRdf), _) => {
            Err(quality_error(
                "SplatTransform raw-RDF SPZ fixtures require the myth-gaussian-source-to-render-local-v1 source contract",
            ))
        }
        ("spz", _, _) => Err(quality_error(
            "official/default RUB SPZ fixtures require the spz-rub-to-myth-render-local-v1 source contract",
        )),
        _ => Err(quality_error(format!(
            "quality fixture source-to-node contract {source_contract:?} is incompatible with .{format} storage"
        ))),
    }
}

fn load_quality_asset(
    assets: &AssetServer,
    path: &Path,
    asset: &QualityAsset,
    format: &str,
    mgs_runtime: Option<&tokio::runtime::Runtime>,
) -> myth::Result<myth::GaussianAssetHandle> {
    if format == "mgs" {
        let runtime = mgs_runtime
            .ok_or_else(|| quality_error("MGS quality fixture has no async I/O runtime"))?;
        return runtime
            .block_on(assets.load_myth_gaussian_stream_async(path.to_path_buf()))
            .map_err(|error| {
                quality_error(format!(
                    "failed to load MGS quality asset '{}': {error}",
                    path.display()
                ))
            });
    }
    if format != "spz" {
        return Ok(load_requested_gaussian_asset(assets, path));
    }

    #[cfg(feature = "3dgs-spz")]
    {
        let untagged_source_frame = match asset
            .spz_untagged_source_frame
            .unwrap_or(QualitySpzUntaggedSourceFrame::OfficialRub)
        {
            QualitySpzUntaggedSourceFrame::OfficialRub => myth::SpzUntaggedSourceFrame::OfficialRub,
            QualitySpzUntaggedSourceFrame::SplatTransformRawRdf => {
                myth::SpzUntaggedSourceFrame::SplatTransformRawRdf
            }
        };
        Ok(assets.load_gaussian_spz_with_options(
            path.to_path_buf(),
            myth::SpzLoadOptions {
                untagged_source_frame,
            },
        ))
    }

    #[cfg(not(feature = "3dgs-spz"))]
    {
        let _ = (assets, path, asset);
        Err(quality_error(
            "SPZ quality fixtures require the 3dgs-spz feature",
        ))
    }
}

fn prepare_mgs_selection(
    snapshot: &MythGaussianStreamSnapshot,
    requested_level: u32,
) -> myth::Result<QualityMgsSelection> {
    let manifest = snapshot.manifest();
    let mut demands = Vec::new();
    let mut adaptive_selections = Vec::new();
    let mut always_resident_representations = Vec::new();
    let mut selected_representations = BTreeSet::new();
    let mut selected_pages = BTreeSet::new();
    let mut logical_splats = 0_u64;

    for (region_index, region) in manifest.regions().iter().enumerate() {
        let region_index = u32::try_from(region_index)
            .map_err(|_| quality_error("MGS quality fixture Region index exceeds u32"))?;
        let region_id = GaussianRegionId::new(region_index);
        let representation = match region.selection() {
            GaussianRegionSelection::AlwaysResident { representation } => {
                always_resident_representations.push(*representation);
                *representation
            }
            GaussianRegionSelection::Adaptive { representations } => {
                let mut matches = representations.iter().copied().filter(|representation| {
                    manifest
                        .representation(*representation)
                        .is_some_and(|descriptor| descriptor.level() == requested_level)
                });
                let representation = matches.next().ok_or_else(|| {
                    quality_error(format!(
                        "MGS adaptive Region {region_index} has no Representation at requested level {requested_level}"
                    ))
                })?;
                if matches.next().is_some() {
                    return Err(quality_error(format!(
                        "MGS adaptive Region {region_index} has more than one Representation at requested level {requested_level}"
                    )));
                }
                demands.push(MgsRegionDemand::new(region_id, representation));
                adaptive_selections.push(QualityMgsAdaptiveSelection {
                    region_id: region_index,
                    representation_id: representation.index(),
                });
                representation
            }
        };

        let descriptor = manifest.representation(representation).ok_or_else(|| {
            quality_error(format!(
                "MGS quality selection references absent Representation {}",
                representation.index()
            ))
        })?;
        logical_splats = logical_splats
            .checked_add(descriptor.splat_count())
            .ok_or_else(|| {
                quality_error("MGS quality selection logical splat count overflowed u64")
            })?;
        selected_representations.insert(representation.index());
        for span_id in descriptor.spans() {
            let span = manifest.span(*span_id).ok_or_else(|| {
                quality_error(format!(
                    "MGS quality selection references absent Span {}",
                    span_id.index()
                ))
            })?;
            selected_pages.insert(span.page().index());
        }
    }

    if demands.is_empty() {
        for representation in &always_resident_representations {
            let descriptor = manifest.representation(*representation).ok_or_else(|| {
                quality_error("static MGS quality selection references an absent Representation")
            })?;
            if descriptor.level() != requested_level {
                return Err(quality_error(format!(
                    "static MGS quality Representation {} declares level {}, requested level \
                     {requested_level}",
                    representation.index(),
                    descriptor.level()
                )));
            }
        }
    }
    let snapshot_always = snapshot.always_resident();
    if snapshot_always != always_resident_representations {
        return Err(quality_error(format!(
            "MGS bootstrap always-resident selection differs from its manifest: expected {:?}, got {:?}",
            always_resident_representations
                .iter()
                .map(|id| id.index())
                .collect::<Vec<_>>(),
            snapshot_always
                .iter()
                .map(|id| id.index())
                .collect::<Vec<_>>()
        )));
    }

    Ok(QualityMgsSelection {
        requested_representation_level: requested_level,
        demands,
        adaptive_selections,
        always_resident_representations,
        selected_representation_ids: selected_representations.into_iter().collect(),
        selected_page_ids: selected_pages.into_iter().collect(),
        logical_splats,
    })
}

fn pin_mgs_selection(
    assets: &AssetServer,
    handle: myth::GaussianAssetHandle,
    selection: &QualityMgsSelection,
    runtime: &tokio::runtime::Runtime,
    timeout: Duration,
) -> myth::Result<MythGaussianStreamSnapshot> {
    let started = Instant::now();
    if selection.demands.is_empty() {
        loop {
            let snapshot = assets
                .myth_gaussian_stream_snapshot(handle)
                .ok_or_else(|| {
                    quality_error("static MGS quality stream snapshot disappeared before capture")
                })?;
            let pages_ready = selection.selected_page_ids.iter().all(|page_id| {
                snapshot
                    .ready_pages()
                    .binary_search(&GaussianStreamPageId::new(*page_id))
                    .is_ok()
            });
            if snapshot.is_settled()
                && snapshot.active_adaptive().is_empty()
                && snapshot.always_resident() == selection.always_resident_representations
                && pages_ready
            {
                return Ok(snapshot);
            }
            if snapshot.is_settled() {
                return Err(quality_error(format!(
                    "static MGS quality stream settled to the wrong bootstrap selection: \
                     expected Representations {:?} and Pages {:?}, got Representations {:?} and \
                     Pages {:?}",
                    selection
                        .always_resident_representations
                        .iter()
                        .map(|id| id.index())
                        .collect::<Vec<_>>(),
                    selection.selected_page_ids,
                    snapshot
                        .always_resident()
                        .iter()
                        .map(|id| id.index())
                        .collect::<Vec<_>>(),
                    snapshot
                        .ready_pages()
                        .iter()
                        .map(|id| id.index())
                        .collect::<Vec<_>>()
                )));
            }
            if started.elapsed() >= timeout {
                return Err(quality_error(format!(
                    "static MGS quality bootstrap did not settle within {:.1}s",
                    timeout.as_secs_f64()
                )));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    loop {
        let before = assets
            .myth_gaussian_stream_snapshot(handle)
            .ok_or_else(|| quality_error("MGS quality stream snapshot disappeared before pin"))?;
        let epoch = before
            .latest_requested_epoch()
            .max(before.demand_epoch())
            .checked_add(1)
            .ok_or_else(|| quality_error("MGS quality demand epoch overflowed u64"))?;
        let accepted = runtime
            .block_on(assets.submit_myth_gaussian_stream_demands(handle, epoch, &selection.demands))
            .map_err(|error| quality_error(format!("MGS quality demand failed: {error}")))?;
        let snapshot = assets
            .myth_gaussian_stream_snapshot(handle)
            .ok_or_else(|| quality_error("MGS quality stream snapshot disappeared after pin"))?;

        if accepted
            && snapshot.demand_epoch() == epoch
            && snapshot.latest_requested_epoch() == epoch
            && snapshot.is_settled()
            && snapshot.active_adaptive()
                == selection
                    .demands
                    .iter()
                    .map(|demand| (demand.region(), demand.representation()))
                    .collect::<Vec<_>>()
            && selection.selected_page_ids.iter().all(|page_id| {
                snapshot
                    .ready_pages()
                    .binary_search(&GaussianStreamPageId::new(*page_id))
                    .is_ok()
            })
        {
            return Ok(snapshot);
        }

        if accepted && snapshot.latest_requested_epoch() == epoch && snapshot.is_settled() {
            return Err(quality_error(format!(
                "MGS quality pin settled to the wrong selection at epoch {epoch}: expected {:?}, got {:?}, ready Pages {:?}",
                selection
                    .adaptive_selections
                    .iter()
                    .map(|value| (value.region_id, value.representation_id))
                    .collect::<Vec<_>>(),
                snapshot
                    .active_adaptive()
                    .iter()
                    .map(|(region, representation)| (region.index(), representation.index()))
                    .collect::<Vec<_>>(),
                snapshot
                    .ready_pages()
                    .iter()
                    .map(|page| page.index())
                    .collect::<Vec<_>>()
            )));
        }
        if started.elapsed() >= timeout {
            return Err(quality_error(format!(
                "MGS quality selection did not pin and settle within {:.1}s; latest epoch {}, published epoch {}, pending={}, active={:?}",
                timeout.as_secs_f64(),
                snapshot.latest_requested_epoch(),
                snapshot.demand_epoch(),
                snapshot.has_pending_work(),
                snapshot
                    .active_adaptive()
                    .iter()
                    .map(|(region, representation)| (region.index(), representation.index()))
                    .collect::<Vec<_>>()
            )));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn mgs_observations(
    selection: &QualityMgsSelection,
    snapshot: &MythGaussianStreamSnapshot,
) -> QualityMgsObservations {
    QualityMgsObservations {
        requested_representation_level: selection.requested_representation_level,
        adaptive_selections: selection.adaptive_selections.clone(),
        always_resident_representation_ids: selection
            .always_resident_representations
            .iter()
            .map(|id| id.index())
            .collect(),
        selected_representation_ids: selection.selected_representation_ids.clone(),
        selected_page_ids: selection.selected_page_ids.clone(),
        logical_splats: selection.logical_splats,
        demand_epoch: snapshot.demand_epoch(),
        cache_revision: snapshot.cache_revision(),
    }
}

fn validate_mgs_workset(
    selection: &QualityMgsSelection,
    candidate_splats: u64,
    selected_splats: u64,
    dropped_splats: u64,
) -> myth::Result<()> {
    if dropped_splats != 0 {
        return Err(quality_error(format!(
            "MGS quality workset dropped {dropped_splats} splats; exact level capture requires zero drops"
        )));
    }
    if candidate_splats != selection.logical_splats || selected_splats != selection.logical_splats {
        return Err(quality_error(format!(
            "MGS quality workset does not contain the exact requested selection: expected {} logical splats, candidate={candidate_splats}, selected={selected_splats}; the fixture camera/frustum may exclude one or more selected Regions",
            selection.logical_splats
        )));
    }
    Ok(())
}

fn inspect_asset(
    asset: &GaussianAsset,
    format: &'static str,
    fixture_asset: &QualityAsset,
) -> QualityAssetObservations {
    let mut page_encodings = Vec::new();
    for page in asset.pages() {
        let encoding = match page.encoding() {
            GaussianPageEncoding::MythPackedV1(_) => "myth-packed-v1",
            GaussianPageEncoding::CodebookQ16(_) => "codebook-q16",
        };
        if !page_encodings.contains(&encoding) {
            page_encodings.push(encoding);
        }
    }
    page_encodings.sort_unstable();
    let appearance_encoding = match asset.settings().appearance_encoding {
        GaussianAppearanceEncoding::Gamma22 => "gamma22",
        GaussianAppearanceEncoding::Linear => "linear",
    };
    QualityAssetObservations {
        format,
        spz_untagged_source_frame: fixture_asset
            .spz_untagged_source_frame
            .or((format == "spz").then_some(QualitySpzUntaggedSourceFrame::OfficialRub))
            .map(QualitySpzUntaggedSourceFrame::label),
        source_basis: QualitySourceBasisObservation {
            signed_axes: asset.source_basis().signed_axes(),
        },
        appearance_encoding,
        streaming_metadata: asset.is_streaming_metadata(),
        page_count: asset.pages().len(),
        page_encodings,
    }
}

fn validate_asset_source_contract(
    asset: &GaussianAsset,
    format: &str,
    contract: &str,
) -> myth::Result<()> {
    match contract {
        QUALITY_SOURCE_TO_NODE_PLY_RDF if matches!(format, "sog" | "ply" | "mgs") => {}
        QUALITY_SOURCE_TO_NODE_PLY_RDF | QUALITY_SOURCE_TO_NODE_SPZ_RUB if format == "spz" => {}
        QUALITY_SOURCE_TO_NODE_PLY_RDF | QUALITY_SOURCE_TO_NODE_SPZ_RUB => {
            return Err(quality_error(format!(
                "quality fixture source-to-node contract {contract:?} is incompatible with .{format} storage"
            )));
        }
        _ => {
            return Err(quality_error(format!(
                "unsupported Gaussian source-to-node contract {contract:?}"
            )));
        }
    }
    // All current file loaders normalize their decoded page coordinates to
    // PLY/RDF and retain the final RDF -> Myth render-local mapping on the
    // asset. `source_to_node` describes the *file storage* adapter used by the
    // external oracle; SPZ/RUB therefore has an identity storage adapter even
    // though the normalized Myth asset still reports Rx(pi) here.
    let expected = [1, -2, -3];
    let actual = asset.source_basis().signed_axes();
    if actual != expected {
        return Err(quality_error(format!(
            "quality fixture source-to-node contract {contract:?} expects signed axes {expected:?}, but the loaded asset reports {actual:?}"
        )));
    }
    Ok(())
}

fn inspect_pixels(
    bytes: &[u8],
    width: u32,
    height: u32,
    splats: usize,
    asset: QualityAssetObservations,
    runtime: QualityRuntimeObservations,
) -> myth::Result<QualityObservations> {
    let expected =
        usize::try_from(u64::from(width) * u64::from(height) * u64::from(BYTES_PER_PIXEL))
            .map_err(|_| quality_error("quality capture byte count exceeds host usize"))?;
    if bytes.len() != expected || !bytes.len().is_multiple_of(8) {
        return Err(quality_error(format!(
            "quality capture returned {} bytes, expected {expected}",
            bytes.len()
        )));
    }
    let mut min_rgba = [f32::INFINITY; 4];
    let mut max_rgba = [f32::NEG_INFINITY; 4];
    let mut nonzero_alpha_pixels = 0usize;
    for pixel in bytes.chunks_exact(8) {
        for channel in 0..4 {
            let offset = channel * 2;
            let value =
                f16::from_bits(u16::from_le_bytes([pixel[offset], pixel[offset + 1]])).to_f32();
            if !value.is_finite() {
                return Err(quality_error(format!(
                    "quality capture contains a non-finite value in channel {channel}"
                )));
            }
            if value < -1e-4 {
                return Err(quality_error(format!(
                    "quality capture contains a negative linear value {value} in channel {channel}"
                )));
            }
            min_rgba[channel] = min_rgba[channel].min(value);
            max_rgba[channel] = max_rgba[channel].max(value);
        }
        let alpha = f16::from_bits(u16::from_le_bytes([pixel[6], pixel[7]])).to_f32();
        if alpha > 1.0 + 1e-3 {
            return Err(quality_error(format!(
                "quality capture alpha {alpha} exceeds the premultiplied-over range"
            )));
        }
        nonzero_alpha_pixels += usize::from(alpha > 0.0);
    }
    if nonzero_alpha_pixels == 0 {
        return Err(quality_error(
            "quality capture contains no Gaussian-contributed pixels",
        ));
    }
    Ok(QualityObservations {
        splats,
        nonzero_alpha_pixels,
        min_rgba,
        max_rgba,
        asset,
        runtime,
    })
}

fn write_exr(path: &Path, bytes: &[u8], width: u32, height: u32) -> myth::Result<()> {
    let values = bytes
        .chunks_exact(2)
        .map(|pair| f16::from_bits(u16::from_le_bytes([pair[0], pair[1]])).to_f32())
        .collect::<Vec<_>>();
    let image = image::Rgba32FImage::from_raw(width, height, values)
        .ok_or_else(|| quality_error("quality EXR dimensions do not match captured pixels"))?;
    image
        .save_with_format(path, ImageFormat::OpenExr)
        .map_err(|error| quality_error(format!("failed to write quality EXR: {error}")))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut result = String::with_capacity(digest.len() * 2);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(result, "{byte:02x}");
    }
    result
}

fn sha256_file(path: &Path) -> myth::Result<String> {
    let file = fs::File::open(path).map_err(|error| {
        quality_error(format!(
            "failed to open quality asset '{}': {error}",
            path.display()
        ))
    })?;
    let mut reader = BufReader::new(file);
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let count = reader.read(&mut buffer).map_err(|error| {
            quality_error(format!(
                "failed to hash quality asset '{}': {error}",
                path.display()
            ))
        })?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    let bytes = digest.finalize();
    let mut result = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(result, "{byte:02x}");
    }
    Ok(result)
}

fn git_output<const N: usize>(args: [&str; N]) -> Option<String> {
    let output = Command::new("git").args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

fn display_absolute(path: &Path) -> String {
    path.canonicalize()
        .unwrap_or_else(|_| path.to_path_buf())
        .display()
        .to_string()
}

fn quality_error(message: impl Into<String>) -> myth::errors::Error {
    myth::errors::Error::General(message.into())
}
