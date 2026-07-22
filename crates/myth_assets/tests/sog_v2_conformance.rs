#![cfg(feature = "3dgs-sog")]

use std::io::{Cursor, Read};

#[cfg(not(target_arch = "wasm32"))]
use std::path::PathBuf;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::atomic::{AtomicU64, Ordering};

use myth_assets::loaders::sog::load_gaussian_sog;
use myth_resources::GaussianAppearanceEncoding;
use myth_resources::gaussian_splat::{GaussianAsset, GaussianPageEncoding};
use serde::Deserialize;

const FIXTURE: &[u8] = include_bytes!("fixtures/sog_v2/playcanvas_3_1_4_minimal.sog");
const EXPECTED: &str = include_str!("fixtures/sog_v2/playcanvas_3_1_4_expected.json");
const SH3_FIXTURE: &[u8] = include_bytes!("fixtures/sog_v2/playcanvas_3_1_4_sh3.sog");
const SH3_EXPECTED: &str = include_str!("fixtures/sog_v2/playcanvas_3_1_4_sh3_expected.json");

fn assert_compact_sog_payload(asset: &GaussianAsset, expected_stride_words: usize) {
    let mut page_payload_bytes = 0usize;
    let mut table_identity = None;
    let mut table_bytes = 0usize;
    for page in asset.pages() {
        let GaussianPageEncoding::SogV2Native(page) = page.encoding() else {
            panic!("SOG fixture did not produce SogV2Native pages");
        };
        assert_eq!(page.point_stride_words() as usize, expected_stride_words);
        page_payload_bytes += std::mem::size_of_val(page.positions());
        page_payload_bytes += std::mem::size_of_val(page.point_stream());
        let identity = std::sync::Arc::as_ptr(page.tables());
        if let Some(expected) = table_identity {
            assert_eq!(identity, expected);
        } else {
            table_identity = Some(identity);
            table_bytes = page.tables().resident_bytes();
        }
    }
    assert_eq!(
        asset.resident_source_bytes(),
        page_payload_bytes + table_bytes
    );
    assert!(page_payload_bytes < asset.num_points() * 128);
}

#[derive(Debug, Deserialize)]
struct ExpectedFixture {
    generator: String,
    count: usize,
    sh_degree: u32,
    antialias: bool,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
}

#[derive(Debug, Deserialize)]
struct Sh3Expected {
    metadata: Sh3Metadata,
    decoded: Sh3Decoded,
}

#[derive(Debug, Deserialize)]
struct Sh3Metadata {
    count: usize,
    antialias: bool,
    sh_degree: u32,
    sh_palette_count: usize,
    sh_codebook_entries: usize,
}

#[derive(Debug, Deserialize)]
struct Sh3Decoded {
    count: usize,
    sh_degree: u32,
    aabb_min: [f32; 3],
    aabb_max: [f32; 3],
    samples: Vec<Sh3Sample>,
}

#[derive(Debug, Deserialize)]
struct Sh3Sample {
    index: usize,
    position: [f32; 3],
    quaternion: [f32; 4],
    scale: [f32; 3],
    alpha: f32,
    sh0: [f32; 3],
    sh_rest_rgb: Vec<[f32; 3]>,
}

fn assert_vec3_near(actual: glam::Vec3, expected: [f32; 3], tolerance: f32) {
    for (actual, expected) in actual.to_array().into_iter().zip(expected) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }
}

fn assert_slice_near(actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (*actual - *expected).abs() <= tolerance,
            "expected {expected}, got {actual} (tolerance {tolerance})"
        );
    }
}

fn unpack_f16_word(word: u32) -> [f32; 2] {
    [
        half::f16::from_bits(word as u16).to_f32(),
        half::f16::from_bits((word >> 16) as u16).to_f32(),
    ]
}

fn expected_covariance(quaternion: [f32; 4], scale: [f32; 3]) -> [f32; 6] {
    let [quaternion_w, quaternion_x, quaternion_y, quaternion_z] = quaternion;
    let rotation_00 = 1.0 - 2.0 * (quaternion_y * quaternion_y + quaternion_z * quaternion_z);
    let rotation_01 = 2.0 * (quaternion_x * quaternion_y - quaternion_w * quaternion_z);
    let rotation_02 = 2.0 * (quaternion_x * quaternion_z + quaternion_w * quaternion_y);
    let rotation_10 = 2.0 * (quaternion_x * quaternion_y + quaternion_w * quaternion_z);
    let rotation_11 = 1.0 - 2.0 * (quaternion_x * quaternion_x + quaternion_z * quaternion_z);
    let rotation_12 = 2.0 * (quaternion_y * quaternion_z - quaternion_w * quaternion_x);
    let rotation_20 = 2.0 * (quaternion_x * quaternion_z - quaternion_w * quaternion_y);
    let rotation_21 = 2.0 * (quaternion_y * quaternion_z + quaternion_w * quaternion_x);
    let rotation_22 = 1.0 - 2.0 * (quaternion_x * quaternion_x + quaternion_y * quaternion_y);

    let transform_00 = rotation_00 * scale[0];
    let transform_01 = rotation_01 * scale[1];
    let transform_02 = rotation_02 * scale[2];
    let transform_10 = rotation_10 * scale[0];
    let transform_11 = rotation_11 * scale[1];
    let transform_12 = rotation_12 * scale[2];
    let transform_20 = rotation_20 * scale[0];
    let transform_21 = rotation_21 * scale[1];
    let transform_22 = rotation_22 * scale[2];

    [
        transform_00 * transform_00 + transform_01 * transform_01 + transform_02 * transform_02,
        transform_00 * transform_10 + transform_01 * transform_11 + transform_02 * transform_12,
        transform_00 * transform_20 + transform_01 * transform_21 + transform_02 * transform_22,
        transform_10 * transform_10 + transform_11 * transform_11 + transform_12 * transform_12,
        transform_10 * transform_20 + transform_11 * transform_21 + transform_12 * transform_22,
        transform_20 * transform_20 + transform_21 * transform_21 + transform_22 * transform_22,
    ]
}

#[test]
fn decodes_playcanvas_splat_transform_3_1_4_oracle() {
    let expected: ExpectedFixture = serde_json::from_str(EXPECTED).unwrap();

    let mut archive = zip::ZipArchive::new(Cursor::new(FIXTURE)).unwrap();
    let mut meta_bytes = Vec::new();
    archive
        .by_name("meta.json")
        .unwrap()
        .read_to_end(&mut meta_bytes)
        .unwrap();
    let meta: serde_json::Value = serde_json::from_slice(&meta_bytes).unwrap();

    assert_eq!(meta["version"].as_u64(), Some(2));
    assert_eq!(meta["count"].as_u64(), Some(expected.count as u64));
    assert_eq!(
        meta["antialias"].as_bool().unwrap_or(false),
        expected.antialias
    );
    assert_eq!(
        meta["asset"]["generator"].as_str(),
        Some(expected.generator.as_str())
    );

    let asset = load_gaussian_sog(Cursor::new(FIXTURE)).unwrap();
    assert_eq!(asset.num_points(), expected.count);
    assert_eq!(asset.sh_degree(), expected.sh_degree);
    assert_eq!(asset.settings().mip_splatting, expected.antialias);
    assert_eq!(
        asset.settings().appearance_encoding,
        GaussianAppearanceEncoding::Gamma22
    );
    assert_compact_sog_payload(&asset, 3);
    let cloud = asset.expand_for_reference().unwrap();
    assert_eq!(cloud.num_points, expected.count);
    assert_eq!(cloud.gaussians.len(), expected.count);
    assert_eq!(cloud.sh_coefficients.len(), expected.count);
    assert_eq!(cloud.sh_degree, expected.sh_degree);
    assert_eq!(cloud.mip_splatting, expected.antialias);
    assert_eq!(
        cloud.appearance_encoding,
        GaussianAppearanceEncoding::Gamma22
    );
    assert!(
        cloud
            .gaussians
            .iter()
            .all(|splat| (splat.sh_idx as usize) < cloud.sh_coefficients.len())
    );

    // SOG positions are quantized to 16 bits, so compare the generated grid
    // bounds with a tolerance instead of requiring bit-identical floats.
    assert_vec3_near(cloud.aabb_min, expected.aabb_min, 5.0e-4);
    assert_vec3_near(cloud.aabb_max, expected.aabb_max, 5.0e-4);
    assert_vec3_near(cloud.center, [0.5, 0.0, -0.5], 5.0e-4);
}

#[test]
fn decodes_playcanvas_sh3_semantic_oracle() {
    let expected: Sh3Expected = serde_json::from_str(SH3_EXPECTED).unwrap();
    let asset = load_gaussian_sog(Cursor::new(SH3_FIXTURE)).unwrap();
    assert_eq!(asset.num_points(), expected.decoded.count);
    assert_eq!(asset.sh_degree(), expected.decoded.sh_degree);
    assert_compact_sog_payload(&asset, 4);
    let cloud = asset.expand_for_reference().unwrap();

    assert_eq!(expected.metadata.count, expected.decoded.count);
    assert_eq!(expected.metadata.sh_degree, expected.decoded.sh_degree);
    assert_eq!(expected.metadata.sh_palette_count, 8);
    assert_eq!(expected.metadata.sh_codebook_entries, 256);
    assert_eq!(cloud.num_points, expected.decoded.count);
    assert_eq!(cloud.sh_degree, expected.decoded.sh_degree);
    assert_eq!(cloud.mip_splatting, expected.metadata.antialias);
    assert_vec3_near(cloud.aabb_min, expected.decoded.aabb_min, 5.0e-4);
    assert_vec3_near(cloud.aabb_max, expected.decoded.aabb_max, 5.0e-4);

    for sample in expected.decoded.samples {
        let splat = &cloud.gaussians[sample.index];
        assert_slice_near(&[splat.x, splat.y, splat.z], &sample.position, 5.0e-4);

        let mut covariance = [0.0; 6];
        for (word_index, word) in splat.cov.iter().copied().enumerate() {
            covariance[word_index * 2..word_index * 2 + 2].copy_from_slice(&unpack_f16_word(word));
        }
        assert_slice_near(
            &covariance,
            &expected_covariance(sample.quaternion, sample.scale),
            5.0e-5,
        );

        let alpha = unpack_f16_word(splat.opacity)[0];
        assert!((alpha - sample.alpha).abs() <= 1.0e-3);

        let sh = &cloud.sh_coefficients[splat.sh_idx as usize].data;
        let mut actual_sh = [[0.0f32; 3]; 16];
        for (coefficient_index, coefficient) in actual_sh.iter_mut().enumerate() {
            for (channel, value) in coefficient.iter_mut().enumerate() {
                let half_index = coefficient_index * 3 + channel;
                *value = unpack_f16_word(sh[half_index / 2])[half_index % 2];
            }
        }
        assert_slice_near(&actual_sh[0], &sample.sh0, 1.0e-3);
        assert_eq!(sample.sh_rest_rgb.len(), 15);
        for (actual, expected) in actual_sh[1..].iter().zip(&sample.sh_rest_rgb) {
            assert_slice_near(actual, expected, 1.0e-3);
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
struct FixtureDirectory(PathBuf);

#[cfg(not(target_arch = "wasm32"))]
static NEXT_FIXTURE_DIRECTORY: AtomicU64 = AtomicU64::new(0);

#[cfg(not(target_arch = "wasm32"))]
impl Drop for FixtureDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn unpack_fixture() -> FixtureDirectory {
    let unique = format!(
        "myth-sog-v2-{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
        NEXT_FIXTURE_DIRECTORY.fetch_add(1, Ordering::Relaxed)
    );
    let root = std::env::temp_dir().join(unique);
    std::fs::create_dir(&root).unwrap();

    let mut archive = zip::ZipArchive::new(Cursor::new(FIXTURE)).unwrap();
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index).unwrap();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes).unwrap();
        std::fs::write(root.join(entry.name()), bytes).unwrap();
    }
    std::fs::write(root.join("scene.sog"), FIXTURE).unwrap();

    FixtureDirectory(root)
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn asset_source_loads_bundled_and_unbundled_layouts() {
    let fixture = unpack_fixture();

    let bundled = myth_assets::load_gaussian_sog_from_source_async(fixture.0.join("scene.sog"))
        .await
        .unwrap();
    let unbundled = myth_assets::load_gaussian_sog_from_source_async(fixture.0.join("meta.json"))
        .await
        .unwrap();

    assert_eq!(bundled.num_points(), 16);
    assert_eq!(unbundled.num_points(), bundled.num_points());
    assert_vec3_near(unbundled.aabb_min(), bundled.aabb_min().to_array(), 1.0e-6);
    assert_vec3_near(unbundled.aabb_max(), bundled.aabb_max().to_array(), 1.0e-6);
}

#[cfg(not(target_arch = "wasm32"))]
#[tokio::test]
async fn asset_server_settles_success_failure_and_deduplicated_requests() {
    let fixture = unpack_fixture();
    let source = fixture.0.join("scene.sog");
    let assets = myth_assets::AssetServer::new();

    let first = assets.load_gaussian_sog(source.clone());
    let duplicate = assets.load_gaussian_sog(source.clone());
    assert_eq!(first, duplicate);
    assert_eq!(assets.loading_progress().pending, 1);

    let awaited = assets.load_gaussian_sog_async(source).await.unwrap();
    assert_eq!(awaited, first);
    assert_eq!(assets.loading_progress().pending, 0);
    assert_eq!(assets.loading_progress().completed, 1);
    assert_eq!(assets.gaussian_clouds.get(first).unwrap().num_points(), 16);

    let failed_assets = myth_assets::AssetServer::new();
    let error = failed_assets
        .load_gaussian_sog_async(fixture.0.join("missing.sog"))
        .await
        .unwrap_err();
    assert!(error.to_string().contains("missing.sog"));
    assert_eq!(failed_assets.loading_progress().pending, 0);
    assert_eq!(failed_assets.loading_progress().completed, 1);
}
