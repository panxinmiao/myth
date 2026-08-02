#![cfg(all(feature = "3dgs", feature = "3dgs-spz"))]

use std::io::Cursor;

use glam::Vec3;
use half::f16;
use myth_assets::loaders::ply::load_gaussian_ply;
use myth_assets::loaders::spz::{
    SpzCoordinateDeclaration, SpzLoadOptions, SpzUntaggedSourceFrame, inspect_gaussian_spz_v4,
    load_gaussian_spz, load_gaussian_spz_with_options,
};
use myth_resources::gaussian_splat::{GaussianCloud, GaussianSplat};

const PLY: &[u8] = include_bytes!("fixtures/spz_v4_producer_pair/playcanvas_3_1_4_sh3_binary.ply");
const SPLAT_TRANSFORM_SPZ: &[u8] = include_bytes!(
    "fixtures/spz_v4_producer_pair/playcanvas_3_1_4_sh3_splat_transform_raw_rdf.spz"
);
const OFFICIAL_SPZ: &[u8] =
    include_bytes!("fixtures/spz_v4_producer_pair/adobe_spz_0_2_2_sh3_rdf_to_rub.spz");

fn unpack_pair(word: u32) -> [f32; 2] {
    [
        f16::from_bits(word as u16).to_f32(),
        f16::from_bits((word >> 16) as u16).to_f32(),
    ]
}

fn source_covariance(splat: &GaussianSplat) -> [[f32; 3]; 3] {
    let c0 = unpack_pair(splat.cov[0]);
    let c1 = unpack_pair(splat.cov[1]);
    let c2 = unpack_pair(splat.cov[2]);
    [
        [c0[0], c0[1], c1[0]],
        [c0[1], c1[1], c2[0]],
        [c1[0], c2[0], c2[1]],
    ]
}

fn render_covariance(cloud: &GaussianCloud, splat: &GaussianSplat) -> [f32; 6] {
    let source = source_covariance(splat);
    let axes = cloud.source_basis.signed_axes();
    let component = |render_row: usize, render_column: usize| {
        let row_axis = axes[render_row];
        let column_axis = axes[render_column];
        let sign = if (row_axis < 0) == (column_axis < 0) {
            1.0
        } else {
            -1.0
        };
        sign * source[(row_axis.unsigned_abs() - 1) as usize]
            [(column_axis.unsigned_abs() - 1) as usize]
    };
    [
        component(0, 0),
        component(0, 1),
        component(0, 2),
        component(1, 1),
        component(1, 2),
        component(2, 2),
    ]
}

fn sh_coefficients(cloud: &GaussianCloud, splat: &GaussianSplat) -> [[f32; 3]; 16] {
    let record = &cloud.sh_coefficients[splat.sh_idx as usize];
    let mut coefficients = [[0.0; 3]; 16];
    for (coefficient, channels) in coefficients.iter_mut().enumerate() {
        for (channel, value) in channels.iter_mut().enumerate() {
            let half_index = coefficient * 3 + channel;
            *value = unpack_pair(record.data[half_index / 2])[half_index % 2];
        }
    }
    coefficients
}

fn evaluate_sh(coefficients: &[[f32; 3]; 16], direction: Vec3) -> [f32; 3] {
    const C0: f32 = 0.282_094_8;
    const C1: f32 = 0.488_602_52;
    const C2: [f32; 5] = [
        1.092_548_5,
        -1.092_548_5,
        0.315_391_57,
        -1.092_548_5,
        0.546_274_24,
    ];
    const C3: [f32; 7] = [
        -0.590_043_6,
        2.890_611_4,
        -0.457_045_8,
        0.373_176_34,
        -0.457_045_8,
        1.445_305_7,
        -0.590_043_6,
    ];

    let [x, y, z] = direction.to_array();
    let basis = [
        C0,
        -C1 * y,
        C1 * z,
        -C1 * x,
        C2[0] * x * y,
        C2[1] * y * z,
        C2[2] * (2.0 * z * z - x * x - y * y),
        C2[3] * x * z,
        C2[4] * (x * x - y * y),
        C3[0] * y * (3.0 * x * x - y * y),
        C3[1] * x * y * z,
        C3[2] * y * (4.0 * z * z - x * x - y * y),
        C3[3] * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y),
        C3[4] * x * (4.0 * z * z - x * x - y * y),
        C3[5] * z * (x * x - y * y),
        C3[6] * x * (x * x - 3.0 * y * y),
    ];
    let mut result = [0.0; 3];
    for coefficient in 0..16 {
        for channel in 0..3 {
            result[channel] += basis[coefficient] * coefficients[coefficient][channel];
        }
    }
    result
}

fn render_bounds(cloud: &GaussianCloud) -> (Vec3, Vec3) {
    cloud.gaussians.iter().fold(
        (Vec3::splat(f32::INFINITY), Vec3::splat(f32::NEG_INFINITY)),
        |(minimum, maximum), splat| {
            let position = cloud
                .source_basis
                .transform_point3(Vec3::new(splat.x, splat.y, splat.z));
            (minimum.min(position), maximum.max(position))
        },
    )
}

fn stored_render_bounds(cloud: &GaussianCloud) -> (Vec3, Vec3) {
    let mut minimum = Vec3::splat(f32::INFINITY);
    let mut maximum = Vec3::splat(f32::NEG_INFINITY);
    for x in [cloud.aabb_min.x, cloud.aabb_max.x] {
        for y in [cloud.aabb_min.y, cloud.aabb_max.y] {
            for z in [cloud.aabb_min.z, cloud.aabb_max.z] {
                let corner = cloud.source_basis.transform_point3(Vec3::new(x, y, z));
                minimum = minimum.min(corner);
                maximum = maximum.max(corner);
            }
        }
    }
    (minimum, maximum)
}

fn assert_near(actual: f32, expected: f32, absolute: f32, relative: f32, label: &str) {
    let tolerance = absolute + relative * actual.abs().max(expected.abs());
    assert!(
        (actual - expected).abs() <= tolerance,
        "{label}: expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn assert_untagged_v4(bytes: &[u8]) {
    assert_eq!(&bytes[..4], b"NGSP");
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 4);
    assert_eq!(bytes[14] & 0x2, 0);
    assert_eq!(u32::from_le_bytes(bytes[16..20].try_into().unwrap()), 32);
}

fn assert_render_equivalent(reference: &GaussianCloud, candidate: &GaussianCloud, producer: &str) {
    assert_eq!(candidate.num_points, reference.num_points, "{producer}");
    assert_eq!(candidate.sh_degree, reference.sh_degree, "{producer}");

    let (reference_min, reference_max) = stored_render_bounds(reference);
    let (candidate_min, candidate_max) = stored_render_bounds(candidate);
    let (reference_point_min, reference_point_max) = render_bounds(reference);
    let (candidate_point_min, candidate_point_max) = render_bounds(candidate);
    for axis in 0..3 {
        assert_near(
            candidate_min[axis],
            reference_min[axis],
            3.0e-4,
            0.0,
            &format!("{producer} render bound min axis {axis}"),
        );
        assert_near(
            candidate_max[axis],
            reference_max[axis],
            3.0e-4,
            0.0,
            &format!("{producer} render bound max axis {axis}"),
        );
        assert_near(
            candidate_min[axis],
            candidate_point_min[axis],
            1.0e-6,
            0.0,
            &format!("{producer} stored/point bound min axis {axis}"),
        );
        assert_near(
            candidate_max[axis],
            candidate_point_max[axis],
            1.0e-6,
            0.0,
            &format!("{producer} stored/point bound max axis {axis}"),
        );
        assert_near(
            reference_min[axis],
            reference_point_min[axis],
            1.0e-6,
            0.0,
            &format!("{producer} reference stored/point bound min axis {axis}"),
        );
        assert_near(
            reference_max[axis],
            reference_point_max[axis],
            1.0e-6,
            0.0,
            &format!("{producer} reference stored/point bound max axis {axis}"),
        );
    }

    let render_directions = [
        Vec3::new(0.31, -0.72, 0.62).normalize(),
        Vec3::new(-0.83, 0.21, 0.52).normalize(),
        Vec3::new(0.18, 0.91, -0.37).normalize(),
    ];
    let mut sh_max_error = 0.0f32;
    let mut sh_squared_error = 0.0f32;
    let mut sh_sample_count = 0usize;
    for (index, (expected, actual)) in reference
        .gaussians
        .iter()
        .zip(&candidate.gaussians)
        .enumerate()
    {
        let expected_position = reference
            .source_basis
            .transform_point3(Vec3::new(expected.x, expected.y, expected.z));
        let actual_position = candidate
            .source_basis
            .transform_point3(Vec3::new(actual.x, actual.y, actual.z));
        for axis in 0..3 {
            assert_near(
                actual_position[axis],
                expected_position[axis],
                3.0e-4,
                0.0,
                &format!("{producer} splat {index} render position axis {axis}"),
            );
        }

        let expected_covariance = render_covariance(reference, expected);
        let actual_covariance = render_covariance(candidate, actual);
        let covariance_scale = expected_covariance
            .iter()
            .copied()
            .map(f32::abs)
            .fold(0.0, f32::max);
        // SPZ's 8-bit log scales and 10-bit rotation perturb near-zero
        // off-diagonals most. Scale the bound by the principal variance.
        for component in 0..6 {
            assert_near(
                actual_covariance[component],
                expected_covariance[component],
                5.0e-5 + 0.08 * covariance_scale,
                0.0,
                &format!("{producer} splat {index} render covariance {component}"),
            );
        }

        assert_near(
            unpack_pair(actual.opacity)[0],
            unpack_pair(expected.opacity)[0],
            0.006,
            0.0,
            &format!("{producer} splat {index} opacity"),
        );

        let expected_sh = sh_coefficients(reference, expected);
        let actual_sh = sh_coefficients(candidate, actual);
        for render_direction in render_directions {
            let expected_source_direction = reference
                .source_basis
                .to_affine()
                .inverse()
                .transform_vector3(render_direction)
                .normalize();
            let actual_source_direction = candidate
                .source_basis
                .to_affine()
                .inverse()
                .transform_vector3(render_direction)
                .normalize();
            let expected_color = evaluate_sh(&expected_sh, expected_source_direction);
            let actual_color = evaluate_sh(&actual_sh, actual_source_direction);
            for channel in 0..3 {
                let error = (actual_color[channel] - expected_color[channel]).abs();
                sh_max_error = sh_max_error.max(error);
                sh_squared_error += error * error;
                sh_sample_count += 1;
            }
        }
    }
    // SPZ's producer defaults retain only 5 bits for degree 1 and 4 bits for
    // degrees 2/3. Bound both outliers and aggregate error after evaluating
    // the complete SH3 signal in common render-local directions.
    let sh_rms_error = (sh_squared_error / sh_sample_count as f32).sqrt();
    assert!(
        sh_max_error <= 0.1,
        "{producer} render SH max error {sh_max_error} exceeds 0.1"
    );
    assert!(
        sh_rms_error <= 0.035,
        "{producer} render SH RMS error {sh_rms_error} exceeds 0.035"
    );
}

#[test]
fn untagged_spz_producers_match_the_binary_ply_in_render_space() {
    assert_untagged_v4(SPLAT_TRANSFORM_SPZ);
    assert_untagged_v4(OFFICIAL_SPZ);
    assert_ne!(SPLAT_TRANSFORM_SPZ, OFFICIAL_SPZ);
    assert_eq!(
        inspect_gaussian_spz_v4(Cursor::new(SPLAT_TRANSFORM_SPZ))
            .unwrap()
            .coordinate_declaration(),
        SpzCoordinateDeclaration::Untagged
    );
    assert_eq!(
        inspect_gaussian_spz_v4(Cursor::new(OFFICIAL_SPZ))
            .unwrap()
            .coordinate_declaration(),
        SpzCoordinateDeclaration::Untagged
    );

    let ply = load_gaussian_ply(Cursor::new(PLY))
        .unwrap()
        .expand_for_reference()
        .unwrap();
    let splat_transform = load_gaussian_spz_with_options(
        Cursor::new(SPLAT_TRANSFORM_SPZ),
        SpzLoadOptions {
            untagged_source_frame: SpzUntaggedSourceFrame::SplatTransformRawRdf,
        },
    )
    .unwrap()
    .expand_for_reference()
    .unwrap();
    let official = load_gaussian_spz(Cursor::new(OFFICIAL_SPZ))
        .unwrap()
        .expand_for_reference()
        .unwrap();

    assert_render_equivalent(&ply, &splat_transform, "SplatTransform raw-RDF SPZ");
    assert_render_equivalent(&ply, &official, "official RDF-to-RUB SPZ");
    assert_render_equivalent(&splat_transform, &official, "SPZ producer pair");
}
