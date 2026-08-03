use myth_gaussian::stream::codebook_q16::{
    GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES, GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1,
    encode_gaussian_codebook_q16_table,
};
use myth_gaussian::stream::codebook_q16_table_rans::{
    decode_gaussian_codebook_q16_table_rans_v1, encode_gaussian_codebook_q16_table_rans_v1,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

fn canonical_table(
    sh_degree: u8,
    palette_count: u32,
    mut centroid: impl FnMut(usize, usize) -> [u8; 3],
) -> Vec<u8> {
    let mut scale = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
    scale[255] = GAUSSIAN_CODEBOOK_Q16_ZERO_SCALE_LOG_V1;
    let sh0 = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
    let sh_n = [0.0_f32; GAUSSIAN_CODEBOOK_Q16_CODEBOOK_ENTRIES];
    let ac_count = (usize::from(sh_degree) + 1).pow(2) - 1;
    let count = usize::try_from(palette_count).unwrap();
    let mut centroids = Vec::with_capacity(count * ac_count);
    for label in 0..count {
        for coefficient in 0..ac_count {
            centroids.push(centroid(label, coefficient));
        }
    }
    encode_gaussian_codebook_q16_table(
        sh_degree,
        palette_count,
        &scale,
        &sh0,
        Some(&sh_n),
        &centroids,
    )
    .unwrap()
}

fn mix(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn table_transform_rdo_is_exact_and_deterministic_on_native_and_wasm() {
    for degree in 1..=3 {
        let rgb = canonical_table(degree, 1_025, |label, coefficient| {
            let red = (label as u8).wrapping_add((coefficient as u8).wrapping_mul(7));
            let green = red.wrapping_add(3 + coefficient as u8 % 5);
            let blue = green.wrapping_add(5 + coefficient as u8 % 3);
            [red, green, blue]
        });
        let absolute = canonical_table(degree, 1_024, |label, coefficient| {
            let label = u32::try_from(label).unwrap();
            let coefficient = u32::try_from(coefficient).unwrap();
            [
                if mix(label ^ coefficient.wrapping_mul(3)) & 1 == 0 {
                    11
                } else {
                    203
                },
                if mix(label ^ coefficient.wrapping_mul(5) ^ 0x1357_9bdf) & 1 == 0 {
                    37
                } else {
                    149
                },
                if mix(label ^ coefficient.wrapping_mul(7) ^ 0x2468_ace0) & 1 == 0 {
                    71
                } else {
                    241
                },
            ]
        });

        for (canonical, count, expected_transform) in
            [(&rgb, 1_025, 0_u8), (&absolute, 1_024, 1_u8)]
        {
            let first =
                encode_gaussian_codebook_q16_table_rans_v1(canonical, count, degree).unwrap();
            let second =
                encode_gaussian_codebook_q16_table_rans_v1(canonical, count, degree).unwrap();
            assert_eq!(first, second, "degree {degree} encoding changed");
            assert_eq!(first[10], expected_transform, "degree {degree} transform");
            assert_eq!(first[11], 0, "degree {degree} reserved byte");
            assert_eq!(
                decode_gaussian_codebook_q16_table_rans_v1(&first, count, degree).unwrap(),
                *canonical,
                "degree {degree} transform {expected_transform}"
            );

            let mut invalid_transform = first.clone();
            invalid_transform[10] = 0xff;
            assert!(
                decode_gaussian_codebook_q16_table_rans_v1(&invalid_transform, count, degree)
                    .is_err()
            );
            let mut dirty_reserved = first;
            dirty_reserved[11] = 1;
            assert!(
                decode_gaussian_codebook_q16_table_rans_v1(&dirty_reserved, count, degree).is_err()
            );
        }
    }
}
