use myth_gaussian::stream::codebook_q16::{
    GaussianCodebookQ16Record, encode_gaussian_codebook_q16_page,
};
use myth_gaussian::stream::codebook_q16_page_rans::{
    GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1, decode_gaussian_codebook_q16_page_rans_v1,
    encode_gaussian_codebook_q16_page_rans_v1, prepare_gaussian_codebook_q16_page_rans_v1,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

fn canonical_page(count: usize, degree: u8, position_bias: u16) -> Vec<u8> {
    let records = (0..count)
        .map(|index| {
            let value = index as u16;
            GaussianCodebookQ16Record::new(
                [
                    value.wrapping_mul(251_u16.wrapping_add(position_bias)),
                    value.wrapping_mul(509_u16.wrapping_sub(position_bias)),
                    value.wrapping_add(position_bias),
                ],
                [index as u8, 127, 255 - index as u8],
                [1, 128, 254],
                (index & 3) as u8,
                [index as u8, 128, 255 - index as u8],
                index as u8,
                (degree != 0).then_some(value.wrapping_mul(17)),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();
    let extent = f64::from(position_bias) / 1024.0;
    encode_gaussian_codebook_q16_page(
        degree,
        [-2.0 - extent, -3.0, -4.0],
        [2.0 + extent, 3.0, 4.0],
        &records,
    )
    .unwrap()
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn page_rans_is_exact_deterministic_and_strict_on_native_and_wasm() {
    for degree in 0..=3 {
        let entry_count = if degree == 0 { 0 } else { 65_536 };
        let canonical = canonical_page(1_025, degree, 0);
        let first =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, degree, entry_count)
                .unwrap();
        let second =
            encode_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, degree, entry_count)
                .unwrap();
        assert_eq!(first, second, "degree {degree} encoding changed");
        assert_eq!(
            decode_gaussian_codebook_q16_page_rans_v1(&first, 1_025, degree, entry_count,).unwrap(),
            canonical,
            "degree {degree} canonical reconstruction"
        );

        let prepared =
            prepare_gaussian_codebook_q16_page_rans_v1(&canonical, 1_025, degree, entry_count)
                .unwrap();
        let candidate = canonical_page(1_025, degree, 11);
        let prepared_bytes = prepared.encode_candidate(&candidate).unwrap();
        assert_eq!(
            prepared_bytes,
            encode_gaussian_codebook_q16_page_rans_v1(&candidate, 1_025, degree, entry_count,)
                .unwrap(),
            "degree {degree} prepared candidate"
        );
        assert_eq!(
            decode_gaussian_codebook_q16_page_rans_v1(&prepared_bytes, 1_025, degree, entry_count,)
                .unwrap(),
            candidate
        );

        let mut trailing = first.clone();
        trailing.push(0);
        assert!(
            decode_gaussian_codebook_q16_page_rans_v1(&trailing, 1_025, degree, entry_count,)
                .is_err()
        );
        let mut invalid_mode = first.clone();
        invalid_mode[GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1] = u8::MAX;
        assert!(
            decode_gaussian_codebook_q16_page_rans_v1(&invalid_mode, 1_025, degree, entry_count,)
                .is_err()
        );
        let mut hostile_payload = first;
        let payload_length = GAUSSIAN_CODEBOOK_Q16_PAGE_RANS_HEADER_BYTES_V1 + 6;
        hostile_payload[payload_length..payload_length + 4]
            .copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(
            decode_gaussian_codebook_q16_page_rans_v1(
                &hostile_payload,
                1_025,
                degree,
                entry_count,
            )
            .is_err()
        );
    }
}
