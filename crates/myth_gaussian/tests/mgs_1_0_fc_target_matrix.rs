use myth_gaussian::conformance::{
    GaussianConformanceFile, verify_mgs_fc_codec_vector_v6, verify_mgs_support_reference_core_v1,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

const INDEX: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/index.json");
const MANIFEST: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/scene.myth-gaussian-stream.json");
const PACKED: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/scene.mgs");
const SUPPORT_REFERENCE: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-support-reference-v1.json");
const LOOSE_FILES: [GaussianConformanceFile<'static>; 10] = [
    GaussianConformanceFile::new(
        "loose/resources/000-always-packed.bin",
        include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/resources/000-always-packed.bin"),
    ),
    GaussianConformanceFile::new(
        "loose/resources/010-adaptive-coarse-block.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/010-adaptive-coarse-block.bin"
        ),
    ),
    GaussianConformanceFile::new(
        "loose/resources/020-adaptive-fine-codebook.rans",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/020-adaptive-fine-codebook.rans"
        ),
    ),
    GaussianConformanceFile::new(
        "loose/resources/030-always-packed-sh-indices.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/030-always-packed-sh-indices.bin"
        ),
    ),
    GaussianConformanceFile::new(
        "loose/resources/100-runtime-sh-f16.zst",
        include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/resources/100-runtime-sh-f16.zst"),
    ),
    GaussianConformanceFile::new(
        "loose/resources/110-codebook-q16-table.rans",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/110-codebook-q16-table.rans"
        ),
    ),
    GaussianConformanceFile::new(
        "sh4/loose/scene.myth-gaussian-stream.json",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/sh4/loose/scene.myth-gaussian-stream.json"
        ),
    ),
    GaussianConformanceFile::new(
        "sh4/loose/resources/000-sh4-packed.bin",
        include_bytes!("../../../tests/fixtures/mgs-1.0-fc/sh4/loose/resources/000-sh4-packed.bin"),
    ),
    GaussianConformanceFile::new(
        "sh4/loose/resources/100-sh4-f16-table.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/sh4/loose/resources/100-sh4-f16-table.bin"
        ),
    ),
    GaussianConformanceFile::new(
        "sh4/scene.mgs",
        include_bytes!("../../../tests/fixtures/mgs-1.0-fc/sh4/scene.mgs"),
    ),
];

const INDEX_SHA256: &str = "9b1a3418d1a7e9774dace997832856b74be477bf4651d3b1e20c8ccc160c8725";
const SUPPORT_REFERENCE_SHA256: &str =
    "ac8791c5a8e4972d4aa6ae105aa4efe217ff6bb3c99f20bc0b65203df6197049";

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fc_bytes_and_math_match_on_native_and_wasm() {
    let fc = verify_mgs_fc_codec_vector_v6(INDEX, MANIFEST, PACKED, &LOOSE_FILES)
        .expect("the embedded FC structure/codec vector must validate");
    assert_eq!(fc.vector_sha256(), INDEX_SHA256);
    assert_eq!(fc.resource_count(), 6);
    assert_eq!(fc.page_count(), 3);
    assert_eq!(fc.physical_splat_count(), 67);
    assert_eq!(fc.sh4_coefficient_count(), 25);
    assert_eq!(fc.sh4_words_per_record(), 38);
    assert_eq!(
        fc.packed_container_sha256(),
        "94a7fca5863648fb9291c9a2e89c18f7a6bfd8f42f636b19a6f3c7fb08303f4f"
    );
    assert_eq!(
        fc.packed_index_sha256(),
        "cf9d7954a83c0bae19e5af886e542964a3c1a4cd999c5a60efe173ae932970ce"
    );

    let support = verify_mgs_support_reference_core_v1(SUPPORT_REFERENCE)
        .expect("the embedded codec/reference-math vector must validate");
    assert_eq!(support.vector_sha256(), SUPPORT_REFERENCE_SHA256);
    assert_eq!(support.page_path_count(), 3);
    assert_eq!(support.reconstructed_splat_count(), 6);
    assert_eq!(support.codebook_position_zero_count(), 1);
    assert_eq!(support.quaternion_boundary_count(), 2);
    assert_eq!(support.canonical_json_case_count(), 10);
}
