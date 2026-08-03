use myth_gaussian::conformance::{
    GaussianConformanceFile, verify_mgs_fc_codec_vector_v4, verify_mgs_support_reference_core_v1,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

const INDEX: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/index.json");
const MANIFEST: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/scene.myth-gaussian-stream.json");
const PACKED: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/scene.mgs");
const SUPPORT_REFERENCE: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-support-reference-v1.json");
const LOOSE_FILES: [GaussianConformanceFile<'static>; 6] = [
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
        "loose/resources/020-adaptive-fine-codebook.vp8l",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/020-adaptive-fine-codebook.vp8l"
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
];

const INDEX_SHA256: &str = "4136d35d60da3c76f62767054302bf16493a7fbb24e699d2b460b35e0ce62f41";
const SUPPORT_REFERENCE_SHA256: &str =
    "ac8791c5a8e4972d4aa6ae105aa4efe217ff6bb3c99f20bc0b65203df6197049";

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fc_bytes_and_math_match_on_native_and_wasm() {
    let fc = verify_mgs_fc_codec_vector_v4(INDEX, MANIFEST, PACKED, &LOOSE_FILES)
        .expect("the embedded FC structure/codec vector must validate");
    assert_eq!(fc.vector_sha256(), INDEX_SHA256);
    assert_eq!(fc.resource_count(), 6);
    assert_eq!(fc.page_count(), 3);
    assert_eq!(fc.physical_splat_count(), 67);
    assert_eq!(
        fc.packed_container_sha256(),
        "ca7f51f1e3f86360b95f718e6ba4945d0a52d247bf6c3309d66f7585908f0699"
    );
    assert_eq!(
        fc.packed_index_sha256(),
        "09c6aeb37f5d628a10fd84aa326f84ee27098b7662c888b31c3ee3cc06ace5a8"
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
