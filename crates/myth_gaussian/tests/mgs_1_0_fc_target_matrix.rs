use myth_gaussian::conformance::{
    GaussianConformanceFile, verify_mgs_fc_codec_vector_v1, verify_mgs_support_reference_core_v1,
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
        "loose/resources/010-adaptive-fine-block.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/010-adaptive-fine-block.bin"
        ),
    ),
    GaussianConformanceFile::new(
        "loose/resources/020-adaptive-coarse-codebook.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/020-adaptive-coarse-codebook.bin"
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
        "loose/resources/110-codebook-q16-table.zst",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/110-codebook-q16-table.zst"
        ),
    ),
];

const INDEX_SHA256: &str = "1a581e375ca5f5047a34261815a455479d2a04fa5160bb79473223ef8932849b";
const SUPPORT_REFERENCE_SHA256: &str =
    "ac8791c5a8e4972d4aa6ae105aa4efe217ff6bb3c99f20bc0b65203df6197049";

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fc4_bytes_and_math_match_on_native_and_wasm() {
    let fc = verify_mgs_fc_codec_vector_v1(INDEX, MANIFEST, PACKED, &LOOSE_FILES)
        .expect("the embedded FC structure/codec vector must validate");
    assert_eq!(fc.vector_sha256(), INDEX_SHA256);
    assert_eq!(fc.resource_count(), 6);
    assert_eq!(fc.page_count(), 3);
    assert_eq!(fc.physical_splat_count(), 4);
    assert_eq!(
        fc.packed_container_sha256(),
        "c09ae66cc99416a516ec4b18ce7158fb2556760430a3590405496a9e7ea352c1"
    );
    assert_eq!(
        fc.packed_index_sha256(),
        "4dfff31ee83186af0b9a04238cf5d3b94b9f59542c9fad0581f9db7e2300d66e"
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
