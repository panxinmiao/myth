use myth_gaussian::conformance::{
    GaussianConformanceFile, verify_mgs_fc_codec_vector_v7, verify_mgs_support_reference_core_v1,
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
];

const INDEX_SHA256: &str = "cf195e831da2491cdd7666402d849ec41e2eff0ccc11f56428f065ab9dfcb50b";
const SUPPORT_REFERENCE_SHA256: &str =
    "a18b360db3a43cd9719da062a7b3e607393f9fd7bd40624ac2c1afb5ba966576";

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fc_bytes_and_math_match_on_native_and_wasm() {
    let fc = verify_mgs_fc_codec_vector_v7(INDEX, MANIFEST, PACKED, &LOOSE_FILES)
        .expect("the embedded FC structure/codec vector must validate");
    assert_eq!(fc.vector_sha256(), INDEX_SHA256);
    assert_eq!(fc.resource_count(), 6);
    assert_eq!(fc.page_count(), 3);
    assert_eq!(fc.physical_splat_count(), 67);
    assert_eq!(
        fc.packed_container_sha256(),
        "de34ed1434e2d061ce5c0d278a2465567479bb87b5b8ea5d32a503c57be6b848"
    );
    assert_eq!(
        fc.packed_index_sha256(),
        "210ea9b54a055bef325c0d988ecc44b4f40f067016f8467ef9bf9d5b5ac088d0"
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
