use myth_gaussian::conformance::{
    GaussianConformanceFile, verify_mgs_fc_codec_vector_v8, verify_mgs_support_reference_core_v1,
};

#[cfg(target_arch = "wasm32")]
use wasm_bindgen_test::wasm_bindgen_test;

const INDEX: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/index.json");
const MANIFEST: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-1.0-fc/loose/scene.myth-gaussian-stream.json");
const PACKED: &[u8] = include_bytes!("../../../tests/fixtures/mgs-1.0-fc/scene.mgs");
const SUPPORT_REFERENCE: &[u8] =
    include_bytes!("../../../tests/fixtures/mgs-support-reference-v1.json");
const LOOSE_FILES: [GaussianConformanceFile<'static>; 7] = [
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
        "loose/resources/900-extension-metadata.bin",
        include_bytes!(
            "../../../tests/fixtures/mgs-1.0-fc/loose/resources/900-extension-metadata.bin"
        ),
    ),
];

const INDEX_SHA256: &str = "bfad5975d23fd24313da05951fcebedcd95cba84b0b797bb202a949f1355b212";
const SUPPORT_REFERENCE_SHA256: &str =
    "a18b360db3a43cd9719da062a7b3e607393f9fd7bd40624ac2c1afb5ba966576";

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn fc_bytes_and_math_match_on_native_and_wasm() {
    let fc = verify_mgs_fc_codec_vector_v8(INDEX, MANIFEST, PACKED, &LOOSE_FILES)
        .expect("the embedded FC structure/codec vector must validate");
    assert_eq!(fc.vector_sha256(), INDEX_SHA256);
    assert_eq!(fc.resource_count(), 7);
    assert_eq!(fc.page_count(), 3);
    assert_eq!(fc.physical_splat_count(), 67);
    assert_eq!(
        fc.packed_container_sha256(),
        "fde81d2211cb61e033b9c3752529bae8ca740d1738e954895a265477c3dbafeb"
    );
    assert_eq!(
        fc.packed_index_sha256(),
        "ce63e81585629824f6101e6bf912e912cc81babe36068ad0503f1ef92adc8421"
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
