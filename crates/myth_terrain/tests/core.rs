use myth_terrain::*;
use std::collections::BTreeMap;

fn root() -> Root {
    Root {
        format: "myth-terrain".into(),
        version: FormatVersion::default(),
        profile: Profile::Source,
        dataset_id: "11111111-1111-4111-8111-111111111111".into(),
        revision_id: "22222222-2222-4222-8222-222222222222".into(),
        grid_id: "33333333-3333-4333-8333-333333333333".into(),
        grid: Grid {
            tile_cells: 32,
            weight_cells: 64,
            cell_size_m: [1., 2.],
            height_quantum_m: 1.,
            region_lod: 1,
            max_lod: 0,
        },
        base_tile_bounds: TileBounds {
            min_x: 0,
            min_z: 0,
            max_x_exclusive: 1,
            max_z_exclusive: 1,
        },
        layers: vec![
            Layer {
                id: 7,
                name: "rock".into(),
                material_slot: "ground".into(),
                uv_period_m: [2., 2.],
            },
            Layer {
                id: 9,
                name: "grass".into(),
                material_slot: "grass".into(),
                uv_period_m: [2., 2.],
            },
        ],
        regions: vec![RegionRef {
            x: 0,
            z: 0,
            container: ContainerRef {
                uri: "one.myth-terrain-region".into(),
                byte_length: 409,
                index_byte_length: 408,
                index_sha256: "0".repeat(64),
            },
        }],
        overview: None,
        build: None,
        required_payloads: [COVR, HGHT, WGHT]
            .into_iter()
            .flat_map(|kind| {
                [0, 1].into_iter().map(move |compression| RequiredPayload {
                    kind,
                    payload_schema: 1,
                    compression,
                })
            })
            .collect(),
        content_refs: vec![],
        extensions: BTreeMap::new(),
    }
}
fn inputs(root: &Root, coord: PageCoord, compression: Compression) -> Vec<PageInput> {
    let n = root.grid.tile_cells as usize;
    let ticks: Vec<_> = (0..=n)
        .flat_map(|z| (0..=n).map(move |x| i64::try_from(x + 2 * z).unwrap()))
        .collect();
    let samples = root.grid.weight_sample_count();
    let w = root.grid.weight_cells as usize;
    let mut weights = vec![0; samples * 2];
    for i in 0..samples {
        let alpha = (i % (w + 1)) as u8;
        weights[i] = 255 - alpha;
        weights[samples + i] = alpha;
    }
    vec![
        PageInput {
            key: PageKey { kind: HGHT, coord },
            payload: PagePayload::Height(HeightPage { ticks }),
            metadata: PageMetadata {
                min_height_tick: 0,
                max_height_tick: i64::try_from(3 * n).unwrap(),
                ..Default::default()
            },
            compression,
        },
        PageInput {
            key: PageKey { kind: COVR, coord },
            payload: PagePayload::Coverage(CoveragePage {
                cells: vec![Coverage::Solid; n * n],
            }),
            metadata: PageMetadata::default(),
            compression,
        },
        PageInput {
            key: PageKey { kind: WGHT, coord },
            payload: PagePayload::Weight(WeightPage {
                palette: vec![7, 9],
                weights,
            }),
            metadata: PageMetadata::default(),
            compression,
        },
    ]
}
fn encoded(compression: Compression) -> (Root, EncodedContainer) {
    let mut root = root();
    let pages = inputs(&root, PageCoord { lod: 0, x: 0, z: 0 }, compression);
    let file =
        encode_container(&root, ContainerLocation::Region { x: 0, z: 0 }, &pages, 3).unwrap();
    root.regions[0].container = file.reference("one.myth-terrain-region");
    (root, file)
}
fn entry_bytes<'a>(file: &'a EncodedContainer, entry: &DirectoryEntry) -> &'a [u8] {
    &file.bytes[entry.payload_offset as usize..(entry.payload_offset + entry.stored_bytes) as usize]
}

#[test]
fn independently_encoded_height_and_coverage_retain_meaning() {
    let root = root();
    let count = root.grid.height_sample_count();
    // Hand-authored u32 height payload: first sample 0, last sample 70000.
    let mut raw = vec![0; 12 + count * 4];
    raw[8..12].copy_from_slice(&2_u32.to_le_bytes());
    raw[12 + (count - 1) * 4..].copy_from_slice(&70000_u32.to_le_bytes());
    let PagePayload::Height(h) = decode_raw_page(&root, PageKey::new(HGHT, 0, 0, 0), &raw).unwrap()
    else {
        panic!()
    };
    assert_eq!(h.ticks[0], 0);
    assert_eq!(h.ticks[count - 1], 70000);
    let mut bits = vec![0; 256];
    bits[0] = 0b01_00_10_01;
    let PagePayload::Coverage(c) =
        decode_raw_page(&root, PageKey::new(COVR, 0, 0, 0), &bits).unwrap()
    else {
        panic!()
    };
    assert_eq!(
        &c.cells[..4],
        &[
            Coverage::Hole,
            Coverage::Outside,
            Coverage::Solid,
            Coverage::Hole
        ]
    );
    bits[0] = 3;
    assert!(
        decode_raw_page(&root, PageKey::new(COVR, 0, 0, 0), &bits).is_err(),
        "LOD0 mixed topology cannot enter runtime"
    );
}

#[test]
fn triangles_differ_from_bilinear_and_holes_are_not_zero_height() {
    let mut grid = root().grid;
    grid.height_quantum_m = 1.;
    let n = grid.tile_cells as usize;
    let mut h = HeightPage {
        ticks: vec![0; (n + 1) * (n + 1)],
    };
    h.ticks[n + 2] = 100;
    let mut c = CoveragePage {
        cells: vec![Coverage::Solid; n * n],
    };
    assert_eq!(
        sample_page_height(&grid, &h, &c, 0.75, 0.25).unwrap(),
        SurfaceSample::Height(25.)
    );
    assert_eq!(
        sample_page_height(&grid, &h, &c, 0.25, 0.75).unwrap(),
        SurfaceSample::Height(25.)
    );
    c.cells[0] = Coverage::Hole;
    assert_eq!(
        sample_page_height(&grid, &h, &c, 0.75, 0.25).unwrap(),
        SurfaceSample::Hole
    );
    c.cells[0] = Coverage::Outside;
    assert_eq!(
        sample_page_height(&grid, &h, &c, 0.75, 0.25).unwrap(),
        SurfaceSample::Outside
    );
}

#[test]
fn index_and_one_selected_payload_do_not_require_other_payload_bytes() {
    for compression in [Compression::Raw, Compression::Zstd] {
        let (root, file) = encoded(compression);
        let reference = &root.regions[0].container;
        // The parser is deliberately given only the prefix, not the complete file.
        let index = ContainerIndex::parse(
            &file.bytes[..reference.index_byte_length as usize],
            &root,
            reference,
            ContainerLocation::Region { x: 0, z: 0 },
        )
        .unwrap();
        let entry = index.entry(PageKey::new(WGHT, 0, 0, 0)).unwrap();
        let PagePayload::Weight(weights) =
            decode_page(&root, entry, entry_bytes(&file, entry)).unwrap()
        else {
            panic!()
        };
        assert_eq!(
            weights.weights.len(),
            2 * 65 * 65,
            "W=64 is independent of N=32"
        );
        assert_eq!(weights.weights[64], 191);
        assert_eq!(weights.weights[65 * 65 + 64], 64);
        file.index.validate_padding(&file.bytes).unwrap();
    }
}

#[test]
fn authenticated_but_overlapping_or_missing_directory_is_rejected() {
    let (mut root, file) = encoded(Compression::Raw);
    let mut prefix = file.bytes[..408].to_vec();
    // Re-sign a structurally bad index; a valid hash alone must not accept it.
    prefix[48 + 120 + 32..48 + 120 + 40].copy_from_slice(&408_u64.to_le_bytes());
    let mut reference = root.regions[0].container.clone();
    reference.index_sha256 = sha256_hex(&prefix);
    root.regions[0].container = reference.clone();
    assert!(
        ContainerIndex::parse(
            &prefix,
            &root,
            &reference,
            ContainerLocation::Region { x: 0, z: 0 }
        )
        .is_err()
    );
    let mut pages = inputs(&root, PageCoord { lod: 0, x: 0, z: 0 }, Compression::Raw);
    pages.retain(|p| p.key.kind != COVR);
    assert!(
        encode_container(&root, ContainerLocation::Region { x: 0, z: 0 }, &pages, 3).is_err(),
        "missing coverage cannot mean solid"
    );
}

#[test]
fn index_rejects_unbound_references_and_nonminimal_alignment_gaps() {
    let (mut root, file) = encoded(Compression::Raw);
    let mut reference = root.regions[0].container.clone();
    let mut prefix = file.bytes[..reference.index_byte_length as usize].to_vec();
    reference.uri = "different-object.myth-terrain-region".into();
    assert!(
        ContainerIndex::parse(
            &prefix,
            &root,
            &reference,
            ContainerLocation::Region { x: 0, z: 0 }
        )
        .is_err(),
        "a matching digest does not replace the root's object binding"
    );

    // Insert an aligned 8-byte gap before the first payload and move every
    // payload and the declared EOF by eight. Ranges remain ordered, aligned,
    // nonoverlapping, and in bounds, but the wire format forbids this gap.
    reference = root.regions[0].container.clone();
    reference.byte_length += 8;
    prefix[32..40].copy_from_slice(&reference.byte_length.to_le_bytes());
    for (i, entry) in file.index.entries.iter().enumerate() {
        let offset = 48 + i * 120 + 32;
        prefix[offset..offset + 8].copy_from_slice(&(entry.payload_offset + 8).to_le_bytes());
    }
    reference.index_sha256 = sha256_hex(&prefix);
    root.regions[0].container = reference.clone();
    assert!(
        ContainerIndex::parse(
            &prefix,
            &root,
            &reference,
            ContainerLocation::Region { x: 0, z: 0 }
        )
        .is_err(),
        "index-only validation rejects excess aligned padding"
    );
}

#[test]
fn payload_hash_and_zstd_frame_boundaries_fail_closed() {
    let (root, file) = encoded(Compression::Zstd);
    let entry = file.index.entry(PageKey::new(HGHT, 0, 0, 0)).unwrap();
    let stored = entry_bytes(&file, entry);
    let mut appended = stored.to_vec();
    appended.extend_from_slice(stored);
    let mut bad = entry.clone();
    bad.stored_bytes = appended.len() as u64;
    assert!(
        decode_page(&root, &bad, &appended).is_err(),
        "concatenated frames must not be accepted"
    );
    let mut trailing = stored.to_vec();
    trailing.push(0);
    bad.stored_bytes = trailing.len() as u64;
    assert!(
        decode_page(&root, &bad, &trailing).is_err(),
        "trailing bytes must not be ignored"
    );
    bad = entry.clone();
    bad.decoded_bytes = 8;
    assert!(
        decode_page(&root, &bad, stored).is_err(),
        "advertised output length bounds decompression"
    );
    bad = entry.clone();
    bad.payload_sha256[0] ^= 1;
    assert!(decode_page(&root, &bad, stored).is_err());
    assert!(decode_page(&root, entry, &stored[..stored.len() - 1]).is_err());
}

#[test]
fn root_rejects_ambiguity_before_container_io() {
    let root = root();
    let json = serde_json::to_string(&root).unwrap();
    Root::from_json(json.as_bytes()).unwrap();
    let duplicate = json.replacen('{', "{\"format\":\"myth-terrain\",", 1);
    assert!(Root::from_json(duplicate.as_bytes()).is_err());
    let nested=json.replace("\"extensions\":{}","\"extensions\":{\"vendor.test\":{\"version\":1,\"required\":false,\"data\":{\"same\":1,\"same\":2}}}");
    assert!(Root::from_json(nested.as_bytes()).is_err());
    assert!(
        Root::from_json(
            json.replace("\"min_x\":\"0\"", "\"min_x\":\"-0\"")
                .as_bytes()
        )
        .is_err()
    );
    let mut unknown = root.clone();
    unknown.required_payloads.push(RequiredPayload {
        kind: FourCc(*b"ZZZZ"),
        payload_schema: 1,
        compression: 0,
    });
    assert!(matches!(unknown.validate(), Err(Error::Unsupported(_))));
    let mut overflow = root;
    overflow.grid.cell_size_m[0] = 1e308;
    assert!(overflow.validate().is_err());
    overflow.grid.cell_size_m[0] = 1.;
    overflow.layers[0].name = "x".repeat(16385);
    assert!(
        overflow.to_json().is_err(),
        "writer must obey the JSON string budget too"
    );
}

#[test]
fn negative_tile_uses_floor_region_and_wrong_routing_is_rejected() {
    let mut root = root();
    root.base_tile_bounds.min_x = -1;
    root.base_tile_bounds.max_x_exclusive = 0;
    root.regions[0].x = -1;
    let coord = PageCoord {
        lod: 0,
        x: -1,
        z: 0,
    };
    assert_eq!(
        coord.location(&root.grid),
        ContainerLocation::Region { x: -1, z: 0 }
    );
    let file = encode_container(
        &root,
        ContainerLocation::Region { x: -1, z: 0 },
        &inputs(&root, coord, Compression::Raw),
        3,
    )
    .unwrap();
    root.regions[0].container = file.reference("negative.region");
    let reference = &root.regions[0].container;
    ContainerIndex::parse(
        &file.bytes[..408],
        &root,
        reference,
        ContainerLocation::Region { x: -1, z: 0 },
    )
    .unwrap();
    assert!(
        ContainerIndex::parse(
            &file.bytes[..408],
            &root,
            reference,
            ContainerLocation::Region { x: 0, z: 0 }
        )
        .is_err()
    );
}

#[test]
fn malformed_heights_and_non_normalized_weights_are_rejected() {
    let root = root();
    let mut raw = vec![0; 12 + root.grid.height_sample_count() * 2];
    raw[..8].copy_from_slice(&i64::MAX.to_le_bytes());
    raw[8..12].copy_from_slice(&1_u32.to_le_bytes());
    raw[12..14].copy_from_slice(&1_u16.to_le_bytes());
    assert!(decode_raw_page(&root, PageKey::new(HGHT, 0, 0, 0), &raw).is_err());
    let mut pages = inputs(&root, PageCoord { lod: 0, x: 0, z: 0 }, Compression::Raw);
    let PagePayload::Weight(p) = &mut pages[2].payload else {
        panic!()
    };
    p.weights[0] = 0;
    assert!(encode_page_payload(&root, pages[2].key, &pages[2].payload).is_err());
}
