//! Local authoring proof reads actual pages from a production-scale source.
//! It publishes a separate local asset; it does not rewrite the complete world.
use super::{N, W, invalid, write_new};
use myth_terrain::{
    COVR, ContainerIndex, ContainerLocation, HGHT, PageCoord, PageKey, PagePayload, Profile,
    Result, Root, WGHT,
    cook::{CookRecipe, PublishFault, SampleInput, read_dataset, validate_dataset},
    decode_page,
    edit::{TerrainBrush, TerrainBrushOperation, TerrainEditSession, TerrainEditSnapshot},
    encode_page_payload, sha256_hex,
};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
    time::Instant,
};

pub(super) fn run(source_path: &Path, directory: &Path) -> Result<()> {
    if directory.exists() {
        return Err(invalid("local edit output already exists"));
    }
    let started = Instant::now();
    let mut bytes = Vec::new();
    File::open(source_path)?
        .take(myth_terrain::MAX_ROOT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    let root = Root::from_json(&bytes)?;
    if root.profile != Profile::Source || root.grid.tile_cells != N || root.grid.weight_cells != W {
        return Err(invalid(
            "local probe requires the production scale source profile",
        ));
    }
    let parent = source_path
        .parent()
        .ok_or_else(|| invalid("source root has no directory"))?;
    let mut input = SampleInput {
        tile_cells: N,
        weight_cells: W,
        tile_origin: [2, 2],
        tile_count: [2, 2],
        cell_size_m: root.grid.cell_size_m,
        height_quantum_m: root.grid.height_quantum_m,
        heights_m: vec![f64::NAN; (2 * N as usize + 1).pow(2)],
        coverage: vec![0; (2 * N as usize).pow(2)],
        layers: root.layers.clone(),
        weights: vec![0; (2 * W as usize + 1).pow(2)],
        dataset_id: Some(root.dataset_id.clone()),
        grid_id: Some(root.grid_id.clone()),
        region_lod: 1,
    };
    if input.layers.len() != 1 {
        return Err(invalid("local probe requires one source layer"));
    }
    let mut cached: BTreeMap<ContainerLocation, ContainerIndex> = BTreeMap::new();
    let mut index_bytes_read = 0_u64;
    let mut payload_bytes_read = 0_u64;
    for z in 2..4 {
        for x in 2..4 {
            let coord = PageCoord { lod: 0, x, z };
            let location = coord.location(&root.grid);
            let reference = root
                .container(location)
                .ok_or_else(|| invalid("source omits local work area"))?;
            let mut file = File::open(parent.join(&reference.uri))?;
            if let std::collections::btree_map::Entry::Vacant(entry) = cached.entry(location) {
                let mut index_bytes = vec![0; reference.index_byte_length as usize];
                file.read_exact(&mut index_bytes)?;
                index_bytes_read += reference.index_byte_length;
                entry.insert(ContainerIndex::parse(
                    &index_bytes,
                    &root,
                    reference,
                    location,
                )?);
            }
            let index = cached.get(&location).expect("inserted index");
            for kind in [COVR, HGHT, WGHT] {
                let entry = index
                    .entry(PageKey { coord, kind })
                    .ok_or_else(|| invalid("source page missing"))?;
                file.seek(SeekFrom::Start(entry.payload_offset))?;
                let mut stored = vec![0; entry.stored_bytes as usize];
                file.read_exact(&mut stored)?;
                payload_bytes_read += entry.stored_bytes;
                let dx = (x - 2) as usize;
                let dz = (z - 2) as usize;
                match decode_page(&root, entry, &stored)? {
                    PagePayload::Height(page) => {
                        let n = N as usize;
                        for j in 0..=n {
                            for i in 0..=n {
                                let at = (dz * n + j) * (2 * n + 1) + dx * n + i;
                                let value =
                                    page.ticks[j * (n + 1) + i] as f64 * root.grid.height_quantum_m;
                                if input.heights_m[at].is_finite()
                                    && input.heights_m[at].to_bits() != value.to_bits()
                                {
                                    return Err(invalid(
                                        "source shared border differs in local work area",
                                    ));
                                }
                                input.heights_m[at] = value;
                            }
                        }
                    }
                    PagePayload::Coverage(page) => {
                        let n = N as usize;
                        for j in 0..n {
                            for i in 0..n {
                                input.coverage[(dz * n + j) * (2 * n) + dx * n + i] =
                                    page.cells[j * n + i] as u8;
                            }
                        }
                    }
                    PagePayload::Weight(page) => {
                        if page.palette != vec![input.layers[0].id] {
                            return Err(invalid("unexpected local source palette"));
                        }
                        let w = W as usize;
                        for j in 0..=w {
                            for i in 0..=w {
                                input.weights[(dz * w + j) * (2 * w + 1) + dx * w + i] =
                                    page.weights[j * (w + 1) + i];
                            }
                        }
                    }
                }
            }
        }
    }
    fs::create_dir_all(directory)?;
    let recipe = CookRecipe {
        max_lod: 1,
        ..CookRecipe::default()
    };
    let snapshot = TerrainEditSnapshot::new(input, recipe)?;
    let original = snapshot.input.clone();
    let mut session = TerrainEditSession::new(snapshot)?;
    let baseline = session.build_candidate(directory, None, PublishFault::None)?;
    session.brush(&TerrainBrush {
        center_base_cell: [768, 768],
        radius_m: 6.0,
        operation: TerrainBrushOperation::HeightDelta { meters: 1.0 },
    })?;
    let edited = session.snapshot().input.clone();
    if !session.undo()
        || session.snapshot().input != original
        || !session.redo()
        || session.snapshot().input != edited
    {
        return Err(invalid("local undo/redo did not restore source data"));
    }
    let corner = session.build_candidate(directory, Some(&baseline), PublishFault::None)?;
    let changed_base_tiles = corner
        .report
        .changed_pages
        .iter()
        .filter(|key| key.kind == HGHT && key.coord.lod == 0)
        .count();
    if changed_base_tiles != 4 {
        return Err(invalid(
            "four-tile corner brush did not update all shared pages",
        ));
    }
    session.brush(&TerrainBrush {
        center_base_cell: [650, 650],
        radius_m: 4.0,
        operation: TerrainBrushOperation::HeightDelta { meters: 0.5 },
    })?;
    let incremental = session.build_candidate(directory, Some(&corner), PublishFault::None)?;
    if incremental.report.cooked_reused.len() != 3 || incremental.report.cooked_rebuilt.len() != 2 {
        return Err(invalid(
            "local edit did not reuse the three unaffected base pages",
        ));
    }
    session.publish_candidate(
        &incremental,
        &directory.join("edited.myth-terrain"),
        PublishFault::None,
    )?;
    let recovered =
        TerrainEditSession::new(TerrainEditSnapshot::load(&incremental.recovery_path)?)?;
    let recovered_candidate = recovered.build_candidate(directory, None, PublishFault::None)?;
    for (key, page) in &incremental.runtime.pages {
        let other = recovered_candidate
            .runtime
            .pages
            .get(key)
            .ok_or_else(|| invalid("recovery omitted page"))?;
        if page.metadata != other.metadata
            || encode_page_payload(&incremental.runtime.root, *key, &page.payload)?
                != encode_page_payload(&recovered_candidate.runtime.root, *key, &other.payload)?
        {
            return Err(invalid("recovery changed derived runtime payload"));
        }
    }
    let loaded = read_dataset(&directory.join("edited.myth-terrain"))?;
    let loaded_source = read_dataset(&incremental.source_path)?;
    let validation = validate_dataset(&loaded, Some(&loaded_source))?;
    write_new(
        &directory.join("local-edit-report.json"),
        &serde_json::to_vec_pretty(&serde_json::json!({
            "version": 1, "source_root": source_path, "source_root_sha256": sha256_hex(&bytes),
            "source_root_bytes_read": bytes.len(), "source_index_bytes_read": index_bytes_read,
            "source_payload_bytes_read": payload_bytes_read, "source_payloads_decoded": 12,
            "local_tile_origin": [2,2], "local_tile_count": [2,2], "tile_cells": N,
            "snapshot_bytes": session.snapshot().to_bytes()?.len(), "four_corner_height_pages_changed": changed_base_tiles,
            "second_edit_rebuilt_coordinates": incremental.report.cooked_rebuilt.len(),
            "second_edit_reused_coordinates": incremental.report.cooked_reused.len(),
            "undo_redo_verified": true, "recovery_rebuild_payloads_identical": true,
            "published_root": directory.join("edited.myth-terrain"), "validation": validation,
            "elapsed_seconds": started.elapsed().as_secs_f64(),
            "scope": "Bounded 2x2 work area read from actual production source, independently edited and published. No claim of full-world editor load or merged large-world root."
        }))?,
    )?;
    println!(
        "local edit verified: {}",
        directory.join("local-edit-report.json").display()
    );
    Ok(())
}
