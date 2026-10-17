//! Bounded production-scale validation fixtures, not a general-purpose cooker.
//!
//! The ordinary editable Dataset intentionally has a smaller memory limit. This
//! tool samples an explicit procedural source one page at a time, writes real
//! source and cooked containers, and authenticates the source root in the build.
mod scale_edit;
use myth_terrain::{
    BuildInfo, COVR, Compression, ContainerIndex, ContainerLocation, ContainerRef, Coverage,
    CoveragePage, DIRECTORY_ENTRY_BYTES, DirectoryEntry, Error, FormatVersion, Grid, HEADER_BYTES,
    HGHT, HeightPage, Layer, MAGIC, PageKey, PageMetadata, PagePayload, Profile, REQUIRED,
    RegionRef, RequiredPayload, Result, Root, TileBounds, WGHT, WeightPage, decode_page,
    encode_page_payload, expected_page_coords, sha256, sha256_hex,
};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashSet},
    env,
    fs::{self, File, OpenOptions},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    process::ExitCode,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    time::Instant,
};

const N: u32 = 256;
const W: u32 = 32;
const SEED: u64 = 0x6d79_7468_7465_7272;
const MAX_TICK: i64 = 1295;
const QUANTUM: f64 = 1.0 / 64.0;

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidAsset(message.into())
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn triangular(value: i64, period: i64) -> i64 {
    let local = value.rem_euclid(period);
    local.min(period - local)
}

fn height_tick(x: i64, z: i64) -> i64 {
    let noise = mix((x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (z as u64).wrapping_mul(0xd6e8_feb8_6659_fd93)
        ^ SEED)
        & 15;
    triangular(x, 8192) / 4
        + triangular(z, 4096) / 8
        + i64::try_from(noise).expect("four-bit noise")
}

fn coverage(x: i64, z: i64, step: i64) -> Coverage {
    // A finite authored hole is identical in all three world sizes. Integer
    // interval overlap is the exact reduction of its fine half-open cells.
    if x >= 800 || z >= 800 || x + step <= 784 || z + step <= 784 {
        Coverage::Solid
    } else if x >= 784 && z >= 784 && x + step <= 800 && z + step <= 800 {
        Coverage::Hole
    } else {
        Coverage::Mixed
    }
}

fn payload(root: &Root, key: PageKey) -> Result<(PagePayload, PageMetadata)> {
    let coord = key.coord;
    let step = 1_i64 << coord.lod;
    let ox = coord.x * i64::from(N) * step;
    let oz = coord.z * i64::from(N) * step;
    let mut metadata = PageMetadata::default();
    let data = if key.kind == HGHT {
        let mut ticks = Vec::with_capacity(root.grid.height_sample_count());
        for z in 0..=i64::from(N) {
            for x in 0..=i64::from(N) {
                ticks.push(height_tick(ox + x * step, oz + z * step));
            }
        }
        metadata.min_height_tick = 0;
        metadata.max_height_tick = MAX_TICK;
        // The unfloored triangular terms are affine inside every coarse cell:
        // their breakpoints are multiples of 2048, and max step is 256. Each
        // floored sample differs from that affine surface by (-2, 0] ticks;
        // deterministic noise is [0, 15]. Both fine and coarse triangular
        // interpolation remain in this interval, hence error < 17 ticks.
        metadata.height_error_m = if coord.lod == 0 { 0.0 } else { 17.0 * QUANTUM };
        PagePayload::Height(HeightPage { ticks })
    } else if key.kind == COVR {
        let mut cells = Vec::with_capacity(root.grid.cell_count());
        for z in 0..i64::from(N) {
            for x in 0..i64::from(N) {
                cells.push(coverage(ox + x * step, oz + z * step, step));
            }
        }
        if cells.contains(&Coverage::Mixed) {
            // Strictly larger than the source solid AABB diagonal, including
            // vertical range, so omitted boundary geometry has a safe bound.
            metadata.coverage_error_m =
                (2.0 * (step as f64).powi(2) + (MAX_TICK as f64 * QUANTUM).powi(2)).sqrt() + 1.0;
        }
        PagePayload::Coverage(CoveragePage { cells })
    } else if key.kind == WGHT {
        PagePayload::Weight(WeightPage {
            palette: vec![1],
            weights: vec![255; root.grid.weight_sample_count()],
        })
    } else {
        return Err(invalid("unsupported fixture payload"));
    };
    Ok((data, metadata))
}

#[derive(Default, Serialize)]
struct Totals {
    containers: u64,
    page_coordinates: u64,
    payloads: u64,
    container_bytes: u64,
    index_bytes: u64,
    stored_payload_bytes: u64,
    decoded_payload_bytes: u64,
    runtime_decoded_page_bytes_all_lods: u64,
    largest_index_bytes: u64,
    largest_decoded_payload_bytes: u64,
}

impl Totals {
    fn include(&mut self, reference: &ContainerRef, entries: &[DirectoryEntry]) {
        self.containers += 1;
        self.page_coordinates += entries.len() as u64 / 3;
        self.payloads += entries.len() as u64;
        self.container_bytes += reference.byte_length;
        self.index_bytes += reference.index_byte_length;
        self.largest_index_bytes = self.largest_index_bytes.max(reference.index_byte_length);
        for entry in entries {
            self.stored_payload_bytes += entry.stored_bytes;
            self.decoded_payload_bytes += entry.decoded_bytes;
            // Decoded format bytes are compact u16/u32/packed cells. Runtime
            // CPU pages use i64 heights and one byte per Coverage instead.
            // This counts actual Vec element storage, excluding allocator and
            // object overhead; it is a lower bound on whole-world residency.
            self.runtime_decoded_page_bytes_all_lods += match entry.key.kind {
                HGHT => u64::from(N + 1).pow(2) * 8,
                COVR => u64::from(N).pow(2),
                WGHT => u64::from(W + 1).pow(2) + 4,
                _ => 0,
            };
            self.largest_decoded_payload_bytes =
                self.largest_decoded_payload_bytes.max(entry.decoded_bytes);
        }
    }
}

/// Only payload scratch buffers and a bounded directory are held. The overview
/// may contain thousands of pages, so encode_container's whole-file Vec is not
/// appropriate here. Every emitted directory is subsequently parsed by the
/// production codec, and every payload is round-tripped before writing.
struct ContainerWriter {
    file: File,
    path: PathBuf,
    entries: Vec<DirectoryEntry>,
    expected_entries: usize,
    offset: u64,
}

impl ContainerWriter {
    fn new(path: PathBuf, count: usize) -> Result<Self> {
        let index_bytes = HEADER_BYTES + count * DIRECTORY_ENTRY_BYTES;
        let mut file = OpenOptions::new()
            .write(true)
            .read(true)
            .create_new(true)
            .open(&path)?;
        file.write_all(&vec![0; index_bytes])?;
        Ok(Self {
            file,
            path,
            entries: Vec::with_capacity(count),
            expected_entries: count,
            offset: index_bytes as u64,
        })
    }

    fn append(&mut self, entry: &DirectoryEntry, stored: &[u8]) -> Result<()> {
        let aligned = (self.offset + 7) & !7;
        self.file
            .write_all(&[0; 8][..(aligned - self.offset) as usize])?;
        self.file.write_all(stored)?;
        let mut entry = entry.clone();
        entry.payload_offset = aligned;
        self.entries.push(entry);
        self.offset = aligned + stored.len() as u64;
        Ok(())
    }

    fn finish(mut self) -> Result<(ContainerRef, Vec<DirectoryEntry>)> {
        if self.entries.len() != self.expected_entries {
            return Err(invalid("fixture container entry count mismatch"));
        }
        self.entries.sort_by_key(|entry| entry.key);
        let mut index =
            Vec::with_capacity(HEADER_BYTES + self.entries.len() * DIRECTORY_ENTRY_BYTES);
        index.extend(MAGIC);
        index.extend(0_u16.to_le_bytes());
        index.extend(1_u16.to_le_bytes());
        index.extend((HEADER_BYTES as u32).to_le_bytes());
        index.extend((HEADER_BYTES as u64).to_le_bytes());
        index.extend((self.entries.len() as u32).to_le_bytes());
        index.extend((DIRECTORY_ENTRY_BYTES as u32).to_le_bytes());
        index.extend(self.offset.to_le_bytes());
        index.extend((self.entries.len() as u64 * DIRECTORY_ENTRY_BYTES as u64).to_le_bytes());
        for entry in &self.entries {
            index.extend(entry.key.kind.0);
            index.extend(entry.payload_schema.to_le_bytes());
            index.extend(entry.flags.to_le_bytes());
            index.extend(entry.key.coord.lod.to_le_bytes());
            index.extend(entry.compression.to_le_bytes());
            index.extend(entry.key.coord.x.to_le_bytes());
            index.extend(entry.key.coord.z.to_le_bytes());
            index.extend(entry.payload_offset.to_le_bytes());
            index.extend(entry.stored_bytes.to_le_bytes());
            index.extend(entry.decoded_bytes.to_le_bytes());
            index.extend(entry.payload_sha256);
            index.extend(entry.metadata.min_height_tick.to_le_bytes());
            index.extend(entry.metadata.max_height_tick.to_le_bytes());
            index.extend(entry.metadata.height_error_m.to_le_bytes());
            index.extend(entry.metadata.coverage_error_m.to_le_bytes());
        }
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&index)?;
        self.file.sync_all()?;
        let reference = ContainerRef {
            uri: self
                .path
                .file_name()
                .ok_or_else(|| invalid("missing container filename"))?
                .to_string_lossy()
                .into_owned(),
            byte_length: self.offset,
            index_byte_length: index.len() as u64,
            index_sha256: sha256_hex(&index),
        };
        Ok((reference, self.entries))
    }
}

fn encode(root: &Root, key: PageKey) -> Result<(DirectoryEntry, Vec<u8>)> {
    let (payload, metadata) = payload(root, key)?;
    let raw = encode_page_payload(root, key, &payload)?;
    let stored = zstd::bulk::compress(&raw, 1)?;
    let entry = DirectoryEntry {
        key,
        payload_schema: 1,
        flags: REQUIRED,
        compression: Compression::Zstd as u32,
        payload_offset: 0,
        stored_bytes: stored.len() as u64,
        decoded_bytes: raw.len() as u64,
        payload_sha256: sha256(&raw),
        metadata,
    };
    if decode_page(root, &entry, &stored)? != payload {
        return Err(invalid(
            "fixture codec roundtrip differs from procedural source",
        ));
    }
    Ok((entry, stored))
}

struct RegionOutput {
    ordinal: usize,
    source: (ContainerRef, Vec<DirectoryEntry>),
    cooked: (ContainerRef, Vec<DirectoryEntry>),
}

fn write_region(directory: &Path, root: &Root, ordinal: usize) -> Result<RegionOutput> {
    let region = &root.regions[ordinal];
    let location = ContainerLocation::Region {
        x: region.x,
        z: region.z,
    };
    let coords = expected_page_coords(root, location)?;
    let source_count = coords.iter().filter(|coord| coord.lod == 0).count();
    let mut source = ContainerWriter::new(
        directory.join(format!(
            "source-{}-{}.myth-terrain-region",
            region.x, region.z
        )),
        source_count * 3,
    )?;
    let mut cooked = ContainerWriter::new(
        directory.join(format!(
            "cooked-{}-{}.myth-terrain-region",
            region.x, region.z
        )),
        coords.len() * 3,
    )?;
    for coord in coords {
        for kind in [COVR, HGHT, WGHT] {
            let (entry, stored) = encode(root, PageKey { kind, coord })?;
            if coord.lod == 0 {
                source.append(&entry, &stored)?;
            }
            cooked.append(&entry, &stored)?;
        }
    }
    Ok(RegionOutput {
        ordinal,
        source: source.finish()?,
        cooked: cooked.finish()?,
    })
}

fn template(side: u32) -> Root {
    let placeholder = ContainerRef {
        uri: "pending".into(),
        byte_length: 48,
        index_byte_length: 48,
        index_sha256: "0".repeat(64),
    };
    let mut regions = Vec::new();
    for z in 0..i64::from(side / 4) {
        for x in 0..i64::from(side / 4) {
            regions.push(RegionRef {
                x,
                z,
                container: placeholder.clone(),
            });
        }
    }
    Root {
        format: "myth-terrain".into(),
        version: FormatVersion::default(),
        profile: Profile::Cooked,
        dataset_id: "00000000-0000-4000-8000-000000000901".into(),
        revision_id: format!("00000000-0000-4000-8000-{:012}", 910_000 + side),
        grid_id: "00000000-0000-4000-8000-000000000902".into(),
        grid: Grid {
            tile_cells: N,
            weight_cells: W,
            cell_size_m: [1.0; 2],
            height_quantum_m: QUANTUM,
            region_lod: 2,
            max_lod: side.ilog2(),
        },
        base_tile_bounds: TileBounds {
            min_x: 0,
            min_z: 0,
            max_x_exclusive: i64::from(side),
            max_z_exclusive: i64::from(side),
        },
        layers: vec![Layer {
            id: 1,
            name: "ground".into(),
            material_slot: "ground".into(),
            uv_period_m: [4.0; 2],
        }],
        regions,
        overview: Some(placeholder),
        build: Some(BuildInfo {
            source_root_sha256: "0".repeat(64),
            cooker: "myth-terrain-scale-fixture".into(),
            cooker_version: "1".into(),
            recipe_sha256: "0".repeat(64),
        }),
        required_payloads: [COVR, HGHT, WGHT]
            .into_iter()
            .map(|kind| RequiredPayload {
                kind,
                payload_schema: 1,
                compression: 1,
            })
            .collect(),
        content_refs: Vec::new(),
        extensions: BTreeMap::new(),
    }
}

fn check_indices(directory: &Path, root: &Root) -> Result<()> {
    let mut locations: Vec<_> = root
        .regions
        .iter()
        .map(|region| ContainerLocation::Region {
            x: region.x,
            z: region.z,
        })
        .collect();
    if root.overview.is_some() {
        locations.push(ContainerLocation::Overview);
    }
    let count = locations.len();
    for (ordinal, location) in locations.into_iter().enumerate() {
        let reference = root
            .container(location)
            .ok_or_else(|| invalid("missing fixture container"))?;
        let mut file = File::open(directory.join(&reference.uri))?;
        if file.metadata()?.len() != reference.byte_length {
            return Err(invalid("stored fixture length mismatch"));
        }
        let mut bytes = vec![0; reference.index_byte_length as usize];
        file.read_exact(&mut bytes)?;
        let index = ContainerIndex::parse(&bytes, root, reference, location)?;
        for entry in &index.entries {
            file.seek(SeekFrom::Start(entry.payload_offset))?;
            let mut stored = vec![0; entry.stored_bytes as usize];
            file.read_exact(&mut stored)?;
            // This verifies the actual file placement, frame boundaries,
            // decoded size, SHA-256, and payload/metadata contracts separately
            // from the pre-write roundtrip above. It never loads a container.
            decode_page(root, entry, &stored)?;
        }
        if (ordinal + 1).is_multiple_of(256) || ordinal + 1 == count {
            eprintln!(
                "verify {:?}: containers {}/{count}",
                root.profile,
                ordinal + 1
            );
        }
    }
    Ok(())
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().create_new(true).write(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

fn generate(directory: &Path, side: u32, workers: usize) -> Result<()> {
    if directory.exists() {
        return Err(invalid(
            "fixture output already exists; choose a new directory",
        ));
    }
    fs::create_dir_all(directory)?;
    let started = Instant::now();
    let mut cooked = template(side);
    let mut source = cooked.clone();
    source.profile = Profile::Source;
    source.grid.max_lod = 0;
    source.overview = None;
    source.build = None;
    source.revision_id = format!("00000000-0000-4000-8000-{:012}", 920_000 + side);
    let recipe = serde_json::to_vec_pretty(&serde_json::json!({
        "kind": "myth-terrain-scale-procedural-source", "version": 1, "seed": SEED.to_string(),
        "tile_count": [side,side], "tile_cells": N, "weight_cells": W, "spacing_m": 1,
        "height_quantum_m": QUANTUM, "source": "triangular(x,8192)/4 + triangular(z,4096)/8 + (splitmix64(x*A xor z*B xor seed) & 15), integer divisions",
        "hash_a": "9e3779b97f4a7c15", "hash_b": "d6e8feb86659fd93",
        "hole_base_cells": [784,784,800,800], "weight": "layer 1, full 255",
        "height_error_bound_m": 17.0 * QUANTUM,
        "height_error_proof": "For steps <=256, triangular breakpoints align with coarse cells. Fine and coarse interpolants lie in the same affine base plus [-2,15] tick interval.",
        "compression": "zstd-0.13.3-level-1", "general_cooker": false
    }))?;
    write_new(&directory.join("recipe.json"), &recipe)?;
    let mut source_totals = Totals::default();
    let mut cooked_totals = Totals::default();
    let mut distinct_heights = HashSet::new();
    let mut ordered_payload_digest = Sha256::new();
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::sync_channel(workers);
    // Worker roots are read-only; each owns at most one page's data. The result
    // channel is bounded too, preventing a slow metadata collector from growing
    // an unbounded queue of completed directories.
    let references = std::thread::scope(|scope| -> Result<Vec<_>> {
        let root = &cooked;
        for _ in 0..workers {
            let sender = sender.clone();
            let next = &next;
            scope.spawn(move || {
                loop {
                    let ordinal = next.fetch_add(1, Ordering::Relaxed);
                    if ordinal >= root.regions.len() {
                        break;
                    }
                    let output = write_region(directory, root, ordinal);
                    let failed = output.is_err();
                    if sender.send(output).is_err() || failed {
                        break;
                    }
                }
            });
        }
        drop(sender);
        let mut references = Vec::with_capacity(root.regions.len());
        for output in receiver {
            let output = output?;
            source_totals.include(&output.source.0, &output.source.1);
            cooked_totals.include(&output.cooked.0, &output.cooked.1);
            for entry in &output.cooked.1 {
                if entry.key.kind == HGHT {
                    distinct_heights.insert(entry.payload_sha256);
                }
            }
            references.push((output.ordinal, output.source.0, output.cooked.0));
            if references.len().is_multiple_of(64) || references.len() == root.regions.len() {
                eprintln!(
                    "world-{side}: regions {}/{}, elapsed {:.1}s",
                    references.len(),
                    root.regions.len(),
                    started.elapsed().as_secs_f64()
                );
            }
        }
        if references.len() != root.regions.len() {
            return Err(invalid("incomplete fixture generation"));
        }
        references.sort_by_key(|item| item.0);
        Ok(references)
    })?;
    for (ordinal, source_ref, cooked_ref) in references {
        ordered_payload_digest.update(cooked_ref.index_sha256.as_bytes());
        source.regions[ordinal].container = source_ref;
        cooked.regions[ordinal].container = cooked_ref;
    }
    let coords = expected_page_coords(&cooked, ContainerLocation::Overview)?;
    let mut overview = ContainerWriter::new(
        directory.join("overview.myth-terrain-region"),
        coords.len() * 3,
    )?;
    for coord in coords {
        for kind in [COVR, HGHT, WGHT] {
            let (entry, stored) = encode(&cooked, PageKey { kind, coord })?;
            if kind == HGHT {
                distinct_heights.insert(entry.payload_sha256);
            }
            overview.append(&entry, &stored)?;
        }
    }
    let (reference, entries) = overview.finish()?;
    cooked_totals.include(&reference, &entries);
    ordered_payload_digest.update(reference.index_sha256.as_bytes());
    cooked.overview = Some(reference);
    let source_bytes = source.to_json()?;
    let build = cooked
        .build
        .as_mut()
        .ok_or_else(|| invalid("missing build"))?;
    build.source_root_sha256 = sha256_hex(&source_bytes);
    build.recipe_sha256 = sha256_hex(&recipe);
    let cooked_bytes = cooked.to_json()?;
    check_indices(directory, &source)?;
    check_indices(directory, &cooked)?;
    if distinct_heights.len() as u64 != cooked_totals.page_coordinates {
        return Err(invalid(
            "unexpected duplicate height payloads in scale fixture",
        ));
    }
    // Both roots are published only after their complete bounded validation.
    write_new(&directory.join("source.myth-terrain"), &source_bytes)?;
    write_new(&directory.join("cooked.myth-terrain"), &cooked_bytes)?;
    let report = serde_json::json!({
        "version": 1, "side_tiles": side, "extent_m": side * N, "workers": workers,
        "elapsed_seconds": started.elapsed().as_secs_f64(),
        "source": source_totals, "cooked": cooked_totals,
        "source_root_bytes": source_bytes.len(), "cooked_root_bytes": cooked_bytes.len(),
        "source_root_sha256": sha256_hex(&source_bytes), "cooked_root_sha256": sha256_hex(&cooked_bytes),
        "ordered_container_indices_sha256": myth_terrain::hex_digest(&ordered_payload_digest.finalize().into()),
        "distinct_cooked_height_payloads": distinct_heights.len(),
        "all_payloads_roundtrip_verified": true, "all_indices_read_back_verified": true,
        "all_payloads_read_back_verified": true,
        "lod0_source_cooked_payloads_identical": true, "height_error_proof": "recipe.json",
        "whole_world_dataset_loaded": false,
        "scope": "procedural production-scale validation fixture; general editable Dataset limits unchanged"
    });
    write_new(
        &directory.join("fixture-report.json"),
        &serde_json::to_vec_pretty(&report)?,
    )?;
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

fn execute() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" {
        println!(
            "myth-terrain-scale DIRECTORY --tiles 8|64|256 [--workers 1..16]\nmyth-terrain-scale edit SOURCE_ROOT OUTPUT_DIRECTORY\nCreates a new directory containing bounded-generated source+cooked fixtures.\nUse a release build for the 256x256 dataset; all real payloads are written.\nThe edit probe independently edits and publishes an actual 2x2 tile work area."
        );
        return Ok(());
    }
    if args[0] == "edit" {
        if args.len() != 3 {
            return Err(invalid("edit requires SOURCE_ROOT OUTPUT_DIRECTORY"));
        }
        return scale_edit::run(Path::new(&args[1]), Path::new(&args[2]));
    }
    let directory = PathBuf::from(&args[0]);
    let mut side = None;
    let mut workers = 4;
    let mut index = 1;
    while index < args.len() {
        let value = args
            .get(index + 1)
            .ok_or_else(|| invalid("missing option value"))?;
        match args[index].as_str() {
            "--tiles" => {
                side = Some(
                    value
                        .parse::<u32>()
                        .map_err(|_| invalid("invalid tile count"))?,
                );
            }
            "--workers" => {
                workers = value
                    .parse::<usize>()
                    .map_err(|_| invalid("invalid worker count"))?;
            }
            _ => return Err(invalid("unknown fixture option")),
        }
        index += 2;
    }
    let side = side.ok_or_else(|| invalid("--tiles is required"))?;
    if ![8, 64, 256].contains(&side) || !(1..=16).contains(&workers) {
        return Err(invalid(
            "supported sizes are 8, 64, 256 tiles; workers 1..16",
        ));
    }
    generate(&directory, side, workers)
}

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
