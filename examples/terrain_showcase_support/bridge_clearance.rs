//! Explicit compatibility for the original, immutable Cedar Crossing package.
//!
//! A road's round grading cap extends inside each bridge entrance. The original
//! package graded those caps to the exact deck height, producing overlapping
//! terrain and bridge surfaces. New authoring leaves an 8cm bridge threshold.
//! This adapter rebuilds that same edit source into a separate cache and changes
//! only the in-memory terrain reference. The opened package is never rewritten.
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

use myth::{
    scene_io::{AssetDocument, Result, SceneDocument, SceneIoError},
    terrain::{
        Root,
        cook::{self, Dataset, PublishFault, SampleInput},
        edit::{TerrainEditSession, TerrainEditSnapshot},
        linear_content::LinearKind,
        sha256_hex,
    },
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

const VERSION: u32 = 1;
const MAP_SHA: &str = "08bf1bac9d0ace0feea46a8e8283b559e65dbd74d2c87f5248e42138bba844f5";
const SOURCE_SHA: &str = "7871b761e39848a5f3bffb302099cea11c1a723a4122a6f9770ec54642b93d16";
const RUNTIME_SHA: &str = "db8471d7f3085f577ebd341ab1f4d3a647016a2318cf304118e24ae0fbaf83d5";
const EDIT_SHA: &str = "579e34a3ccf2782f7edf87957c12a7aa8395c0b8e27cc7498e1d7021d96f2d1d";
const BRIDGE_ID: &str = "00000000-0000-4000-8000-000000000913";
const APPROACH_IDS: [&str; 2] = [
    "00000000-0000-4000-8000-000000000914",
    "00000000-0000-4000-8000-000000000915",
];
const DECK_Y: f64 = 13.4;

fn invalid(message: impl std::fmt::Display) -> SceneIoError {
    SceneIoError::Invalid(format!("Cedar bridge-clearance compatibility: {message}"))
}

fn checked_bytes(path: &Path, expected: &str) -> Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    if sha256_hex(&bytes) != expected {
        return Err(invalid(format!(
            "input changed; refusing automatic rebuild: {}",
            path.display()
        )));
    }
    Ok(bytes)
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CacheRecord {
    format: String,
    version: u32,
    original_map_sha256: String,
    original_source_sha256: String,
    original_runtime_sha256: String,
    original_edit_sha256: String,
    derived_snapshot_sha256: String,
    source_uri: PathBuf,
    source_sha256: String,
    runtime_uri: PathBuf,
    runtime_sha256: String,
    recovery_uri: PathBuf,
    recovery_sha256: String,
    runtime_revision: String,
    verification: Value,
}

/// Canonicalize the existing prefix before creating any output. This also
/// rejects a cache path which resolves through a symlink into the source map.
fn future_directory(path: &Path) -> Result<PathBuf> {
    let mut ancestor = std::path::absolute(path)?;
    let mut tail = Vec::new();
    while !ancestor.exists() {
        tail.push(
            ancestor
                .file_name()
                .ok_or_else(|| invalid("cache has no existing ancestor"))?
                .to_owned(),
        );
        ancestor = ancestor
            .parent()
            .ok_or_else(|| invalid("cache has no parent"))?
            .to_owned();
    }
    let mut result = ancestor.canonicalize()?;
    for component in tail.into_iter().rev() {
        result.push(component);
    }
    Ok(result)
}

/// Restrict the compatibility change to two explicit, verified road ends. The
/// full original snapshot digest is checked before entering this function.
fn lower_approaches(snapshot: &mut TerrainEditSnapshot) -> Result<()> {
    let source = snapshot
        .composition
        .as_mut()
        .ok_or_else(|| invalid("missing composition"))?;
    let bridge = source
        .features
        .iter()
        .find(|feature| feature.id == BRIDGE_ID)
        .ok_or_else(|| invalid("missing authored bridge"))?;
    if bridge.kind != LinearKind::Bridge
        || bridge.width_m != 5.2
        || bridge.points.len() != 2
        || bridge
            .points
            .iter()
            .any(|point| point.offset_m[1] != DECK_Y)
    {
        return Err(invalid("unexpected original bridge profile"));
    }
    let bridge_ends = bridge.points.clone();
    for (id, expected_end) in APPROACH_IDS.into_iter().zip(bridge_ends) {
        let approach = source
            .features
            .iter_mut()
            .find(|feature| feature.id == id)
            .ok_or_else(|| invalid("missing authored bridge approach"))?;
        if approach.kind != LinearKind::Road
            || approach.width_m != 5.2
            || approach.shoulder_m != 2.0
            || approach.points.len() != 2
            || approach.points.last() != Some(&expected_end)
        {
            return Err(invalid("unexpected original approach connection"));
        }
        approach.points.last_mut().unwrap().offset_m[1] = crate::world::BRIDGE_APPROACH_Y;
    }
    Ok(())
}

fn sample(input: &SampleInput, x: i64, z: i64) -> Result<f64> {
    let nx = i64::from(input.tile_count[0]) * i64::from(input.tile_cells);
    let nz = i64::from(input.tile_count[1]) * i64::from(input.tile_cells);
    let ix = x - input.tile_origin[0] * i64::from(input.tile_cells);
    let iz = z - input.tile_origin[1] * i64::from(input.tile_cells);
    if ix < 0 || ix > nx || iz < 0 || iz > nz {
        return Err(invalid("bridge verification is outside its source grid"));
    }
    input
        .heights_m
        .get((iz * (nx + 1) + ix) as usize)
        .copied()
        .ok_or_else(|| invalid("incomplete source heights"))
}

/// Source-level geometric check, independent of rendering order or AA. All
/// vertices of every cell intersecting the bridge rectangle remain below the
/// deck, so neither of its affine HF triangles can coincide with the deck.
fn verify_clearance(original: &Dataset, derived: &Dataset) -> Result<Value> {
    let before = cook::export_samples(original).map_err(invalid)?;
    let after = cook::export_samples(derived).map_err(invalid)?;
    if before.coverage != after.coverage || before.cell_size_m != [1.0, 1.0] {
        return Err(invalid("rebuild changed coverage or the known grid metric"));
    }
    let center_x = crate::world::river_x(crate::world::BRIDGE_Z);
    let min_x = center_x - 19.0;
    let max_x = center_x + 19.0;
    let min_z = crate::world::BRIDGE_Z - 2.6;
    let max_z = crate::world::BRIDGE_Z + 2.6;
    let mut maximum_height = f64::NEG_INFINITY;
    let mut samples = 0;
    let mut original_coplanar = 0;
    for z in min_z.floor() as i64..=max_z.ceil() as i64 {
        for x in min_x.floor() as i64..=max_x.ceil() as i64 {
            maximum_height = maximum_height.max(sample(&after, x, z)?);
            samples += 1;
            for triangle in [
                [(x, z), (x + 1, z), (x + 1, z + 1)],
                [(x, z), (x + 1, z + 1), (x, z + 1)],
            ] {
                if triangle.iter().all(|&(x, z)| {
                    (x as f64) >= min_x
                        && (x as f64) <= max_x
                        && (z as f64) >= min_z
                        && (z as f64) <= max_z
                }) && triangle.iter().all(|&(x, z)| {
                    sample(&before, x, z).is_ok_and(|height| (height - DECK_Y).abs() < 0.000_001)
                }) {
                    original_coplanar += 1;
                }
            }
        }
    }
    let clearance = DECK_Y - maximum_height;
    let river_cell = (center_x.floor() as i64, crate::world::BRIDGE_Z as i64);
    let river_before = sample(&before, river_cell.0, river_cell.1)?;
    let river_after = sample(&after, river_cell.0, river_cell.1)?;
    if clearance < 0.075 || river_before != river_after || original_coplanar == 0 {
        return Err(invalid(format!(
            "geometric acceptance failed: clearance={clearance}, river_before={river_before}, river_after={river_after}, original_coplanar={original_coplanar}"
        )));
    }
    Ok(json!({
        "original_fully_contained_coplanar_triangles": original_coplanar,
        "original_fully_contained_coplanar_area_m2": f64::from(original_coplanar) * 0.5,
        "checked_source_height_samples": samples,
        "minimum_bridge_clearance_m": clearance,
        "coverage_unchanged": true,
        "riverbed_center_before_m": river_before,
        "riverbed_center_after_m": river_after,
        "scope": "All LOD0 HF cell vertices intersecting the known rectangular bridge footprint; unchanged full coverage array and central riverbed height. No render bias or riverbed holes."
    }))
}

fn cache_file(directory: &Path, uri: &Path, sha: &str) -> Result<PathBuf> {
    if uri.is_absolute()
        || uri
            .components()
            .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(invalid("cache record contains a nonlocal URI"));
    }
    let path = directory.join(uri).canonicalize()?;
    if !path.starts_with(directory) {
        return Err(invalid("cache artifact escaped its directory"));
    }
    checked_bytes(&path, sha)?;
    Ok(path)
}

/// Returns migration evidence when the original known package was upgraded.
/// Unknown maps pass through unchanged. A recognized package with changed
/// source dependencies fails closed instead of overwriting user-authored data.
/// `cache_base` must resolve outside the entire source map directory.
pub fn prepare_document(
    document: &mut SceneDocument,
    map_path: &Path,
    cache_base: &Path,
) -> Result<Option<Value>> {
    if sha256_hex(&fs::read(map_path)?) != MAP_SHA {
        return Ok(None);
    }
    let map_path = map_path.canonicalize()?;
    let map_directory = map_path
        .parent()
        .ok_or_else(|| invalid("map has no directory"))?;
    let terrain_directory = map_directory.join("terrain");
    let source_path = terrain_directory.join("source.myth-terrain");
    let runtime_path = terrain_directory.join("cedar-crossing.myth-terrain");
    let edit_path = terrain_directory.join("cedar-crossing.myth-terrain-edit.json");
    checked_bytes(&source_path, SOURCE_SHA)?;
    checked_bytes(&runtime_path, RUNTIME_SHA)?;
    let edit_bytes = checked_bytes(&edit_path, EDIT_SHA)?;
    let mut snapshot = TerrainEditSnapshot::from_bytes(&edit_bytes).map_err(invalid)?;
    lower_approaches(&mut snapshot)?;
    for content in &mut snapshot.content_sources {
        for prototype in &mut content.prototypes {
            let uri = terrain_directory
                .join(&prototype.resource_uri)
                .canonicalize()?;
            if !uri.starts_with(map_directory) {
                return Err(invalid("known prototype escaped the original package"));
            }
            // Preserve Windows verbatim paths; this content URI is consumed by
            // native filesystem loaders rather than the scene URI normalizer.
            prototype.resource_uri = uri.to_string_lossy().into_owned();
        }
    }
    let session = TerrainEditSession::new(snapshot).map_err(invalid)?;
    let snapshot_digest = session.snapshot().digest().map_err(invalid)?;
    let key = sha256_hex(
        format!("cedar-bridge-clearance-{VERSION}:{MAP_SHA}:{snapshot_digest}").as_bytes(),
    );
    let cache_base = future_directory(cache_base)?;
    if cache_base.starts_with(map_directory) {
        return Err(invalid("cache must be outside the opened map package"));
    }
    let directory = cache_base
        .join(format!("cedar-bridge-clearance-v{VERSION}"))
        .join(key);
    fs::create_dir_all(&directory)?;
    let directory = directory.canonicalize()?;
    if directory.starts_with(map_directory) {
        return Err(invalid("cache resolves into the opened map package"));
    }
    let record_path = directory.join("migration.json");
    let original = cook::read_dataset(&source_path).map_err(invalid)?;
    let reused = record_path.is_file();
    let mut record: CacheRecord = if reused {
        serde_json::from_slice(&fs::read(&record_path)?).map_err(invalid)?
    } else {
        println!(
            "Cedar Crossing: deriving 8cm bridge clearance into {} (original map remains unchanged)",
            directory.display()
        );
        // UUID build directories preserve interrupted candidates and avoid
        // conflicting with another process deriving the same immutable input.
        let build_directory = directory.join(format!("build-{}", uuid::Uuid::new_v4()));
        let candidate = session
            .build_candidate(&build_directory, None, PublishFault::None)
            .map_err(invalid)?;
        let verification = verify_clearance(&original, &candidate.source)?;
        let relative = |path: &Path| -> Result<PathBuf> {
            path.strip_prefix(&directory)
                .map(Path::to_path_buf)
                .map_err(invalid)
        };
        let record = CacheRecord {
            format: "myth-showcase-bridge-clearance".into(),
            version: VERSION,
            original_map_sha256: MAP_SHA.into(),
            original_source_sha256: SOURCE_SHA.into(),
            original_runtime_sha256: RUNTIME_SHA.into(),
            original_edit_sha256: EDIT_SHA.into(),
            derived_snapshot_sha256: snapshot_digest.clone(),
            source_uri: relative(&candidate.source_path)?,
            source_sha256: sha256_hex(&fs::read(&candidate.source_path)?),
            runtime_uri: relative(&candidate.runtime_path)?,
            runtime_sha256: sha256_hex(&fs::read(&candidate.runtime_path)?),
            recovery_uri: relative(&candidate.recovery_path)?,
            recovery_sha256: sha256_hex(&fs::read(&candidate.recovery_path)?),
            runtime_revision: candidate.runtime.root.revision_id.clone(),
            verification,
        };
        let pending = directory.join(format!(".migration-{}.pending", uuid::Uuid::new_v4()));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&pending)?;
        file.write_all(&serde_json::to_vec_pretty(&record).map_err(invalid)?)?;
        file.sync_all()?;
        drop(file);
        match fs::rename(&pending, &record_path) {
            Ok(()) => record,
            Err(_) if record_path.is_file() => {
                serde_json::from_slice(&fs::read(&record_path)?).map_err(invalid)?
            }
            Err(failure) => return Err(failure.into()),
        }
    };
    if record.format != "myth-showcase-bridge-clearance"
        || record.version != VERSION
        || record.original_map_sha256 != MAP_SHA
        || record.original_source_sha256 != SOURCE_SHA
        || record.original_runtime_sha256 != RUNTIME_SHA
        || record.original_edit_sha256 != EDIT_SHA
        || record.derived_snapshot_sha256 != snapshot_digest
    {
        return Err(invalid("cache identity does not match the known source"));
    }
    let derived_source = cache_file(&directory, &record.source_uri, &record.source_sha256)?;
    let derived_runtime = cache_file(&directory, &record.runtime_uri, &record.runtime_sha256)?;
    cache_file(&directory, &record.recovery_uri, &record.recovery_sha256)?;
    let derived = cook::read_dataset(&derived_source).map_err(invalid)?;
    record.verification = verify_clearance(&original, &derived)?;
    let runtime = Root::from_json(&fs::read(&derived_runtime)?).map_err(invalid)?;
    if runtime.revision_id != record.runtime_revision
        || runtime.dataset_id != original.root.dataset_id
    {
        return Err(invalid(
            "derived runtime identity does not match cache record",
        ));
    }
    // Recheck immutable inputs before adopting the separate result. The scene
    // document itself is changed only after every derivation and guard passed.
    checked_bytes(&map_path, MAP_SHA)?;
    checked_bytes(&source_path, SOURCE_SHA)?;
    checked_bytes(&runtime_path, RUNTIME_SHA)?;
    checked_bytes(&edit_path, EDIT_SHA)?;
    let mut terrain_assets = document
        .assets
        .values_mut()
        .filter_map(|asset| match asset {
            AssetDocument::Terrain(source) => Some(source),
            _ => None,
        });
    let target = terrain_assets
        .next()
        .ok_or_else(|| invalid("known map has no terrain asset"))?;
    if terrain_assets.next().is_some()
        || map_directory.join(&target.uri).canonicalize()? != runtime_path.canonicalize()?
        || target.expected_revision
            != Root::from_json(&fs::read(&runtime_path)?)
                .map_err(invalid)?
                .revision_id
    {
        return Err(invalid("known map terrain binding changed"));
    }
    target.uri = derived_runtime.to_string_lossy().into_owned();
    target.expected_revision = runtime.revision_id;
    let mut report = serde_json::to_value(record).map_err(invalid)?;
    report["reused"] = json!(reused);
    report["original_map"] = json!(map_path);
    report["cache_directory"] = json!(directory);
    report["derived_runtime"] = json!(derived_runtime);
    report["original_package_modified"] = json!(false);
    println!("Cedar Crossing: bridge-clearance migration ready (cache reused: {reused})");
    Ok(Some(report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth::terrain::{
        cook::{CookRecipe, import_samples},
        linear_content::{LinearContentSource, LinearFeature, LinearPoint, bake_linear_content},
    };

    fn point(x: f64, y: f64) -> LinearPoint {
        LinearPoint {
            base_cell: [x.floor() as i64, crate::world::BRIDGE_Z as i64],
            offset_m: [x.fract(), y, 0.0],
        }
    }

    #[test]
    fn bridge_approach_grade_separates_two_real_surfaces_and_preserves_riverbed() {
        // This is the observed failure: valid round road caps and an independent
        // bridge deck authored at the same height produce coincident triangles.
        // The fixture goes through the real terrain and linear-content baker;
        // it does not mock a renderer or merely compare authoring constants.
        let input = SampleInput {
            tile_cells: 32,
            weight_cells: 32,
            tile_origin: [7, 6],
            tile_count: [3, 1],
            cell_size_m: [1.0, 1.0],
            height_quantum_m: 0.005,
            heights_m: vec![5.0; 97 * 33],
            coverage: Vec::new(),
            layers: Vec::new(),
            weights: Vec::new(),
            dataset_id: Some("00000000-0000-4000-8000-000000000901".into()),
            grid_id: Some("00000000-0000-4000-8000-000000000902".into()),
            region_lod: 2,
        };
        let mut edit = TerrainEditSnapshot::new(input, CookRecipe::default()).unwrap();
        let x = crate::world::river_x(crate::world::BRIDGE_Z);
        let bridge = LinearFeature {
            id: BRIDGE_ID.into(),
            kind: LinearKind::Bridge,
            points: vec![point(x - 19.0, DECK_Y), point(x + 19.0, DECK_Y)],
            width_m: 5.2,
            shoulder_m: 0.0,
            bed_depth_m: 0.0,
            wall_height_m: 0.0,
            layer_id: None,
            binding_slot: "bridge".into(),
        };
        let mut features = vec![bridge];
        for (id, side) in APPROACH_IDS.into_iter().zip([-1.0, 1.0]) {
            features.push(LinearFeature {
                id: id.into(),
                kind: LinearKind::Road,
                points: vec![point(x + side * 40.0, 8.0), point(x + side * 19.0, DECK_Y)],
                width_m: 5.2,
                shoulder_m: 2.0,
                bed_depth_m: 0.0,
                wall_height_m: 0.0,
                layer_id: None,
                binding_slot: "path".into(),
            });
        }
        edit.composition = Some(LinearContentSource {
            version: 1,
            dataset_id: edit.input.dataset_id.clone().unwrap(),
            terrain_grid_id: edit.input.grid_id.clone().unwrap(),
            namespace: "00000000-0000-4000-8000-000000000910".into(),
            features,
        });
        let source = import_samples(&edit.input).unwrap();
        let before = bake_linear_content(&source, edit.composition.as_ref().unwrap()).unwrap();
        let original_samples = cook::export_samples(&before.terrain).unwrap();
        assert!((sample(&original_samples, 254, 216).unwrap() - DECK_Y).abs() < 0.000_001);
        assert!(verify_clearance(&before.terrain, &before.terrain).is_err());

        lower_approaches(&mut edit).unwrap();
        let after = bake_linear_content(&source, edit.composition.as_ref().unwrap()).unwrap();
        let proof = verify_clearance(&before.terrain, &after.terrain).unwrap();
        assert!(proof["minimum_bridge_clearance_m"].as_f64().unwrap() >= 0.075);
        assert!(
            proof["original_fully_contained_coplanar_area_m2"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        let after_samples = cook::export_samples(&after.terrain).unwrap();
        assert_eq!(original_samples.coverage, after_samples.coverage);
        assert!(after_samples.coverage.iter().all(|&cell| cell == 0));
        assert_eq!(sample(&after_samples, x.floor() as i64, 216).unwrap(), 5.0);
        let bridge_meshes: Vec<_> = after
            .pages
            .values()
            .flat_map(|page| &page.meshes)
            .filter(|mesh| mesh.kind == LinearKind::Bridge)
            .collect();
        assert!(!bridge_meshes.is_empty());
        assert!(bridge_meshes.iter().all(|mesh| mesh.collidable
            && mesh.vertices.iter().all(|point| {
                (mesh.origin_height_m + f64::from(point[1]) - DECK_Y).abs() < 0.000_001
            })));
    }
}
