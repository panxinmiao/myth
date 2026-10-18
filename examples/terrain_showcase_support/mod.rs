//! Deterministic authoring for the Cedar Crossing terrain showcase.
mod vegetation;

use myth::terrain::{
    Layer,
    content::*,
    cook::{self, CookRecipe, PublishFault, SampleInput},
    linear_content::*,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Clone, Deserialize)]
pub struct Model {
    pub slot: String,
    pub kind: String,
    pub file: String,
    pub triangles: u32,
    /// Material parts with the same variant form one complete authored tree.
    /// Old manifests omit this and retain the original single-tree grouping.
    #[serde(default)]
    pub variant: Option<String>,
}
#[derive(Deserialize)]
pub struct RuntimeAssets {
    #[serde(default)]
    pub preparation_version: u32,
    pub models: Vec<Model>,
}
pub const EXTENT: u32 = 512;
pub const CELL_M: f64 = 1.;
pub const CELLS: u32 = EXTENT;
pub const BRIDGE_Z: f64 = 216.;
// A graded road has round end caps. Keep their terrain below the separate P8
// deck, including the part of each cap which extends inside the bridge span.
// This is a normal 8cm bridge threshold, not a render-only depth offset.
pub const BRIDGE_APPROACH_Y: f64 = 13.32;
pub fn river_x(z: f64) -> f64 {
    256. + 33. * (z * 0.014).sin() + 11. * (z * 0.037).sin() + 1.6 * (z * 0.065).sin()
}
pub fn floor(z: f64) -> f64 {
    5.0 + z * 0.008
}
pub fn height(x: f64, z: f64) -> f64 {
    let d = (x - river_x(z)).abs();
    let foothills = ((d - 24.).max(0.) / 95.).powf(1.65) * 23.;
    let ridges = ((x * 0.036 + (z * 0.015).sin()).sin().abs() * 9.
        + (z * 0.047 + x * 0.021).sin() * 4.
        + (x * 0.12 + z * 0.081).sin() * 1.3)
        * ((d - 22.) / 65.).clamp(0., 1.);
    let north = ((z - 360.) / 150.).clamp(0., 1.).powi(2)
        * (35. + 35. * (x * 0.021).sin().abs())
        * (d / 50.).clamp(0., 1.);
    // Broad buttresses and erosion gullies give the heightfield an uneven
    // skyline. The photographed P6 outcrops below supply the smaller silhouette.
    let buttresses: f64 = [
        (164., 290., 33., 43., 23.),
        (342., 322., 27., 35., 27.),
        (150., 386., 32., 40., 22.),
        (336., 427., 29., 38., 24.),
    ]
    .into_iter()
    .map(|(cx, cz, sx, sz, amplitude)| {
        amplitude * (-((x - cx) / sx).powi(2) - ((z - cz) / sz).powi(2)).exp()
    })
    .sum();
    let erosion = (noise(x / 18., z / 33.) - 0.5) * 9. + (noise(x / 7., z / 17.) - 0.5) * 2.5;
    let bank = (noise(x / 9., z / 12.) - 0.5) * 0.55;
    floor(z)
        + foothills
        + ridges
        + north
        + (buttresses + erosion) * ((d - 40.) / 35.).clamp(0., 1.)
        + bank * ((d - 13.) / 8.).clamp(0., 1.)
}
fn hash(mut x: u64) -> f64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58476d1ce4e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d049bb133111eb);
    (x ^ (x >> 31)) as f64 / u64::MAX as f64
}
fn noise(x: f64, z: f64) -> f64 {
    let (ix, iz) = (x.floor() as i64, z.floor() as i64);
    let smooth = |t: f64| t * t * (3. - 2. * t);
    let (u, v) = (smooth(x.rem_euclid(1.)), smooth(z.rem_euclid(1.)));
    let sample = |dx: i64, dz: i64| {
        hash((ix + dx) as u64 ^ ((iz + dz) as u64).wrapping_mul(0x9e3779b97f4a7c15))
    };
    let a = sample(0, 0) * (1. - u) + sample(1, 0) * u;
    let b = sample(0, 1) * (1. - u) + sample(1, 1) * u;
    a * (1. - v) + b * v
}
fn habitat(x: f64, z: f64) -> f64 {
    noise(x / 24., z / 27.) * 0.7 + noise(x / 7., z / 9.) * 0.3
}
fn point(x: f64, z: f64, y: f64) -> LinearPoint {
    LinearPoint {
        base_cell: [(x / CELL_M).floor() as i64, (z / CELL_M).floor() as i64],
        offset_m: [x.rem_euclid(CELL_M), y, z.rem_euclid(CELL_M)],
    }
}
pub fn build(
    root: &Path,
    assets: &Path,
    models: &[Model],
    prototype_uri_prefix: Option<&str>,
) -> PathBuf {
    std::fs::create_dir_all(root).unwrap();
    let mut input = SampleInput {
        tile_cells: 32,
        weight_cells: 32,
        tile_origin: [0, 0],
        tile_count: [16, 16],
        cell_size_m: [CELL_M, CELL_M],
        height_quantum_m: 0.005,
        region_lod: 2,
        dataset_id: Some("00000000-0000-4000-8000-000000000901".into()),
        grid_id: Some("00000000-0000-4000-8000-000000000902".into()),
        heights_m: Vec::new(),
        coverage: vec![0; (CELLS * CELLS) as usize],
        layers: [
            (1, "forest", 2.5),
            (2, "rock", 48.),
            (3, "gravel", 2.),
            (4, "mud", 2.),
        ]
        .into_iter()
        .map(|(id, slot, period)| Layer {
            id,
            name: slot.into(),
            material_slot: slot.into(),
            uv_period_m: [period, period],
        })
        .collect(),
        weights: vec![0; ((CELLS + 1) * (CELLS + 1) * 4) as usize],
    };
    let plane = ((CELLS + 1) * (CELLS + 1)) as usize;
    for z in 0..=CELLS {
        for x in 0..=CELLS {
            let (xm, zm) = (f64::from(x) * CELL_M, f64::from(z) * CELL_M);
            let h = height(xm, zm);
            input.heights_m.push(h);
            let slope = ((height(xm + 1., zm) - height(xm - 1., zm)).powi(2)
                + (height(xm, zm + 1.) - height(xm, zm - 1.)).powi(2))
            .sqrt()
                * 0.5;
            let patch = noise(xm / 17., zm / 23.);
            let rock = ((slope - 0.36) * 1.65 + (h - 62.).max(0.) * 0.012 + (patch - 0.5) * 0.24)
                .clamp(0., 1.);
            let d = (xm - river_x(zm)).abs();
            let wet = (1. - (d - 6.).max(0.) / 12.).clamp(0., 1.);
            let litter = ((habitat(xm, zm) - 0.37) * 1.8).clamp(0., 0.6);
            // Low-frequency soil islands break up the meadow independently of
            // the photographed two-metre micro-detail. All four weights remain
            // a normalized source field; bank grading preserves this mixture.
            let weights = [
                (1. - wet) * (1. - rock) * (1. - litter),
                rock * (1. - wet),
                wet * (0.28 + patch * 0.18),
                wet * (0.72 - patch * 0.18) + (1. - wet) * (1. - rock) * litter,
            ];
            let p = (z * (CELLS + 1) + x) as usize;
            let mut remaining = 255_u16;
            for layer in 0..3 {
                let w = (weights[layer] * 255.).round().min(f64::from(remaining)) as u8;
                input.weights[layer * plane + p] = w;
                remaining -= u16::from(w);
            }
            input.weights[3 * plane + p] = remaining as u8;
        }
    }
    let mut recovery = myth::terrain::edit::TerrainEditSnapshot::new(
        input.clone(),
        CookRecipe {
            max_lod: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let source = cook::import_samples(&input).unwrap();
    let bridge_x = river_x(BRIDGE_Z);
    let mut composition = LinearContentSource {
        version: 1,
        dataset_id: source.root.dataset_id.clone(),
        terrain_grid_id: source.root.grid_id.clone(),
        namespace: "00000000-0000-4000-8000-000000000910".into(),
        features: vec![
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000911".into(),
                kind: LinearKind::River,
                points: (0..=128)
                    .map(|i| {
                        let z = f64::from(i * 4);
                        point(river_x(z), z, floor(z) - 0.45)
                    })
                    .collect(),
                width_m: 17.,
                shoulder_m: 5.,
                bed_depth_m: 1.5,
                wall_height_m: 0.,
                layer_id: None,
                binding_slot: "water".into(),
            },
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000912".into(),
                kind: LinearKind::Road,
                points: (0..=16)
                    .map(|i| {
                        let z = f64::from(i * 32);
                        let x = river_x(z) - 27.;
                        point(x, z, height(x, z) + 0.07)
                    })
                    .collect(),
                width_m: 4.2,
                shoulder_m: 2.,
                bed_depth_m: 0.,
                wall_height_m: 0.,
                layer_id: Some(3),
                binding_slot: "path".into(),
            },
            LinearFeature {
                id: "00000000-0000-4000-8000-000000000913".into(),
                kind: LinearKind::Bridge,
                points: vec![
                    point(bridge_x - 19., BRIDGE_Z, 13.4),
                    point(bridge_x + 19., BRIDGE_Z, 13.4),
                ],
                width_m: 5.2,
                shoulder_m: 0.,
                bed_depth_m: 0.,
                wall_height_m: 0.,
                layer_id: None,
                binding_slot: "bridge".into(),
            },
        ],
    };
    // The P8 v1 river profile has a constant width. Two authored grading
    // polylines raise irregular muddy banks through its wider water surface.
    // This deliberately reuses Road's terrain grading profile. A four-metre
    // bank spans four one-metre samples; a sub-cell ridge would alias
    // into disconnected triangular dams. Both the actual
    // HGHT shoreline and the linear records survive save/rebuild/reload.
    for (id, side) in [(916, -1.), (917, 1.)] {
        composition.features.push(LinearFeature {
            id: format!("00000000-0000-4000-8000-{id:012}"),
            kind: LinearKind::Road,
            points: (0..=128)
                .map(|i| {
                    let z = f64::from(i * 4);
                    let width =
                        9.4 + 1.1 * (z * 0.07 + side).sin() + 0.7 * (z * 0.11 - side * 2.).sin();
                    let bank_y = floor(z) + 0.08 + (noise(z / 15., side + 5.) - 0.5) * 0.24;
                    point(river_x(z) + side * width, z, bank_y)
                })
                .collect(),
            width_m: 4.,
            shoulder_m: 3.,
            bed_depth_m: 0.,
            wall_height_m: 0.,
            layer_id: None,
            binding_slot: "bank".into(),
        });
    }
    for (id, side) in [(914, -1.), (915, 1.)] {
        let outer = bridge_x + side * 40.;
        composition.features.push(LinearFeature {
            id: format!("00000000-0000-4000-8000-{id:012}"),
            kind: LinearKind::Road,
            points: vec![
                point(outer, BRIDGE_Z, height(outer, BRIDGE_Z)),
                point(bridge_x + side * 19., BRIDGE_Z, BRIDGE_APPROACH_Y),
            ],
            width_m: 5.2,
            shoulder_m: 2.,
            bed_depth_m: 0.,
            wall_height_m: 0.,
            layer_id: Some(3),
            binding_slot: "path".into(),
        });
    }
    recovery.composition = Some(composition.clone());
    let linear = bake_linear_content(&source, &composition).unwrap();
    let mut terrain = linear.terrain.clone();
    let path = publish_linear_content(&linear, root).unwrap();
    terrain.root.content_refs.push(
        linear
            .manifest
            .content_ref(path.file_name().unwrap().to_str().unwrap().into())
            .unwrap(),
    );
    for (kind_index, label, kind, span, distance) in [
        (1, "tree", ContentKind::Tree, 64, 310.),
        (2, "rock", ContentKind::Rock, 32, 300.),
        (3, "grass", ContentKind::Grass, 16, 85.),
        (4, "fern", ContentKind::Grass, 16, 105.),
    ] {
        let parts: Vec<_> = models.iter().filter(|m| m.kind == label).collect();
        let mut cells = BTreeMap::new();
        for z in 0..CELLS / span {
            for x in 0..CELLS / span {
                let cell = ContentCellKey {
                    x: i64::from(x),
                    z: i64::from(z),
                };
                cells.insert(
                    cell,
                    ContentSourceCell {
                        cell,
                        field_resolution: 1,
                        density: vec![255],
                        exclusion: vec![0],
                        authored: Vec::new(),
                    },
                );
            }
        }
        let placements = vegetation::placements(label);
        let tree_variants: Vec<_> = parts
            .iter()
            .filter_map(|part| part.variant.as_deref())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut variant_counts = BTreeMap::<&str, usize>::new();
        let mut authored_id = 1_u64;
        for (xm, zm, mut scale, yaw, height_offset) in placements {
            let variant = if label == "tree" && !tree_variants.is_empty() {
                let selected = vegetation::tree_variant(xm, zm, scale, &tree_variants);
                scale = vegetation::tree_variant_scale(xm, zm, scale, selected);
                *variant_counts.entry(selected).or_default() += 1;
                Some(selected)
            } else {
                None
            };
            let position = [(xm / CELL_M).floor() as i64, (zm / CELL_M).floor() as i64];
            let cell = ContentCellKey {
                x: position[0].div_euclid(i64::from(span)),
                z: position[1].div_euclid(i64::from(span)),
            };
            for (part_index, part) in parts.iter().enumerate() {
                if variant.is_some() && part.variant.as_deref() != variant {
                    continue;
                }
                cells
                    .get_mut(&cell)
                    .unwrap()
                    .authored
                    .push(ContentAuthoredInstance {
                        id: format!(
                            "00000000-0000-4000-8000-{:012}",
                            kind_index * 1_000_000 + authored_id
                        ),
                        prototype_id: part_index as u32 + 1,
                        position_base_cell: position,
                        offset_m: [xm.rem_euclid(CELL_M), height_offset, zm.rem_euclid(CELL_M)],
                        yaw_radians: yaw as f32,
                        scale: scale as f32,
                    });
                authored_id += 1;
            }
        }
        let content = ContentSource {
            version: CONTENT_VERSION,
            dataset_id: terrain.root.dataset_id.clone(),
            terrain_grid_id: terrain.root.grid_id.clone(),
            kind,
            cell_span: span,
            recipe: ContentRecipe {
                namespace: format!("00000000-0000-4000-8000-{:012}", 920 + kind_index),
                version: 1,
                seed: 901,
            },
            prototypes: parts
                .iter()
                .enumerate()
                .map(|(i, m)| ContentPrototype {
                    id: i as u32 + 1,
                    kind,
                    // Preserve Windows canonical verbatim paths as native
                    // filesystem paths; replacing their backslashes would
                    // corrupt the \\?\ prefix used for long-path support.
                    resource_uri: prototype_uri_prefix.map_or_else(
                        || assets.join(&m.file).to_string_lossy().into_owned(),
                        |prefix| format!("{prefix}/{}", m.file.replace('\\', "/")),
                    ),
                    binding_slot: m.slot.clone(),
                    interactive: kind == ContentKind::Tree,
                    load_distance_m: distance,
                })
                .collect(),
            rules: vec![],
            cells: cells.into_values().collect(),
        };
        let bake = bake_content(&content, &terrain, None).unwrap();
        let path = publish_content(&bake, root).unwrap();
        terrain.root.content_refs.push(
            bake.manifest
                .content_ref(path.file_name().unwrap().to_str().unwrap().into())
                .unwrap(),
        );
        recovery.content_sources.push(content);
        println!("Baked {label}: {} material-part instances", authored_id - 1);
        if !variant_counts.is_empty() {
            println!("Tree families: {variant_counts:?}");
        }
    }
    // Publish the complete source before cooking, including both content
    // families. Source/cooked correspondence covers their reference tables too.
    cook::publish(
        &mut terrain,
        &root.join("source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    let mut terrain = cook::cook(
        &terrain,
        &CookRecipe {
            max_lod: 4,
            ..Default::default()
        },
    )
    .unwrap();
    let result = root.join("cedar-crossing.myth-terrain");
    cook::publish(&mut terrain, &result, 3, PublishFault::None).unwrap();
    recovery
        .save_atomic(&root.join("cedar-crossing.myth-terrain-edit.json"))
        .unwrap();
    result
}
