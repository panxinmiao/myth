//! Deterministic authoring for the Cedar Crossing terrain showcase.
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
}
#[derive(Deserialize)]
pub struct RuntimeAssets {
    pub models: Vec<Model>,
}
pub const EXTENT: u32 = 512;
pub const CELLS: u32 = 256;
pub const BRIDGE_Z: f64 = 216.;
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
        base_cell: [(x / 2.).floor() as i64, (z / 2.).floor() as i64],
        offset_m: [x.rem_euclid(2.), y, z.rem_euclid(2.)],
    }
}
pub fn build(root: &Path, assets: &Path, models: &[Model]) -> PathBuf {
    std::fs::create_dir_all(root).unwrap();
    let mut input = SampleInput {
        tile_cells: 32,
        weight_cells: 32,
        tile_origin: [0, 0],
        tile_count: [8, 8],
        cell_size_m: [2., 2.],
        height_quantum_m: 0.005,
        region_lod: 2,
        dataset_id: Some("00000000-0000-4000-8000-000000000901".into()),
        grid_id: Some("00000000-0000-4000-8000-000000000902".into()),
        heights_m: Vec::new(),
        coverage: vec![0; (CELLS * CELLS) as usize],
        layers: [
            (1, "forest", 4.),
            (2, "rock", 64.),
            (3, "gravel", 4.),
            (4, "mud", 6.),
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
            let (xm, zm) = (f64::from(x * 2), f64::from(z * 2));
            let h = height(xm, zm);
            input.heights_m.push(h);
            let slope = ((height(xm + 1., zm) - height(xm - 1., zm)).powi(2)
                + (height(xm, zm + 1.) - height(xm, zm - 1.)).powi(2))
            .sqrt()
                * 0.5;
            let rock = ((slope - 0.32) * 1.7 + (h - 54.).max(0.) * 0.016).clamp(0., 1.);
            let wet = (1. - ((xm - river_x(zm)).abs() - 5.).max(0.) / 10.).clamp(0., 1.);
            let weights = [
                (1. - wet) * (1. - rock),
                rock * (1. - wet),
                wet * 0.65,
                wet * 0.35,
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
            max_lod: 3,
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
                layer_id: Some(3),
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
    // This deliberately reuses Road's terrain grading profile. A six-metre
    // mud bank spans several height samples; a sub-cell ridge would alias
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
                    point(river_x(z) + side * width, z, floor(z) + 0.15)
                })
                .collect(),
            width_m: 6.,
            shoulder_m: 4.,
            bed_depth_m: 0.,
            wall_height_m: 0.,
            layer_id: Some(4),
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
                point(bridge_x + side * 19., BRIDGE_Z, 13.4),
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
            max_lod: 3,
            ..Default::default()
        },
    )
    .unwrap();
    let path = publish_linear_content(&linear, root).unwrap();
    terrain.root.content_refs.push(
        linear
            .manifest
            .content_ref(path.file_name().unwrap().to_str().unwrap().into())
            .unwrap(),
    );
    for (kind_index, label, kind, span, stride, distance) in [
        (1, "tree", ContentKind::Tree, 32, 12, 270.),
        (2, "rock", ContentKind::Rock, 16, 7, 300.),
        (3, "grass", ContentKind::Grass, 8, 1, 85.),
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
        let mut placements = Vec::new();
        for z in (4..EXTENT - 4).step_by(stride) {
            for x in (4..EXTENT - 4).step_by(stride) {
                let seed = u64::from(x) * 73856093 ^ u64::from(z) * 19349663;
                let xm = f64::from(x) + (hash(seed) - 0.5) * stride as f64 * 0.9;
                let zm = f64::from(z) + (hash(seed ^ 0xa324) - 0.5) * stride as f64 * 0.9;
                // Jitter is wider than the four-metre inset for large tree
                // strides. Ownership is half-open, exactly like the root.
                if !(0. ..f64::from(EXTENT)).contains(&xm)
                    || !(0. ..f64::from(EXTENT)).contains(&zm)
                {
                    continue;
                }
                let d = (xm - river_x(zm)).abs();
                let h = height(xm, zm);
                let slope = (height(xm + 1., zm) - height(xm - 1., zm)).abs() * 0.5;
                let ecology = habitat(xm, zm);
                let hero_distance = (xm - 257.).hypot(zm - 165.);
                if d < if label == "rock" { 7. } else { 12. }
                    || (xm - river_x(zm) + 27.).abs() < 5.
                    || ((zm - BRIDGE_Z).abs() < 6. && d < 42.)
                {
                    continue;
                }
                if label == "tree" {
                    let vista_x = 257. + (zm - 151.) / (BRIDGE_Z - 151.) * (bridge_x - 257.);
                    if d > 135.
                        || slope > 0.72
                        || h > 76.
                        || ecology < 0.40
                        || hash(seed ^ 73) > (ecology - 0.31) * 3.2
                        || ((145. ..240.).contains(&zm) && (xm - vista_x).abs() < 9.)
                    {
                        continue;
                    }
                }
                if label == "rock" && (zm - BRIDGE_Z).abs() < 35. && d < 21. {
                    continue;
                }
                if label == "grass" {
                    // A near-bank meadow overlaps its clumps, while correlated
                    // empty patches remain beyond it. Distant sparse coverage
                    // no longer turns into an even grid of identical tufts.
                    let near = hero_distance < 47.;
                    let meadow = ecology + if d < 23. { 0.14 } else { 0. };
                    if slope > 0.55
                        || d > 95.
                        || (!near && (x % 2 != 0 || z % 2 != 0))
                        || meadow < if near { 0.35 } else { 0.57 }
                        || hash(seed ^ 91) > if near { 0.94 } else { 0.78 }
                    {
                        continue;
                    }
                }
                if label == "rock" {
                    let shoal = noise(xm / 10., zm / 16.);
                    if slope > 0.5
                        || hash(seed ^ 41)
                            > if d < 22. {
                                shoal * 0.8
                            } else {
                                (shoal - 0.6).max(0.) * 0.55
                            }
                    {
                        continue;
                    }
                }
                let scale = match label {
                    "tree" => 1.15 + hash(seed ^ 13) * 1.0,
                    "grass" => 3.8 + hash(seed ^ 31) * 2.6,
                    _ => 0.65 + hash(seed ^ 23) * 1.8,
                };
                placements.push((
                    xm,
                    zm,
                    scale,
                    hash(seed ^ 103) * std::f64::consts::TAU,
                    if label == "rock" { -scale * 0.45 } else { 0. },
                ));
            }
        }
        if label == "rock" {
            // Reuse the scanned rock as interlocking outcrops. These are P6
            // instances, with the same residency and terrain anchor as debris.
            for (cluster, (side, cz, size)) in [
                (-1., 270., 4.),
                (-1., 295., 4.5),
                (1., 280., 4.),
                (1., 324., 5.),
                (-1., 370., 4.5),
                (1., 408., 4.),
            ]
            .into_iter()
            .enumerate()
            {
                for member in 0..3 {
                    let seed = (cluster * 3 + member) as u64 + 5061;
                    let cx = river_x(cz) + side * 42.;
                    placements.push((
                        cx + (hash(seed) - 0.5) * size * 2.,
                        cz + (hash(seed ^ 7) - 0.5) * size * 1.5,
                        size * (0.75 + hash(seed ^ 11) * 0.4),
                        hash(seed ^ 19) * std::f64::consts::TAU,
                        -size * 0.8,
                    ));
                }
            }
            // A small asymmetric foreground group frames the river without
            // occluding the bridge's arch opening.
            placements.extend([
                (265.2, 157., 1.6, 0.8, -0.7),
                (267., 160., 0.9, 2.1, -0.4),
                (262.4, 153.5, 0.8, 1.4, -0.35),
                (292., 188., 2.2, 0.4, -0.5),
            ]);
        }
        if label == "tree" {
            placements.extend([
                (246., 167., 1.65, 1.2, 0.),
                (241., 176., 1.35, 2.7, 0.),
                (292., 198., 1.35, 0.5, 0.),
                (297., 207., 1.8, 2.0, 0.),
            ]);
        }
        let mut authored_id = 1_u64;
        for (xm, zm, scale, yaw, height_offset) in placements {
            let position = [(xm / 2.).floor() as i64, (zm / 2.).floor() as i64];
            let cell = ContentCellKey {
                x: position[0].div_euclid(i64::from(span)),
                z: position[1].div_euclid(i64::from(span)),
            };
            for (part_index, _) in parts.iter().enumerate() {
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
                        offset_m: [xm.rem_euclid(2.), height_offset, zm.rem_euclid(2.)],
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
                    resource_uri: assets.join(&m.file).to_string_lossy().into_owned(),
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
    }
    let result = root.join("cedar-crossing.myth-terrain");
    cook::publish(&mut terrain, &result, 3, PublishFault::None).unwrap();
    recovery
        .save_atomic(&root.join("cedar-crossing.myth-terrain-edit.json"))
        .unwrap();
    result
}
