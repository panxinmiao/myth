//! Deterministic plant communities for the authored river valley.
//!
//! Positions remain terrain anchored by P6. The fifth value is only a local
//! offset for seating scanned stones, never an absolute authored elevation.
use super::{BRIDGE_Z, EXTENT, floor, habitat, hash, height, noise, river_x};

type Placement = (f64, f64, f64, f64, f64);

fn slope(x: f64, z: f64) -> f64 {
    let dx = (height(x + 1., z) - height(x - 1., z)) * 0.5;
    let dz = (height(x, z + 1.) - height(x, z - 1.)) * 0.5;
    dx.hypot(dz)
}

fn inside(x: f64, z: f64) -> bool {
    (2. ..f64::from(EXTENT) - 2.).contains(&x) && (2. ..f64::from(EXTENT) - 2.).contains(&z)
}

fn path_distance(x: f64, z: f64) -> f64 {
    (x - river_x(z) + 27.).abs()
}

fn bridge_approach(x: f64, z: f64) -> bool {
    (z - BRIDGE_Z).abs() < 5.7 && (x - river_x(BRIDGE_Z)).abs() < 43.
}

fn hero_distance(x: f64, z: f64) -> f64 {
    (x - 257.).hypot(z - 165.).min((x - 297.).hypot(z - 187.))
}

fn camera_clearance(x: f64, z: f64) -> bool {
    [(257., 151., 4.5), (297., 174., 4.5), (176., 147., 7.)]
        .into_iter()
        .all(|(cx, cz, radius)| (x - cx).hypot(z - cz) > radius)
}

fn trees() -> Vec<Placement> {
    let mut result = Vec::new();
    for z in (7..EXTENT - 7).step_by(7) {
        for x in (7..EXTENT - 7).step_by(7) {
            let seed = u64::from(x) * 73856093 ^ u64::from(z) * 19349663;
            let x = f64::from(x) + (hash(seed) - 0.5) * 6.0;
            let z = f64::from(z) + (hash(seed ^ 0xa324) - 0.5) * 6.0;
            let bank_distance = (x - river_x(z)).abs();
            let ecology = habitat(x, z);
            let aspect = slope(x, z);
            let corridor = 257. + (z - 151.) * (270. - 257.) / (233. - 151.);
            if !inside(x, z)
                || bank_distance < 19.
                || bank_distance > 149.
                || path_distance(x, z) < 5.5
                || bridge_approach(x, z)
                || aspect > 0.34
                || height(x, z) > 101.
                || ecology < 0.31
                || hash(seed ^ 73) > ((ecology - 0.23) * 1.9).clamp(0., 0.80)
                || ((138. ..248.).contains(&z) && (x - corridor).abs() < 9.)
                || !camera_clearance(x, z)
                || (x - 297.).hypot(z - 174.) < 18.
                || ((x > 289.) && (139. ..190.).contains(&z))
            {
                continue;
            }
            // Adjacent plants share an age tendency, with regeneration in the
            // gaps. This makes coherent crowns rather than equal-size rows.
            let age = hash(seed ^ 13) * 0.68 + noise(x / 42., z / 46.) * 0.32;
            let scale = if age < 0.20 {
                0.62 + hash(seed ^ 113) * 0.34
            } else if age < 0.55 {
                1.02 + hash(seed ^ 127) * 0.43
            } else {
                1.53 + hash(seed ^ 139) * 0.43
            };
            let scale = if hero_distance(x, z) < 43. {
                scale.min(1.22)
            } else {
                scale
            };
            result.push((x, z, scale, hash(seed ^ 103) * std::f64::consts::TAU, 0.));
        }
    }
    // Close, asymmetric groups frame the bridge. Their younger trees leave
    // the arch and sky open, while the larger crowns sit behind them.
    result.extend([
        (245.0, 169., 1.05, 1.2, 0.),
        (239.5, 179., 1.58, 2.7, 0.),
        (247.0, 180., 0.72, 0.9, 0.),
        (238.0, 162., 0.91, 2.0, 0.),
        (296.0, 200., 1.24, 0.5, 0.),
        (303.0, 211., 1.62, 2.0, 0.),
        (301.0, 197., 0.76, 1.7, 0.),
    ]);
    // The sheltered banks above the bridge carry small interlocking groves.
    // Keep the exposed cliff slopes bare, and let crowns overlap on the low
    // terraces instead of placing one isolated tree on every distant summit.
    for row in 0..18 {
        let z = 250. + f64::from(row) * 9.5;
        for (side_index, side) in [-1., 1.].into_iter().enumerate() {
            let seed = row as u64 * 173 + side_index as u64 * 1009 + 0xa377;
            let center_x = river_x(z) + side * (35. + hash(seed) * 18.);
            for member in 0..3_u64 {
                let x = center_x + (hash(seed ^ (member + 17)) - 0.5) * 7.;
                let z = z + (hash(seed ^ (member + 71)) - 0.5) * 8.;
                if slope(x, z) > 0.34 || path_distance(x, z) < 5.5 {
                    continue;
                }
                result.push((
                    x,
                    z,
                    1.28 + hash(seed ^ (member + 131)) * 0.63,
                    hash(seed ^ (member + 163)) * std::f64::consts::TAU,
                    0.,
                ));
            }
        }
    }
    result
}

fn sapling_variant(variant: &str) -> bool {
    variant.contains("sapling") || variant.contains("young")
}

fn broadleaf_variant(variant: &str) -> bool {
    ["broadleaf", "deciduous", "oak", "maple", "beech"]
        .into_iter()
        .any(|name| variant.contains(name))
}

/// Choose a complete tree family at an existing planting position. Material
/// slots are never selected independently. Species follow broad habitat patches,
/// with a small regeneration layer rather than more copies on a denser grid.
pub fn tree_variant<'a>(x: f64, z: f64, age_scale: f64, variants: &[&'a str]) -> &'a str {
    let seed = (x * 100.).round() as u64 ^ ((z * 100.).round() as u64).wrapping_mul(19349663);
    // Keep an understory even where the original age field favours mature
    // trees. The same existing planting sites carry mixed ages; no extra grid
    // samples or roadside/camera encroachment are introduced.
    let regeneration_chance = if age_scale < 1.2 { 0.36 } else { 0.10 };
    let regeneration = hash(seed ^ 0x7a13) < regeneration_chance;
    let river_terrace = (x - river_x(z)).abs() < 65.;
    let broadleaf_chance = if river_terrace { 0.35 } else { 0.20 };
    let broadleaf = hash(seed ^ 0xa72d) < broadleaf_chance;
    let select = |sapling: bool, broadleaf: bool| {
        variants
            .iter()
            .copied()
            .filter(|variant| {
                sapling_variant(variant) == sapling
                    && (sapling || broadleaf_variant(variant) == broadleaf)
            })
            .collect::<Vec<_>>()
    };
    let mut candidates = select(regeneration, broadleaf);
    // Partial asset sets remain usable; a missing species falls back to mature
    // trees before considering any available complete family.
    if candidates.is_empty() {
        candidates = select(false, false);
    }
    if candidates.is_empty() {
        candidates.extend_from_slice(variants);
    }
    let patch = noise(x / 43., z / 39.) * 0.58 + hash(seed ^ 0x431d) * 0.42;
    candidates[((patch * candidates.len() as f64) as usize).min(candidates.len() - 1)]
}

/// New variants already contain their native mature trunk/crown proportions.
/// Mature firs keep their native proportions. The small source broadleaf is
/// enlarged into a shorter, wider canopy tier. Legacy manifests retain their
/// original authored scale.
pub fn tree_variant_scale(x: f64, z: f64, age_scale: f64, variant: &str) -> f64 {
    let age = ((age_scale - 0.62) / 1.34).clamp(0., 1.);
    let scale = if sapling_variant(variant) {
        0.85 + age * 0.35
    } else if broadleaf_variant(variant) {
        // The author's small broadleaf is 4.56m tall. This places its wider
        // crown at 7.5–10.3m, with a 25–34cm trunk instead of sapling thickness.
        1.65 + age * 0.60
    } else {
        0.85 + age * 0.35
    };
    // Preserve the open bridge compositions and the camera shoulder; distant
    // terraces carry the taller crowns rather than closing the foreground.
    if hero_distance(x, z) < 43. {
        scale.min(if broadleaf_variant(variant) {
            1.95
        } else {
            1.06
        })
    } else {
        scale
    }
}

fn grass() -> Vec<Placement> {
    let mut near = Vec::new();
    let mut distant = Vec::new();
    let river_foreground_distance = |x: f64, z: f64| {
        [(265., 169.), (287., 190.)]
            .into_iter()
            .map(|(cx, cz)| (x - cx).hypot(z - cz))
            .fold(f64::INFINITY, f64::min)
    };
    let foreground_distance =
        |x: f64, z: f64| river_foreground_distance(x, z).min((x - 197.).hypot(z - 176.));
    let suitable = |x: f64, z: f64| {
        let d = (x - river_x(z)).abs();
        inside(x, z)
            && (13. ..112.).contains(&d)
            && path_distance(x, z) > 3.35
            && !bridge_approach(x, z)
            && slope(x, z) < 0.62
            && height(x, z) - floor(z) < 33.
    };
    // Distribute the low layer itself, rather than scattering circular groups
    // of full-height tufts. Sub-metre offsets overlap the photographed grass
    // footprints while leaving individual alpha-masked blades unchanged.
    // The three foregrounds receive the detail budget; a gradual density falloff
    // continues into the meadow instead of exposing a hard colony perimeter.
    for row in 0..165_u64 {
        for column in 0..257_u64 {
            let seed = column * 73856093 ^ row * 19349663 ^ 0x7053;
            let x = 174. + column as f64 * 0.60 + (hash(seed) - 0.5) * 0.54;
            let z = 136. + row as f64 * 0.60 + (hash(seed ^ 0xa324) - 0.5) * 0.54;
            let distance = foreground_distance(x, z);
            let fade = ((36. - distance) / 16.).clamp(0., 1.);
            if fade == 0. || !suitable(x, z) {
                continue;
            }
            let meadow = noise(x / 8., z / 10.) * 0.64 + noise(x / 2.4, z / 3.1) * 0.36;
            // A high overlook sees these as small surface accents; reserve
            // the overlapping low cover for the two ground-level cameras.
            let river_distance = river_foreground_distance(x, z);
            let overlook_reduction = ((river_distance - 25.) / 18.).clamp(0., 1.);
            let density = (0.69 + meadow * 0.28) * fade * (1. - overlook_reduction * 0.75);
            if hash(seed ^ 91) > density {
                continue;
            }
            // Most blades rise 28–42 cm. An occasional taller individual
            // breaks the canopy without replacing the low continuous layer.
            let scale = if hash(seed ^ 37) < 0.09 {
                3.15 + hash(seed ^ 31) * 1.05
            } else {
                1.9 + hash(seed ^ 31) * 0.95
            };
            near.push((
                distance + overlook_reduction * 12. + hash(seed ^ 0xc3d7) * 6.,
                (
                    x,
                    z,
                    scale,
                    hash(seed ^ 103) * std::f64::consts::TAU,
                    -0.012,
                ),
            ));
        }
    }
    // Farther meadow hints use a small remainder of the same fixed budget.
    // They never displace the low foreground layer when habitat is retuned.
    for z in (4..EXTENT - 4).step_by(4) {
        for x in (4..EXTENT - 4).step_by(4) {
            let seed = u64::from(x) * 73856093 ^ u64::from(z) * 19349663;
            let x = f64::from(x) + (hash(seed) - 0.5) * 3.6;
            let z = f64::from(z) + (hash(seed ^ 0xa324) - 0.5) * 3.6;
            if foreground_distance(x, z) < 31.
                || !suitable(x, z)
                || habitat(x, z) < 0.47
                || hash(seed ^ 91) > 0.25
            {
                continue;
            }
            distant.push((
                hash(seed ^ 0xc3d7),
                (
                    x,
                    z,
                    2.5 + hash(seed ^ 31) * 1.0,
                    hash(seed ^ 103) * std::f64::consts::TAU,
                    -0.012,
                ),
            ));
        }
    }
    near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    distant.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(4_700);
    distant.truncate(300);
    near.into_iter()
        .chain(distant)
        .map(|(_, placement)| placement)
        .collect()
}

fn rocks() -> Vec<Placement> {
    let mut result = Vec::new();
    // Gravel-sized members and embedded boulders follow the actual bank,
    // interrupting its continuous edge without building a repeated rock wall.
    for step in 0..210 {
        for side in [-1., 1.] {
            let seed = step as u64 * 773 + if side < 0. { 41 } else { 119 };
            let z = 5. + f64::from(step) * 2.4 + (hash(seed) - 0.5) * 1.7;
            let patch = noise(z / 19., side + 3.);
            if hash(seed ^ 37) > 0.37 + patch * 0.30 {
                continue;
            }
            let x = river_x(z) + side * (10.8 + hash(seed ^ 19) * 7.8);
            if !inside(x, z) || (z - BRIDGE_Z).abs() < 10.5 || slope(x, z) > 0.8 {
                continue;
            }
            let scale = if hash(seed ^ 5) < 0.75 {
                0.18 + hash(seed ^ 7) * 0.40
            } else {
                0.65 + hash(seed ^ 11) * 0.68
            };
            result.push((
                x,
                z,
                scale,
                hash(seed ^ 103) * std::f64::consts::TAU,
                -scale * 0.38,
            ));
        }
    }
    for (cluster, (side, cz, size)) in [
        (-1., 270., 3.8),
        (-1., 295., 4.3),
        (1., 280., 3.7),
        (1., 324., 4.6),
        (-1., 370., 4.1),
        (1., 408., 3.8),
    ]
    .into_iter()
    .enumerate()
    {
        for member in 0..3 {
            let seed = (cluster * 3 + member) as u64 + 5061;
            let cx = river_x(cz) + side * 42.;
            result.push((
                cx + (hash(seed) - 0.5) * size * 2.,
                cz + (hash(seed ^ 7) - 0.5) * size * 1.5,
                size * (0.75 + hash(seed ^ 11) * 0.4),
                hash(seed ^ 19) * std::f64::consts::TAU,
                -size * 0.65,
            ));
        }
    }
    result.extend([
        (265.2, 157., 1.40, 0.8, -0.55),
        (267., 160., 0.53, 2.1, -0.24),
        (262.4, 153.5, 0.41, 1.4, -0.18),
        (292., 188., 2.12, 0.4, -0.76),
        (291.4, 186., 0.48, 1.9, -0.23),
        (264.0, 159.5, 0.28, 2.6, -0.12),
    ]);
    // Broken talus around the abutments seats the masonry in the graded
    // shoulder. Keep the central channel and the collidable deck clear.
    let crossing = river_x(BRIDGE_Z);
    for (x, z, scale, yaw) in [
        (-19.7, -5.2, 0.72, 0.8),
        (-21.1, -6.8, 0.46, 2.2),
        (-18.5, 5.4, 0.85, 1.5),
        (19.8, -5.8, 0.88, 0.2),
        (21.5, -7.2, 0.48, 2.8),
        (19.3, 6.4, 0.63, 1.1),
    ] {
        result.push((crossing + x, BRIDGE_Z + z, scale, yaw, -scale * 0.42));
    }
    result
}

fn ferns() -> Vec<Placement> {
    let mut candidates = Vec::new();
    for z in (5..EXTENT - 5).step_by(4) {
        for x in (5..EXTENT - 5).step_by(4) {
            let seed = u64::from(x) * 43828917 ^ u64::from(z) * 83691463;
            let xm = f64::from(x) + (hash(seed) - 0.5) * 3.6;
            let zm = f64::from(z) + (hash(seed ^ 0xa324) - 0.5) * 3.6;
            let d = (xm - river_x(zm)).abs();
            let shade = habitat(xm, zm) * 0.60 + noise(xm / 15., zm / 18.) * 0.40;
            if !inside(xm, zm)
                || !(16. ..68.).contains(&d)
                || path_distance(xm, zm) < 4.3
                || bridge_approach(xm, zm)
                || slope(xm, zm) > 0.44
                || shade < 0.39
                || hash(seed ^ 71) > 0.46
                || !camera_clearance(xm, zm)
            {
                continue;
            }
            // The authenticated fern is 28.7 cm tall. A mature understory
            // plant spans roughly 0.66–1.3 m and rises 0.35–0.69 m.
            let scale = 1.2 + hash(seed ^ 17) * 1.2;
            candidates.push((
                hash(seed ^ 0xc3d7),
                (
                    xm,
                    zm,
                    scale,
                    hash(seed ^ 103) * std::f64::consts::TAU,
                    -0.015,
                ),
            ));
        }
    }
    candidates.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    candidates.truncate(530);
    let mut result: Vec<_> = candidates
        .into_iter()
        .map(|(_, placement)| placement)
        .collect();
    // Distinctive broad leaves introduce a middle layer between low grass
    // and tree trunks. Small groups sit beside stones, outside walking space.
    result.extend([
        (261.3, 161.8, 1.8, 0.8, -0.015),
        (260.5, 164.0, 1.4, 2.1, -0.015),
        (264.1, 173.5, 2.2, 1.4, -0.015),
        (263.0, 175.0, 1.5, 2.7, -0.015),
        (291.0, 181.5, 1.9, 1.2, -0.015),
        (292.4, 183.4, 1.4, 2.5, -0.015),
        (298.5, 195.4, 2.4, 0.3, -0.015),
    ]);
    result
}

/// Return `(x, z, uniform_scale, yaw_radians, terrain_height_offset)`.
pub fn placements(label: &str) -> Vec<Placement> {
    match label {
        "tree" => trees(),
        "grass" => grass(),
        "rock" => rocks(),
        "fern" => ferns(),
        _ => Vec::new(),
    }
}
