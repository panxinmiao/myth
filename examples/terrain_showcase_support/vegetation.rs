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

fn grass() -> Vec<Placement> {
    let mut near = Vec::new();
    let mut distant = Vec::new();
    for z in (4..EXTENT - 4).step_by(3) {
        for x in (4..EXTENT - 4).step_by(3) {
            let seed = u64::from(x) * 73856093 ^ u64::from(z) * 19349663;
            let xm = f64::from(x) + (hash(seed) - 0.5) * 2.7;
            let zm = f64::from(z) + (hash(seed ^ 0xa324) - 0.5) * 2.7;
            let d = (xm - river_x(zm)).abs();
            let close = hero_distance(xm, zm) < 63. && d < 30. && (137. ..238.).contains(&zm);
            if !(13. ..98.).contains(&d)
                || path_distance(xm, zm) < 3.6
                || bridge_approach(xm, zm)
                || slope(xm, zm) > 0.62
                || height(xm, zm) - floor(zm) > 33.
            {
                continue;
            }
            // Broad, correlated colonies have ragged boundaries and narrow
            // bare-soil channels. Each centre emits many overlapping members,
            // rather than exposing the circular outline of isolated models.
            let patch = noise(xm / 11., zm / 16.) * 0.56
                + noise(xm / 4.3, zm / 5.9) * 0.29
                + habitat(xm, zm) * 0.15;
            let wet_margin = (1. - ((d - 18.).abs() / 13.)).clamp(0., 1.);
            let growth = patch + wet_margin * 0.08;
            if growth < if close { 0.43 } else { 0.59 }
                || hash(seed ^ 91) > if close { 0.92 } else { 0.24 }
            {
                continue;
            }
            let members = if close {
                14 + (hash(seed ^ 37) * 13.) as u64
            } else {
                4 + (hash(seed ^ 37) * 5.) as u64
            };
            for member in 0..members {
                let member_seed = seed ^ (member + 1).wrapping_mul(0x9e3779b97f4a7c15);
                let angle = hash(member_seed ^ 3) * std::f64::consts::TAU;
                let radius = hash(member_seed ^ 7).sqrt() * 1.85;
                let x = xm + angle.cos() * radius;
                let z = zm + angle.sin() * radius * 1.24;
                let d = (x - river_x(z)).abs();
                if !inside(x, z)
                    || d < 13.
                    || path_distance(x, z) < 3.6
                    || bridge_approach(x, z)
                    || slope(x, z) > 0.62
                {
                    continue;
                }
                // The source is 14.7 cm tall. Irregular edge members are
                // shorter; the densest sheltered centres reach about 60 cm.
                let edge = (radius / 1.85).powi(3);
                let scale =
                    (2.15 + hash(member_seed ^ 31) * 1.8 + wet_margin * 0.25) * (1. - edge * 0.15);
                let placement = (
                    x,
                    z,
                    scale,
                    hash(member_seed ^ 103) * std::f64::consts::TAU,
                    -0.012,
                );
                // Rank entire communities together. If the budget is reached,
                // keep a complete colony rather than thinning every colony
                // back into the same uniform sprinkling of separate tufts.
                let priority = hash(seed ^ 0xc3d7);
                if close {
                    near.push((priority, placement));
                } else {
                    distant.push((priority, placement));
                }
            }
        }
    }
    // A fixed per-community cap keeps artwork deterministic and bounded as
    // habitat tuning changes. Random ranks preserve the full spatial extent.
    near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    distant.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    near.truncate(4_900);
    distant.truncate(1_500);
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
        (265.2, 157., 1.06, 0.8, -0.44),
        (267., 160., 0.53, 2.1, -0.24),
        (262.4, 153.5, 0.41, 1.4, -0.18),
        (292., 188., 1.46, 0.4, -0.52),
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
