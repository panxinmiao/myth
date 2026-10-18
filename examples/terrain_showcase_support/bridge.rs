//! Masonry around the streamed P8 bridge deck. Dimensions are metres.
//!
//! The walking surface remains the P8 38 x 5.2 m deck at y=13.4. The
//! conventional scene geometry supplies its arch, masonry and parapets.
use myth::assets::AssetServer;
use myth::prelude::*;
use myth::resources::{Attribute, VertexFormat};

use crate::world;

const SPRING: f32 = 5.85;
const INNER_A: f32 = 17.65;
const INNER_B: f32 = 6.30;
const OUTER_A: f32 = 18.38;
const OUTER_B: f32 = 7.01;
const DECK_UNDERSIDE: f32 = 13.32;

#[derive(Default)]
struct Masonry {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    uvs: Vec<[f32; 2]>,
    indices: Vec<u32>,
}

impl Masonry {
    fn face(&mut self, points: &[Vec3], shift: Vec2, pose: Pose) {
        let normal = (points[1] - points[0]).cross(points[2] - points[0]);
        if normal.length_squared() < 1e-10 {
            return;
        }
        let normal = normal.normalize();
        let n = normal.abs();
        let first = self.positions.len() as u32;
        for &p in points {
            // The photograph covers two metres. Project before rotating each
            // block, so wing-wall textures follow the actual masonry courses.
            let uv = if n.y > n.x && n.y > n.z {
                Vec2::new(p.x, p.z)
            } else if n.z >= n.x {
                Vec2::new(p.x, p.y)
            } else {
                Vec2::new(p.z, p.y)
            } * 0.5
                + shift;
            self.positions.push(pose.point(p).to_array());
            self.normals.push(pose.vector(normal).to_array());
            self.uvs.push(uv.to_array());
        }
        for i in 1..points.len() - 1 {
            self.indices
                .extend([first, first + i as u32, first + i as u32 + 1]);
        }
    }

    /// A convex XY stone extruded through Z. Inset faces and bevel bands give
    /// the joints actual light-catching geometry rather than dark painted lines.
    fn prism(&mut self, polygon: &[Vec2], z0: f32, z1: f32, bevel: f32, seed: u32, pose: Pose) {
        // Clipping a course exactly at an arch intersection can repeat a
        // corner. Remove it before computing miter directions.
        let mut clean = Vec::with_capacity(polygon.len());
        for &point in polygon {
            if clean
                .last()
                .is_none_or(|previous: &Vec2| previous.distance_squared(point) > 1e-10)
            {
                clean.push(point);
            }
        }
        if clean.len() > 1 && clean[0].distance_squared(clean[clean.len() - 1]) < 1e-10 {
            clean.pop();
        }
        if clean.len() < 3 || z1 <= z0 {
            return;
        }
        let area: f32 = (0..clean.len())
            .map(|i| clean[i].perp_dot(clean[(i + 1) % clean.len()]))
            .sum();
        if area.abs() < 1e-7 {
            return;
        }
        if area < 0. {
            clean.reverse();
        }
        let polygon = clean.as_slice();
        let shortest = (0..polygon.len())
            .map(|i| polygon[i].distance(polygon[(i + 1) % polygon.len()]))
            .fold(f32::INFINITY, f32::min);
        let bevel = bevel.min(shortest * 0.14).min((z1 - z0) * 0.2);
        let mut inset = Vec::with_capacity(polygon.len());
        for i in 0..polygon.len() {
            let p = polygon[i];
            let before = (p - polygon[(i + polygon.len() - 1) % polygon.len()]).normalize();
            let after = (polygon[(i + 1) % polygon.len()] - p).normalize();
            let a = Vec2::new(-before.y, before.x);
            let b = Vec2::new(-after.y, after.x);
            inset.push(p + (a + b) * (bevel / (1. + a.dot(b)).max(0.12)));
        }
        let shift = Vec2::new(random(seed), random(seed ^ 0x5c37)) * 3.;
        let front: Vec<_> = inset.iter().map(|p| p.extend(z1)).collect();
        let back: Vec<_> = inset.iter().rev().map(|p| p.extend(z0)).collect();
        self.face(&front, shift, pose);
        self.face(&back, shift, pose);
        for i in 0..polygon.len() {
            let j = (i + 1) % polygon.len();
            let (a, b) = (polygon[i], polygon[j]);
            let (ia, ib) = (inset[i], inset[j]);
            self.face(
                &[
                    a.extend(z0 + bevel),
                    b.extend(z0 + bevel),
                    b.extend(z1 - bevel),
                    a.extend(z1 - bevel),
                ],
                shift,
                pose,
            );
            self.face(
                &[
                    a.extend(z1 - bevel),
                    b.extend(z1 - bevel),
                    ib.extend(z1),
                    ia.extend(z1),
                ],
                shift,
                pose,
            );
            self.face(
                &[
                    b.extend(z0 + bevel),
                    a.extend(z0 + bevel),
                    ia.extend(z0),
                    ib.extend(z0),
                ],
                shift,
                pose,
            );
        }
    }

    fn block(&mut self, center: Vec3, size: Vec3, bevel: f32, seed: u32, yaw: f32) {
        let h = size * 0.5;
        self.prism(
            &[
                Vec2::new(-h.x, -h.y),
                Vec2::new(h.x, -h.y),
                Vec2::new(h.x, h.y),
                Vec2::new(-h.x, h.y),
            ],
            -h.z,
            h.z,
            bevel,
            seed,
            Pose { center, yaw },
        );
    }

    fn publish(self, scene: &mut Scene, assets: &AssetServer, material: MaterialHandle) {
        let origin = Vec3::new(
            world::river_x(world::BRIDGE_Z) as f32,
            0.,
            world::BRIDGE_Z as f32,
        );
        let positions: Vec<_> = self
            .positions
            .into_iter()
            .map(|p| (Vec3::from_array(p) + origin).to_array())
            .collect();
        let mut geometry = Geometry::new();
        geometry.set_attribute(
            "position",
            Attribute::new_planar(&positions, VertexFormat::Float32x3),
        );
        geometry.set_attribute(
            "normal",
            Attribute::new_planar(&self.normals, VertexFormat::Float32x3),
        );
        geometry.set_attribute(
            "uv",
            Attribute::new_planar(&self.uvs, VertexFormat::Float32x2),
        );
        geometry.set_indices_u32(&self.indices);
        let node = scene.add_mesh(Mesh::new(assets.geometries.add(geometry), material));
        scene.edit_node(node).set_shadows(true, true);
    }
}

#[derive(Clone, Copy, Default)]
struct Pose {
    center: Vec3,
    yaw: f32,
}
impl Pose {
    fn vector(self, p: Vec3) -> Vec3 {
        let (s, c) = self.yaw.sin_cos();
        Vec3::new(p.x * c + p.z * s, p.y, -p.x * s + p.z * c)
    }
    fn point(self, p: Vec3) -> Vec3 {
        self.vector(p) + self.center
    }
}

fn random(mut seed: u32) -> f32 {
    seed ^= seed >> 16;
    seed = seed.wrapping_mul(0x7feb352d);
    seed ^= seed >> 15;
    seed = seed.wrapping_mul(0x846ca68b);
    (seed ^ (seed >> 16)) as f32 / u32::MAX as f32
}
fn ellipse(a: f32, b: f32, angle: f32) -> Vec2 {
    Vec2::new(a * angle.cos(), SPRING + b * angle.sin())
}
fn outer_height(x: f32) -> f32 {
    SPRING + OUTER_B * (1. - (x / OUTER_A).powi(2)).max(0.).sqrt()
}
fn variant(seed: u32, y: f32) -> usize {
    if y < 8.4 && random(seed ^ 0x4e15) < 0.58 {
        2
    } else {
        usize::from(random(seed) > 0.68)
    }
}

/// Clip one masonry course against the local arch tangent. Clipping preserves
/// convexity; the continuous backing fills the tiny mortar recess behind it.
fn above_arch(mut points: Vec<Vec2>, x: f32) -> Vec<Vec2> {
    if x.abs() >= OUTER_A {
        return points;
    }
    let x = x.clamp(-OUTER_A + 0.08, OUTER_A - 0.08);
    let y = outer_height(x) + 0.018;
    let slope = -OUTER_B * x / (OUTER_A * OUTER_A * (1. - (x / OUTER_A).powi(2)).sqrt());
    let distance = |p: Vec2| p.y - y - slope * (p.x - x);
    let source = std::mem::take(&mut points);
    for i in 0..source.len() {
        let a = source[i];
        let b = source[(i + 1) % source.len()];
        let (da, db) = (distance(a), distance(b));
        if da >= 0. {
            points.push(a);
        }
        if (da >= 0.) != (db >= 0.) {
            points.push(a.lerp(b, da / (da - db)));
        }
    }
    points
}

fn below_line(source: &[Vec2], x: f32, height: f32, slope: f32) -> Vec<Vec2> {
    let mut result = Vec::new();
    let distance = |p: Vec2| height + slope * (p.x - x) - p.y;
    for i in 0..source.len() {
        let a = source[i];
        let b = source[(i + 1) % source.len()];
        let (da, db) = (distance(a), distance(b));
        if da >= 0. {
            result.push(a);
        }
        if (da >= 0.) != (db >= 0.) {
            result.push(a.lerp(b, da / (da - db)));
        }
    }
    result
}

fn wing_wall(batches: &mut [Masonry; 4], side: f32, end: f32) {
    let length = 6.1;
    let pose = Pose {
        center: Vec3::new(end * 19., 0., side * 2.94),
        yaw: if end < 0. {
            std::f32::consts::PI + side * 0.28
        } else {
            -side * 0.28
        },
    };
    let bridge_x = world::river_x(world::BRIDGE_Z);
    let approach_end = world::height(bridge_x + f64::from(end) * 40., world::BRIDGE_Z);
    let ground = |u: f32| {
        let p = pose.point(Vec3::new(u, 0., 0.));
        world::height(bridge_x + f64::from(p.x), world::BRIDGE_Z + f64::from(p.z)) as f32
    };
    let top = |u: f32| {
        let p = pose.point(Vec3::new(u, 0., 0.));
        let t = (u / length).clamp(0., 1.);
        // Same 21 m approach, 5.2 m road and 2 m shoulder as the authored P8
        // grading profile. The outer end descends into that actual shoulder,
        // rather than continuing as a floating horizontal parapet.
        let road_t = ((p.x.abs() - 19.) / 21.).clamp(0., 1.);
        let road = 13.4 + (approach_end as f32 - 13.4) * road_t;
        let shoulder = (1. - (p.z.abs() - 2.6).max(0.) / 2.).clamp(0., 1.);
        let graded = ground(u) + (road - ground(u)) * shoulder;
        let blend = t * t * (3. - 2. * t);
        let parapet = road + 0.9 * (1. - t);
        parapet * (1. - blend) + (graded - 0.08) * blend
    };
    // Extend the whole retaining structure below the ungraded land. The road
    // only raises these banks; their 2 m sample interpolation cannot expose
    // the previous suspended underside. All masonry remains outside the arch.
    let foundation = (0..=16)
        .map(|i| ground(i as f32 * length / 16.))
        .fold(f32::INFINITY, f32::min)
        - 0.55;
    for segment in 0..24 {
        let u0 = segment as f32 * length / 24.;
        let u1 = (segment + 1) as f32 * length / 24.;
        batches[2].prism(
            &[
                Vec2::new(u0, foundation),
                Vec2::new(u1, foundation),
                Vec2::new(u1, top(u1)),
                Vec2::new(u0, top(u0)),
            ],
            -0.285,
            0.285,
            0.,
            7000 + segment,
            pose,
        );
    }
    for row in 0..22 {
        let y0 = foundation + row as f32 * 0.405;
        let y1 = y0 + 0.38;
        let mut u0 = 0.;
        let mut column = 0;
        while u0 < length - 0.04 {
            let block_length = if row % 2 == 1 && column == 0 {
                0.53
            } else {
                1.04
            };
            let u1 = (u0 + block_length).min(length);
            let seed = 7200 + row * 71 + column * 23;
            let middle = (u0 + u1) * 0.5;
            let slope = (top(u1) - top(u0)) / (u1 - u0);
            let polygon = below_line(
                &[
                    Vec2::new(u0 + 0.012, y0),
                    Vec2::new(u1 - 0.012, y0),
                    Vec2::new(u1 - 0.012, y1),
                    Vec2::new(u0 + 0.012, y1),
                ],
                middle,
                top(middle),
                slope,
            );
            batches[variant(seed, y0)].prism(&polygon, -0.33, 0.33, 0.022, seed, pose);
            u0 = u1;
            column += 1;
        }
    }
    for segment in 0..8 {
        let u0 = segment as f32 * length / 8. + 0.012;
        let u1 = (segment + 1) as f32 * length / 8. - 0.012;
        batches[3].prism(
            &[
                Vec2::new(u0, top(u0) - 0.025),
                Vec2::new(u1, top(u1) - 0.025),
                Vec2::new(u1, top(u1) + 0.16),
                Vec2::new(u0, top(u0) + 0.16),
            ],
            -0.42,
            0.42,
            0.022,
            8900 + segment,
            pose,
        );
    }
}

/// Build four material batches instead of a node/draw call for every stone.
pub fn build(scene: &mut Scene, assets: &AssetServer, stone: MaterialHandle) {
    let source = assets.materials.get(stone).expect("bridge stone material");
    let source = source.as_physical().expect("bridge stone uses PBR");
    let altered = |factor: Vec3, roughness: f32| {
        let material = source.clone();
        {
            let mut u = material.uniforms_mut();
            u.color *= factor.extend(1.);
            u.roughness = roughness;
            u.normal_scale = Vec2::splat(0.6);
        }
        assets.materials.add(material)
    };
    let materials = [
        stone,
        altered(Vec3::new(1.08, 1.01, 0.92), 0.93),
        altered(Vec3::new(0.52, 0.61, 0.55), 0.82),
        altered(Vec3::new(1.15, 1.13, 1.06), 0.87),
    ];
    let mut batches: [Masonry; 4] = std::array::from_fn(|_| Masonry::default());

    // Full-width barrel: the recessed continuous ring is visible through the
    // centimetre-scale joints and prevents accidental daylight between stones.
    for i in 0..80 {
        let a = i as f32 * std::f32::consts::PI / 80.;
        let b = (i + 1) as f32 * std::f32::consts::PI / 80.;
        batches[2].prism(
            &[
                ellipse(INNER_A + 0.025, INNER_B + 0.025, a),
                ellipse(OUTER_A - 0.025, OUTER_B - 0.025, a),
                ellipse(OUTER_A - 0.025, OUTER_B - 0.025, b),
                ellipse(INNER_A + 0.025, INNER_B + 0.025, b),
            ],
            -2.94,
            2.94,
            0.,
            i,
            Pose::default(),
        );
    }
    // Separate tapered voussoirs make the arch construction legible at the
    // hero camera. The central, slightly proud keystone is genuinely larger.
    let count = 47;
    for i in 0..count {
        let gap = 0.0012;
        let a = i as f32 * std::f32::consts::PI / count as f32 + gap;
        let b = (i + 1) as f32 * std::f32::consts::PI / count as f32 - gap;
        let keystone = i == count / 2;
        let proud = if keystone { 0.11 } else { 0. };
        batches[if keystone { 3 } else { variant(i, 12.) }].prism(
            &[
                ellipse(INNER_A, INNER_B - proud * 0.5, a),
                ellipse(OUTER_A, OUTER_B + proud, a),
                ellipse(OUTER_A, OUTER_B + proud, b),
                ellipse(INNER_A, INNER_B - proud * 0.5, b),
            ],
            -3.02 - proud,
            3.02 + proud,
            0.025,
            i + 1300,
            Pose::default(),
        );
    }

    for side in [-1., 1.] {
        // Recessed solid spandrel mass sits behind individual dressed faces.
        for i in 0..160 {
            let x0 = -19. + 38. * i as f32 / 160.;
            let x1 = -19. + 38. * (i + 1) as f32 / 160.;
            let y0 = outer_height(x0);
            let y1 = outer_height(x1);
            let polygon = [
                Vec2::new(x0, y0),
                Vec2::new(x1, y1),
                Vec2::new(x1, DECK_UNDERSIDE),
                Vec2::new(x0, DECK_UNDERSIDE),
            ];
            let z = side * 2.82;
            batches[2].prism(&polygon, z - 0.14, z + 0.14, 0., 0, Pose::default());
        }
        for row in 0..18 {
            let y0 = SPRING + row as f32 * 0.415 + 0.014;
            let y1 = (y0 + 0.386).min(DECK_UNDERSIDE);
            let mut x0: f32 = -19.;
            let mut column = 0;
            while x0 < 19. - 0.05 {
                let seed = row * 153 + column * 17 + if side < 0. { 83 } else { 972 };
                let length = if column == 0 && row % 2 == 1 {
                    0.52
                } else {
                    0.95 + random(seed) * 0.50
                };
                let x1 = (x0 + length).min(19.);
                let polygon = above_arch(
                    vec![
                        Vec2::new(x0 + 0.014, y0),
                        Vec2::new(x1 - 0.014, y0),
                        Vec2::new(x1 - 0.014, y1),
                        Vec2::new(x0 + 0.014, y1),
                    ],
                    (x0 + x1) * 0.5,
                );
                if polygon.len() >= 3 && x1 - x0 > 0.06 {
                    let z = side * (2.985 + random(seed ^ 42) * 0.016);
                    batches[variant(seed, y0)].prism(
                        &polygon,
                        z - 0.10,
                        z + 0.10,
                        0.022,
                        seed,
                        Pose::default(),
                    );
                }
                x0 = x1;
                column += 1;
            }
        }

        // A projecting string course throws a thin continuous shadow below
        // the deck. Parapet joints then stagger across two stone courses.
        for row in 0..4 {
            let (y, h, width, step): (f32, f32, f32, f32) = match row {
                0 => (13.16, 0.18, 0.71, 1.65),
                1 => (13.36, 0.18, 0.70, 1.65),
                _ => (13.43 + (row - 2) as f32 * 0.435 + 0.208, 0.408, 0.62, 1.23),
            };
            let mut x0 = -19.;
            let mut column = 0;
            while x0 < 18.98 {
                let length = if row == 3 && column == 0 {
                    step * 0.5
                } else {
                    step
                };
                let x1 = (x0 + length).min(19.);
                let seed = 3000 + row * 57 + column;
                batches[if row < 2 { 3 } else { variant(seed, 14.) }].block(
                    Vec3::new((x0 + x1) * 0.5, y, side * 2.94),
                    Vec3::new((x1 - x0 - 0.024).max(0.02), h, width),
                    0.025,
                    seed,
                    0.,
                );
                x0 = x1;
                column += 1;
            }
        }
        for i in 0..31 {
            let x = -19. + (i as f32 + 0.5) * 38. / 31.;
            // Shallow pitched coping sheds rain and breaks the ruler-straight
            // profile. Small deterministic settlements avoid identical blocks.
            let y = 14.27 + random(i + 459) * 0.012;
            batches[3].prism(
                &[
                    Vec2::new(x - 0.596, y),
                    Vec2::new(x + 0.596, y),
                    Vec2::new(x + 0.596, y + 0.14),
                    Vec2::new(x, y + 0.195),
                    Vec2::new(x - 0.596, y + 0.14),
                ],
                side * 2.94 - 0.43,
                side * 2.94 + 0.43,
                0.022,
                5000 + i,
                Pose::default(),
            );
        }
        for end in [-1., 1.] {
            // The foundations and short splayed wings lie on the graded banks,
            // outside the waterway and the 5.2 m collidable carriageway.
            for row in 0..8 {
                let y = 7. + row as f32 * 0.73;
                for col in 0..3 {
                    let x = end * (17.92 + col as f32 * 0.88);
                    batches[variant(row * 19 + col, y)].block(
                        Vec3::new(x, y, side * 3.02),
                        Vec3::new(0.855, 0.70, 0.94),
                        0.035,
                        6500 + row * 3 + col,
                        0.,
                    );
                }
            }
            wing_wall(&mut batches, side, end);
        }
    }
    for (batch, material) in batches.into_iter().zip(materials) {
        batch.publish(scene, assets, material);
    }
}
