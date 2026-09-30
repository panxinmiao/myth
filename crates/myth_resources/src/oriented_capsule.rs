//! Allocation-free, analytic capsule/axis-aligned-box geometry.
//!
//! A capsule is the radius-neighbourhood of its centre segment. Distance to a
//! box is piecewise quadratic along that segment. During translation every
//! possible minimizer is an endpoint, a box-slab crossing, or a stationary
//! point for one of the 27 box clamp regions. Each is affine in time. Enumerating
//! these finite candidates and solving their quadratic contact intervals avoids
//! temporal sampling, conservative bounding-box contacts, and iterative CCD.

use glam::{DVec3, Vec3};

use crate::OrientedCapsule;

fn split_times(
    origin: DVec3,
    velocity: DVec3,
    min: DVec3,
    max: DVec3,
    lo: f64,
    hi: f64,
) -> ([f64; 8], usize) {
    let mut times = [0.0; 8];
    times[0] = lo;
    times[1] = hi;
    let mut count = 2;
    for axis in 0..3 {
        if velocity[axis] == 0.0 {
            continue;
        }
        for plane in [min[axis], max[axis]] {
            let t = (plane - origin[axis]) / velocity[axis];
            if t > lo && t < hi {
                times[count] = t;
                count += 1;
            }
        }
    }
    times[..count].sort_by(f64::total_cmp);
    (times, count)
}

/// Vector from the closest box point to the closest centre-segment point.
fn separation(center: DVec3, half_axis: DVec3, min: DVec3, max: DVec3) -> DVec3 {
    let (times, count) = split_times(center, half_axis, min, max, -1.0, 1.0);
    let mut best = DVec3::splat(f64::INFINITY);
    let mut consider = |s: f64| {
        let point = center + half_axis * s;
        let delta = point - point.clamp(min, max);
        if delta.length_squared() < best.length_squared() {
            best = delta;
        }
    };
    for interval in times[..count].windows(2) {
        let [lo, hi] = [interval[0], interval[1]];
        consider(lo);
        consider(hi);
        let middle = center + half_axis * (0.5 * (lo + hi));
        let mut a = 0.0;
        let mut b = 0.0;
        for axis in 0..3 {
            let boundary = if middle[axis] < min[axis] {
                Some(min[axis])
            } else if middle[axis] > max[axis] {
                Some(max[axis])
            } else {
                None
            };
            if let Some(boundary) = boundary {
                a += half_axis[axis] * half_axis[axis];
                b += half_axis[axis] * (center[axis] - boundary);
            }
        }
        if a > 0.0 {
            consider((-b / a).clamp(lo, hi));
        }
    }
    best
}

pub(crate) fn overlaps(center: Vec3, capsule: OrientedCapsule, min: Vec3, max: Vec3) -> bool {
    separation(
        center.as_dvec3(),
        capsule.half_axis.as_dvec3(),
        min.as_dvec3(),
        max.as_dvec3(),
    )
    .length_squared()
        < f64::from(capsule.radius).powi(2)
}

/// Returns a separating translation for this obstacle which remains in-grid.
/// When the segment intersects the box, six full-extent separating planes are
/// safe finite candidates; the controller still bounds multi-contact recovery.
pub(crate) fn penetration(
    center: Vec3,
    capsule: OrientedCapsule,
    min: Vec3,
    max: Vec3,
    grid_min: Vec3,
    grid_max: Vec3,
) -> Option<Vec3> {
    let delta = separation(
        center.as_dvec3(),
        capsule.half_axis.as_dvec3(),
        min.as_dvec3(),
        max.as_dvec3(),
    );
    let distance = delta.length();
    if distance >= f64::from(capsule.radius) {
        return None;
    }
    let extent = capsule.half_axis.abs() + Vec3::splat(capsule.radius);
    let mut shortest: Option<Vec3> = None;
    let mut consider = |candidate: Vec3| {
        if !candidate.is_finite() || candidate.length_squared() == 0.0 {
            return;
        }
        let moved = center + candidate;
        if !(moved - extent).cmpge(grid_min).all() || !(moved + extent).cmple(grid_max).all() {
            return;
        }
        if shortest.is_none_or(|old| {
            candidate.as_dvec3().length_squared() < old.as_dvec3().length_squared()
        }) {
            shortest = Some(candidate);
        }
    };
    if distance > 0.0 {
        consider((delta * ((f64::from(capsule.radius) - distance) / distance)).as_vec3());
    }
    for axis in 0..3 {
        consider(-Vec3::AXES[axis] * (center[axis] + extent[axis] - min[axis]));
        consider(Vec3::AXES[axis] * (max[axis] - (center[axis] - extent[axis])));
    }
    shortest
}

struct Sweep {
    center: DVec3,
    axis: DVec3,
    movement: DVec3,
    min: DVec3,
    max: DVec3,
    radius: f64,
    best: Option<(f64, DVec3)>,
}

impl Sweep {
    /// Evaluate the actual segment point s(t) = offset + rate*t, clipped to the
    /// segment. Even candidates from inactive clamp regions are real points,
    /// so they cannot invent a contact earlier than the capsule itself.
    fn candidate(&mut self, offset: f64, rate: f64) {
        if !offset.is_finite() || !rate.is_finite() {
            return;
        }
        let mut lo: f64 = 0.0;
        let mut hi = self.best.map_or(1.0, |(t, _)| t);
        if rate == 0.0 {
            if !(-1.0..=1.0).contains(&offset) {
                return;
            }
        } else {
            let a = (-1.0 - offset) / rate;
            let b = (1.0 - offset) / rate;
            lo = lo.max(a.min(b));
            hi = hi.min(a.max(b));
            if lo > hi {
                return;
            }
        }
        let origin = self.center + self.axis * offset;
        let velocity = self.movement + self.axis * rate;
        let (times, count) = split_times(origin, velocity, self.min, self.max, lo, hi);
        for interval in times[..count].windows(2) {
            let start = interval[0];
            let end = interval[1];
            let middle = origin + velocity * (0.5 * (start + end));
            // Shift the polynomial origin to this interval, reducing large
            // world-coordinate and long-sweep cancellation in the root solve.
            let at_start = origin + velocity * start;
            let mut a = 0.0;
            let mut b = 0.0;
            let mut c = -self.radius * self.radius;
            for axis in 0..3 {
                let boundary = if middle[axis] < self.min[axis] {
                    Some(self.min[axis])
                } else if middle[axis] > self.max[axis] {
                    Some(self.max[axis])
                } else {
                    None
                };
                if let Some(boundary) = boundary {
                    let d = at_start[axis] - boundary;
                    a += velocity[axis] * velocity[axis];
                    b += 2.0 * d * velocity[axis];
                    c += d * d;
                }
            }
            if c <= 0.0 {
                self.contact(start, origin, velocity);
            }
            if a == 0.0 {
                continue;
            }
            let discriminant = b.mul_add(b, -4.0 * a * c);
            if discriminant < 0.0 {
                continue;
            }
            // The stable quadratic formula retains the near root when b and
            // sqrt(discriminant) nearly cancel (e.g. a very long movement).
            let q = -0.5 * (b + discriminant.sqrt().copysign(b));
            let roots = if q == 0.0 {
                [-b / (2.0 * a); 2]
            } else {
                [q / a, c / q]
            };
            for root in roots {
                let epsilon = 64.0 * f64::EPSILON;
                if root >= -epsilon && root <= end - start + epsilon {
                    self.contact(start + root.clamp(0.0, end - start), origin, velocity);
                }
            }
        }
    }

    fn contact(&mut self, t: f64, origin: DVec3, velocity: DVec3) {
        if self.best.is_some_and(|(old, _)| t > old) {
            return;
        }
        let point = origin + velocity * t;
        let delta = point - point.clamp(self.min, self.max);
        let distance = delta.length();
        if distance == 0.0 || !distance.is_finite() {
            return;
        }
        let normal = delta / distance;
        if self.movement.dot(normal) >= 0.0 {
            return;
        }
        if self
            .best
            .is_none_or(|(old, n)| t < old || self.movement.dot(normal) < self.movement.dot(n))
        {
            self.best = Some((t, normal));
        }
    }
}

pub(crate) fn cast(
    center: Vec3,
    capsule: OrientedCapsule,
    movement: Vec3,
    min: Vec3,
    max: Vec3,
) -> Option<(f32, Vec3)> {
    let mut sweep = Sweep {
        center: center.as_dvec3(),
        axis: capsule.half_axis.as_dvec3(),
        movement: movement.as_dvec3(),
        min: min.as_dvec3(),
        max: max.as_dvec3(),
        radius: f64::from(capsule.radius),
        best: None,
    };
    sweep.candidate(-1.0, 0.0);
    sweep.candidate(1.0, 0.0);
    for axis in 0..3 {
        if sweep.axis[axis] != 0.0 {
            for plane in [sweep.min[axis], sweep.max[axis]] {
                sweep.candidate(
                    (plane - sweep.center[axis]) / sweep.axis[axis],
                    -sweep.movement[axis] / sweep.axis[axis],
                );
            }
        }
    }
    for region in 1..27 {
        let mut code = region;
        let mut denominator = 0.0;
        let mut offset = 0.0;
        let mut rate = 0.0;
        for axis in 0..3 {
            let state = code % 3;
            code /= 3;
            if state == 0 {
                continue;
            }
            let plane = if state == 1 {
                sweep.min[axis]
            } else {
                sweep.max[axis]
            };
            denominator += sweep.axis[axis] * sweep.axis[axis];
            offset += sweep.axis[axis] * (sweep.center[axis] - plane);
            rate += sweep.axis[axis] * sweep.movement[axis];
        }
        if denominator > 0.0 {
            sweep.candidate(-offset / denominator, -rate / denominator);
        }
    }
    sweep.best.map(|(time, normal)| {
        let rounded = time as f32;
        let fraction = if f64::from(rounded) > time && rounded > 0.0 {
            f32::from_bits(rounded.to_bits() - 1)
        } else {
            rounded
        };
        (fraction, normal.as_vec3())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Independent convex minimization oracle: no slab regions, stationary
    // formulas, or quadratic roots from the production implementation.
    fn reference_distance(center: DVec3, axis: DVec3, min: DVec3, max: DVec3) -> f64 {
        let value = |s: f64| {
            let p = center + axis * s;
            (p - p.clamp(min, max)).length_squared()
        };
        let (mut lo, mut hi) = (-1.0, 1.0);
        for _ in 0..72 {
            let a = lo + (hi - lo) / 3.0;
            let b = hi - (hi - lo) / 3.0;
            if value(a) <= value(b) {
                hi = b;
            } else {
                lo = a;
            }
        }
        value((lo + hi) * 0.5).min(value(-1.0)).min(value(1.0))
    }

    #[test]
    fn general_oriented_sweeps_match_an_independent_convex_distance_oracle() {
        let mut seed = 0x5183_7ac9_u32;
        let mut random = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / 16_777_216.0
        };
        let min = Vec3::new(-0.02, -0.7, -0.4); // thin obstacle
        let max = Vec3::new(0.02, 0.7, 0.4);
        let mut hits = 0;
        for case in 0..240 {
            let shape = OrientedCapsule {
                radius: 0.06 + random() * 0.3,
                half_axis: Vec3::new(
                    random() * 1.6 - 0.8,
                    random() * 1.6 - 0.8,
                    random() * 1.6 - 0.8,
                ),
            };
            let center = Vec3::new(2. + random(), random() * 4. - 2., random() * 4. - 2.);
            let motion = Vec3::new(-6., random() * 3. - 1.5, random() * 3. - 1.5)
                * if case % 5 == 0 { 100.0 } else { 1.0 };
            let value = |t: f64| {
                reference_distance(
                    center.as_dvec3() + motion.as_dvec3() * t,
                    shape.half_axis.as_dvec3(),
                    min.as_dvec3(),
                    max.as_dvec3(),
                )
            };
            let radius_squared = f64::from(shape.radius).powi(2);
            assert!(value(0.) > radius_squared);
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..72 {
                let a = lo + (hi - lo) / 3.0;
                let b = hi - (hi - lo) / 3.0;
                if value(a) <= value(b) {
                    hi = b;
                } else {
                    lo = a;
                }
            }
            let minimum = (lo + hi) * 0.5;
            let actual = cast(center, shape, motion, min, max);
            if value(minimum) > radius_squared + 1e-10 {
                assert!(actual.is_none(), "spurious cast: case {case}, {actual:?}");
                continue;
            }
            hits += 1;
            let (mut lo, mut hi) = (0.0, minimum);
            for _ in 0..64 {
                let mid = (lo + hi) * 0.5;
                if value(mid) > radius_squared {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let (time, normal) = actual.unwrap_or_else(|| panic!("missed contact: case {case}"));
            assert!(
                (f64::from(time) - hi).abs() < 2e-6,
                "case {case}: actual {time}, reference {hi}"
            );
            assert!(motion.dot(normal) < 0.0 && (normal.length() - 1.).abs() < 1e-5);
        }
        assert!(hits > 30, "oracle must exercise contacts as well as misses");
    }

    #[test]
    #[expect(
        clippy::float_cmp,
        reason = "touching contact must report exactly zero travel"
    )]
    fn oriented_capsule_side_endpoint_corner_and_touch_contacts() {
        let capsule = OrientedCapsule {
            radius: 0.25,
            half_axis: Vec3::X,
        };
        let min = Vec3::splat(-0.5);
        let max = Vec3::splat(0.5);
        let (t, n) = cast(Vec3::new(0., 2., 0.), capsule, Vec3::NEG_Y * 2., min, max).unwrap();
        assert!((t - 0.625).abs() < 1e-6 && n.abs_diff_eq(Vec3::Y, 1e-6));
        let (t, n) = cast(Vec3::new(3., 0., 0.), capsule, Vec3::NEG_X * 2., min, max).unwrap();
        assert!((t - 0.625).abs() < 1e-6 && n.abs_diff_eq(Vec3::X, 1e-6));
        // Bounding boxes overlap, but the rounded capsule corner remains clear.
        assert!(!overlaps(Vec3::new(1.7, 0.7, 0.), capsule, min, max));
        assert!(!overlaps(Vec3::new(0., 0.75, 0.), capsule, min, max));
        assert_eq!(
            cast(Vec3::new(0., 0.75, 0.), capsule, Vec3::Y, min, max),
            None
        );
        assert_eq!(
            cast(Vec3::new(0., 0.75, 0.), capsule, Vec3::X, min, max),
            None
        );
        assert_eq!(
            cast(Vec3::new(0., 0.75, 0.), capsule, Vec3::NEG_Y, min, max)
                .unwrap()
                .0,
            0.
        );
    }

    #[test]
    fn almost_parallel_tiny_axis_and_grazing_contacts_remain_bounded() {
        let min = Vec3::splat(-0.5);
        let max = Vec3::splat(0.5);
        for axis in [Vec3::new(1e-9, 0.6, -2e-9), Vec3::new(1e-9, -3e-9, 2e-9)] {
            let capsule = OrientedCapsule {
                radius: 0.25,
                half_axis: axis,
            };
            let (time, normal) = cast(
                Vec3::new(0., 2., 0.),
                capsule,
                Vec3::new(1e-8, -2., -1e-8),
                min,
                max,
            )
            .unwrap();
            let expected = (2. - 0.5 - 0.25 - axis.y.abs()) / 2.;
            assert!((time - expected).abs() < 1e-6);
            assert!(normal.abs_diff_eq(Vec3::Y, 1e-6));
        }
        let capsule = OrientedCapsule {
            radius: 0.25,
            half_axis: Vec3::new(0., 0., 1e-8),
        };
        assert!(cast(Vec3::new(-2., 0.75, 0.), capsule, Vec3::X * 4., min, max).is_none());
        let center = Vec3::new(-2., 0.749, 0.);
        let (time, normal) = cast(center, capsule, Vec3::X * 4., min, max).unwrap();
        let expected = (1.5 - (0.25f64.powi(2) - (f64::from(center.y) - 0.5).powi(2)).sqrt()) / 4.;
        assert!((f64::from(time) - expected).abs() < 1e-7);
        assert!(normal.x < 0. && normal.y > 0.99);
    }

    #[test]
    fn oriented_capsule_diagonal_overlap_recovers_and_sweep_does_not_tunnel() {
        let capsule = OrientedCapsule {
            radius: 0.2,
            half_axis: Vec3::new(0.7, 0.5, 0.3),
        };
        let min = Vec3::splat(-0.5);
        let max = Vec3::splat(0.5);
        for center in [Vec3::ZERO, Vec3::new(0.8, 0.6, 0.2)] {
            assert!(overlaps(center, capsule, min, max));
            let mtv = penetration(
                center,
                capsule,
                min,
                max,
                Vec3::splat(-10.),
                Vec3::splat(10.),
            )
            .unwrap();
            assert!(!overlaps(center + mtv * 1.0001, capsule, min, max));
        }
        let center = Vec3::new(0., 1_000., 0.);
        let movement = Vec3::NEG_Y * 2_000.;
        let (t, n) = cast(center, capsule, movement, min, max).unwrap();
        assert!(t > 0.49 && t < 0.5 && n.y > 0.0);
        assert!(!overlaps(
            center + movement * (t - 0.00001),
            capsule,
            min,
            max
        ));
        assert!(overlaps(
            center + movement * (t + 0.00001),
            capsule,
            min,
            max
        ));
    }
}
