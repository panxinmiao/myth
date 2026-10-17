use glam::Vec3;
use myth_resources::{
    CharacterCollisionQuery, CharacterCollisionQueryError as Error, CollisionRecoveryLimits,
    CompositeCollision, OrientedCapsule, TriangleMeshCollider, VerticalCapsule,
};

fn plane(y: f32) -> TriangleMeshCollider {
    TriangleMeshCollider::new(vec![
        [
            Vec3::new(-100.0, y, -100.0),
            Vec3::new(-100.0, y, 100.0),
            Vec3::new(100.0, y, 100.0),
        ],
        [
            Vec3::new(-100.0, y, -100.0),
            Vec3::new(100.0, y, 100.0),
            Vec3::new(100.0, y, -100.0),
        ],
    ])
    .unwrap()
}
fn capsule() -> VerticalCapsule {
    VerticalCapsule {
        radius: 0.5,
        half_height: 0.5,
    }
}

#[test]
fn continuous_cast_hits_faces_from_both_sides_and_does_not_block_tangent_motion() {
    let plane = plane(0.0);
    for (center, movement, normal) in [
        (Vec3::new(0., 5., 0.), Vec3::new(0., -10000., 0.), Vec3::Y),
        (Vec3::new(0., -5., 0.), Vec3::new(0., 10000., 0.), -Vec3::Y),
    ] {
        let hit = plane
            .vertical_capsule_cast(center, capsule(), movement)
            .unwrap()
            .unwrap();
        assert!((hit.distance - 4.0).abs() < 1e-5);
        assert!(hit.normal.abs_diff_eq(normal, 1e-6));
    }
    assert!(
        plane
            .vertical_capsule_cast(Vec3::Y, capsule(), Vec3::X * 20.)
            .unwrap()
            .is_none()
    );
    assert!(
        plane
            .vertical_capsule_cast(Vec3::Y, capsule(), Vec3::Y)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        plane.vertical_capsule_cast(Vec3::Y * 0.75, capsule(), -Vec3::Y),
        Err(Error::InitialOverlap)
    );
    assert_eq!(
        plane
            .vertical_capsule_cast(Vec3::Y, capsule(), -Vec3::Y)
            .unwrap()
            .unwrap()
            .fraction,
        0.0
    );
}

#[test]
fn capsule_interior_hits_triangle_edge_and_endpoint_hits_vertex() {
    // Vertical triangle: the nearest point is edge x=0,z=0, with capsule
    // segment interior y=0. Expected distance follows a circle in XZ.
    let triangle = TriangleMeshCollider::new(vec![[
        Vec3::new(0., -0.1, 0.),
        Vec3::new(0., 0.1, 0.),
        Vec3::new(0., 0., 2.),
    ]])
    .unwrap();
    let hit = triangle
        .vertical_capsule_cast(Vec3::new(-2., 0., -0.3), capsule(), Vec3::X * 4.)
        .unwrap()
        .unwrap();
    assert!((hit.distance - 1.6).abs() < 1e-5);
    assert!(hit.normal.abs_diff_eq(Vec3::new(-0.8, 0., -0.6), 1e-5));
    // Sphere endpoint approaches the unique vertex at the origin, with YZ
    // offset length 0.3, hence the first X contact is -sqrt(.25-.09)=-.4.
    let triangle = TriangleMeshCollider::new(vec![[
        Vec3::ZERO,
        Vec3::new(0., 2., 0.),
        Vec3::new(0., 0., 2.),
    ]])
    .unwrap();
    let sphere = VerticalCapsule {
        radius: 0.5,
        half_height: 0.,
    };
    let hit = triangle
        .vertical_capsule_cast(Vec3::new(-2., -0.18, -0.24), sphere, Vec3::X * 4.)
        .unwrap()
        .unwrap();
    assert!((hit.distance - 1.6).abs() < 1e-5);
    assert!(hit.normal.abs_diff_eq(Vec3::new(-0.8, -0.36, -0.48), 1e-5));
}

#[test]
fn tilted_capsule_contacts_slope_and_overlap_recovers_intersecting_axis() {
    // Plane y=x, with a horizontal capsule axis. Support in normal (-1,1,0)
    // contributes .5/sqrt(2), plus the sphere radius .5.
    let slope = TriangleMeshCollider::new(vec![
        [
            Vec3::new(-10., -10., -10.),
            Vec3::new(-10., -10., 10.),
            Vec3::new(10., 10., 10.),
        ],
        [
            Vec3::new(-10., -10., -10.),
            Vec3::new(10., 10., 10.),
            Vec3::new(10., 10., -10.),
        ],
    ])
    .unwrap();
    let shape = OrientedCapsule {
        radius: 0.5,
        half_axis: Vec3::X * 0.5,
    };
    let hit = slope
        .oriented_capsule_cast(Vec3::new(0., 4., 0.), shape, -Vec3::Y * 8.)
        .unwrap()
        .unwrap();
    assert!((hit.center.y - (0.5 + 0.5 * 2f32.sqrt())).abs() < 1e-5);
    assert!(
        hit.normal
            .abs_diff_eq(Vec3::new(-1., 1., 0.).normalize(), 1e-5)
    );
    let plane = plane(0.);
    let overlap = plane
        .vertical_capsule_overlap(Vec3::new(0., 0.1, 0.), capsule())
        .unwrap()
        .unwrap();
    assert!(overlap.normal.abs_diff_eq(Vec3::Y, 1e-5));
    assert!(
        plane
            .vertical_capsule_overlap(Vec3::new(0., 0.1, 0.) + overlap.translation, capsule())
            .unwrap()
            .is_none()
    );
}

struct Missing;
impl CharacterCollisionQuery for Missing {
    fn vertical_capsule_overlap(
        &self,
        _: Vec3,
        _: VerticalCapsule,
    ) -> Result<Option<myth_resources::CapsuleOverlap>, Error> {
        Err(Error::Unavailable)
    }
    fn vertical_capsule_cast(
        &self,
        _: Vec3,
        _: VerticalCapsule,
        _: Vec3,
    ) -> Result<Option<myth_resources::CapsuleCastHit>, Error> {
        Err(Error::Unavailable)
    }
}

#[test]
fn composition_selects_earliest_but_unavailable_always_wins() {
    let low = plane(-3.);
    let high = plane(0.);
    for providers in [
        vec![&low as &dyn CharacterCollisionQuery, &high],
        vec![&high as &dyn CharacterCollisionQuery, &low],
    ] {
        let composite = CompositeCollision::new(providers);
        assert!(
            (composite
                .vertical_capsule_cast(Vec3::Y * 5., capsule(), -Vec3::Y * 20.)
                .unwrap()
                .unwrap()
                .distance
                - 4.)
                .abs()
                < 1e-5
        );
    }
    let missing = Missing;
    let composite = CompositeCollision::new(vec![&high, &missing]);
    assert_eq!(
        composite.vertical_capsule_cast(Vec3::Y * 5., capsule(), -Vec3::Y * 20.),
        Err(Error::Unavailable)
    );
    assert_eq!(
        composite.vertical_capsule_overlap(Vec3::Y * 0.9, capsule()),
        Err(Error::Unavailable)
    );
}

#[test]
fn composition_recovery_is_verified_and_bounded_in_a_narrow_gap() {
    let floor = plane(0.);
    let ceiling = plane(1.5);
    let combined = CompositeCollision::new(vec![&floor, &ceiling])
        .with_recovery_limits(CollisionRecoveryLimits {
            max_iterations: 8,
            max_distance: 2.,
        })
        .unwrap();
    // A capsule of total height 2 cannot fit between these two surfaces.
    assert_eq!(
        combined.vertical_capsule_overlap(Vec3::Y * 0.75, capsule()),
        Err(Error::Unresolvable)
    );
    let clean = CompositeCollision::new(vec![&floor]);
    let recovery = clean
        .vertical_capsule_overlap(Vec3::Y * 0.75, capsule())
        .unwrap()
        .unwrap();
    assert!(
        clean
            .vertical_capsule_overlap(Vec3::Y * 0.75 + recovery.translation, capsule())
            .unwrap()
            .is_none()
    );
}

// Independent numerical oracle: point/triangle Voronoi regions followed by
// convex one-dimensional minimization along the capsule axis and motion. It
// does not use the production active-set projection or quadratic contact roots.
fn point_triangle_distance(p: glam::DVec3, [a, b, c]: [glam::DVec3; 3]) -> f64 {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    let closest = if d1 <= 0. && d2 <= 0. {
        a
    } else {
        let bp = p - b;
        let d3 = ab.dot(bp);
        let d4 = ac.dot(bp);
        if d3 >= 0. && d4 <= d3 {
            b
        } else {
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0. && d1 >= 0. && d3 <= 0. {
                a + ab * (d1 / (d1 - d3))
            } else {
                let cp = p - c;
                let d5 = ab.dot(cp);
                let d6 = ac.dot(cp);
                if d6 >= 0. && d5 <= d6 {
                    c
                } else {
                    let vb = d5 * d2 - d1 * d6;
                    if vb <= 0. && d2 >= 0. && d6 <= 0. {
                        a + ac * (d2 / (d2 - d6))
                    } else {
                        let va = d3 * d6 - d5 * d4;
                        if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
                            b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
                        } else {
                            let denominator = 1. / (va + vb + vc);
                            a + ab * (vb * denominator) + ac * (vc * denominator)
                        }
                    }
                }
            }
        }
    };
    (p - closest).length()
}
fn convex_minimum(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> f64 {
    for _ in 0..64 {
        let left = (2. * lo + hi) / 3.;
        let right = (lo + 2. * hi) / 3.;
        if f(left) < f(right) {
            hi = right;
        } else {
            lo = left;
        }
    }
    (lo + hi) * 0.5
}

#[test]
fn varied_oriented_sweeps_match_an_independent_convex_distance_oracle() {
    let mut state = 0x957a_0c85_3a7f_f383u64;
    let mut random = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / ((1u32 << 24) as f32) * 2. - 1.
    };
    let mut checked_hits = 0;
    for _ in 0..80 {
        let mut vector = || Vec3::new(random(), random(), random());
        let triangle = [vector() * 2., vector() * 2., vector() * 2.];
        if (triangle[1] - triangle[0])
            .cross(triangle[2] - triangle[0])
            .length()
            < 0.1
        {
            continue;
        }
        let center = vector() * 3.;
        let destination = vector();
        let displacement = destination - center;
        let shape = OrientedCapsule {
            radius: 0.2 + vector().x.abs() * 0.4,
            half_axis: vector() * 0.7,
        };
        let triangle64 = triangle.map(Vec3::as_dvec3);
        let distance = |t: f64| {
            let position = center.as_dvec3() + displacement.as_dvec3() * t;
            let along = |s: f64| {
                point_triangle_distance(position + shape.half_axis.as_dvec3() * s, triangle64)
            };
            let s = convex_minimum(-1., 1., along);
            along(s).min(along(-1.)).min(along(1.))
        };
        let radius = f64::from(shape.radius);
        if distance(0.) <= radius + 1e-5 {
            continue;
        }
        let collider = TriangleMeshCollider::new(vec![triangle]).unwrap();
        let actual = collider
            .oriented_capsule_cast(center, shape, displacement)
            .unwrap();
        let minimum = convex_minimum(0., 1., distance);
        if distance(minimum) > radius + 1e-5 {
            assert!(actual.is_none());
            continue;
        }
        if distance(minimum) >= radius - 1e-5 {
            continue;
        } // avoid numerical tangent ambiguity
        let mut lo = 0.;
        let mut hi = minimum;
        for _ in 0..64 {
            let middle = (lo + hi) * 0.5;
            if distance(middle) > radius {
                lo = middle;
            } else {
                hi = middle;
            }
        }
        let hit = actual.expect("continuous contact predicted by independent distance oracle");
        assert!(
            (f64::from(hit.fraction) - hi).abs() < 2e-5,
            "{} vs {hi}; triangle={triangle:?}, center={center:?}, shape={shape:?}",
            hit.fraction
        );
        checked_hits += 1;
    }
    assert!(
        checked_hits >= 10,
        "fixture must exercise actual crossings: {checked_hits}"
    );
}
