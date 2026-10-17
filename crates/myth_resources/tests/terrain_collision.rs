#![cfg(feature = "terrain")]

use glam::Vec3;
use myth_resources::{
    CharacterCollisionQuery, CharacterCollisionQueryError as Error, CompositeCollision,
    TerrainCollisionQuery, TriangleMeshCollider, VerticalCapsule,
};
use myth_terrain::cook::{SampleInput, import_samples};
use myth_terrain::{
    COVR, HGHT, PageKey, PagePayload, TerrainQueryFrame, TerrainQueryLimits, TerrainQuerySnapshot,
    TerrainSurfacePage,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};

fn snapshot(
    height: impl Fn(i64, i64) -> f64,
    holes: impl Fn(i64, i64) -> bool,
    keep: impl Fn(i64, i64) -> bool,
) -> Arc<TerrainQuerySnapshot> {
    let mut heights_m = Vec::new();
    let mut coverage = Vec::new();
    for z in -32..=32 {
        for x in -32..=64 {
            heights_m.push(height(x, z));
        }
    }
    for z in -32..32 {
        for x in -32..64 {
            coverage.push(u8::from(holes(x, z)));
        }
    }
    let data = import_samples(&SampleInput {
        tile_cells: 32,
        weight_cells: 1,
        tile_origin: [-1, -1],
        tile_count: [3, 2],
        cell_size_m: [1., 1.],
        height_quantum_m: 0.001,
        heights_m,
        coverage,
        layers: vec![],
        weights: vec![],
        dataset_id: None,
        grid_id: None,
        region_lod: 1,
    })
    .unwrap();
    let mut pages = Vec::new();
    for (key, page) in &data.pages {
        if key.kind != HGHT || !keep(key.coord.x, key.coord.z) {
            continue;
        }
        let PagePayload::Height(height) = &page.payload else {
            unreachable!()
        };
        let PagePayload::Coverage(coverage) = &data.pages[&PageKey {
            kind: COVR,
            coord: key.coord,
        }]
            .payload
        else {
            unreachable!()
        };
        pages.push(Arc::new(TerrainSurfacePage {
            coord: key.coord,
            height: Arc::new(height.clone()),
            coverage: Arc::new(coverage.clone()),
        }));
    }
    Arc::new(
        TerrainQuerySnapshot::new(
            Arc::new(data.root),
            TerrainQueryFrame::default(),
            pages,
            TerrainQueryLimits::default(),
        )
        .unwrap(),
    )
}
fn capsule() -> VerticalCapsule {
    VerticalCapsule {
        radius: 0.25,
        half_height: 0.5,
    }
}

#[test]
fn terrain_cast_checks_the_entire_closed_sweep_including_missing_middle_pages() {
    let query = TerrainCollisionQuery::new(snapshot(|_, _| 0., |_, _| false, |x, _| x != 0));
    // Both endpoint pages exist; the middle page does not. Even a path far
    // above the known plane cannot certify the absent page's surface height.
    assert!(
        query
            .vertical_capsule_overlap(Vec3::new(-10., 100., 4.), capsule())
            .unwrap()
            .is_none()
    );
    assert!(
        query
            .vertical_capsule_overlap(Vec3::new(40., 100., 4.), capsule())
            .unwrap()
            .is_none()
    );
    assert_eq!(
        query.vertical_capsule_cast(Vec3::new(-10., 100., 4.), capsule(), Vec3::X * 50.),
        Err(Error::Unavailable)
    );
    // Exact seam contacts conservatively retain both adjacent tiles.
    assert_eq!(
        query.vertical_capsule_overlap(Vec3::new(-0.25, 2., 4.), capsule()),
        Err(Error::Unavailable)
    );
}

#[test]
fn folded_cell_capsule_contact_matches_triangle_plane_and_four_tile_corner() {
    let query = TerrainCollisionQuery::new(snapshot(
        |x, z| if x == 1 && z == 1 { 4. } else { 0. },
        |_, _| false,
        |_, _| true,
    ));
    let sphere = VerticalCapsule {
        radius: 0.01,
        half_height: 0.,
    };
    let hit = query
        .vertical_capsule_cast(Vec3::new(0.75, 5., 0.25), sphere, -Vec3::Y * 10.)
        .unwrap()
        .unwrap();
    assert!((hit.center.y - (1. + 0.01 * 17f32.sqrt())).abs() < 2e-5);
    assert!(
        hit.normal
            .abs_diff_eq(Vec3::new(0., 1., -4.).normalize(), 1e-5)
    );
    let flat = TerrainCollisionQuery::new(snapshot(|_, _| 0., |_, _| false, |_, _| true));
    let hit = flat
        .vertical_capsule_cast(Vec3::new(0., 4., 0.), capsule(), -Vec3::Y * 10.)
        .unwrap()
        .unwrap();
    assert!((hit.center.y - 0.75).abs() < 1e-5);
}

#[test]
fn a_hole_is_empty_surface_but_explicit_mesh_below_it_still_collides() {
    let query = TerrainCollisionQuery::new(snapshot(
        |_, _| 0.,
        |x, z| (4..8).contains(&x) && (4..8).contains(&z),
        |_, _| true,
    ));
    let platform = TriangleMeshCollider::new(vec![
        [
            Vec3::new(4., -4., 4.),
            Vec3::new(4., -4., 8.),
            Vec3::new(8., -4., 8.),
        ],
        [
            Vec3::new(4., -4., 4.),
            Vec3::new(8., -4., 8.),
            Vec3::new(8., -4., 4.),
        ],
    ])
    .unwrap();
    let center = Vec3::new(6., 3., 6.);
    let movement = -Vec3::Y * 20.;
    assert!(
        query
            .vertical_capsule_cast(center, capsule(), movement)
            .unwrap()
            .is_none()
    );
    let composite = CompositeCollision::new(vec![&query, &platform]);
    let hit = composite
        .vertical_capsule_cast(center, capsule(), movement)
        .unwrap()
        .unwrap();
    assert!((hit.distance - 6.25).abs() < 1e-5);
    // A missing terrain tile cannot be hidden by the independently available platform.
    let missing =
        TerrainCollisionQuery::new(snapshot(|_, _| 0., |_, _| true, |x, z| x != 0 || z != 0));
    assert_eq!(
        CompositeCollision::new(vec![&platform, &missing]).vertical_capsule_cast(
            center,
            capsule(),
            movement
        ),
        Err(Error::Unavailable)
    );
}

#[test]
fn revoking_live_query_lease_does_not_mutate_the_pinned_snapshot() {
    let snapshot = snapshot(|_, _| 0., |_, _| false, |_, _| true);
    let valid = Arc::new(AtomicBool::new(true));
    let lease = valid.clone();
    let streamed = TerrainCollisionQuery::new(snapshot.clone())
        .with_validity_guard(Arc::new(move || lease.load(Ordering::Acquire)));
    let center = Vec3::new(3., 3., 3.);
    assert!(
        streamed
            .vertical_capsule_cast(center, capsule(), -Vec3::Y * 4.)
            .unwrap()
            .is_some()
    );
    valid.store(false, Ordering::Release);
    assert_eq!(
        streamed.vertical_capsule_cast(center, capsule(), -Vec3::Y * 4.),
        Err(Error::Unavailable)
    );
    let independent = TerrainCollisionQuery::new(snapshot);
    assert!(
        independent
            .vertical_capsule_cast(center, capsule(), -Vec3::Y * 4.)
            .unwrap()
            .is_some()
    );
}
