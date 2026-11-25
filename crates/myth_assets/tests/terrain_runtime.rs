#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth_assets::{
    AssetServer,
    terrain::{
        PreparedTerrainCut, TerrainFocus, TerrainOwnerInput, TerrainRuntime, TerrainRuntimeConfig,
    },
};
use myth_scene::{Scene, TerrainInstance, WorldOrigin};
use myth_terrain::cook::{
    CookRecipe, PublishFault, SampleInput, cook, fixture_input, import_samples, publish,
};
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture(PathBuf, SampleInput);
impl Fixture {
    fn new(hole: bool, high: bool) -> Self {
        let mut input = fixture_input(high);
        input.tile_origin = if high {
            [-1_000_000_000, 1_000_000_000]
        } else {
            [0, 0]
        };
        input.tile_count = [8, 4];
        input.weight_cells = 32;
        let n = input.tile_cells as usize;
        let width = n * 8;
        let depth = n * 4;
        input.heights_m = (0..=depth)
            .flat_map(|z| {
                (0..=width).map(move |x| {
                    ((x as f64 * 0.19).sin() * 3.0
                        + (z as f64 * 0.23).sin() * 1.7
                        + (x * z) as f64 * 0.0007)
                        * 0.5
                })
            })
            .collect();
        // This detail is absent from every LOD2 sample: a coarsening
        // transition must keep its fine vertex until it has moved downward.
        input.heights_m[19 * (width + 1) + 17] += 20.0;
        input.coverage = vec![0; width * depth];
        input.weights.clear();
        if hole {
            input.coverage[17 * width + 31] = 1;
        }
        Self::from_input(input)
    }
    fn from_input(mut input: SampleInput) -> Self {
        // Republish the same dataset and grid; only revision/content changes.
        input
            .dataset_id
            .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
        input
            .grid_id
            .get_or_insert_with(|| uuid::Uuid::new_v4().to_string());
        let dir =
            std::env::temp_dir().join(format!("myth-terrain-runtime-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let fixture = Self(dir, input);
        fixture.publish_height_offset(0.0);
        fixture
    }
    fn publish_height_offset(&self, delta: f64) {
        let mut input = self.1.clone();
        for height in &mut input.heights_m {
            *height += delta;
        }
        let mut source = import_samples(&input).unwrap();
        publish(
            &mut source,
            &self.0.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        publish(
            &mut cooked,
            &self.0.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
    }
    fn setup(&self) -> (AssetServer, Scene, myth_core::NodeHandle) {
        let assets = AssetServer::new();
        let handle = assets
            .load_terrain(self.0.join("world.myth-terrain"))
            .unwrap();
        let root = assets.terrains.get(handle).unwrap().root.clone();
        let n = i64::from(root.grid.tile_cells);
        let mut scene = Scene::new();
        scene
            .set_initial_world_origin(WorldOrigin {
                base_cells: [
                    root.base_tile_bounds.min_x * n,
                    root.base_tile_bounds.min_z * n,
                ],
                cell_size_m: root.grid.cell_size_m,
                ..WorldOrigin::default()
            })
            .unwrap();
        let owner = scene.add_terrain_instance("Runtime", TerrainInstance::new(handle));
        (assets, scene, owner)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn focus(x: f64, z: f64) -> TerrainFocus {
    TerrainFocus {
        position_m: [x, 25.0, z],
        load_radius_m: 2.0,
        unload_radius_m: 5.0,
        max_error_pixels: 1e12,
        ..TerrainFocus::default()
    }
}
fn settle(
    runtime: &mut TerrainRuntime,
    scene: &Scene,
    focuses: &[TerrainFocus],
) -> Arc<PreparedTerrainCut> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        runtime.update(scene, focuses).unwrap_or_else(|error| {
            panic!("runtime did not settle: {error:?}; {:?}", runtime.stats())
        });
        if let Some(cut) = runtime.ready_cut().filter(|cut| cut.settle_to.is_some()) {
            runtime.complete_transition(cut.generation);
        }
        if runtime.is_settled() {
            return runtime.ready_cut().unwrap();
        }
        assert!(
            Instant::now() < deadline,
            "runtime timeout: {:?}",
            runtime.stats()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn attr3(patch: &myth_assets::terrain::PreparedTerrainPatch, name: &str) -> Vec<[f32; 3]> {
    patch
        .geometry
        .get_attribute(name)
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .chunks_exact(12)
        .map(|v| {
            std::array::from_fn(|i| f32::from_le_bytes(v[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect()
}

fn grid_vertex_height(cut: &PreparedTerrainCut, cell: [i64; 2]) -> f64 {
    let n = cut.root.grid.tile_cells as i64;
    for patch in &cut.patches {
        let step = 1i64 << patch.coord.lod;
        let local = [cell[0] - patch.base_cells[0], cell[1] - patch.base_cells[1]];
        if local
            .into_iter()
            .all(|v| v >= 0 && v <= n * step && v % step == 0)
        {
            let index = (local[1] / step * (n + 1) + local[0] / step) as usize;
            return patch.base_height_m + f64::from(attr3(patch, "position")[index][1]);
        }
    }
    panic!("cut has no rendered grid vertex at {cell:?}");
}
fn indices(patch: &myth_assets::terrain::PreparedTerrainPatch) -> Vec<usize> {
    patch
        .geometry
        .index_attribute()
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()) as usize)
        .collect()
}

/// Boundary segments, rather than just matching endpoint heights, establish
/// that the coarse edge was actually split and no geometric T edge remains.
fn inspect_edges(cut: &PreparedTerrainCut, position_attribute: &str) -> f64 {
    let mut edges = BTreeMap::<[[i64; 2]; 2], Vec<([f64; 2], [[f32; 3]; 2])>>::new();
    let mut area = 0.0;
    for patch in &cut.patches {
        let positions = attr3(patch, position_attribute);
        let normals = attr3(
            patch,
            if position_attribute == "position" {
                "normal"
            } else {
                "terrain_morph_normal"
            },
        );
        let size = (cut.root.grid.tile_cells as i64) << patch.coord.lod;
        for triangle in indices(patch).chunks_exact(3) {
            let p = std::array::from_fn::<_, 3, _>(|j| positions[triangle[j]]);
            let signed = (f64::from(p[1][2]) - f64::from(p[0][2]))
                * (f64::from(p[2][0]) - f64::from(p[0][0]))
                - (f64::from(p[1][0]) - f64::from(p[0][0]))
                    * (f64::from(p[2][2]) - f64::from(p[0][2]));
            assert!(signed > 0.0, "zero area or inverted seam triangle");
            area += signed * 0.5;
            for j in 0..3 {
                let i0 = triangle[j];
                let i1 = triangle[(j + 1) % 3];
                let local = [positions[i0], positions[i1]];
                let on_boundary = (local[0][0] == local[1][0]
                    && (local[0][0] == 0.0 || f64::from(local[0][0]) == size as f64))
                    || (local[0][2] == local[1][2]
                        && (local[0][2] == 0.0 || f64::from(local[0][2]) == size as f64));
                if !on_boundary {
                    continue;
                }
                let mut keys = local.map(|p| {
                    [
                        patch.base_cells[0] + p[0].round() as i64,
                        patch.base_cells[1] + p[2].round() as i64,
                    ]
                });
                let mut heights = [
                    f64::from(local[0][1]) + patch.base_height_m,
                    f64::from(local[1][1]) + patch.base_height_m,
                ];
                let mut normals = [normals[i0], normals[i1]];
                if keys[0] > keys[1] {
                    keys.swap(0, 1);
                    heights.swap(0, 1);
                    normals.swap(0, 1);
                }
                edges.entry(keys).or_default().push((heights, normals));
            }
        }
    }
    let n = i64::from(cut.root.grid.tile_cells);
    let bounds = cut.root.base_tile_bounds;
    let min = [bounds.min_x * n, bounds.min_z * n];
    let max = [bounds.max_x_exclusive * n, bounds.max_z_exclusive * n];
    for (edge, values) in edges {
        let exterior = (edge[0][0] == edge[1][0] && (edge[0][0] == min[0] || edge[0][0] == max[0]))
            || (edge[0][1] == edge[1][1] && (edge[0][1] == min[1] || edge[0][1] == max[1]));
        if exterior {
            assert_eq!(values.len(), 1);
        } else {
            assert_eq!(values.len(), 2, "unpaired seam segment {edge:?}");
            for endpoint in 0..2 {
                assert!(
                    (values[0].0[endpoint] - values[1].0[endpoint]).abs() < 1e-5,
                    "height seam {edge:?}"
                );
                for axis in 0..3 {
                    assert!(
                        (values[0].1[endpoint][axis] - values[1].1[endpoint][axis]).abs() < 1e-5,
                        "normal seam {edge:?}"
                    );
                }
            }
        }
    }
    area
}

#[test]
fn nonplanar_mixed_lod_has_matching_edge_segments_and_shared_morph_endpoints() {
    let fixture = Fixture::new(false, false);
    let (assets, scene, owner) = fixture.setup();
    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    let coarse = settle(&mut runtime, &scene, &[]);
    assert!(coarse.patches.iter().all(|p| p.coord.lod == 2));
    let fine = settle(&mut runtime, &scene, &[focus(16.0, 16.0)]);
    assert!(
        fine.patches.iter().any(|p| p.coord.lod == 0)
            && fine.patches.iter().any(|p| p.coord.lod > 0)
    );
    assert!((inspect_edges(&fine, "position") - 256.0 * 128.0).abs() < 1e-5);
    assert!(fine.morph_compatible);
    assert!((inspect_edges(&fine, "terrain_morph_position") - 256.0 * 128.0).abs() < 1e-5);
    assert!(fine.patches.iter().any(|p| {
        attr3(p, "position")
            .iter()
            .zip(attr3(p, "terrain_morph_position"))
            .any(|(a, b)| (a[1] - b[1]).abs() > 0.001)
    }));
    for patch in &fine.patches {
        for p in attr3(patch, "terrain_morph_position") {
            let p = glam::Vec3::from_array(p);
            assert!(
                p.cmpge(patch.geometry.bounding_box.min).all()
                    && p.cmple(patch.geometry.bounding_box.max).all()
            );
        }
    }
    let stats = runtime.stats();
    assert!(stats.cpu_high_water_bytes > fine.retained_bytes() as u64);
    assert!(stats.inflight_high_water_bytes > 0 && stats.index_high_water_bytes > 0);
}

#[test]
fn hole_forces_authoritative_coverage_and_multiple_sources_keep_both_regions_fine() {
    let fixture = Fixture::new(true, false);
    let (assets, scene, owner) = fixture.setup();
    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    let cut = settle(
        &mut runtime,
        &scene,
        &[focus(16.0, 16.0), focus(240.0, 112.0)],
    );
    assert!(cut.patches.iter().all(|p| {
        !p.page
            .coverage
            .cells
            .contains(&myth_terrain::Coverage::Mixed)
    }));
    let mut area = 0.0;
    for patch in &cut.patches {
        let positions = attr3(patch, "position");
        for tri in indices(patch).chunks_exact(3) {
            let a = positions[tri[0]];
            let b = positions[tri[1]];
            let c = positions[tri[2]];
            area += f64::from((b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2])) * 0.5;
        }
    }
    assert!(
        (area - (256.0 * 128.0 - 1.0)).abs() < 1e-5,
        "hole must remove its full base cell"
    );
    let min = cut.root.base_tile_bounds.min_x;
    assert!(
        cut.patches
            .iter()
            .any(|p| p.coord.lod == 0 && p.coord.x == min)
    );
    assert!(
        cut.patches
            .iter()
            .any(|p| p.coord.lod == 0 && p.coord.x == min + 7)
    );
}

#[test]
fn one_cell_land_sliver_is_omitted_by_coarse_coverage_and_recovered_without_filling_holes() {
    let mut input = fixture_input(false);
    input.tile_origin = [0, 0];
    input.tile_count = [4, 4];
    let width = input.tile_cells as usize * 4;
    let depth = width;
    input.heights_m = vec![5.0; (width + 1) * (depth + 1)];
    input.coverage = vec![1; width * depth];
    // A one-metre land strip is narrower than a LOD2 cell. It is surrounded
    // by real holes, so coarse rendering must omit it instead of bridging them.
    input.coverage[17 * width..18 * width].fill(0);
    input.weights.clear();
    let fixture = Fixture::from_input(input);
    let (assets, mut scene, owner) = fixture.setup();
    let mut instance = scene.terrain_instance(owner).unwrap().clone();
    let asset = assets.terrains.get(instance.asset).unwrap();
    let material = assets
        .materials
        .add(myth_resources::material::UnlitMaterial::new(
            glam::Vec4::ONE,
        ));
    for layer in &asset.root.layers {
        instance
            .material_bindings
            .insert(layer.material_slot.clone(), material);
    }
    drop(asset);
    scene.set_terrain_instance(owner, instance);
    let mut coarse_adapter =
        myth_assets::terrain::TerrainStreamManager::new(&assets, owner, [0, 0], 0.0);
    let deadline = Instant::now() + Duration::from_secs(15);
    loop {
        coarse_adapter
            .update(&mut scene, [1024.0, 1024.0], 0.0)
            .unwrap();
        if coarse_adapter.is_settled() && !coarse_adapter.active_pages().is_empty() {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(
        coarse_adapter
            .active_pages()
            .iter()
            .all(|page| page.lod == 2)
    );
    let coarse_indices: usize = coarse_adapter
        .geometry_handles()
        .iter()
        .map(|handle| {
            assets
                .geometries
                .get(*handle)
                .unwrap()
                .index_attribute()
                .map_or(0, |index| index.count as usize)
        })
        .sum();
    assert_eq!(
        coarse_indices, 0,
        "coarse-only rendering intentionally loses this sub-cell land strip"
    );
    coarse_adapter.clear(&mut scene);

    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    let near = settle(&mut runtime, &scene, &[focus(16.0, 17.5)]);
    assert!(near.patches.iter().any(|patch| patch.coord.lod == 0));
    assert!(
        (inspect_edges(&near, "position") - width as f64).abs() < 1e-5,
        "refinement must restore exactly the one-cell strip, with no triangles in its surrounding holes"
    );
    for patch in &near.patches {
        let positions = attr3(patch, "position");
        for index in indices(patch) {
            let z = patch.base_cells[1] as f64 + f64::from(positions[index][2]);
            assert!((17.0..=18.0).contains(&z));
        }
    }
    eprintln!(
        "sliver validation: coarse_indices={coarse_indices} restored_area_m2={} near_pages={}",
        width,
        near.patches.len()
    );
}

#[test]
fn coarsening_keeps_the_fine_interior_spike_until_its_morph_finishes() {
    let fixture = Fixture::new(false, false);
    let (assets, scene, owner) = fixture.setup();
    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    let fine = settle(&mut runtime, &scene, &[focus(16.0, 16.0)]);
    let old = fine
        .patches
        .iter()
        .find(|patch| patch.coord.lod == 0 && patch.coord.x == 0 && patch.coord.z == 0)
        .unwrap();
    let spike = 19 * 33 + 17;
    let old_height = f64::from(attr3(old, "position")[spike][1]) + old.base_height_m;
    assert!(old_height > 15.0);
    let deadline = Instant::now() + Duration::from_secs(20);
    let transition = loop {
        runtime.update(&scene, &[]).unwrap();
        if let Some(cut) = runtime.ready_cut().filter(|cut| cut.settle_to.is_some()) {
            break cut;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    };
    let patch = transition
        .patches
        .iter()
        .find(|patch| patch.coord == old.coord)
        .unwrap();
    assert_eq!(
        indices(patch),
        indices(old),
        "fine topology must remain through the downward morph"
    );
    let start = f64::from(attr3(patch, "terrain_morph_position")[spike][1]) + patch.base_height_m;
    let end = f64::from(attr3(patch, "position")[spike][1]) + patch.base_height_m;
    assert!((start - old_height).abs() < 1e-5);
    assert!(
        end < 5.0 && start - end > 10.0,
        "nested coarse endpoints alone would leave no downward morph"
    );
    assert!((inspect_edges(&transition, "position") - 256.0 * 128.0).abs() < 1e-5);
    assert!((inspect_edges(&transition, "terrain_morph_position") - 256.0 * 128.0).abs() < 1e-5);
    assert!(runtime.complete_transition(transition.generation));
    let final_cut = runtime.ready_cut().unwrap();
    assert!(final_cut.patches.len() < transition.patches.len());
    assert!(final_cut.patches.iter().all(|patch| patch.coord.lod == 2));
    assert!(final_cut.generation > transition.generation);
}

#[test]
fn atomic_refinement_and_coarsening_fit_a_bounded_workspace_without_morphs() {
    let fixture = Fixture::new(false, true);
    let (assets, scene, owner) = fixture.setup();
    // This is an application-level residency constraint for a 32-page cut.
    // The old all-purpose morph workspace rejected it despite atomic mode.
    let config = TerrainRuntimeConfig {
        max_cpu_bytes: 6 * 1024 * 1024,
        max_geometry_bytes: 4 * 1024 * 1024,
        morph_duration_s: 0.0,
        ..TerrainRuntimeConfig::default()
    };
    let mut runtime = TerrainRuntime::new(&assets, owner, config.clone());
    let coarse = settle(&mut runtime, &scene, &[]);
    let demands = [TerrainFocus {
        load_radius_m: 1000.0,
        unload_radius_m: 1000.0,
        ..focus(128.0, 64.0)
    }];
    runtime.update(&scene, &demands).unwrap();
    assert!(
        Arc::ptr_eq(&runtime.ready_cut().unwrap(), &coarse),
        "the verified old cover remains visible while the new cut is built"
    );
    let fine = settle(&mut runtime, &scene, &demands);
    assert_eq!(fine.patches.len(), 32);
    assert!(fine.patches.iter().all(|patch| patch.coord.lod == 0));
    assert!((inspect_edges(&fine, "position") - 256.0 * 128.0).abs() < 1e-5);
    assert!(coarse.is_current(&scene, &assets));
    runtime.update(&scene, &[]).unwrap();
    assert!(Arc::ptr_eq(&runtime.ready_cut().unwrap(), &fine));
    let coarsened = settle(&mut runtime, &scene, &[]);
    assert!(coarsened.patches.len() < fine.patches.len());
    assert!(fine.is_current(&scene, &assets));
    for cut in [&fine, &coarsened] {
        assert!(!cut.morph_compatible);
        assert!(cut.settle_to.is_none());
        assert!(cut.transition_from.is_none());
        assert!(cut.patches.iter().all(|patch| {
            patch.morph_duration_s == 0.0
                && patch
                    .geometry
                    .get_attribute("terrain_morph_position")
                    .is_none()
                && patch
                    .geometry
                    .get_attribute("terrain_morph_normal")
                    .is_none()
        }));
    }
    assert!(runtime.stats().cpu_high_water_bytes <= config.max_cpu_bytes as u64);
    assert!(runtime.stats().last_error.is_none());
}

#[test]
fn center_refinement_degrades_within_geometry_and_live_cut_cpu_budgets() {
    let mut input = fixture_input(false);
    input.tile_origin = [0, 0];
    input.tile_count = [8, 8];
    input.weight_cells = 32;
    let width = input.tile_cells as usize * 8;
    input.heights_m = (0..=width)
        .flat_map(|z| (0..=width).map(move |x| (x as f64 * 0.17).sin() + (z as f64 * 0.23).cos()))
        .collect();
    input.coverage = vec![0; width * width];
    input.weights.clear();
    let fixture = Fixture::from_input(input);
    for (max_geometry_bytes, max_cpu_bytes) in [
        (2 * 1024 * 1024, 16 * 1024 * 1024),
        (16 * 1024 * 1024, 5 * 1024 * 1024),
    ] {
        let (assets, scene, owner) = fixture.setup();
        let config = TerrainRuntimeConfig {
            max_geometry_bytes,
            max_cpu_bytes,
            morph_duration_s: 0.0,
            ..TerrainRuntimeConfig::default()
        };
        let mut runtime = TerrainRuntime::new(&assets, owner, config.clone());
        let coarse = settle(&mut runtime, &scene, &[]);
        assert_eq!(
            coarse.patches.len(),
            4,
            "the center spans four overview pages"
        );
        let demand = [TerrainFocus {
            load_radius_m: 512.0,
            unload_radius_m: 512.0,
            ..focus(width as f64 / 2.0, width as f64 / 2.0)
        }];
        runtime.update(&scene, &demand).unwrap();
        assert!(Arc::ptr_eq(&runtime.ready_cut().unwrap(), &coarse));
        let fine = settle(&mut runtime, &scene, &demand);
        assert!(fine.patches.len() > coarse.patches.len());
        assert!(fine.patches.len() < 64);
        assert!(runtime.stats().budget_limited_refinements > 0);
        assert!(fine.geometry_bytes <= max_geometry_bytes);
        assert_complete_balanced_cover(&fine);
        assert!((inspect_edges(&fine, "position") - (width * width) as f64).abs() < 1e-5);
        assert!(coarse.is_current(&scene, &assets));
        // Keep both snapshots pinned while moving: admission must subtract
        // their live storage before preparing a new complete cover.
        let moved = [focus(8.0, 8.0)];
        runtime.update(&scene, &moved).unwrap();
        assert!(Arc::ptr_eq(&runtime.ready_cut().unwrap(), &fine));
        let moved = settle(&mut runtime, &scene, &moved);
        assert_complete_balanced_cover(&moved);
        assert!((inspect_edges(&moved, "position") - (width * width) as f64).abs() < 1e-5);
        assert!(runtime.stats().cpu_high_water_bytes <= max_cpu_bytes as u64);
        assert!(runtime.stats().last_error.is_none());
    }
}

fn assert_complete_balanced_cover(cut: &PreparedTerrainCut) {
    let bounds = cut.root.base_tile_bounds;
    for z in bounds.min_z..bounds.max_z_exclusive {
        for x in bounds.min_x..bounds.max_x_exclusive {
            assert_eq!(
                cut.patches
                    .iter()
                    .filter(|patch| {
                        let scale = 1i64 << patch.coord.lod;
                        x.div_euclid(scale) == patch.coord.x && z.div_euclid(scale) == patch.coord.z
                    })
                    .count(),
                1,
                "every base tile has exactly one owner"
            );
        }
    }
    for a in &cut.patches {
        let sa = 1i64 << a.coord.lod;
        let (ax, az) = (a.coord.x * sa, a.coord.z * sa);
        assert!(ax >= bounds.min_x && az >= bounds.min_z);
        assert!(ax + sa <= bounds.max_x_exclusive && az + sa <= bounds.max_z_exclusive);
        for b in &cut.patches {
            let sb = 1i64 << b.coord.lod;
            let (bx, bz) = (b.coord.x * sb, b.coord.z * sb);
            let adjacent = ((ax + sa == bx || bx + sb == ax) && az < bz + sb && bz < az + sa)
                || ((az + sa == bz || bz + sb == az) && ax < bx + sb && bx < ax + sa);
            if adjacent {
                assert!(a.coord.lod.abs_diff(b.coord.lod) <= 1);
            }
        }
    }
}

#[test]
fn mandatory_hole_coverage_is_not_coarsened_to_satisfy_a_geometry_budget() {
    let fixture = Fixture::new(true, false);
    let (assets, scene, owner) = fixture.setup();
    let config = TerrainRuntimeConfig {
        morph_duration_s: 0.0,
        max_retries: 0,
        ..TerrainRuntimeConfig::default()
    };
    let mut runtime = TerrainRuntime::new(&assets, owner, config.clone());
    let verified = settle(&mut runtime, &scene, &[]);
    assert!(verified.patches.len() > 4);
    assert_complete_balanced_cover(&verified);
    assert!(verified.patches.iter().all(|patch| {
        !patch
            .page
            .coverage
            .cells
            .contains(&myth_terrain::Coverage::Mixed)
    }));
    // This hole touches a page edge: its open triangle boundary is required,
    // so the closed-surface seam helper would incorrectly reject it.
    let rendered_area = |cut: &PreparedTerrainCut| -> f64 {
        cut.patches
            .iter()
            .map(|patch| {
                let positions = attr3(patch, "position");
                indices(patch)
                    .chunks_exact(3)
                    .map(|triangle| {
                        let [a, b, c] = std::array::from_fn::<_, 3, _>(|i| positions[triangle[i]]);
                        let world = [a, b, c].map(|vertex| {
                            [
                                patch.base_cells[0] as f64 + f64::from(vertex[0]),
                                patch.base_cells[1] as f64 + f64::from(vertex[2]),
                            ]
                        });
                        let sides: [f64; 3] = std::array::from_fn(|i| {
                            let start = world[i];
                            let end = world[(i + 1) % 3];
                            (end[0] - start[0]) * (17.5 - start[1])
                                - (end[1] - start[1]) * (31.5 - start[0])
                        });
                        assert!(
                            !(sides.iter().all(|&side| side >= 0.0)
                                || sides.iter().all(|&side| side <= 0.0)),
                            "no emitted triangle may cover the authored hole center"
                        );
                        let signed = f64::from(b[2] - a[2]) * f64::from(c[0] - a[0])
                            - f64::from(b[0] - a[0]) * f64::from(c[2] - a[2]);
                        assert!(signed > 0.0);
                        signed * 0.5
                    })
                    .sum::<f64>()
            })
            .sum()
    };
    assert!((rendered_area(&verified) - (256.0 * 128.0 - 1.0)).abs() < 1e-5);
    // Four ordinary coarse pages fit, but cannot describe this one-cell hole.
    runtime.set_config(TerrainRuntimeConfig {
        max_geometry_bytes: 256 * 1024,
        ..config
    });
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        if let Err(error) = runtime.update(&scene, &[]) {
            assert!(error.to_string().contains("mandatory coverage"));
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(Arc::ptr_eq(&runtime.ready_cut().unwrap(), &verified));
    assert!(verified.is_current(&scene, &assets));
    assert!(!runtime.is_settled());
    assert!((rendered_area(&verified) - (256.0 * 128.0 - 1.0)).abs() < 1e-5);
}

#[test]
fn published_owner_keeps_its_placement_and_rejects_a_reloaded_source() {
    let fixture = Fixture::new(false, true);
    let (assets, mut scene, owner) = fixture.setup();
    let published = {
        let frame = scene.publish_frame();
        TerrainOwnerInput::capture(frame.scene(), owner, &assets).unwrap()
    };
    let origin = scene.world_origin();
    scene
        .rebase_world([origin.base_cells[0] + 64, origin.base_cells[1] - 32], 0.0)
        .unwrap();

    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    let deadline = Instant::now() + Duration::from_secs(30);
    let cut = loop {
        runtime.update_published(&published, &[]).unwrap();
        if let Some(cut) = runtime.ready_cut() {
            break cut;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    };
    assert_eq!(cut.frame.origin_base_cells, origin.base_cells);
    assert!(cut.matches_input(&published, &assets));
    assert!(!cut.is_current(&scene, &assets));

    // Rebase republishes the active geometry immediately. Subsequent updates
    // can complete another worker cut for the new publication.
    runtime.update(&scene, &[]).unwrap();
    let next = runtime.ready_cut().unwrap();
    assert_eq!(next.generation, cut.generation);
    assert_eq!(
        next.frame.origin_base_cells,
        scene.world_origin().base_cells
    );
    assert!(Arc::ptr_eq(
        &cut.patches[0].geometry,
        &next.patches[0].geometry
    ));

    // Same handle, URI, and revision text; the asset allocation is new.
    let handle = published.instance.asset;
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(assets.reload_terrain_async(handle, fixture.0.join("world.myth-terrain")))
        .unwrap();
    assert!(!cut.matches_input(&published, &assets));
    assert!(runtime.update_published(&published, &[]).is_err());
    assert!(runtime.ready_cut().is_none());
    let reloaded = settle(&mut runtime, &scene, &[]);
    assert_ne!(cut.asset_identity, reloaded.asset_identity);
    assert!(reloaded.is_current(&scene, &assets));
}

#[test]
fn source_lookup_retires_unrelated_sources_removed_from_asset_storage() {
    let fixture = Fixture::new(false, false);
    let (assets, scene, owner) = fixture.setup();
    let kept = scene.terrain_instance(owner).unwrap().asset;
    let removed = assets
        .load_terrain(fixture.0.join("world.myth-terrain"))
        .unwrap();
    let orphan = Arc::downgrade(&assets.terrain_source(removed).unwrap());
    assets.terrains.remove(removed);
    assert!(assets.terrain_source(kept).is_some());
    assert!(orphan.upgrade().is_none());
}

#[test]
fn rebase_reuses_ready_geometry_while_budget_failure_preserves_verified_cover() {
    let fixture = Fixture::new(false, true);
    let (assets, mut scene, owner) = fixture.setup();
    let config = TerrainRuntimeConfig {
        max_retries: 1,
        retry_backoff_frames: 1,
        ..TerrainRuntimeConfig::default()
    };
    let mut runtime = TerrainRuntime::new(&assets, owner, config.clone());
    let coarse = settle(&mut runtime, &scene, &[]);
    let origin = scene.world_origin();
    let requests = runtime.stats().io.requests;
    scene
        .rebase_world([origin.base_cells[0] + 64, origin.base_cells[1] - 32], 0.0)
        .unwrap();
    runtime.update(&scene, &[]).unwrap();
    let rebased = runtime.ready_cut().unwrap();
    assert!(rebased.is_current(&scene, &assets));
    assert_eq!(coarse.generation, rebased.generation);
    assert_eq!(requests, runtime.stats().io.requests);
    for (old, new) in coarse.patches.iter().zip(&rebased.patches) {
        assert!(Arc::ptr_eq(&old.geometry, &new.geometry));
        assert_eq!(new.offset_m[0], old.offset_m[0] - 64.0);
        assert_eq!(new.offset_m[2], old.offset_m[2] + 32.0);
    }
    drop(coarse);
    drop(rebased);
    let current = settle(&mut runtime, &scene, &[]);
    let generation = current.generation;
    drop(current);
    runtime.set_config(TerrainRuntimeConfig {
        max_pages: 1,
        ..config.clone()
    });
    let demands = [focus(-48.0, 48.0)];
    let deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let _ = runtime.update(&scene, &demands);
        if runtime.stats().retry_count > 1 {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(runtime.ready_cut().unwrap().generation, generation);
    assert!(runtime.ready_cut().unwrap().is_current(&scene, &assets));
    let requests = runtime.stats().io.requests;
    for _ in 0..30 {
        runtime.update(&scene, &demands).unwrap();
    }
    assert_eq!(requests, runtime.stats().io.requests);
    runtime.set_config(config);
    let recovered = settle(&mut runtime, &scene, &demands);
    assert!(recovered.patches.len() > 3);
}

#[test]
fn independently_refined_weights_read_no_height_and_obey_material_page_budget() {
    let fixture = Fixture::new(false, false);
    let (assets, scene, owner) = fixture.setup();
    let mut config = TerrainRuntimeConfig::default();
    let mut runtime = TerrainRuntime::new(&assets, owner, config.clone());
    let coarse = settle(&mut runtime, &scene, &[]);
    let geometry_coords: Vec<_> = coarse.patches.iter().map(|patch| patch.coord).collect();
    let reads = runtime.stats().io.recent_reads.len();
    drop(coarse);
    config.material_lod_bias = 1;
    runtime.set_config(config.clone());
    let detailed = settle(&mut runtime, &scene, &[]);
    assert_eq!(
        geometry_coords,
        detailed
            .patches
            .iter()
            .map(|patch| patch.coord)
            .collect::<Vec<_>>()
    );
    assert!(detailed.patches.iter().all(|patch| patch.coord.lod == 2));
    assert!(
        detailed
            .surface_pages
            .iter()
            .all(|page| page.coord.lod == 1)
    );
    assert_eq!(detailed.surface_pages.len(), geometry_coords.len() * 4);
    let stats = runtime.stats();
    let extra = &stats.io.recent_reads[reads..];
    assert_eq!(
        extra
            .iter()
            .filter(|read| read.purpose == "material-WGHT")
            .count(),
        detailed.surface_pages.len()
    );
    assert!(
        extra
            .iter()
            .all(|read| read.purpose == "index" || read.purpose == "material-WGHT")
    );
    let generation = detailed.generation;
    config.max_material_pages = 1;
    config.max_retries = 0;
    runtime.set_config(config);
    let deadline = Instant::now() + Duration::from_secs(10);
    while runtime.stats().last_error.is_none() {
        let _ = runtime.update(&scene, &[]);
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    assert_eq!(runtime.ready_cut().unwrap().generation, generation);
    assert!(
        runtime
            .stats()
            .last_error
            .unwrap()
            .contains("material pages")
    );
}

#[test]
fn publication_gate_holds_ready_surface_until_renderer_finishes_morph() {
    let fixture = Fixture::new(false, false);
    let (assets, mut scene, owner) = fixture.setup();
    let mut runtime = TerrainRuntime::new(&assets, owner, TerrainRuntimeConfig::default());
    runtime.set_publication_gate(true);
    let deadline = Instant::now() + Duration::from_secs(15);
    while runtime.ready_cut().is_none() {
        runtime.update(&scene, &[focus(16.0, 16.0)]).unwrap();
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
    let ready = runtime.ready_cut().unwrap();
    let reads = runtime.stats().io.requests;
    for _ in 0..40 {
        runtime.update(&scene, &[focus(240.0, 112.0)]).unwrap();
    }
    assert_eq!(reads, runtime.stats().io.requests);
    assert!(!runtime.has_pending_work());
    assert!(!runtime.acknowledge_cut(ready.generation + 1));
    scene.rebase_world([64, 0], 0.0).unwrap();
    runtime.update(&scene, &[focus(176.0, 112.0)]).unwrap();
    let rebased = runtime.ready_cut().unwrap();
    assert_eq!(rebased.generation, ready.generation);
    assert!(Arc::ptr_eq(
        &rebased.patches[0].geometry,
        &ready.patches[0].geometry
    ));
    assert!(rebased.is_current(&scene, &assets));
    assert_eq!(reads, runtime.stats().io.requests);
    assert!(runtime.acknowledge_cut(ready.generation));
    runtime.update(&scene, &[focus(176.0, 112.0)]).unwrap();
    assert!(runtime.has_pending_work());
    runtime.cancel_updates();
    let deadline = Instant::now() + Duration::from_secs(15);
    while !runtime.poll_cancelled() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(2));
    }
}

#[cfg(feature = "http")]
mod http_faults {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Write},
        net::{TcpListener, TcpStream},
        sync::{
            Mutex,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        },
    };

    #[derive(Default)]
    struct Gate {
        entered: AtomicBool,
        release: AtomicBool,
    }
    #[derive(Default)]
    struct RateProbe {
        chunks: AtomicUsize,
        bytes: AtomicUsize,
        elapsed_ms: AtomicUsize,
    }
    enum Fault {
        Normal,
        Slow(Arc<Gate>),
        RateLimited {
            chunk_bytes: usize,
            pause: Duration,
            probe: Arc<RateProbe>,
        },
        Corrupt(usize),
        Disconnect(usize),
    }
    struct ServerState {
        fault: Mutex<Fault>,
        active: AtomicUsize,
        peak: AtomicUsize,
        requests: AtomicUsize,
        whole_container: AtomicUsize,
        stop: AtomicBool,
    }
    struct Server {
        url: String,
        state: Arc<ServerState>,
        thread: Option<std::thread::JoinHandle<()>>,
    }
    impl Server {
        fn new(directory: PathBuf) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.set_nonblocking(true).unwrap();
            let address = listener.local_addr().unwrap();
            let state = Arc::new(ServerState {
                fault: Mutex::new(Fault::Normal),
                active: AtomicUsize::new(0),
                peak: AtomicUsize::new(0),
                requests: AtomicUsize::new(0),
                whole_container: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
            });
            let control = state.clone();
            let thread = std::thread::spawn(move || {
                let mut workers = Vec::new();
                while !control.stop.load(Ordering::Acquire) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let state = control.clone();
                            let directory = directory.clone();
                            workers.push(std::thread::spawn(move || {
                                serve(stream, &directory, &state)
                            }));
                        }
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(Duration::from_millis(1))
                        }
                        Err(error) => panic!("HTTP fixture accept: {error}"),
                    }
                }
                for worker in workers {
                    worker.join().unwrap();
                }
            });
            Self {
                url: format!("http://{address}/world.myth-terrain"),
                state,
                thread: Some(thread),
            }
        }
        fn fault(&self, fault: Fault) {
            *self.state.fault.lock().unwrap() = fault;
        }
    }
    impl Drop for Server {
        fn drop(&mut self) {
            self.state.stop.store(true, Ordering::Release);
            if let Some(thread) = self.thread.take() {
                thread.join().unwrap();
            }
        }
    }
    struct Active<'a>(&'a ServerState);
    impl Drop for Active<'_> {
        fn drop(&mut self) {
            self.0.active.fetch_sub(1, Ordering::AcqRel);
        }
    }
    fn serve(mut stream: TcpStream, directory: &std::path::Path, state: &ServerState) {
        // Windows accepted sockets inherit the listener's nonblocking mode.
        // Each worker uses bounded blocking reads for a complete HTTP header.
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        stream
            .set_write_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        let mut input = BufReader::new(&stream);
        let mut request = String::new();
        if input.read_line(&mut request).is_err() {
            return;
        }
        let path = request
            .split_whitespace()
            .nth(1)
            .unwrap_or("/")
            .trim_start_matches('/');
        assert!(!path.contains(".."));
        let mut range = None;
        loop {
            let mut line = String::new();
            if input.read_line(&mut line).is_err() {
                return;
            }
            if line == "\r\n" || line.is_empty() {
                break;
            }
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                let (start, end) = value.trim().split_once('-').unwrap();
                range = Some((
                    start.parse::<usize>().unwrap(),
                    end.parse::<usize>().unwrap(),
                ));
            }
        }
        drop(input);
        let bytes = std::fs::read(directory.join(path)).unwrap();
        let total = bytes.len();
        let (start, end) = range.unwrap_or((0, total - 1));
        assert!(start <= end && end < total);
        let container = path.contains("terrain-objects/");
        let _active = if container {
            let active = state.active.fetch_add(1, Ordering::AcqRel) + 1;
            state.peak.fetch_max(active, Ordering::AcqRel);
            state.requests.fetch_add(1, Ordering::AcqRel);
            if range.is_none() || end + 1 - start == total {
                state.whole_container.fetch_add(1, Ordering::AcqRel);
            }
            Some(Active(state))
        } else {
            None
        };
        let selected = if container && start > 0 {
            let mut fault = state.fault.lock().unwrap();
            match &mut *fault {
                Fault::RateLimited {
                    chunk_bytes,
                    pause,
                    probe,
                } => {
                    let result = Fault::RateLimited {
                        chunk_bytes: *chunk_bytes,
                        pause: *pause,
                        probe: probe.clone(),
                    };
                    *fault = Fault::Normal;
                    result
                }
                Fault::Slow(gate) => {
                    let result = Fault::Slow(gate.clone());
                    *fault = Fault::Normal;
                    result
                }
                Fault::Corrupt(count) if *count > 0 => {
                    *count -= 1;
                    Fault::Corrupt(1)
                }
                Fault::Disconnect(count) if *count > 0 => {
                    *count -= 1;
                    Fault::Disconnect(1)
                }
                _ => Fault::Normal,
            }
        } else {
            Fault::Normal
        };
        let mut body = bytes[start..=end].to_vec();
        let status = if range.is_some() {
            "206 Partial Content"
        } else {
            "200 OK"
        };
        let headers = format!(
            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nContent-Range: bytes {start}-{end}/{total}\r\nAccept-Ranges: bytes\r\nConnection: close\r\n\r\n",
            body.len()
        );
        if let Err(error) = stream.write_all(headers.as_bytes()) {
            eprintln!("HTTP fixture header write failed: {error}");
            return;
        }
        match selected {
            Fault::RateLimited {
                chunk_bytes,
                pause,
                probe,
            } => {
                let started = Instant::now();
                for (i, chunk) in body.chunks(chunk_bytes).enumerate() {
                    if i != 0 {
                        std::thread::sleep(pause);
                    }
                    stream.write_all(chunk).unwrap();
                    stream.flush().unwrap();
                    probe.bytes.fetch_add(chunk.len(), Ordering::AcqRel);
                    probe.chunks.fetch_add(1, Ordering::AcqRel);
                }
                probe
                    .elapsed_ms
                    .store(started.elapsed().as_millis() as usize, Ordering::Release);
            }
            Fault::Slow(gate) => {
                let split = body.len().min(8);
                let _ = stream.write_all(&body[..split]);
                let _ = stream.flush();
                gate.entered.store(true, Ordering::Release);
                while !gate.release.load(Ordering::Acquire) && !state.stop.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(2));
                }
                let _ = stream.write_all(&body[split..]);
            }
            Fault::Corrupt(_) => {
                body[0] ^= 0xff;
                let _ = stream.write_all(&body);
            }
            Fault::Disconnect(_) => {
                let _ = stream.write_all(&body[..body.len() / 2]);
            }
            _ => {
                if let Err(error) = stream.write_all(&body) {
                    eprintln!("HTTP fixture body write failed: {error}");
                }
            }
        }
        let _ = stream.flush();
        let _ = stream.shutdown(std::net::Shutdown::Write);
    }
    fn wait_gate(
        runtime: &mut TerrainRuntime,
        scene: &Scene,
        focuses: &[TerrainFocus],
        gate: &Gate,
    ) {
        let deadline = Instant::now() + Duration::from_secs(15);
        while !gate.entered.load(Ordering::Acquire) {
            let _ = runtime.update(scene, focuses);
            assert!(
                Instant::now() < deadline,
                "slow Range never started: {:?}",
                runtime.stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // Let the client consume the first eight bytes and block on the
        // unfinished body before cancellation; this exercises a late result.
        std::thread::sleep(Duration::from_millis(20));
    }
    fn wait_failed(runtime: &mut TerrainRuntime, scene: &Scene, focuses: &[TerrainFocus]) {
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            let _ = runtime.update(scene, focuses);
            if runtime.stats().retry_count >= 2 {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "fault did not finish: {:?}",
                runtime.stats()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    #[test]
    fn slow_range_cancel_corrupt_disconnect_and_reload_keep_epoch_and_budgets() {
        let fixture = Fixture::new(false, false);
        let server = Server::new(fixture.0.clone());
        let assets = AssetServer::new();
        let handle = assets.load_terrain(server.url.as_str()).unwrap();
        let mut scene = Scene::new();
        let owner = scene.add_terrain_instance("HTTP terrain", TerrainInstance::new(handle));
        let mut runtime = TerrainRuntime::new(
            &assets,
            owner,
            TerrainRuntimeConfig {
                max_retries: 1,
                retry_backoff_frames: 1,
                ..TerrainRuntimeConfig::default()
            },
        );
        eprintln!("HTTP fault validation: bootstrap");
        let rate = Arc::new(RateProbe::default());
        let rate_pause = Duration::from_millis(10);
        server.fault(Fault::RateLimited {
            chunk_bytes: 64,
            pause: rate_pause,
            probe: rate.clone(),
        });
        let rate_started = Instant::now();
        let coarse = settle(&mut runtime, &scene, &[]);
        let rate_elapsed = rate_started.elapsed();
        let chunks = rate.chunks.load(Ordering::Acquire);
        assert!(chunks >= 4, "fixture must stream multiple paced chunks");
        let minimum_ms = (chunks - 1) * rate_pause.as_millis() as usize;
        assert!(rate.elapsed_ms.load(Ordering::Acquire) >= minimum_ms);
        assert!(
            rate_elapsed >= Duration::from_millis(minimum_ms as u64),
            "client completed before the rate-limited body could arrive"
        );
        eprintln!(
            "HTTP bandwidth validation: chunk_bytes=64 pause_ms=10 chunks={chunks} body_bytes={} body_ms={} client_ms={}",
            rate.bytes.load(Ordering::Acquire),
            rate.elapsed_ms.load(Ordering::Acquire),
            rate_elapsed.as_millis()
        );
        let generation = coarse.generation;
        drop(coarse);
        let left = [focus(16.0, 16.0)];
        let right = [focus(240.0, 112.0)];
        let gate = Arc::new(Gate::default());
        server.fault(Fault::Slow(gate.clone()));
        wait_gate(&mut runtime, &scene, &left, &gate);
        let started = server.state.requests.load(Ordering::Acquire);
        for _ in 0..25 {
            runtime.update(&scene, &right).unwrap();
            assert_eq!(runtime.ready_cut().unwrap().generation, generation);
        }
        assert_eq!(
            server.state.requests.load(Ordering::Acquire),
            started,
            "cancelled task must drain before another transport starts"
        );
        assert_eq!(server.state.active.load(Ordering::Acquire), 1);
        gate.release.store(true, Ordering::Release);
        eprintln!("HTTP fault validation: cancelled body released; converge on right demand");
        let right_cut = settle(&mut runtime, &scene, &right);
        assert!(runtime.stats().cancelled_requests >= 1 && runtime.stats().stale_results >= 1);
        let generation = right_cut.generation;
        drop(right_cut);
        server.fault(Fault::Corrupt(2));
        eprintln!("HTTP fault validation: corrupt Range retries");
        wait_failed(&mut runtime, &scene, &left);
        assert_eq!(runtime.ready_cut().unwrap().generation, generation);
        let requests = server.state.requests.load(Ordering::Acquire);
        for _ in 0..25 {
            runtime.update(&scene, &left).unwrap();
        }
        assert_eq!(
            server.state.requests.load(Ordering::Acquire),
            requests,
            "retry must stop at its configured bound"
        );
        server.fault(Fault::Disconnect(2));
        eprintln!("HTTP fault validation: disconnected Range retries");
        runtime.retry();
        wait_failed(&mut runtime, &scene, &left);
        assert_eq!(runtime.ready_cut().unwrap().generation, generation);
        server.fault(Fault::Normal);
        runtime.retry();
        eprintln!("HTTP fault validation: recover after transport failures");
        let old = settle(&mut runtime, &scene, &left);
        let identity = old.asset_identity;
        let old_revision = old.revision_id.clone();
        let old_height = grid_vertex_height(&old, [240, 112]);
        let stale_before_reload = runtime.stats().stale_results;
        let gate = Arc::new(Gate::default());
        server.fault(Fault::Slow(gate.clone()));
        wait_gate(&mut runtime, &scene, &right, &gate);
        // The parked response already owns bytes from the old immutable
        // container. Publish a genuinely changed root at the same URL while
        // those bytes are still in flight.
        fixture.publish_height_offset(24.0);
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(assets.reload_terrain_async(handle, server.url.as_str()))
            .unwrap();
        let new_root = assets.terrains.get(handle).unwrap().root.clone();
        assert_ne!(new_root.revision_id, old_revision);
        assert_eq!(new_root.dataset_id, old.root.dataset_id);
        assert_eq!(new_root.grid_id, old.root.grid_id);
        assert!(!old.is_current(&scene, &assets));
        runtime.update(&scene, &right).unwrap();
        assert!(runtime.ready_cut().is_none());
        drop(old);
        gate.release.store(true, Ordering::Release);
        eprintln!("HTTP fault validation: reload while cancelled body drains");
        let deadline = Instant::now() + Duration::from_secs(30);
        let current = loop {
            runtime.update(&scene, &right).unwrap();
            if let Some(cut) = runtime.ready_cut() {
                assert_eq!(
                    cut.revision_id, new_root.revision_id,
                    "a late old-revision cut must never become ready"
                );
                assert!(
                    (grid_vertex_height(&cut, [240, 112]) - old_height - 24.0).abs() < 0.02,
                    "every published replacement, including bootstrap, must contain the new height"
                );
                if cut.settle_to.is_some() {
                    runtime.complete_transition(cut.generation);
                }
                if runtime.is_settled() {
                    break runtime.ready_cut().unwrap();
                }
            }
            assert!(Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(2));
        };
        assert_ne!(current.asset_identity, identity);
        assert!(current.is_current(&scene, &assets));
        assert!(runtime.stats().stale_results > stale_before_reload);
        eprintln!(
            "HTTP revision validation: old={old_revision} new={} old_height={old_height} new_height={}",
            current.revision_id,
            grid_vertex_height(&current, [240, 112])
        );
        assert_eq!(server.state.whole_container.load(Ordering::Acquire), 0);
        assert_eq!(
            server.state.peak.load(Ordering::Acquire),
            1,
            "one runtime must not overlap container requests"
        );
        let stats = runtime.stats();
        eprintln!(
            "HTTP fault validation: container_requests={} peak_inflight={} cancelled={} stale={} cpu_high={} inflight_high={} index_high={}",
            server.state.requests.load(Ordering::Acquire),
            server.state.peak.load(Ordering::Acquire),
            stats.cancelled_requests,
            stats.stale_results,
            stats.cpu_high_water_bytes,
            stats.inflight_high_water_bytes,
            stats.index_high_water_bytes,
        );
        assert!(stats.inflight_high_water_bytes <= 8 * 1024 * 1024);
        assert!(stats.cpu_high_water_bytes <= 256 * 1024 * 1024);
        assert!(stats.index_high_water_bytes <= 16 * 1024 * 1024);
    }
}
