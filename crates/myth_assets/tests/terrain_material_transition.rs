#![cfg(all(feature = "terrain", not(target_arch = "wasm32")))]

use myth_assets::{
    AssetServer,
    terrain::{
        PreparedTerrainCut, PreparedTerrainPatch, TerrainFocus, TerrainRuntime,
        TerrainRuntimeConfig, prepare_terrain_cut_material,
    },
};
use myth_resources::{Material, PhysicalMaterial};
use myth_scene::{Scene, TerrainInstance, WorldOrigin};
use myth_terrain::{
    Layer, PageCoord, TERRAIN_MAX_WEIGHT_SOURCES, TerrainMaterialProfile, TerrainWeightSource,
    cook::{CookRecipe, PublishFault, cook, fixture_input, import_samples, publish},
    prepare_weight_atlas,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "myth-terrain-material-transition-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let mut input = fixture_input(false);
        input.tile_origin = [-4, -4];
        input.tile_count = [8, 8];
        input.weight_cells = 64;
        input.layers = [(41, "grass"), (7, "sand"), (99, "stone"), (13, "path")]
            .into_iter()
            .map(|(id, name)| Layer {
                id,
                name: name.into(),
                material_slot: name.into(),
                uv_period_m: [4.0, 4.0],
            })
            .collect();
        input.heights_m = (0..257)
            .flat_map(|z| {
                (0..257).map(move |x| {
                    let (x, z) = (x as f64, z as f64);
                    4.0 + 3.0 * (x * 0.037).sin() * (z * 0.031).cos() + 0.012 * x + 0.006 * z
                })
            })
            .collect();
        input.coverage = (0..256)
            .flat_map(|z| {
                (0..256).map(move |x| u8::from((92..100).contains(&x) && (92..100).contains(&z)))
            })
            .collect();
        let side = 513usize;
        input.weights = vec![0; side * side * 4];
        for z in 0..side {
            for x in 0..side {
                // Independent half-metre material detail remains present in
                // every LOD field; this is not a one-layer admission fixture.
                let grass = if (x / 3 + z / 5) % 2 == 0 { 120 } else { 30 };
                let sand = if x % 7 < 3 { 60 } else { 20 };
                let stone = 25;
                for (layer, value) in [grass, sand, stone, 255 - grass - sand - stone]
                    .into_iter()
                    .enumerate()
                {
                    input.weights[layer * side * side + z * side + x] = value;
                }
            }
        }
        let mut source = import_samples(&input).unwrap();
        publish(
            &mut source,
            &dir.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(
            &source,
            &CookRecipe {
                max_lod: 3,
                ..Default::default()
            },
        )
        .unwrap();
        publish(
            &mut cooked,
            &dir.join("world.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        Self(dir)
    }
    fn setup(&self) -> (AssetServer, Scene, myth_core::NodeHandle) {
        let assets = AssetServer::new();
        let handle = assets
            .load_terrain(self.0.join("world.myth-terrain"))
            .unwrap();
        let root = assets.terrains.get(handle).unwrap().root.clone();
        let mut instance = TerrainInstance::new(handle);
        for (i, layer) in root.layers.iter().enumerate() {
            let color = glam::Vec4::new(0.15 + i as f32 * 0.15, 0.3, 0.5, 1.0);
            let material = assets
                .materials
                .add(Material::from(PhysicalMaterial::new(color)));
            instance
                .material_bindings
                .insert(layer.material_slot.clone(), material);
        }
        let mut scene = Scene::new();
        scene
            .set_initial_world_origin(WorldOrigin {
                base_cells: [-128, -128],
                cell_size_m: root.grid.cell_size_m,
                ..Default::default()
            })
            .unwrap();
        let owner = scene.add_terrain_instance("Moving material demand", instance);
        (assets, scene, owner)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn focus(position_m: [f64; 3], radius: f64, error: f64) -> TerrainFocus {
    TerrainFocus {
        position_m,
        pixel_scale: 600.0 / (2.0 * 25f64.to_radians().tan()),
        load_radius_m: radius,
        unload_radius_m: radius + 8.0,
        max_error_pixels: error,
        ..Default::default()
    }
}
fn vec3_attribute(patch: &PreparedTerrainPatch, name: &str) -> Vec<[f32; 3]> {
    patch
        .geometry
        .get_attribute(name)
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .chunks_exact(12)
        .map(|v| {
            std::array::from_fn(|i| f32::from_ne_bytes(v[i * 4..i * 4 + 4].try_into().unwrap()))
        })
        .collect()
}
fn indices(patch: &PreparedTerrainPatch) -> Vec<usize> {
    patch
        .geometry
        .index_attribute()
        .unwrap()
        .data
        .as_ref()
        .unwrap()
        .chunks_exact(4)
        .map(|v| u32::from_ne_bytes(v.try_into().unwrap()) as usize)
        .collect()
}

/// Inspect the actual emitted triangle boundary graph, including old and new
/// morph endpoints. Coincident endpoint heights alone do not exclude T edges.
fn check_surface(cut: &PreparedTerrainCut, attribute: &str) {
    let mut area = 0.0;
    let mut edges = BTreeMap::<[[i64; 2]; 2], Vec<([f64; 2], [[f32; 3]; 2])>>::new();
    for patch in &cut.patches {
        let vertices = vec3_attribute(patch, attribute);
        let normals = vec3_attribute(
            patch,
            if attribute == "position" {
                "normal"
            } else {
                "terrain_morph_normal"
            },
        );
        let span = i64::from(cut.root.grid.tile_cells) << patch.coord.lod;
        for tri in indices(patch).chunks_exact(3) {
            let p = tri.iter().map(|&i| vertices[i]).collect::<Vec<_>>();
            let signed = f64::from(
                (p[1][2] - p[0][2]) * (p[2][0] - p[0][0])
                    - (p[1][0] - p[0][0]) * (p[2][2] - p[0][2]),
            );
            assert!(signed > 0.0, "transition inverted/degenerate triangle");
            area += signed * 0.5;
            let cx =
                patch.base_cells[0] as f64 + p.iter().map(|p| f64::from(p[0])).sum::<f64>() / 3.0;
            let cz =
                patch.base_cells[1] as f64 + p.iter().map(|p| f64::from(p[2])).sum::<f64>() / 3.0;
            assert!(
                !((-36.0..-28.0).contains(&cx) && (-36.0..-28.0).contains(&cz)),
                "transition filled the real hole"
            );
            for j in 0..3 {
                let endpoints = [p[j], p[(j + 1) % 3]];
                let boundary = (endpoints[0][0] == endpoints[1][0]
                    && (endpoints[0][0] == 0.0 || f64::from(endpoints[0][0]) == span as f64))
                    || (endpoints[0][2] == endpoints[1][2]
                        && (endpoints[0][2] == 0.0 || f64::from(endpoints[0][2]) == span as f64));
                if !boundary {
                    continue;
                }
                let mut key = endpoints.map(|p| {
                    [
                        patch.base_cells[0] + p[0].round() as i64,
                        patch.base_cells[1] + p[2].round() as i64,
                    ]
                });
                let mut heights = endpoints.map(|p| patch.base_height_m + f64::from(p[1]));
                let mut edge_normals = [normals[tri[j]], normals[tri[(j + 1) % 3]]];
                if key[0] > key[1] {
                    key.swap(0, 1);
                    heights.swap(0, 1);
                    edge_normals.swap(0, 1);
                }
                edges.entry(key).or_default().push((heights, edge_normals));
            }
        }
    }
    assert!(
        (area - (256.0 * 256.0 - 8.0 * 8.0)).abs() < 1e-4,
        "transition lost or duplicated projected surface area: {area}"
    );
    for (edge, values) in edges {
        let exterior = (edge[0][0] == edge[1][0] && [-128, 128].contains(&edge[0][0]))
            || (edge[0][1] == edge[1][1] && [-128, 128].contains(&edge[0][1]));
        if exterior {
            assert_eq!(values.len(), 1);
        } else {
            assert_eq!(values.len(), 2, "unpaired transition boundary {edge:?}");
            for i in 0..2 {
                assert!(
                    (values[0].0[i] - values[1].0[i]).abs() < 2e-5,
                    "transition boundary height gap at {edge:?}"
                );
                for axis in 0..3 {
                    assert!(
                        (values[0].1[i][axis] - values[1].1[i][axis]).abs() < 1e-5,
                        "transition boundary normal gap at {edge:?}"
                    );
                }
            }
        }
    }
}

fn check_materials(assets: &AssetServer, cut: &PreparedTerrainCut) -> usize {
    let current: Vec<_> = cut
        .surface_pages
        .iter()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    let previous: Vec<_> = cut
        .transition_from
        .iter()
        .filter(|_| cut.morph_compatible)
        .flatten()
        .map(|page| TerrainWeightSource {
            coord: page.coord,
            weights: &page.weights,
        })
        .collect();
    let mut maximum = 0;
    for patch in &cut.patches {
        let atlas = prepare_weight_atlas(
            &cut.root,
            patch.coord,
            &current,
            &previous,
            TerrainMaterialProfile::default(),
        )
        .unwrap_or_else(|error| {
            panic!(
                "generation {} patch {:?} cannot prepare its complete material field: {error:?}",
                cut.generation, patch.coord
            )
        });
        maximum = maximum.max(atlas.rects.len());
        assert!(atlas.rects.len() <= TERRAIN_MAX_WEIGHT_SOURCES);
        assert_eq!(
            atlas.palette.len(),
            4,
            "do not discard layers to make a transition fit"
        );
        assert!(
            atlas.rgba.chunks_exact(4).all(|sample| sample
                .iter()
                .map(|&v| u32::from(v))
                .sum::<u32>()
                == 255)
        );
        let prepared =
            prepare_terrain_cut_material(assets, cut, patch, TerrainMaterialProfile::default())
                .unwrap_or_else(|error| {
                    panic!(
                        "generation {} patch {:?} cannot compile its PBR material: {error:?}",
                        cut.generation, patch.coord
                    )
                });
        assert!(prepared.is_current());
        let image = assets.images.get(prepared.images[0]).unwrap();
        assert_eq!(image.depth as usize, atlas.rects.len());
        assert_eq!(image.data().unwrap().as_ref(), atlas.rgba.as_slice());
    }
    check_surface(cut, "position");
    if cut.morph_compatible {
        check_surface(cut, "terrain_morph_position");
    }
    maximum
}

fn converge(
    runtime: &mut TerrainRuntime,
    assets: &AssetServer,
    scene: &Scene,
    demand: TerrainFocus,
    checked: &mut BTreeSet<u64>,
    transition_count: &mut usize,
) -> Arc<PreparedTerrainCut> {
    let deadline = Instant::now() + Duration::from_secs(45);
    loop {
        runtime
            .update(scene, std::slice::from_ref(&demand))
            .unwrap_or_else(|error| {
                panic!(
                    "moving demand could not converge: {error:?}; {:?}",
                    runtime.stats()
                )
            });
        if let Some(cut) = runtime.ready_cut() {
            if checked.insert(cut.generation) {
                let peak = check_materials(assets, &cut);
                eprintln!(
                    "material transition: generation={} patches={} peak_weight_sources={peak} two_stage={}",
                    cut.generation,
                    cut.patches.len(),
                    cut.settle_to.is_some()
                );
                if let Some(next) = &cut.settle_to {
                    *transition_count += 1;
                    check_materials(assets, next);
                }
            }
            if cut.settle_to.is_some() {
                assert!(runtime.complete_transition(cut.generation));
            } else {
                runtime.acknowledge_cut(cut.generation);
            }
            if runtime.is_settled() {
                return runtime.ready_cut().unwrap();
            }
        }
        assert!(
            Instant::now() < deadline,
            "material transition never settled: {:?}",
            runtime.stats()
        );
        std::thread::sleep(Duration::from_millis(2));
    }
}
fn lod_at(coords: &[PageCoord], x: i64, z: i64) -> u32 {
    coords
        .iter()
        .find(|p| {
            let size = 32i64 << p.lod;
            x >= p.x * size && x < (p.x + 1) * size && z >= p.z * size && z < (p.z + 1) * size
        })
        .unwrap()
        .lod
}

#[test]
fn simultaneous_coarsening_and_refinement_keep_all_transition_materials_publishable() {
    let fixture = Fixture::new();
    let (assets, scene, owner) = fixture.setup();
    let mut runtime = TerrainRuntime::new(
        &assets,
        owner,
        TerrainRuntimeConfig {
            material_lod_bias: 1,
            ..Default::default()
        },
    );
    runtime.set_publication_gate(true);
    let mut checked = BTreeSet::new();
    let mut transitions = 0;
    let near = converge(
        &mut runtime,
        &assets,
        &scene,
        focus([80.0, 12.0, 94.0], 24.0, 2.0),
        &mut checked,
        &mut transitions,
    );
    let before: Vec<_> = near.patches.iter().map(|patch| patch.coord).collect();
    drop(near);
    let mixed = converge(
        &mut runtime,
        &assets,
        &scene,
        focus([165.0, 50.0, 170.0], 16.0, 3.0),
        &mut checked,
        &mut transitions,
    );
    let after: Vec<_> = mixed.patches.iter().map(|patch| patch.coord).collect();
    let mut refined = false;
    let mut coarsened = false;
    for z in -128..128 {
        for x in -128..128 {
            refined |= lod_at(&after, x, z) < lod_at(&before, x, z);
            coarsened |= lod_at(&after, x, z) > lod_at(&before, x, z);
        }
    }
    assert!(
        refined && coarsened,
        "fixture must move detail in both directions in the same cut"
    );
    assert!(
        transitions > 0,
        "fixture must exercise the coarsening intermediate cut"
    );
    assert!(mixed.is_current(&scene, &assets));
    drop(mixed);
    converge(
        &mut runtime,
        &assets,
        &scene,
        focus([80.0, 12.0, 94.0], 24.0, 2.0),
        &mut checked,
        &mut transitions,
    );
}
