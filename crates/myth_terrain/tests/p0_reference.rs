//! Analytic geometry and topology expectations, independent of the cooker's
//! reconstruction validator and binary writer/reader round trips.
use myth_terrain::cook::{
    CookRecipe, Dataset, PublishFault, SampleInput, cook, import_samples, publish, read_dataset,
};
use myth_terrain::{COVR, Coverage, HGHT, PageKey, PagePayload};
use std::{fs, path::PathBuf};

struct Workspace(PathBuf);
impl Workspace {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-terrain-p0-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn build(&self, input: &SampleInput) -> Dataset {
        let mut source = import_samples(input).unwrap();
        publish(
            &mut source,
            &self.0.join("source.myth-terrain"),
            3,
            PublishFault::None,
        )
        .unwrap();
        let mut cooked = cook(&source, &CookRecipe::default()).unwrap();
        let path = self.0.join("cooked.myth-terrain");
        publish(&mut cooked, &path, 3, PublishFault::None).unwrap();
        read_dataset(&path).unwrap()
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        // Only a freshly generated, owned test workspace is removed.
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn input(height: impl Fn(i32, i32) -> f64) -> SampleInput {
    let mut heights_m = Vec::new();
    for z in 0..=64 {
        for x in 0..=64 {
            heights_m.push(height(x, z));
        }
    }
    SampleInput {
        tile_cells: 32,
        weight_cells: 64,
        tile_origin: [0, 0],
        tile_count: [2, 2],
        cell_size_m: [1., 1.],
        height_quantum_m: 1.,
        heights_m,
        coverage: vec![0; 64 * 64],
        layers: vec![],
        weights: vec![],
        dataset_id: None,
        grid_id: None,
        region_lod: 1,
    }
}

#[test]
#[allow(
    clippy::float_cmp,
    reason = "Analytic planes require exactly zero geometric error."
)]
fn constant_and_analytic_planes_have_exact_heights_and_zero_geometric_error() {
    for slope in [false, true] {
        let work = Workspace::new();
        let data = work.build(&input(|x, z| {
            f64::from(if slope { 17 + 2 * x + 3 * z } else { 17 })
        }));
        for lod in 1..=2 {
            let page = &data.pages[&PageKey::new(HGHT, lod, 0, 0)];
            let PagePayload::Height(height) = &page.payload else {
                panic!("expected heights")
            };
            assert_eq!(page.metadata.height_error_m, 0.);
            for z in 0..=32usize {
                for x in 0..=32usize {
                    let base_x = (x << lod).min(64) as u32;
                    let base_z = (z << lod).min(64) as u32;
                    let expected = if slope {
                        17 + 2 * base_x + 3 * base_z
                    } else {
                        17
                    };
                    assert_eq!(height.ticks[z * 33 + x], i64::from(expected));
                }
            }
            assert_eq!(page.metadata.min_height_tick, 17);
            assert_eq!(page.metadata.max_height_tick, if slope { 337 } else { 17 });
        }
    }
}

#[test]
fn one_cell_hole_remains_distinct_and_omits_only_its_ancestor_cells() {
    let work = Workspace::new();
    let mut source = input(|_, _| 0.);
    source.coverage[65] = 1; // Cell (1,1), surrounded by SOLID cells.
    let data = work.build(&source);
    let PagePayload::Coverage(base) = &data.pages[&PageKey::new(COVR, 0, 0, 0)].payload else {
        panic!("expected coverage")
    };
    assert_eq!(base.cells[33], Coverage::Hole);
    for lod in 1..=2 {
        let page = &data.pages[&PageKey::new(COVR, lod, 0, 0)];
        let PagePayload::Coverage(coverage) = &page.payload else {
            panic!("expected coverage")
        };
        let interior_width = 64usize >> lod;
        assert_eq!(coverage.cells[0], Coverage::Mixed);
        assert_eq!(
            coverage
                .cells
                .iter()
                .filter(|&&c| c == Coverage::Mixed)
                .count(),
            1
        );
        assert_eq!(
            coverage
                .cells
                .iter()
                .filter(|&&c| c == Coverage::Solid)
                .count(),
            interior_width.pow(2) - 1
        );
        assert!(!coverage.cells.contains(&Coverage::Hole));
        // The discarded flat patch has a square AABB of side 2^LOD metres.
        let exact_diagonal = f64::from(1u32 << lod) * 2f64.sqrt();
        assert!(page.metadata.coverage_error_m >= exact_diagonal);
        assert!(page.metadata.coverage_error_m < exact_diagonal + 1e-12);
    }
}

#[test]
fn one_cell_wide_land_is_conservatively_absent_at_coarse_levels() {
    let work = Workspace::new();
    let mut source = input(|_, _| 0.);
    source.coverage.fill(2); // Explicit OUTSIDE inside a rectangular address domain.
    for z in 0..64usize {
        source.coverage[z * 64 + 1] = 0;
    }
    let data = work.build(&source);
    let base_solid: usize = data
        .pages
        .iter()
        .filter_map(|(key, page)| {
            if key.kind != COVR || key.coord.lod != 0 {
                return None;
            }
            let PagePayload::Coverage(coverage) = &page.payload else {
                return None;
            };
            Some(
                coverage
                    .cells
                    .iter()
                    .filter(|&&c| c == Coverage::Solid)
                    .count(),
            )
        })
        .sum();
    assert_eq!(base_solid, 64);
    for lod in 1..=2 {
        let page = &data.pages[&PageKey::new(COVR, lod, 0, 0)];
        let PagePayload::Coverage(coverage) = &page.payload else {
            panic!("expected coverage")
        };
        assert!(!coverage.cells.contains(&Coverage::Solid));
        assert!(!coverage.cells.contains(&Coverage::Hole));
        assert_eq!(
            coverage
                .cells
                .iter()
                .filter(|&&c| c == Coverage::Mixed)
                .count(),
            64 >> lod
        );
        // Every mixed cell contains a 1 x 2^LOD metre strip of true surface.
        let step = f64::from(1u32 << lod);
        let exact_diagonal = 1f64.hypot(step);
        assert!(page.metadata.coverage_error_m >= exact_diagonal);
        assert!(page.metadata.coverage_error_m < exact_diagonal + 1e-12);
    }
}

#[test]
fn negative_partial_pages_clamp_heights_but_classify_padding_as_outside() {
    let work = Workspace::new();
    let mut source = input(|x, z| f64::from(x + 2 * z));
    source.tile_origin = [-1, -1];
    source.tile_count = [1, 1];
    source.heights_m = (0..=32)
        .flat_map(|z| (0..=32).map(move |x| f64::from(x + 2 * z)))
        .collect();
    source.coverage = vec![0; 32 * 32];
    let data = work.build(&source);
    let PagePayload::Height(height) = &data.pages[&PageKey::new(HGHT, 1, -1, -1)].payload else {
        panic!("expected heights")
    };
    let PagePayload::Coverage(coverage) = &data.pages[&PageKey::new(COVR, 1, -1, -1)].payload
    else {
        panic!("expected coverage")
    };
    assert_eq!(height.ticks[0], 0);
    assert_eq!(height.ticks[16 * 33 + 16], 0);
    assert_eq!(height.ticks[32 * 33 + 32], 96);
    assert_eq!(coverage.cells[15 * 32 + 15], Coverage::Outside);
    assert_eq!(coverage.cells[16 * 32 + 16], Coverage::Solid);
    assert_eq!(
        coverage
            .cells
            .iter()
            .filter(|&&c| c == Coverage::Solid)
            .count(),
        256
    );
    assert!(!coverage.cells.contains(&Coverage::Mixed));
}
