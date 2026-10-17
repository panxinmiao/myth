use myth_terrain::cook::*;
use myth_terrain::*;
use std::{fs, path::PathBuf, process::Command};

struct Workspace(PathBuf);
impl Workspace {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("myth-terrain-cook-{}", uuid::Uuid::new_v4()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}
impl Drop for Workspace {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn source(work: &Workspace, input: &SampleInput) -> Dataset {
    let mut source = import_samples(input).unwrap();
    publish(
        &mut source,
        &work.path("source.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    source
}

#[test]
fn fixture_builds_independent_overview_and_deterministic_containers() {
    let work = Workspace::new();
    let source = source(&work, &fixture_input(false));
    assert_eq!(source.root.regions.len(), 2);
    let recipe = CookRecipe::default();
    let mut first = cook(&source, &recipe).unwrap();
    let mut second = cook(&source, &recipe).unwrap();
    publish(
        &mut first,
        &work.path("first.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    let second_report = publish(
        &mut second,
        &work.path("second.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    assert_eq!(second_report.reused_containers, 3);
    assert_eq!(first.root.regions, second.root.regions);
    assert_eq!(first.root.overview, second.root.overview);
    let loaded = read_dataset(&work.path("first.myth-terrain")).unwrap();
    let report = validate_dataset(&loaded, Some(&source)).unwrap();
    assert_eq!(report.lod_count, 3);
    assert!(report.source_correspondence_verified);
    let peak_page = loaded.pages.get(&PageKey::new(HGHT, 1, -1, 0)).unwrap();
    // The isolated 1.47 m spike is absent from every coarse sample. Its error
    // follows from this hand-authored input, not from copying cooker formulas.
    assert!(
        peak_page.metadata.height_error_m >= 1.47 && peak_page.metadata.height_error_m < 1.470_001
    );
    let PagePayload::Height(coarse_height) = &peak_page.payload else {
        unreachable!()
    };
    assert!(!coarse_height.ticks.contains(&236));
}

#[test]
fn imports_real_samples_with_subcell_materials_and_explicit_quantization() {
    let work = Workspace::new();
    let mut input = fixture_input(false);
    input.layers = vec![
        Layer {
            id: 3,
            name: "dirt".into(),
            material_slot: "dirt".into(),
            uv_period_m: [1., 1.],
        },
        Layer {
            id: 9,
            name: "stone".into(),
            material_slot: "stone".into(),
            uv_period_m: [1., 1.],
        },
    ];
    let width = input.tile_count[0] as usize * input.weight_cells as usize + 1;
    let height = input.tile_count[1] as usize * input.weight_cells as usize + 1;
    input.weights = vec![0; width * height * 2];
    for z in 0..height {
        for x in 0..width {
            // A one-weight-sample stripe lies between height vertices (W=2*N).
            input.weights[z * width + x] = if x == 1 { 0 } else { 255 };
            input.weights[width * height + z * width + x] = if x == 1 { 255 } else { 0 };
        }
    }
    input.height_quantum_m = 0.5;
    input.heights_m[0] = 0.25;
    input.heights_m[1] = 0.75;
    input.heights_m[2] = -0.25;
    let json = serde_json::to_vec_pretty(&input).unwrap();
    fs::write(work.path("survey.json"), &json).unwrap();
    let imported: SampleInput =
        serde_json::from_slice(&fs::read(work.path("survey.json")).unwrap()).unwrap();
    let source = source(&work, &imported);
    let PagePayload::Height(h) = &source.pages[&PageKey::new(HGHT, 0, -1, 0)].payload else {
        unreachable!()
    };
    assert_eq!(&h.ticks[..3], &[0, 2, 0]);
    let PagePayload::Weight(weight) = &source.pages[&PageKey::new(WGHT, 0, -1, 0)].payload else {
        unreachable!()
    };
    assert_eq!(weight.weights[1], 0);
    assert_eq!(weight.weights[65 * 65 + 1], 255);
    validate_dataset(&source, None).unwrap();
}

#[test]
fn full_check_rejects_seam_topology_and_error_corruption() {
    let work = Workspace::new();
    let original = source(&work, &fixture_input(false));
    let mut seam = original.clone();
    if let PagePayload::Height(h) = &mut seam
        .pages
        .get_mut(&PageKey::new(HGHT, 0, -1, 0))
        .unwrap()
        .payload
    {
        h.ticks[32] += 1;
    }
    assert!(
        validate_dataset(&seam, None)
            .unwrap_err()
            .to_string()
            .contains("seam")
    );
    let good = cook(&original, &CookRecipe::default()).unwrap();
    let mut bad = good.clone();
    if let PagePayload::Coverage(c) = &mut bad
        .pages
        .get_mut(&PageKey::new(COVR, 1, -1, 0))
        .unwrap()
        .payload
    {
        let i = c.cells.iter().position(|v| *v == Coverage::Mixed).unwrap();
        c.cells[i] = Coverage::Solid;
    }
    assert!(validate_dataset(&bad, None).is_err());
    let mut bad = good.clone();
    bad.pages
        .get_mut(&PageKey::new(HGHT, 1, -1, 0))
        .unwrap()
        .metadata
        .height_error_m = 0.;
    assert!(
        validate_dataset(&bad, None)
            .unwrap_err()
            .to_string()
            .contains("nonconservative")
    );
    let mut bad = good.clone();
    bad.pages.remove(&PageKey::new(WGHT, 0, -1, 0));
    assert!(validate_dataset(&bad, None).is_err());
    let mut wrong_source = original.clone();
    wrong_source.root_bytes.push(b' ');
    assert!(
        validate_dataset(&good, Some(&wrong_source))
            .unwrap_err()
            .to_string()
            .contains("digest")
    );
}

#[test]
fn bounds_include_unsampled_peak_and_high_addresses_do_not_allocate_world_gap() {
    let work = Workspace::new();
    let mut input = fixture_input(true);
    input.heights_m[19 * 65 + 17] = 100.;
    let source = source(&work, &input);
    let cooked = cook(&source, &CookRecipe::default()).unwrap();
    assert_eq!(source.root.regions.len(), 2);
    assert!(cooked.pages.len() < 30);
    let fine = input.tile_origin[0];
    let k = PageKey::new(
        HGHT,
        1,
        fine.div_euclid(2),
        input.tile_origin[1].div_euclid(2),
    );
    let page = &cooked.pages[&k];
    assert_eq!(page.metadata.max_height_tick, 10_000);
    assert!(page.metadata.height_error_m > 99.);
    let mut bad = cooked.clone();
    bad.pages.get_mut(&k).unwrap().metadata.max_height_tick = 500;
    assert!(validate_dataset(&bad, None).is_err());
}

#[test]
fn interrupted_publication_preserves_old_root_and_can_retry() {
    let work = Workspace::new();
    let mut old = source(&work, &fixture_input(false));
    let active = work.path("active.myth-terrain");
    publish(&mut old, &active, 3, PublishFault::None).unwrap();
    let old_bytes = fs::read(&active).unwrap();
    let old_objects: Vec<_> = old
        .root
        .regions
        .iter()
        .map(|r| work.0.join(&r.container.uri))
        .collect();
    let mut input = fixture_input(false);
    input.heights_m[20 * 65 + 20] += 3.;
    input.dataset_id = Some(old.root.dataset_id.clone());
    input.grid_id = Some(old.root.grid_id.clone());
    let mut next = import_samples(&input).unwrap();
    for fault in [
        PublishFault::AfterContainers(1),
        PublishFault::BeforeRootReplace,
    ] {
        assert!(publish(&mut next, &active, 3, fault).is_err());
        assert_eq!(fs::read(&active).unwrap(), old_bytes);
        validate_dataset(&read_dataset(&active).unwrap(), None).unwrap();
        assert!(old_objects.iter().all(|p| p.exists()));
    }
    let report = publish(&mut next, &active, 3, PublishFault::None).unwrap();
    assert!(report.reused_containers > 0);
    assert_ne!(fs::read(&active).unwrap(), old_bytes);
    validate_dataset(&read_dataset(&active).unwrap(), None).unwrap();
    assert!(old_objects.iter().all(|p| p.exists()));
}

#[test]
fn cli_import_cook_and_check_report_source_proof_explicitly() {
    let work = Workspace::new();
    fs::write(
        work.path("input.json"),
        serde_json::to_vec(&fixture_input(false)).unwrap(),
    )
    .unwrap();
    let run = |args: Vec<String>| {
        let output = Command::new(env!("CARGO_BIN_EXE_myth-terrain"))
            .args(args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let path = |name: &str| work.path(name).to_string_lossy().into_owned();
    run(vec![
        "import".into(),
        path("input.json"),
        path("source.myth-terrain"),
    ]);
    run(vec![
        "cook".into(),
        path("source.myth-terrain"),
        path("cooked.myth-terrain"),
        "--max-lod".into(),
        "2".into(),
    ]);
    let alone = run(vec!["check".into(), path("cooked.myth-terrain")]);
    assert!(alone.contains("\"source_correspondence_verified\": false"));
    let paired = run(vec![
        "check".into(),
        path("cooked.myth-terrain"),
        "--source".into(),
        path("source.myth-terrain"),
    ]);
    assert!(paired.contains("\"source_correspondence_verified\": true"));
}

#[test]
fn edited_published_source_requires_republication_and_a_new_revision() {
    let work = Workspace::new();
    let original = source(&work, &fixture_input(false));
    let existing_cooked = cook(&original, &CookRecipe::default()).unwrap();
    let mut edited = original.clone();
    if let PagePayload::Height(h) = &mut edited
        .pages
        .get_mut(&PageKey::new(HGHT, 0, -1, 0))
        .unwrap()
        .payload
    {
        h.ticks[12 * 33 + 12] += 1;
    }
    // It remains a valid standalone surface; only its claim to be the already
    // published source is false. This isolates the provenance behavior.
    validate_dataset(&edited, None).unwrap();
    assert!(
        cook(&edited, &CookRecipe::default())
            .unwrap_err()
            .to_string()
            .contains("digest")
    );
    assert!(validate_dataset(&existing_cooked, Some(&edited)).is_err());
    publish(
        &mut edited,
        &work.path("edited.myth-terrain"),
        3,
        PublishFault::None,
    )
    .unwrap();
    assert_ne!(edited.root.revision_id, original.root.revision_id);
    let fresh = cook(&edited, &CookRecipe::default()).unwrap();
    validate_dataset(&fresh, Some(&edited)).unwrap();
    assert_ne!(
        fresh.root.build.unwrap().source_root_sha256,
        existing_cooked.root.build.unwrap().source_root_sha256
    );
}

#[test]
fn unknown_optional_dependencies_remain_readable_but_cannot_be_republished() {
    let work = Workspace::new();
    let original = source(&work, &fixture_input(false));
    let active = work.path("source.myth-terrain");
    let mut root = original.root;
    root.extensions.insert(
        "example.future-detail-cache".into(),
        Extension {
            version: 1,
            required: false,
            data: serde_json::Map::new(),
        },
    );
    let original_bytes = root.to_json().unwrap();
    fs::write(&active, &original_bytes).unwrap();
    let mut loaded = read_dataset(&active).unwrap();
    validate_dataset(&loaded, None).unwrap();
    assert!(publish(&mut loaded, &active, 3, PublishFault::None).is_err());
    assert_eq!(fs::read(&active).unwrap(), original_bytes);
}
