//! Thread-scoped allocation baseline for exact RDG SceneSubmission workloads.
//!
//! This is deliberately separate from Criterion so its allocator wrapper
//! cannot perturb wall-time measurements. Run with:
//! `cargo bench --bench rdg_allocation_probe --features rdg_bench_support`

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::mem;

use myth_render::graph::bench_support::{
    DrawDemandBenchHarness, DrawDemandBenchSpec, DrawDemandDependencyPattern, DrawDemandRoot,
    DrawDemandTextureTopology, GpuDrivenMatrixBenchHarness, GpuDrivenMatrixBenchSpec,
    GpuDrivenMatrixMode, GpuDrivenMatrixRunToken, HighFanOutBenchHarness, HighFanOutBenchSpec,
    HighFanOutRoot, HighFanOutRunToken, MaterialSceneCpuBenchHarness, MaterialSceneCpuBenchStage,
    MaterialSceneCpuRunToken, MorphHistoryWarmBenchHarness, MorphHistoryWarmBenchSpec,
    MorphHistoryWarmRunToken, PureForwardingBenchHarness, PureForwardingRunToken,
    RdgBenchDiagnosticsMode, RdgRecorderLifecycleBenchHarness, RdgRecorderLifecycleToken,
    ScenePipelineWarmBenchHarness, ScenePipelineWarmBenchSpec, ScenePipelineWarmRunToken,
};
use myth_resources::buffer::CpuBuffer;
use myth_resources::uniforms::MorphUniforms;

#[path = "support/morph_prepare.rs"]
mod morph_prepare;

use morph_prepare::{
    MORPH_PREPARE_CASES, MorphPrepareCase, MorphPrepareFixture, MorphPrepareObservation, rigid_mesh,
};

#[global_allocator]
static ALLOCATOR: ThreadScopedAllocator = ThreadScopedAllocator;

struct ThreadScopedAllocator;

unsafe impl GlobalAlloc for ThreadScopedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates the exact layout to the process System allocator.
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(|stats| {
                stats.alloc_calls += 1;
                stats.allocated_bytes += layout.size() as u64;
            });
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: Delegates the exact layout to the process System allocator.
        let ptr = unsafe { System.alloc_zeroed(layout) };
        if !ptr.is_null() {
            record(|stats| {
                stats.alloc_zeroed_calls += 1;
                stats.allocated_bytes += layout.size() as u64;
            });
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(|stats| {
            stats.dealloc_calls += 1;
            stats.deallocated_bytes += layout.size() as u64;
        });
        // SAFETY: `ptr` was allocated by System with the matching layout.
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: Delegates the original pointer/layout and requested size to System.
        let new_ptr = unsafe { System.realloc(ptr, layout, new_size) };
        if !new_ptr.is_null() {
            record(|stats| {
                stats.realloc_calls += 1;
                stats.reallocated_old_bytes += layout.size() as u64;
                stats.reallocated_new_bytes += new_size as u64;
            });
        }
        new_ptr
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct AllocationStats {
    alloc_calls: u64,
    alloc_zeroed_calls: u64,
    realloc_calls: u64,
    dealloc_calls: u64,
    allocated_bytes: u64,
    deallocated_bytes: u64,
    reallocated_old_bytes: u64,
    reallocated_new_bytes: u64,
}

#[derive(Debug, Clone, Copy, Default)]
struct CounterState {
    active: bool,
    stats: AllocationStats,
}

thread_local! {
    static COUNTER: Cell<CounterState> = const { Cell::new(CounterState {
        active: false,
        stats: AllocationStats {
            alloc_calls: 0,
            alloc_zeroed_calls: 0,
            realloc_calls: 0,
            dealloc_calls: 0,
            allocated_bytes: 0,
            deallocated_bytes: 0,
            reallocated_old_bytes: 0,
            reallocated_new_bytes: 0,
        },
    }) };
}

fn record(update: impl FnOnce(&mut AllocationStats)) {
    let _ = COUNTER.try_with(|counter| {
        let mut state = counter.get();
        if state.active {
            update(&mut state.stats);
            counter.set(state);
        }
    });
}

struct CountingScope {
    active: bool,
}

impl CountingScope {
    fn begin() -> Self {
        COUNTER.with(|counter| {
            let state = counter.get();
            assert!(!state.active, "allocation measurement scopes cannot nest");
            counter.set(CounterState {
                active: true,
                stats: AllocationStats::default(),
            });
        });
        Self { active: true }
    }

    fn finish(mut self) -> AllocationStats {
        let stats = disable_counter();
        self.active = false;
        stats
    }
}

impl Drop for CountingScope {
    fn drop(&mut self) {
        if self.active {
            let _ = disable_counter();
        }
    }
}

fn disable_counter() -> AllocationStats {
    COUNTER.with(|counter| {
        let mut state = counter.get();
        assert!(state.active, "allocation counter was not active");
        state.active = false;
        counter.set(state);
        state.stats
    })
}

fn measure<T: Copy>(operation: impl FnOnce() -> T) -> (T, AllocationStats) {
    // Prime native TLS before enabling the allocator callback.
    COUNTER.with(|counter| black_box(counter.get()));
    let scope = CountingScope::begin();
    let value = operation();
    let stats = scope.finish();
    (value, stats)
}

fn main() {
    verify_counter_is_live();
    run_view_publication_allocation_scenarios();
    println!(
        "RDG retained-topology allocation guard (warm samples cover real graph and Material transaction paths)"
    );
    println!(
        "dealloc columns include preceding same-shape topology retirement and current-frame temporaries; bytes are diagnostic, not a leak/net-balance metric"
    );
    println!(
        "pattern root plans repeats alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );

    for root in [DrawDemandRoot::Both, DrawDemandRoot::None] {
        for pattern in [
            DrawDemandDependencyPattern::Shared,
            DrawDemandDependencyPattern::Disjoint,
        ] {
            for plan_count in [32, 64, 128] {
                run_scenario(pattern, root, plan_count, 1);
            }
        }
    }
    for repetitions in [2, 4] {
        run_scenario(
            DrawDemandDependencyPattern::Shared,
            DrawDemandRoot::Both,
            64,
            repetitions,
        );
    }
    run_wide_dependency_scenario();

    println!("producer_fan_in");
    println!(
        "pattern root plans alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for root in [DrawDemandRoot::Both, DrawDemandRoot::None] {
        for pattern in [
            DrawDemandDependencyPattern::Shared,
            DrawDemandDependencyPattern::Disjoint,
        ] {
            for plan_count in [32, 64, 128] {
                run_producer_fan_in_scenario(pattern, root, plan_count);
            }
        }
    }

    println!("high_fan_out");
    println!(
        "root consumers alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for root in [HighFanOutRoot::AllConsumers, HighFanOutRoot::None] {
        for consumer_count in [4, 8, 16, 64, 128] {
            run_high_fan_out_scenario(root, consumer_count);
        }
    }

    println!(
        "pure_forwarding pairs declared live folded alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    run_pure_forwarding_scenario(128);

    println!(
        "recorder_lifecycle live alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for live_passes in [0, 32, 64, 128] {
        run_recorder_scenario(live_passes);
    }

    println!(
        "scene_pipeline_warm plans draws_per_plan vertex_bindings alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    run_scene_pipeline_warm_scenario();

    println!(
        "morph_history sources aliases stride alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for morph_source_stride in [0, 7] {
        run_morph_history_warm_scenario(morph_source_stride);
    }

    println!(
        "morph_prepare case shape targets alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for case in MORPH_PREPARE_CASES {
        run_morph_prepare_allocation_scenario(case);
    }

    println!(
        "morph_lazy path initialized alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    run_morph_lazy_allocation_scenarios();

    println!(
        "material_scene_cpu textures alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for texture_count in [0, 5, 12] {
        run_material_scene_cpu_scenario(texture_count);
    }

    println!("gpu_driven_policy_warm");
    println!(
        "mode backend reason N B cpu gpu batches family_bits exact alloc zeroed realloc dealloc alloc_bytes realloc_old realloc_new dealloc_bytes"
    );
    for spec in [
        GpuDrivenMatrixBenchSpec::main_only(1, 1),
        GpuDrivenMatrixBenchSpec::main_only(10_000, 64),
        GpuDrivenMatrixBenchSpec::main_only(10_000, 10_000),
    ] {
        for mode in [
            GpuDrivenMatrixMode::Off,
            GpuDrivenMatrixMode::Auto,
            GpuDrivenMatrixMode::Required,
        ] {
            run_gpu_driven_matrix_scenario(spec, mode);
        }
    }
}

fn run_view_publication_allocation_scenarios() {
    use myth_render::{ViewInstance, graph::bench_support::ViewPoseBenchHarness};
    use myth_scene::{Node, Scene, camera::Camera};

    // Object count is deliberately varied: publication must not clone or walk
    // a clean scene merely because a second view consumes the same result.
    for count in [1, 10_000] {
        let mut scene = Scene::new();
        for _ in 0..count {
            scene.add_node(Node::new());
        }
        scene.prepare_render();
        // Finish construction and release its historical capacity before
        // measuring the stable publication path. Scene already reclaims idle
        // journal/transform capacity every 300 acknowledgements; otherwise the
        // two cases below cross that maintenance boundary with construction's
        // 10,000-node high-water mark still retained. Keep that existing
        // lifecycle work visible, but outside the zero-allocation plateau.
        drop(scene.publish_frame());
        let journal_before = scene.render_mutation_journal_stats();
        assert!(!scene.render_mutations().requires_full_rebuild);
        assert_eq!(journal_before.pending_entries, 0);
        let (_, journal_maintenance) = measure(|| scene.trim_render_mutation_journal());
        let (_, transform_maintenance) = measure(|| scene.trim_transform_update_capacity());
        let journal_after = scene.render_mutation_journal_stats();
        println!(
            "view_publication_setup nodes={count} journal_bytes_before={} journal_bytes_after={} journal_maintenance={journal_maintenance:?} transform_maintenance={transform_maintenance:?}",
            journal_before.estimated_retained_bytes, journal_after.estimated_retained_bytes,
        );
        let sample = Camera::new_perspective(60.0, 1.0, 0.1).sample();
        let mut views = [ViewInstance::new(), ViewInstance::new()];
        for view_count in [1, 2] {
            let mut run = || {
                let frame = scene.publish_frame();
                for view in &mut views[..view_count] {
                    black_box(
                        view.prepare(&sample, frame.id().scene_id(), 640, 360)
                            .unwrap(),
                    );
                    assert!(view.commit());
                }
                black_box(frame.mutations().cursor);
            };
            for _ in 0..32 {
                run();
            }
            let ((), stats) = measure(|| {
                for _ in 0..128 {
                    run();
                }
            });
            assert_eq!(
                stats,
                AllocationStats::default(),
                "warm scene publication and view camera submission must not allocate"
            );
            println!(
                "view_publication nodes={count} views={view_count} iterations=128 allocations=0 bytes=0"
            );
        }
    }
    for (joints, targets) in [(1, 1), (128, 32), (256, 128)] {
        let mut harness = ViewPoseBenchHarness::new(joints, targets);
        for _ in 0..32 {
            black_box(harness.run());
        }
        let ((), stats) = measure(|| {
            for _ in 0..128 {
                black_box(harness.run());
            }
        });
        assert_eq!(
            stats,
            AllocationStats::default(),
            "warm submitted skin/morph history must reuse its storage"
        );
        println!(
            "view_pose joints={joints} targets={targets} iterations=128 allocations=0 bytes=0"
        );
    }
}

fn verify_counter_is_live() {
    let ((), stats) = measure(|| {
        let mut values = Vec::with_capacity(1);
        values.push(1_u64);
        values.reserve_exact(1024);
        black_box(values);
    });
    assert!(
        stats.alloc_calls + stats.alloc_zeroed_calls + stats.realloc_calls > 0,
        "allocation counter self-test observed no allocation"
    );
    assert!(
        stats.dealloc_calls > 0,
        "allocation counter self-test observed no deallocation"
    );
}

fn run_scenario(
    pattern: DrawDemandDependencyPattern,
    root: DrawDemandRoot,
    plan_count: usize,
    demand_repetitions: usize,
) {
    let spec = DrawDemandBenchSpec {
        plan_count,
        textures_per_plan: 8,
        dependency_pattern: pattern,
        texture_topology: DrawDemandTextureTopology::ResidentInputs,
        demand_repetitions,
        compile_topology: true,
        root,
    };
    let mut enabled =
        DrawDemandBenchHarness::new_with_diagnostics(RdgBenchDiagnosticsMode::Enabled);
    let mut disabled =
        DrawDemandBenchHarness::new_with_diagnostics(RdgBenchDiagnosticsMode::Disabled);
    let (enabled_token, enabled_stats) = measure_plateau(&mut enabled, spec);
    let (disabled_token, disabled_stats) = measure_plateau(&mut disabled, spec);

    assert_eq!(
        enabled_token, disabled_token,
        "diagnostics A/B routes produced different RDG topology"
    );
    assert_eq!(
        enabled_stats, disabled_stats,
        "diagnostics bookkeeping changed steady-state allocator traffic"
    );
    assert_eq!(
        enabled_stats,
        AllocationStats::default(),
        "resident SceneSubmission workload regressed from its zero-allocation plateau"
    );
    let expected_passes = if root == DrawDemandRoot::None { 3 } else { 4 };
    let expected_live = match root {
        DrawDemandRoot::None => 0,
        DrawDemandRoot::D2 | DrawDemandRoot::Cube => 3,
        DrawDemandRoot::Both => 4,
    };
    assert_eq!(enabled_token.registered_pass_count, expected_passes);
    assert_eq!(enabled_token.compiled_pass_count, expected_live);
    assert_eq!(
        enabled_token.d2_demand_count + enabled_token.cube_demand_count,
        plan_count
    );

    println!(
        "{} {} {} {} {} {} {} {} {} {} {} {}",
        pattern.label(),
        root_label(root),
        plan_count,
        demand_repetitions,
        enabled_stats.alloc_calls,
        enabled_stats.alloc_zeroed_calls,
        enabled_stats.realloc_calls,
        enabled_stats.dealloc_calls,
        enabled_stats.allocated_bytes,
        enabled_stats.reallocated_old_bytes,
        enabled_stats.reallocated_new_bytes,
        enabled_stats.deallocated_bytes,
    );
}

fn run_producer_fan_in_scenario(
    pattern: DrawDemandDependencyPattern,
    root: DrawDemandRoot,
    plan_count: usize,
) {
    let resident_spec = DrawDemandBenchSpec {
        plan_count,
        textures_per_plan: 8,
        dependency_pattern: pattern,
        texture_topology: DrawDemandTextureTopology::ResidentInputs,
        demand_repetitions: 1,
        compile_topology: true,
        root,
    };
    let produced_spec = DrawDemandBenchSpec {
        texture_topology: DrawDemandTextureTopology::PerTextureProducer,
        ..resident_spec
    };

    // Each topology owns and warms an independent high-water-mark store. The
    // measured equality therefore checks steady churn, not retained capacity.
    let mut resident = DrawDemandBenchHarness::new();
    let mut produced = DrawDemandBenchHarness::new();
    let (resident_token, resident_stats) = measure_plateau(&mut resident, resident_spec);
    let (produced_token, produced_stats) = measure_plateau(&mut produced, produced_spec);

    assert_eq!(
        produced_stats, resident_stats,
        "real texture producers added steady-state allocation churn"
    );
    assert_eq!(
        produced_stats,
        AllocationStats::default(),
        "producer-heavy SceneSubmission workload regressed from its zero-allocation plateau"
    );
    assert_eq!(
        produced_token.registered_resource_count, resident_token.registered_resource_count,
        "producer topology changed the logical resource count"
    );
    assert_eq!(produced_token.d2_read_count, resident_token.d2_read_count);
    assert_eq!(
        produced_token.cube_read_count,
        resident_token.cube_read_count
    );
    assert_eq!(
        produced_token.d2_demand_count,
        resident_token.d2_demand_count
    );
    assert_eq!(
        produced_token.cube_demand_count,
        resident_token.cube_demand_count
    );

    let d2_plan_count = plan_count / 4;
    let cube_plan_count = plan_count - d2_plan_count;
    let producer_count = match pattern {
        DrawDemandDependencyPattern::Shared => 8,
        DrawDemandDependencyPattern::Disjoint => plan_count * 8,
    };
    let d2_texture_count = match pattern {
        DrawDemandDependencyPattern::Shared => 8,
        DrawDemandDependencyPattern::Disjoint => d2_plan_count * 8,
    };
    let cube_texture_count = match pattern {
        DrawDemandDependencyPattern::Shared => 8,
        DrawDemandDependencyPattern::Disjoint => cube_plan_count * 8,
    };
    let root_pass_count = usize::from(root != DrawDemandRoot::None);
    assert_eq!(
        produced_token.registered_pass_count,
        producer_count + 3 + root_pass_count
    );
    assert_eq!(
        produced_token.d2_physical_dependency_count,
        d2_texture_count + 1
    );
    assert_eq!(
        produced_token.cube_physical_dependency_count,
        cube_texture_count + 1
    );
    assert_eq!(
        produced_token.root_physical_dependency_count,
        match root {
            DrawDemandRoot::None => 0,
            DrawDemandRoot::D2 | DrawDemandRoot::Cube => 1,
            DrawDemandRoot::Both => 2,
        }
    );
    let expected_live = match root {
        DrawDemandRoot::None => 0,
        DrawDemandRoot::D2 => 3 + d2_texture_count,
        DrawDemandRoot::Cube => 3 + cube_texture_count,
        DrawDemandRoot::Both => 4 + producer_count,
    };
    assert_eq!(produced_token.compiled_pass_count, expected_live);

    println!(
        "{} {} {} {} {} {} {} {} {} {} {}",
        pattern.label(),
        root_label(root),
        plan_count,
        produced_stats.alloc_calls,
        produced_stats.alloc_zeroed_calls,
        produced_stats.realloc_calls,
        produced_stats.dealloc_calls,
        produced_stats.allocated_bytes,
        produced_stats.reallocated_old_bytes,
        produced_stats.reallocated_new_bytes,
        produced_stats.deallocated_bytes,
    );
}

fn measure_plateau(
    harness: &mut DrawDemandBenchHarness,
    spec: DrawDemandBenchSpec,
) -> (
    myth_render::graph::bench_support::DrawDemandRunToken,
    AllocationStats,
) {
    for _ in 0..3 {
        black_box(harness.run_iteration(spec));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(spec)));
        if let Some(expected) = baseline {
            assert_eq!(stats, expected, "steady allocation counts did not plateau");
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("SceneSubmission workload was not sampled"),
        baseline.expect("allocation baseline was not sampled"),
    )
}

fn run_high_fan_out_scenario(root: HighFanOutRoot, consumer_count: usize) {
    let spec = HighFanOutBenchSpec {
        consumer_count,
        root,
    };
    let mut harness = HighFanOutBenchHarness::new();
    let (token, stats) = measure_high_fan_out_plateau(&mut harness, spec);
    let rooted = usize::from(root == HighFanOutRoot::AllConsumers);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "high-fan-out workload regressed from its zero-allocation plateau"
    );

    assert_eq!(token.registered_pass_count, consumer_count + 1 + rooted);
    assert_eq!(token.registered_resource_count, consumer_count + 1 + rooted);
    assert_eq!(token.logical_consumer_count, consumer_count);
    assert_eq!(
        token.producer_reverse_consumer_count,
        consumer_count * rooted
    );
    assert_eq!(
        token.root_physical_dependency_count,
        consumer_count * rooted
    );
    assert_eq!(token.compiled_pass_count, (consumer_count + 2) * rooted);

    println!(
        "{} {} {} {} {} {} {} {} {} {}",
        root.label(),
        consumer_count,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_high_fan_out_plateau(
    harness: &mut HighFanOutBenchHarness,
    spec: HighFanOutBenchSpec,
) -> (HighFanOutRunToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(spec));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(spec)));
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "high-fan-out steady allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("high-fan-out workload was not sampled"),
        baseline.expect("high-fan-out allocation baseline was not sampled"),
    )
}

fn run_pure_forwarding_scenario(pair_count: usize) {
    let mut harness = PureForwardingBenchHarness::new();
    let (token, stats) = measure_pure_forwarding_plateau(&mut harness, pair_count);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "pure-forwarding workload regressed from its zero-allocation plateau"
    );
    assert_eq!(token.declared_pass_count, pair_count * 2);
    assert_eq!(token.compiled_live_pass_count, pair_count);
    assert_eq!(token.folded_pass_count, pair_count);

    println!(
        "{} {} {} {} {} {} {} {} {} {} {} {}",
        pair_count,
        token.declared_pass_count,
        token.compiled_live_pass_count,
        token.folded_pass_count,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_pure_forwarding_plateau(
    harness: &mut PureForwardingBenchHarness,
    pair_count: usize,
) -> (PureForwardingRunToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(pair_count));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(pair_count)));
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "pure-forwarding steady allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("pure-forwarding workload was not sampled"),
        baseline.expect("pure-forwarding allocation baseline was not sampled"),
    )
}

const fn root_label(root: DrawDemandRoot) -> &'static str {
    match root {
        DrawDemandRoot::None => "all_dead",
        DrawDemandRoot::D2 => "d2",
        DrawDemandRoot::Cube => "cube",
        DrawDemandRoot::Both => "live",
    }
}

fn run_recorder_scenario(live_passes: usize) {
    let mut enabled = RdgRecorderLifecycleBenchHarness::new(RdgBenchDiagnosticsMode::Enabled);
    let mut disabled = RdgRecorderLifecycleBenchHarness::new(RdgBenchDiagnosticsMode::Disabled);
    let (enabled_token, enabled_stats) = measure_recorder_plateau(&mut enabled, live_passes);
    let (disabled_token, disabled_stats) = measure_recorder_plateau(&mut disabled, live_passes);

    assert_eq!(
        enabled_token, disabled_token,
        "diagnostics recorder A/B routes produced different work tokens"
    );
    assert_eq!(
        enabled_stats, disabled_stats,
        "diagnostics recorder changed steady-state allocator traffic"
    );

    println!(
        "recorder_lifecycle {} {} {} {} {} {} {} {} {}",
        live_passes,
        enabled_stats.alloc_calls,
        enabled_stats.alloc_zeroed_calls,
        enabled_stats.realloc_calls,
        enabled_stats.dealloc_calls,
        enabled_stats.allocated_bytes,
        enabled_stats.reallocated_old_bytes,
        enabled_stats.reallocated_new_bytes,
        enabled_stats.deallocated_bytes,
    );
}

fn measure_recorder_plateau(
    harness: &mut RdgRecorderLifecycleBenchHarness,
    live_passes: usize,
) -> (RdgRecorderLifecycleToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(live_passes));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(live_passes)));
        if let Some(expected) = baseline {
            assert_eq!(stats, expected, "steady allocation counts did not plateau");
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("recorder lifecycle workload was not sampled"),
        baseline.expect("recorder lifecycle allocation baseline was not sampled"),
    )
}

fn run_scene_pipeline_warm_scenario() {
    let spec = ScenePipelineWarmBenchSpec {
        plan_count: 8,
        draws_per_plan: 64,
        pipeline_variant_count: 16,
        vertex_bindings_per_draw: 4,
    };
    let mut harness = ScenePipelineWarmBenchHarness::new();
    let (token, stats) = measure_scene_pipeline_warm_plateau(&mut harness, spec);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "warm M6 Gather/Plan/Finalize regressed from its zero-allocation plateau"
    );
    assert_eq!(token.plan_count, spec.plan_count);
    assert_eq!(token.command_count, spec.plan_count * spec.draws_per_plan);
    assert_eq!(
        token.vertex_binding_count,
        token.command_count * spec.vertex_bindings_per_draw
    );
    assert_eq!(
        token.exact_pipeline_request_count,
        spec.plan_count * spec.pipeline_variant_count
    );
    assert_ne!(token.checksum, 0);

    println!(
        "scene_pipeline_warm {} {} {} {} {} {} {} {} {} {} {}",
        spec.plan_count,
        spec.draws_per_plan,
        spec.vertex_bindings_per_draw,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_scene_pipeline_warm_plateau(
    harness: &mut ScenePipelineWarmBenchHarness,
    spec: ScenePipelineWarmBenchSpec,
) -> (ScenePipelineWarmRunToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(spec));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(spec)));
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "warm scene-pipeline allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("warm scene-pipeline workload was not sampled"),
        baseline.expect("warm scene-pipeline allocation baseline was not sampled"),
    )
}

fn run_gpu_driven_matrix_scenario(spec: GpuDrivenMatrixBenchSpec, mode: GpuDrivenMatrixMode) {
    let mut harness = GpuDrivenMatrixBenchHarness::new(spec, mode);
    black_box(harness.stabilize());
    let (token, stats) = measure_gpu_driven_matrix_window(&mut harness);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "warm M7.5 policy/planning window regressed from zero allocation"
    );
    assert_eq!(
        token.cpu_main_source_count + token.gpu_main_source_count,
        spec.item_count,
        "M7.5 comparison routes lost or duplicated a source"
    );

    println!(
        "{} {} {} {} {} {} {} {} {:#05b} {} {} {} {} {} {} {} {} {}",
        mode.label(),
        token.backend.label(),
        token.selection_reason.label(),
        spec.item_count,
        spec.bin_count,
        token.cpu_main_source_count,
        token.gpu_main_source_count,
        token.gpu_batch_count,
        token.selected_family_bits,
        token.exact_policy_evaluated,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_gpu_driven_matrix_window(
    harness: &mut GpuDrivenMatrixBenchHarness,
) -> (GpuDrivenMatrixRunToken, AllocationStats) {
    measure(|| {
        let mut token = harness.run_iteration();
        // Cross Auto's 30-submission periodic exact-recheck boundary inside a
        // single counted window so both cheap and exact warm paths are guarded.
        for _ in 1..64 {
            token = harness.run_iteration();
        }
        black_box(token)
    })
}

fn run_morph_history_warm_scenario(morph_source_stride: usize) {
    let spec = MorphHistoryWarmBenchSpec {
        source_count: 8192,
        plan_alias_count: 3,
        morph_source_stride,
    };
    let mut harness = MorphHistoryWarmBenchHarness::new();
    let (token, stats) = measure_morph_history_warm_plateau(&mut harness, spec);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "warm morph-history membership regressed from its zero-allocation plateau"
    );
    let expected = if morph_source_stride == 0 {
        0
    } else {
        spec.source_count.div_ceil(morph_source_stride)
    };
    assert_eq!(token.recorded_source_count, expected);
    assert_eq!(token.checksum == 0, expected == 0);

    println!(
        "morph_history {} {} {} {} {} {} {} {} {} {} {}",
        spec.source_count,
        spec.plan_alias_count,
        spec.morph_source_stride,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_morph_history_warm_plateau(
    harness: &mut MorphHistoryWarmBenchHarness,
    spec: MorphHistoryWarmBenchSpec,
) -> (MorphHistoryWarmRunToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(spec));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| black_box(harness.run_iteration(spec)));
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "warm morph-history allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("warm morph-history workload was not sampled"),
        baseline.expect("warm morph-history allocation baseline was not sampled"),
    )
}

fn run_morph_prepare_allocation_scenario(case: MorphPrepareCase) {
    let fixture = MorphPrepareFixture::new(case);
    let (observation, stats) = measure_morph_prepare_plateau(&fixture);
    fixture.validate();
    assert_eq!(observation, fixture.observation());

    if case.source_target_count() <= 128 {
        assert_eq!(
            stats,
            AllocationStats::default(),
            "warm morph packing at or below 128 source targets must remain allocation-free"
        );
    } else {
        // The 256-target stress arms can exceed SmallVec's 128-entry inline
        // capacity once. The same spill is retained while selecting the
        // previous set. Accept zero if that spill is eliminated in the future,
        // but reject a second allocation or any realloc.
        assert!(stats.alloc_calls <= 1);
        assert_eq!(stats.alloc_zeroed_calls, 0);
        assert_eq!(stats.realloc_calls, 0);
        assert_eq!(stats.dealloc_calls, stats.alloc_calls);
        assert_eq!(stats.allocated_bytes, stats.deallocated_bytes);
    }

    println!(
        "morph_prepare {} {} {} {} {} {} {} {} {} {} {}",
        case.label(),
        case.parameter(),
        case.source_target_count(),
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_morph_prepare_plateau(
    fixture: &MorphPrepareFixture,
) -> (MorphPrepareObservation, AllocationStats) {
    for _ in 0..3 {
        fixture.prepare();
        black_box(fixture.observation());
    }

    let mut baseline = None;
    let mut observation = None;
    for _ in 0..3 {
        let (current_observation, stats) = measure(|| {
            fixture.prepare();
            black_box(fixture.observation())
        });
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "warm morph packing allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        observation = Some(current_observation);
    }

    (
        observation.expect("warm morph packing workload was not sampled"),
        baseline.expect("warm morph packing allocation baseline was not sampled"),
    )
}

fn run_morph_lazy_allocation_scenarios() {
    let mesh = rigid_mesh();
    assert!(
        !mesh.morph_uniforms.is_initialized(),
        "a rigid Mesh unexpectedly materialized its morph uniform"
    );

    let (rigid_initialized, rigid_stats) = measure(|| {
        for _ in 0..64 {
            black_box(mesh.morph_uniforms.is_initialized());
        }
        mesh.morph_uniforms.is_initialized()
    });
    assert!(!rigid_initialized);
    assert_eq!(
        rigid_stats,
        AllocationStats::default(),
        "observing a rigid Mesh must not materialize its morph uniform"
    );
    print_morph_lazy_stats("rigid", rigid_initialized, rigid_stats);

    let (buffer_id, first_stats) = measure(|| black_box(mesh.morph_uniforms.id()));
    assert!(mesh.morph_uniforms.is_initialized());
    assert_eq!(first_stats.alloc_calls, 1);
    assert_eq!(first_stats.alloc_zeroed_calls, 0);
    assert_eq!(first_stats.realloc_calls, 0);
    assert_eq!(first_stats.dealloc_calls, 0);
    assert_eq!(
        first_stats.allocated_bytes,
        u64::try_from(mem::size_of::<CpuBuffer<MorphUniforms>>())
            .expect("CpuBuffer size exceeds u64"),
        "the first lazy access must allocate exactly one CpuBuffer payload"
    );
    print_morph_lazy_stats("first_materialize", true, first_stats);

    let (warm_buffer_id, warm_stats) = measure(|| black_box(mesh.morph_uniforms.id()));
    assert_eq!(warm_buffer_id, buffer_id);
    assert_eq!(
        warm_stats,
        AllocationStats::default(),
        "an initialized lazy morph buffer must remain allocation-free"
    );
    print_morph_lazy_stats("warm_materialized", true, warm_stats);
}

fn print_morph_lazy_stats(path: &str, initialized: bool, stats: AllocationStats) {
    println!(
        "morph_lazy {} {} {} {} {} {} {} {} {} {}",
        path,
        initialized,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn run_wide_dependency_scenario() {
    const TEXTURES_PER_PLAN: usize = 12;
    let spec = DrawDemandBenchSpec {
        plan_count: 16,
        textures_per_plan: TEXTURES_PER_PLAN,
        dependency_pattern: DrawDemandDependencyPattern::Shared,
        texture_topology: DrawDemandTextureTopology::ResidentInputs,
        demand_repetitions: 1,
        compile_topology: true,
        root: DrawDemandRoot::Both,
    };
    let mut harness = DrawDemandBenchHarness::new();
    let (token, stats) = measure_plateau(&mut harness, spec);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "the >8 texture DrawPlan flat dependency arena regressed from its warm zero-allocation plateau"
    );
    assert_eq!(
        token.d2_demand_count + token.cube_demand_count,
        spec.plan_count
    );
    assert!(token.d2_read_count > TEXTURES_PER_PLAN);
    assert!(token.cube_read_count > TEXTURES_PER_PLAN);
    println!(
        "wide_dependencies {} {} {} {} {} {} {} {} {} {} {} {}",
        TEXTURES_PER_PLAN,
        root_label(spec.root),
        spec.plan_count,
        spec.demand_repetitions,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn run_material_scene_cpu_scenario(texture_count: usize) {
    let mut harness = MaterialSceneCpuBenchHarness::new(texture_count);
    let (token, stats) = measure_material_scene_cpu_plateau(&mut harness);

    assert_eq!(
        stats,
        AllocationStats::default(),
        "warm MaterialPlan/AssetTexture/ScenePipeline transaction regressed from its zero-allocation plateau"
    );
    assert_eq!(token.configured_texture_count, texture_count);
    assert_eq!(token.topology_recipe_count, 4);
    assert_eq!(token.opaque_texture_count, texture_count);
    assert_eq!(token.shadow_texture_count, texture_count);
    assert_eq!(token.selected_source_count, 1);
    assert_eq!(token.scene_command_count, 1);
    assert_ne!(token.checksum, 0);

    println!(
        "material_scene_cpu {} {} {} {} {} {} {} {} {}",
        texture_count,
        stats.alloc_calls,
        stats.alloc_zeroed_calls,
        stats.realloc_calls,
        stats.dealloc_calls,
        stats.allocated_bytes,
        stats.reallocated_old_bytes,
        stats.reallocated_new_bytes,
        stats.deallocated_bytes,
    );
}

fn measure_material_scene_cpu_plateau(
    harness: &mut MaterialSceneCpuBenchHarness,
) -> (MaterialSceneCpuRunToken, AllocationStats) {
    for _ in 0..3 {
        black_box(harness.run_iteration(MaterialSceneCpuBenchStage::WarmScenePipeline));
    }

    let mut baseline = None;
    let mut token = None;
    for _ in 0..3 {
        let (current_token, stats) = measure(|| {
            black_box(harness.run_iteration(MaterialSceneCpuBenchStage::WarmScenePipeline))
        });
        if let Some(expected) = baseline {
            assert_eq!(
                stats, expected,
                "warm material-scene allocation counts did not plateau"
            );
        } else {
            baseline = Some(stats);
        }
        token = Some(current_token);
    }

    (
        token.expect("warm material-scene workload was not sampled"),
        baseline.expect("warm material-scene allocation baseline was not sampled"),
    )
}
