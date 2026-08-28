//! RenderGraph Performance Benchmarks
//!
//! Measures pure CPU-side framework overhead for:
//! - Graph construction (add_pass + topology wiring)
//! - Compilation (dependency analysis, dead-pass culling, topological sort, lifetime computation)
//! - Arena allocation throughput
//! - SSA alias chain relay rendering patterns
//! - Scaling linearity verification (O(n) proof)
//!
//! **Design Principles:**
//! 1. Zero GPU involvement — no wgpu::Device, no CommandEncoder submission
//! 2. Strict use of `black_box` to defeat LLVM dead-code elimination
//! 3. Parameterised benchmarks for O(n) linearity verification

use std::{hint::black_box, time::Duration};

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use myth::renderer::graph::core::{
    ExecuteContext, FrameArena, GraphStorage, PassBuilder, PassNode, RenderGraph, TextureDesc,
};
use myth_render::graph::bench_support::import_synthetic_asset_texture;

// ═══════════════════════════════════════════════════════════════════════════
// Mock Infrastructure
// ═══════════════════════════════════════════════════════════════════════════

/// Minimal POD PassNode — no heap allocations, no Drop.
/// Carries only a borrowed pointer to satisfy the lifetime model.
struct MockNode {
    /// Opaque payload to prevent the compiler from optimising the node away.
    tag: u32,
}

impl<'a> PassNode<'a> for MockNode {
    fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {
        black_box(self.tag);
    }
}

/// PassNode with a borrowed reference — validates the `'a` lifetime model.
struct BorrowingMockNode<'a> {
    data_ref: &'a u32,
}

impl<'a> PassNode<'a> for BorrowingMockNode<'a> {
    fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {
        black_box(self.data_ref);
    }
}

/// Creates a standard 2D texture descriptor for benchmarking.
#[inline]
fn bench_desc() -> TextureDesc {
    TextureDesc::new_2d(
        1920,
        1080,
        wgpu::TextureFormat::Rgba16Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}

/// Creates the reverse-Z depth descriptor used by the transparent-access A/B.
#[inline]
fn bench_depth_desc() -> TextureDesc {
    TextureDesc::new_2d(
        1920,
        1080,
        wgpu::TextureFormat::Depth32Float,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    )
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 1: Linear Chain — Build + Compile Topology
// ═══════════════════════════════════════════════════════════════════════════
//
// Constructs a linear dependency chain:  Pass_0 → Pass_1 → ... → Pass_N
// Each pass reads the previous output and creates a new texture.
// The final pass writes to an external backbuffer.
//
// This is the fundamental scaling benchmark proving O(n) complexity for
// Kahn's topological sort and lifetime computation.

fn bench_linear_chain_build_and_compile(c: &mut Criterion) {
    let mut group = c.benchmark_group("LinearChain_BuildAndCompile");

    for &pass_count in &[10, 50, 100, 200, 500] {
        group.bench_with_input(
            BenchmarkId::from_parameter(pass_count),
            &pass_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);

                    // External backbuffer — prevents culling of the final pass
                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    // First pass: create the initial texture
                    let mut current_tex = graph.add_pass("Pass_0", |builder: &mut PassBuilder| {
                        let out = builder.create_texture("Tex_0", bench_desc());
                        (MockNode { tag: 0 }, out)
                    });

                    // Intermediate passes: read previous, create next
                    for i in 1..count {
                        let prev = current_tex;
                        current_tex = graph.add_pass("Pass_N", |builder: &mut PassBuilder| {
                            builder.read_texture(prev);
                            let out = builder.create_texture("Tex_N", bench_desc());
                            (MockNode { tag: i as u32 }, out)
                        });
                    }

                    // Final pass: write to external backbuffer (prevents culling)
                    graph.add_pass("Final", |builder: &mut PassBuilder| {
                        builder.read_texture(current_tex);
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    // Compile: dependency build, dead-pass culling, topo sort, lifetimes
                    graph.compile_topology();

                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 2: Wide Fan-In — Multiple Producers Into Single Consumer
// ═══════════════════════════════════════════════════════════════════════════
//
// Creates N independent producer passes, each creating a unique texture,
// all consumed by a single composite pass that writes to the backbuffer.
//
// Stress-tests the dependency builder and dead-pass culler with a high
// fan-in topology (common in deferred shading: GBuffer → Lighting).

fn bench_fan_in_topology(c: &mut Criterion) {
    let mut group = c.benchmark_group("FanIn_Topology");

    for &producer_count in &[10, 50, 100, 200, 500] {
        group.bench_with_input(
            BenchmarkId::from_parameter(producer_count),
            &producer_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);

                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    // N independent producers
                    let mut textures = Vec::with_capacity(count);
                    for i in 0..count {
                        let tex = graph.add_pass("Producer", |builder: &mut PassBuilder| {
                            let out = builder.create_texture("ProdTex", bench_desc());
                            (MockNode { tag: i as u32 }, out)
                        });
                        textures.push(tex);
                    }

                    // Single consumer reads all textures, writes to backbuffer
                    graph.add_pass("Composite", |builder: &mut PassBuilder| {
                        for &tex in &textures {
                            builder.read_texture(tex);
                        }
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 3: Diamond DAG — Realistic Rendering Pipeline
// ═══════════════════════════════════════════════════════════════════════════
//
// Simulates a typical High-Fidelity rendering pipeline with a diamond-shaped
// DAG (multiple paths converge). Tests that the compiler handles shared
// resources correctly without performance degradation.
//
// Topology:
//   Depth → SSAO ───────┐
//   Depth → Opaque ─────┼→ ToneMap → Backbuffer
//   Opaque → Bloom ─────┘

fn bench_diamond_dag(c: &mut Criterion) {
    let mut group = c.benchmark_group("DiamondDAG_Realistic");

    for &repetitions in &[1, 5, 10, 20] {
        group.bench_with_input(
            BenchmarkId::new("pipelines", repetitions),
            &repetitions,
            |b, &reps| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);

                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    let mut final_color = None;

                    for r in 0..reps {
                        // Depth prepass
                        let depth = graph.add_pass("Prepass", |builder: &mut PassBuilder| {
                            let out = builder.create_texture("Depth", bench_desc());
                            (MockNode { tag: r * 10 }, out)
                        });

                        // SSAO (reads depth)
                        let ssao = graph.add_pass("SSAO", |builder: &mut PassBuilder| {
                            builder.read_texture(depth);
                            let out = builder.create_texture("SSAO", bench_desc());
                            (MockNode { tag: r * 10 + 1 }, out)
                        });

                        // Opaque (reads depth + SSAO)
                        let scene_color = graph.add_pass("Opaque", |builder: &mut PassBuilder| {
                            builder.read_texture(depth);
                            builder.read_texture(ssao);
                            let out = builder.create_texture("SceneColor", bench_desc());
                            (MockNode { tag: r * 10 + 2 }, out)
                        });

                        // Bloom (reads scene color)
                        let bloom_tex = graph.add_pass("Bloom", |builder: &mut PassBuilder| {
                            builder.read_texture(scene_color);
                            let out = builder.create_texture("BloomTex", bench_desc());
                            (MockNode { tag: r * 10 + 3 }, out)
                        });

                        // ToneMap (reads scene color + bloom)
                        final_color =
                            Some(graph.add_pass("ToneMap", |builder: &mut PassBuilder| {
                                builder.read_texture(scene_color);
                                builder.read_texture(bloom_tex);
                                let out = builder.create_texture("Final", bench_desc());
                                (MockNode { tag: r * 10 + 4 }, out)
                            }));
                    }

                    // Final write to backbuffer
                    graph.add_pass("Present", |builder: &mut PassBuilder| {
                        builder.read_texture(
                            final_color.expect("the benchmark always builds at least one pipeline"),
                        );
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 4: SSA Alias Relay Chain
// ═══════════════════════════════════════════════════════════════════════════
//
// Simulates the engine's relay rendering pattern:
//   Opaque → Skybox (mutate) → Transparent (mutate) → ... → ToneMap
//
// Each pass uses `mutate_texture` to create an alias that shares
// physical memory. Tests the alias propagation and lifetime unification
// paths in the compiler.

fn bench_alias_relay_chain(c: &mut Criterion) {
    let mut group = c.benchmark_group("AliasRelayChain");

    for &relay_count in &[5, 10, 50, 100, 200] {
        group.bench_with_input(
            BenchmarkId::from_parameter(relay_count),
            &relay_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);

                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    // Initial producer
                    let mut current = graph.add_pass("Opaque", |builder: &mut PassBuilder| {
                        let out = builder.create_texture("SceneColor_v0", bench_desc());
                        (MockNode { tag: 0 }, out)
                    });

                    // Relay chain: each pass mutates the previous version (alias)
                    for i in 1..count {
                        let prev = current;
                        current = graph.add_pass("Relay", |builder: &mut PassBuilder| {
                            let out = builder.mutate_texture(prev, "SceneColor_vN");
                            (MockNode { tag: i as u32 }, out)
                        });
                    }

                    // Final consumer
                    graph.add_pass("ToneMap", |builder: &mut PassBuilder| {
                        builder.read_texture(current);
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 5: Dead-Pass Culling Effectiveness
// ═══════════════════════════════════════════════════════════════════════════
//
// Adds N passes but only a fraction are reachable from the backbuffer.
// Tests that the mark-and-sweep culler runs in O(pass_count) and doesn't
// degrade with many dead passes.

fn bench_dead_pass_culling(c: &mut Criterion) {
    let mut group = c.benchmark_group("DeadPassCulling");

    for &total_count in &[50, 100, 200, 500] {
        group.bench_with_input(
            BenchmarkId::new("total_passes", total_count),
            &total_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                // Only 10% of passes are alive (reachable from backbuffer)
                let alive_count = count / 10;

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);

                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    // Dead passes: produce textures nobody reads
                    for i in 0..(count - alive_count) {
                        graph.add_pass("DeadPass", |builder: &mut PassBuilder| {
                            let _out = builder.create_texture("DeadTex", bench_desc());
                            (MockNode { tag: i as u32 }, ())
                        });
                    }

                    // Alive chain: linear chain ending at backbuffer
                    let mut current = graph.add_pass("AliveStart", |builder: &mut PassBuilder| {
                        let out = builder.create_texture("AliveTex_0", bench_desc());
                        (MockNode { tag: 1000 }, out)
                    });

                    for i in 1..alive_count {
                        let prev = current;
                        current = graph.add_pass("AliveN", |builder: &mut PassBuilder| {
                            builder.read_texture(prev);
                            let out = builder.create_texture("AliveTex_N", bench_desc());
                            (
                                MockNode {
                                    tag: 1000 + i as u32,
                                },
                                out,
                            )
                        });
                    }

                    graph.add_pass("AliveEnd", |builder: &mut PassBuilder| {
                        builder.read_texture(current);
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    graph.compile_topology();

                    // Force the compiler to keep the compiled graph alive
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 6: FrameArena Allocation Throughput
// ═══════════════════════════════════════════════════════════════════════════
//
// Measures raw arena allocation throughput: alloc + reset cycle.
// This is the foundation of zero-drop node storage.

fn bench_arena_allocation(c: &mut Criterion) {
    let mut group = c.benchmark_group("FrameArena_Allocation");

    for &alloc_count in &[100, 500, 1000, 5000] {
        group.bench_with_input(
            BenchmarkId::from_parameter(alloc_count),
            &alloc_count,
            |b, &count| {
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    for i in 0..count {
                        let ptr = arena.alloc(MockNode { tag: i as u32 });
                        black_box(ptr);
                    }
                    black_box(arena.allocated_bytes());
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 7: Arena Allocation with Borrowing Nodes
// ═══════════════════════════════════════════════════════════════════════════
//
// Tests arena allocation with nodes that carry borrowed references,
// validating the lifetime model doesn't impose hidden overhead.

fn bench_arena_borrowing_nodes(c: &mut Criterion) {
    let shared_data: Vec<u32> = (0..5000).collect();

    c.bench_function("FrameArena_BorrowingNodes_1000", |b| {
        let mut arena = FrameArena::new();

        b.iter(|| {
            arena.reset();
            for i in 0..1000 {
                let ptr = arena.alloc(BorrowingMockNode {
                    data_ref: &shared_data[i],
                });
                black_box(ptr);
            }
            black_box(arena.allocated_bytes());
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 8: Graph Storage Capacity Reuse Across Frames
// ═══════════════════════════════════════════════════════════════════════════
//
// Simulates multiple frames to verify that GraphStorage's Vec capacity
// reuse eliminates heap allocation after the first frame.
// The second and subsequent frames should be as fast or faster than the
// first, proving zero-alloc steady-state operation.

fn bench_multi_frame_capacity_reuse(c: &mut Criterion) {
    let mut group = c.benchmark_group("MultiFrame_CapacityReuse");

    let pass_count = 100;

    // Warm up: run one frame to establish Vec capacity
    let mut storage = GraphStorage::new();
    let mut arena = FrameArena::new();

    {
        arena.reset();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let bb = graph.register_texture("Backbuffer", bench_desc(), true);

        let mut cur = graph.add_pass("P0", |builder: &mut PassBuilder| {
            let out = builder.create_texture("T0", bench_desc());
            (MockNode { tag: 0 }, out)
        });
        for i in 1..pass_count {
            let prev = cur;
            cur = graph.add_pass("PN", |builder: &mut PassBuilder| {
                builder.read_texture(prev);
                let out = builder.create_texture("TN", bench_desc());
                (MockNode { tag: i }, out)
            });
        }
        graph.add_pass("Final", |builder: &mut PassBuilder| {
            builder.read_texture(cur);
            builder.write_texture(bb);
            (MockNode { tag: u32::MAX }, ())
        });
        graph.compile_topology();
    }

    // Now benchmark the steady-state (capacity already allocated)
    group.bench_function("steady_state_100_passes", |b| {
        b.iter(|| {
            arena.reset();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let bb = graph.register_texture("Backbuffer", bench_desc(), true);

            let mut cur = graph.add_pass("P0", |builder: &mut PassBuilder| {
                let out = builder.create_texture("T0", bench_desc());
                (MockNode { tag: 0 }, out)
            });
            for i in 1..pass_count {
                let prev = cur;
                cur = graph.add_pass("PN", |builder: &mut PassBuilder| {
                    builder.read_texture(prev);
                    let out = builder.create_texture("TN", bench_desc());
                    (MockNode { tag: i }, out)
                });
            }
            graph.add_pass("Final", |builder: &mut PassBuilder| {
                builder.read_texture(cur);
                builder.write_texture(bb);
                (MockNode { tag: u32::MAX }, ())
            });
            graph.compile_topology();
            black_box(&graph);
        });
    });

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 9: Side-Effect Pass Interaction
// ═══════════════════════════════════════════════════════════════════════════
//
// Simulates the Shadow Pass pattern: side-effect passes that always execute
// regardless of downstream consumers. Verifies the culler correctly preserves
// side-effect passes while still culling truly dead passes.

fn bench_side_effect_passes(c: &mut Criterion) {
    let mut group = c.benchmark_group("SideEffect_Passes");

    for &count in &[10, 50, 100, 200] {
        group.bench_with_input(BenchmarkId::from_parameter(count), &count, |b, &n| {
            let mut storage = GraphStorage::new();
            let mut arena = FrameArena::new();

            b.iter(|| {
                arena.reset();
                let mut graph = RenderGraph::new(&mut storage, &arena);

                let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                // Half are side-effect passes (like shadow maps)
                for i in 0..n / 2 {
                    graph.add_pass("ShadowPass", |builder: &mut PassBuilder| {
                        builder.mark_side_effect();
                        (MockNode { tag: i as u32 }, ())
                    });
                }

                // Other half form a normal render chain
                let mut cur = graph.add_pass("Opaque", |builder: &mut PassBuilder| {
                    let out = builder.create_texture("Color", bench_desc());
                    (MockNode { tag: 100 }, out)
                });

                for i in 1..(n / 2) {
                    let prev = cur;
                    cur = graph.add_pass("PostFX", |builder: &mut PassBuilder| {
                        builder.read_texture(prev);
                        let out = builder.create_texture("PostTex", bench_desc());
                        (
                            MockNode {
                                tag: 100 + i as u32,
                            },
                            out,
                        )
                    });
                }

                graph.add_pass("Present", |builder: &mut PassBuilder| {
                    builder.read_texture(cur);
                    builder.write_texture(backbuffer);
                    (MockNode { tag: u32::MAX }, ())
                });

                graph.compile_topology();
                black_box(&graph);
            });
        });
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 10: High-Fidelity Pipeline Simulation
// ═══════════════════════════════════════════════════════════════════════════
//
// Simulates the engine's actual HighFidelity rendering pipeline with the
// realistic pass count and topology from the composer:
//   IBL → Shadow → Prepass → SSAO → Opaque → MSAA_Sync
//   → Skybox (relay) → TransmissionCopy → Transparent (relay)
//   → Bloom (downsample chain + upsample) → ToneMap → FXAA → Backbuffer
//
// This is the "real world" benchmark — if this is fast, the engine is fast.

fn bench_high_fidelity_pipeline(c: &mut Criterion) {
    c.bench_function("HighFidelity_FullPipeline", |b| {
        let mut storage = GraphStorage::new();
        let mut arena = FrameArena::new();

        b.iter(|| {
            arena.reset();
            let mut graph = RenderGraph::new(&mut storage, &arena);

            let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

            // 1. Shadow (side-effect, external)
            graph.add_pass("Shadow", |builder: &mut PassBuilder| {
                builder.mark_side_effect();
                (MockNode { tag: 1 }, ())
            });

            // 2. Prepass (creates depth + normals)
            let (depth, normals) = graph.add_pass("Prepass", |builder: &mut PassBuilder| {
                let depth = builder.create_texture("Scene_Depth", bench_desc());
                let normals = builder.create_texture("Scene_Normals", bench_desc());
                (MockNode { tag: 2 }, (depth, normals))
            });

            // 3. SSAO Raw (reads depth + normals)
            let ssao_raw = graph.add_pass("SSAO_Raw", |builder: &mut PassBuilder| {
                builder.read_texture(depth);
                builder.read_texture(normals);
                let out = builder.create_texture("SSAO_Raw", bench_desc());
                (MockNode { tag: 3 }, out)
            });

            // 4. SSAO Blur
            let ssao = graph.add_pass("SSAO_Blur", |builder: &mut PassBuilder| {
                builder.read_texture(ssao_raw);
                let out = builder.create_texture("SSAO", bench_desc());
                (MockNode { tag: 4 }, out)
            });

            // 5. Opaque (reads depth, SSAO)
            let scene_color = graph.add_pass("Opaque", |builder: &mut PassBuilder| {
                builder.read_texture(depth);
                builder.read_texture(ssao);
                let out = builder.create_texture("Scene_Color_HDR", bench_desc());
                (MockNode { tag: 5 }, out)
            });

            // 6. Skybox (relay: mutate scene color)
            let scene_color_sky = graph.add_pass("Skybox", |builder: &mut PassBuilder| {
                let out = builder.mutate_texture(scene_color, "Scene_Color_Sky");
                (MockNode { tag: 6 }, out)
            });

            // 7. Transmission Copy
            let transmission = graph.add_pass("TransmissionCopy", |builder: &mut PassBuilder| {
                builder.read_texture(scene_color_sky);
                let out = builder.create_texture("Transmission", bench_desc());
                (MockNode { tag: 7 }, out)
            });

            // 8. Transparent (relay: mutate scene color, reads transmission + depth)
            let scene_color_transparent =
                graph.add_pass("Transparent", |builder: &mut PassBuilder| {
                    let out = builder.mutate_texture(scene_color_sky, "Scene_Color_Transparent");
                    builder.read_texture(transmission);
                    builder.read_texture(depth);
                    (MockNode { tag: 8 }, out)
                });

            // 9. Bloom Downsample Chain (5 levels)
            let mut bloom_mips = Vec::with_capacity(5);
            let mut bloom_src = scene_color_transparent;
            for i in 0..5 {
                let src = bloom_src;
                let mip = graph.add_pass("Bloom_Down", |builder: &mut PassBuilder| {
                    builder.read_texture(src);
                    let out = builder.create_texture("Bloom_Mip", bench_desc());
                    (MockNode { tag: 10 + i }, out)
                });
                bloom_mips.push(mip);
                bloom_src = mip;
            }

            // 10. Bloom Upsample Chain (4 levels, reads adjacent mips)
            let mut bloom_up = *bloom_mips.last().unwrap();
            for i in (0..4).rev() {
                let up = bloom_up;
                let down = bloom_mips[i];
                bloom_up = graph.add_pass("Bloom_Up", |builder: &mut PassBuilder| {
                    builder.read_texture(up);
                    builder.read_texture(down);
                    let out = builder.create_texture("Bloom_Up", bench_desc());
                    (MockNode { tag: 20 + i as u32 }, out)
                });
            }

            // 11. Bloom Composite
            let bloom_result = graph.add_pass("Bloom_Composite", |builder: &mut PassBuilder| {
                builder.read_texture(scene_color_transparent);
                builder.read_texture(bloom_up);
                let out = builder.create_texture("Bloom_Result", bench_desc());
                (MockNode { tag: 30 }, out)
            });

            // 12. ToneMapping
            let tonemapped = graph.add_pass("ToneMapping", |builder: &mut PassBuilder| {
                builder.read_texture(bloom_result);
                let out = builder.create_texture("ToneMapped", bench_desc());
                (MockNode { tag: 31 }, out)
            });

            // 13. FXAA → Backbuffer
            graph.add_pass("FXAA", |builder: &mut PassBuilder| {
                builder.read_texture(tonemapped);
                builder.write_texture(backbuffer);
                (MockNode { tag: 32 }, ())
            });

            graph.compile_topology();
            black_box(&graph);
        });
    });
}

// ═══════════════════════════════════════════════════════════════════════════
// Targeted Benchmark: Transparent Depth Access
// ═══════════════════════════════════════════════════════════════════════════
// Compares the two exact logical declarations used by Transparent:
//
//   read_only:   read depth_v0 and forward it unchanged
//   depth_write: mutate depth_v0 and forward depth_v1
//
// Opaque deliberately reads depth before Transparent. Consequently the
// depth-write arm exercises the live in-place hazard rebuild, while the
// read-only arm retains the ordinary RAW-only compiler fast path. Both arms
// keep the same pass count, logical-read count, and execution order.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TransparentDepthAccess {
    ReadOnly,
    DepthWrite,
}

impl TransparentDepthAccess {
    const ALL: [Self; 2] = [Self::ReadOnly, Self::DepthWrite];

    #[inline]
    const fn label(self) -> &'static str {
        match self {
            Self::ReadOnly => "read_only",
            Self::DepthWrite => "depth_write",
        }
    }

    #[inline]
    const fn writes_depth(self) -> bool {
        matches!(self, Self::DepthWrite)
    }

    #[inline]
    const fn resources_per_pipeline(self) -> usize {
        if self.writes_depth() { 5 } else { 4 }
    }
}

/// Builds independent production-shaped mini-pipelines:
///
/// `Prepass(depth) -> Opaque(color) -> Transparent(color + active depth) -> Final`.
fn build_transparent_depth_access_topology(
    graph: &mut RenderGraph<'_>,
    pipeline_count: usize,
    access: TransparentDepthAccess,
) {
    for pipeline_index in 0..pipeline_count {
        let tag = pipeline_index as u32;
        let surface = graph.register_texture("TransparentDepth_Surface", bench_desc(), true);

        let depth_v0 = graph.add_pass("TransparentDepth_Prepass", |builder| {
            let depth = builder.create_texture("TransparentDepth_Depth_v0", bench_depth_desc());
            (MockNode { tag }, depth)
        });

        let color_v0 = graph.add_pass("TransparentDepth_Opaque", |builder| {
            builder.read_texture(depth_v0);
            let color = builder.create_texture("TransparentDepth_Color_v0", bench_desc());
            (MockNode { tag }, color)
        });

        let (color_v1, active_depth) = graph.add_pass("TransparentDepth_Transparent", |builder| {
            let color = builder.mutate_texture(color_v0, "TransparentDepth_Color_Transparent");
            let depth = if access.writes_depth() {
                builder.mutate_texture(depth_v0, "TransparentDepth_Depth_Transparent")
            } else {
                builder.read_texture(depth_v0);
                depth_v0
            };
            (MockNode { tag }, (color, depth))
        });

        graph.add_pass("TransparentDepth_Final", |builder| {
            builder.read_texture(color_v1);
            builder.read_texture(active_depth);
            builder.write_texture(surface);
            (MockNode { tag }, ())
        });
    }
}

/// Validate the fixture once outside Criterion's timed loops. This keeps the
/// measured work limited to graph construction/compilation while preventing a
/// benchmark refactor from silently changing the compared topology.
fn verify_transparent_depth_access_topology(pipeline_count: usize, access: TransparentDepthAccess) {
    const PASSES_PER_PIPELINE: usize = 4;
    const READS_PER_PIPELINE: usize = 5;

    let mut storage = GraphStorage::new();
    let arena = FrameArena::new();
    {
        let mut graph = RenderGraph::new(&mut storage, &arena);
        build_transparent_depth_access_topology(&mut graph, pipeline_count, access);
        graph.compile_topology();
    }

    let expected_pass_count = pipeline_count * PASSES_PER_PIPELINE;
    let expected_resource_count = pipeline_count * access.resources_per_pipeline();
    let expected_write_count = pipeline_count * if access.writes_depth() { 5 } else { 4 };
    let expected_alias_count = pipeline_count * if access.writes_depth() { 2 } else { 1 };

    assert_eq!(storage.passes.len(), expected_pass_count);
    assert_eq!(storage.execution_queue.len(), expected_pass_count);
    assert_eq!(storage.resources.len(), expected_resource_count);
    assert_eq!(
        storage
            .passes
            .iter()
            .map(|pass| pass.writes.len())
            .sum::<usize>(),
        expected_write_count
    );
    assert_eq!(
        (0..storage.passes.len())
            .map(|pass_index| storage.pass_reads(pass_index).len())
            .sum::<usize>(),
        pipeline_count * READS_PER_PIPELINE
    );
    assert_eq!(
        storage
            .resources
            .iter()
            .filter(|resource| resource.alias_of.is_some())
            .count(),
        expected_alias_count
    );
    assert!(
        storage
            .resources
            .iter()
            .all(|resource| resource.physical_index.is_none()),
        "topology-only benchmark must not materialize GPU resources"
    );
    assert!(
        storage
            .execution_queue
            .iter()
            .copied()
            .eq(0..expected_pass_count),
        "depth access must not change the production-shaped pass order"
    );

    for pipeline_index in 0..pipeline_count {
        let pass_base = pipeline_index * PASSES_PER_PIPELINE;
        let resource_base = pipeline_index * access.resources_per_pipeline();
        let surface_index = resource_base;
        let depth_v0_index = resource_base + 1;
        let color_v0_index = resource_base + 2;
        let color_v1_index = resource_base + 3;
        let depth_v1_index = access.writes_depth().then_some(resource_base + 4);

        let prepass_index = pass_base;
        let opaque_index = pass_base + 1;
        let transparent_index = pass_base + 2;
        let final_index = pass_base + 3;

        assert_eq!(
            storage.passes[prepass_index].name,
            "TransparentDepth_Prepass"
        );
        assert_eq!(storage.passes[opaque_index].name, "TransparentDepth_Opaque");
        assert_eq!(
            storage.passes[transparent_index].name,
            "TransparentDepth_Transparent"
        );
        assert_eq!(storage.passes[final_index].name, "TransparentDepth_Final");
        assert!(
            storage.passes[pass_base..pass_base + PASSES_PER_PIPELINE]
                .iter()
                .all(|pass| pass.reference_count > 0),
            "all fixture passes must remain DPE-live"
        );

        let surface = &storage.resources[surface_index];
        let depth_v0 = &storage.resources[depth_v0_index];
        let color_v0 = &storage.resources[color_v0_index];
        let color_v1 = &storage.resources[color_v1_index];

        assert!(surface.is_external && surface.is_output_root);
        assert_eq!(surface.producer, Some(final_index));
        assert!(surface.alias_of.is_none());
        assert_eq!(depth_v0.producer, Some(prepass_index));
        assert!(depth_v0.alias_of.is_none());
        assert_eq!(depth_v0.ssa_version(), 0);
        assert_eq!(color_v0.producer, Some(opaque_index));
        assert!(color_v0.alias_of.is_none());
        assert_eq!(color_v0.ssa_version(), 0);
        assert_eq!(color_v1.producer, Some(transparent_index));
        assert_eq!(
            color_v1.alias_of.map(|root| root.index() as usize),
            Some(color_v0_index)
        );
        assert_eq!(color_v1.ssa_version(), 1);

        let expected_depth_v0_consumers = if access.writes_depth() { 2 } else { 3 };
        assert_eq!(depth_v0.consumer_edge_count(), expected_depth_v0_consumers);
        assert_eq!(color_v0.consumer_edge_count(), 1);
        assert_eq!(color_v1.consumer_edge_count(), 1);

        let transparent_reads = storage.pass_reads(transparent_index);
        assert_eq!(transparent_reads.len(), 2);
        assert_eq!(transparent_reads[0].index() as usize, color_v0_index);
        assert_eq!(transparent_reads[1].index() as usize, depth_v0_index);

        let final_reads = storage.pass_reads(final_index);
        assert_eq!(final_reads.len(), 2);
        assert_eq!(final_reads[0].index() as usize, color_v1_index);
        assert_eq!(
            final_reads[1].index() as usize,
            depth_v1_index.unwrap_or(depth_v0_index),
            "Final must consume the exact active depth returned by Transparent"
        );

        if let Some(depth_v1_index) = depth_v1_index {
            let depth_v1 = &storage.resources[depth_v1_index];
            assert_eq!(depth_v1.producer, Some(transparent_index));
            assert_eq!(
                depth_v1.alias_of.map(|root| root.index() as usize),
                Some(depth_v0_index)
            );
            assert_eq!(depth_v1.ssa_version(), 1);
            assert_eq!(depth_v1.consumer_edge_count(), 1);
            assert_eq!(depth_v1.first_use, depth_v0.first_use);
            assert_eq!(depth_v1.last_use, depth_v0.last_use);
        }

        assert_eq!(depth_v0.first_use, prepass_index);
        assert_eq!(depth_v0.last_use, final_index);
        assert_eq!(color_v0.first_use, opaque_index);
        assert_eq!(color_v0.last_use, final_index);
        assert_eq!(color_v1.first_use, color_v0.first_use);
        assert_eq!(color_v1.last_use, color_v0.last_use);

        assert_eq!(storage.passes[prepass_index].writes.len(), 1);
        assert_eq!(storage.passes[opaque_index].writes.len(), 1);
        assert_eq!(
            storage.passes[transparent_index].writes.len(),
            if access.writes_depth() { 2 } else { 1 }
        );
        assert_eq!(storage.passes[final_index].writes.len(), 1);

        assert!(storage.pass_physical_dependencies(prepass_index).is_empty());
        assert_eq!(
            storage.pass_physical_dependencies(opaque_index),
            [prepass_index]
        );
        assert_eq!(
            storage.pass_physical_dependencies(transparent_index),
            [opaque_index, prepass_index]
        );
        if access.writes_depth() {
            assert_eq!(
                storage.pass_physical_dependencies(final_index),
                [transparent_index]
            );
        } else {
            assert_eq!(
                storage.pass_physical_dependencies(final_index),
                [transparent_index, prepass_index]
            );
        }
    }
}

fn bench_transparent_depth_access(c: &mut Criterion) {
    const PIPELINE_COUNTS: &[usize] = &[1, 64, 256];

    let mut group = c.benchmark_group("TransparentDepthAccess");
    group.sample_size(50);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for &pipeline_count in PIPELINE_COUNTS {
        group.throughput(Throughput::Elements(pipeline_count as u64));

        for access in TransparentDepthAccess::ALL {
            verify_transparent_depth_access_topology(pipeline_count, access);

            for (phase, compile_topology) in [("build", false), ("build_and_compile", true)] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{}_{}", access.label(), phase), pipeline_count),
                    &pipeline_count,
                    |b, &count| {
                        let mut storage = GraphStorage::new();
                        let mut arena = FrameArena::new();

                        b.iter(|| {
                            arena.reset();
                            let mut graph = RenderGraph::new(&mut storage, &arena);
                            build_transparent_depth_access_topology(&mut graph, count, access);
                            if compile_topology {
                                graph.compile_topology();
                            }
                            black_box(&graph);
                        });
                    },
                );
            }
        }
    }

    group.finish();
}

// Benchmark 11: Isolated Compilation Phases
//
// Measures build-only vs compile-only costs separately to identify which
// phase dominates. This helps focus optimisation efforts.
fn bench_build_only(c: &mut Criterion) {
    let mut group = c.benchmark_group("Isolated_BuildOnly");

    for &pass_count in &[50, 100, 500] {
        group.bench_with_input(
            BenchmarkId::from_parameter(pass_count),
            &pass_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    let mut cur = graph.add_pass("P0", |builder: &mut PassBuilder| {
                        let out = builder.create_texture("T0", bench_desc());
                        (MockNode { tag: 0 }, out)
                    });
                    for i in 1..count {
                        let prev = cur;
                        cur = graph.add_pass("PN", |builder: &mut PassBuilder| {
                            builder.read_texture(prev);
                            let out = builder.create_texture("TN", bench_desc());
                            (MockNode { tag: i as u32 }, out)
                        });
                    }
                    graph.add_pass("Final", |builder: &mut PassBuilder| {
                        builder.read_texture(cur);
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    // Do NOT compile — only measure build cost
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

fn bench_compile_only(c: &mut Criterion) {
    let mut group = c.benchmark_group("Isolated_CompileOnly");

    for &pass_count in &[50, 100, 500] {
        group.bench_with_input(
            BenchmarkId::from_parameter(pass_count),
            &pass_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                // Pre-build the graph once outside the benchmark loop,
                // then measure _only_ the compile step by rebuilding and
                // timing compile_topology.
                // NOTE: We must rebuild each iteration because compile_topology
                // mutates storage. But we measure the full build+compile and
                // subtract the build-only cost from the group above.
                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);

                    let mut cur = graph.add_pass("P0", |builder: &mut PassBuilder| {
                        let out = builder.create_texture("T0", bench_desc());
                        (MockNode { tag: 0 }, out)
                    });
                    for i in 1..count {
                        let prev = cur;
                        cur = graph.add_pass("PN", |builder: &mut PassBuilder| {
                            builder.read_texture(prev);
                            let out = builder.create_texture("TN", bench_desc());
                            (MockNode { tag: i as u32 }, out)
                        });
                    }
                    graph.add_pass("Final", |builder: &mut PassBuilder| {
                        builder.read_texture(cur);
                        builder.write_texture(backbuffer);
                        (MockNode { tag: u32::MAX }, ())
                    });

                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Benchmark 12: High-Cardinality Asset Texture Topologies
// ═══════════════════════════════════════════════════════════════════════════
//
// Asset textures are logical, lazy external inputs in the runtime graph. The
// resident and cold CPU-only topologies use the benchmark-support seam to
// import distinct synthetic AssetTextureSnapshots, exercising the production
// backing kind, import lookup, producer-free root contract, and post-DPE
// validation without materializing a GPU texture. The legacy baseline keeps
// its historical explicit per-texture producer shape.
//
// Resident / no-mip:
//   N lazy imports ────────────────→ Opaque → Backbuffer
//
// Legacy proxy upload:
//   N proxy Upload producers ──────→ Opaque → Backbuffer
//
// Cold / mip producer:
//   N lazy imports → N Mipmap passes → Opaque → Backbuffer
//
// The cardinality sweeps keep every texture live, measuring the worst normal
// material fan-in without conflating it with dead-import culling. A separate
// fixed-10k group below covers 0%, 10%, and 100% live ratios. The resident
// shape is the target steady-state after removing no-op per-texture upload
// passes; the cold shape retains one real producer for every texture that needs
// mip work.
//
// Each topology has paired measurements:
// - `build`: resource registration and dependency wiring only.
// - `build_and_compile`: the same work plus DPE, dependency construction,
//   topological sorting, and lifetime computation.
//
// Their difference is a useful approximation of compilation cost. They are
// kept as separate Criterion measurements instead of timing compilation with
// `Instant` inside the benchmark loop, which would add timer overhead and make
// the smaller cardinalities noisy.

const ASSET_TEXTURE_COUNTS: &[usize] = &[128, 512, 1_000, 2_000, 5_000, 10_000];

#[derive(Clone, Copy)]
enum AssetTextureTopology {
    ResidentNoMip,
    LegacyProxyUpload,
    ColdMip,
}

fn build_asset_texture_topology(
    graph: &mut RenderGraph<'_>,
    texture_count: usize,
    topology: AssetTextureTopology,
) {
    build_asset_texture_topology_with_live_count(graph, texture_count, texture_count, topology);
}

fn build_asset_texture_topology_with_live_count(
    graph: &mut RenderGraph<'_>,
    texture_count: usize,
    live_texture_count: usize,
    topology: AssetTextureTopology,
) {
    assert!(live_texture_count <= texture_count);
    let backbuffer = graph.register_texture("Backbuffer", bench_desc(), true);
    let mut sampled_textures = Vec::with_capacity(live_texture_count);

    for i in 0..texture_count {
        let sampled = match topology {
            AssetTextureTopology::ResidentNoMip => {
                import_synthetic_asset_texture(graph, "Asset_Texture_Import", i, bench_desc())
            }
            AssetTextureTopology::LegacyProxyUpload => {
                graph.add_pass("Asset_Texture_Upload", |builder| {
                    let proxy = builder.create_texture("Asset_Texture_Proxy", bench_desc());
                    (MockNode { tag: i as u32 }, proxy)
                })
            }
            AssetTextureTopology::ColdMip => {
                let imported =
                    import_synthetic_asset_texture(graph, "Asset_Texture_Import", i, bench_desc());
                graph.add_pass("Asset_Texture_Mipmap_Generation", |builder| {
                    let mip_ready = builder.mutate_texture(imported, "Asset_Texture_MipReady");
                    (MockNode { tag: i as u32 }, mip_ready)
                })
            }
        };
        if i < live_texture_count {
            sampled_textures.push(sampled);
        }
    }

    graph.add_pass("Opaque", |builder| {
        for &texture in &sampled_textures {
            builder.read_texture(texture);
        }
        builder.write_texture(backbuffer);
        (MockNode { tag: u32::MAX }, ())
    });
}

fn configure_high_cardinality_group(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
) {
    // The high-cardinality suites contain many measurements. Bound their
    // per-measurement duration so a full manual run remains practical while
    // retaining Criterion's minimum sample count.
    group.sample_size(10);
    group.warm_up_time(Duration::from_millis(250));
    group.measurement_time(Duration::from_secs(1));
}

fn bench_asset_texture_resident_no_mip(c: &mut Criterion) {
    let mut group = c.benchmark_group("AssetTexture_ResidentNoMip");
    configure_high_cardinality_group(&mut group);

    for &texture_count in ASSET_TEXTURE_COUNTS {
        group.throughput(Throughput::Elements(texture_count as u64));

        group.bench_with_input(
            BenchmarkId::new("build", texture_count),
            &texture_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    build_asset_texture_topology(
                        &mut graph,
                        count,
                        AssetTextureTopology::ResidentNoMip,
                    );
                    black_box(&graph);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("build_and_compile", texture_count),
            &texture_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    build_asset_texture_topology(
                        &mut graph,
                        count,
                        AssetTextureTopology::ResidentNoMip,
                    );
                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

/// Baseline for the removed one-pass-per-texture proxy architecture.
///
/// Only the end-to-end measurement is retained because it is the number that
/// should be compared with `AssetTexture_ResidentNoMip/build_and_compile`.
/// It includes both the cost of constructing the redundant pass records and
/// the compiler work induced by their N extra nodes and N dependency edges.
fn bench_asset_texture_legacy_proxy_upload(c: &mut Criterion) {
    let mut group = c.benchmark_group("AssetTexture_LegacyProxyUpload");
    configure_high_cardinality_group(&mut group);

    for &texture_count in ASSET_TEXTURE_COUNTS {
        group.throughput(Throughput::Elements(texture_count as u64));
        group.bench_with_input(
            BenchmarkId::new("build_and_compile", texture_count),
            &texture_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    build_asset_texture_topology(
                        &mut graph,
                        count,
                        AssetTextureTopology::LegacyProxyUpload,
                    );
                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

fn bench_asset_texture_cold_mip(c: &mut Criterion) {
    let mut group = c.benchmark_group("AssetTexture_ColdMip");
    configure_high_cardinality_group(&mut group);

    for &texture_count in ASSET_TEXTURE_COUNTS {
        group.throughput(Throughput::Elements(texture_count as u64));

        group.bench_with_input(
            BenchmarkId::new("build", texture_count),
            &texture_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    build_asset_texture_topology(&mut graph, count, AssetTextureTopology::ColdMip);
                    black_box(&graph);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("build_and_compile", texture_count),
            &texture_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    build_asset_texture_topology(&mut graph, count, AssetTextureTopology::ColdMip);
                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

fn bench_asset_texture_dpe_live_ratio(c: &mut Criterion) {
    const TEXTURE_COUNT: usize = 10_000;
    const LIVE_RATIOS: &[(&str, usize)] = &[
        ("live_0_percent", 0),
        ("live_10_percent", TEXTURE_COUNT / 10),
        ("live_100_percent", TEXTURE_COUNT),
    ];
    const SHAPES: &[(&str, AssetTextureTopology)] = &[
        ("resident", AssetTextureTopology::ResidentNoMip),
        ("legacy_proxy", AssetTextureTopology::LegacyProxyUpload),
        ("cold_mip", AssetTextureTopology::ColdMip),
    ];

    let mut group = c.benchmark_group("AssetTexture_DpeLiveRatio_10k");
    configure_high_cardinality_group(&mut group);
    group.throughput(Throughput::Elements(TEXTURE_COUNT as u64));

    for &(shape, topology) in SHAPES {
        for &(ratio, live_texture_count) in LIVE_RATIOS {
            let input = (topology, live_texture_count);
            group.bench_with_input(
                BenchmarkId::new(shape, ratio),
                &input,
                |b, &(topology, live_count)| {
                    let mut storage = GraphStorage::new();
                    let mut arena = FrameArena::new();

                    b.iter(|| {
                        arena.reset();
                        let mut graph = RenderGraph::new(&mut storage, &arena);
                        build_asset_texture_topology_with_live_count(
                            &mut graph,
                            TEXTURE_COUNT,
                            live_count,
                            topology,
                        );
                        graph.compile_topology();
                        black_box(&graph);
                    });
                },
            );
        }
    }

    group.finish();
}

/// Stresses the realistic sparse-hazard shape: a high-cardinality texture
/// graph plus one old-version reader registered after its in-place writer.
/// This keeps the correctness path visible in CPU compile benchmarks without
/// turning every unrelated asset chain into a version hazard.
fn bench_asset_texture_sparse_version_hazard(c: &mut Criterion) {
    const TEXTURE_COUNT: usize = 10_000;

    let mut group = c.benchmark_group("AssetTexture_SparseVersionHazard_10k");
    configure_high_cardinality_group(&mut group);
    group.throughput(Throughput::Elements(TEXTURE_COUNT as u64));

    group.bench_function("cold_mip", |b| {
        let mut storage = GraphStorage::new();
        let mut arena = FrameArena::new();

        b.iter(|| {
            arena.reset();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            build_asset_texture_topology(&mut graph, TEXTURE_COUNT, AssetTextureTopology::ColdMip);

            let color_v0 = graph.add_pass("HazardWriter", |builder| {
                let output = builder.create_texture("HazardColor_v0", bench_desc());
                (MockNode { tag: 1 }, output)
            });
            let color_v1 = graph.add_pass("HazardMutator", |builder| {
                let output = builder.mutate_texture(color_v0, "HazardColor_v1");
                (MockNode { tag: 2 }, output)
            });
            graph.add_pass("HazardOldReader", |builder| {
                builder.read_texture(color_v0);
                builder.mark_side_effect();
                (MockNode { tag: 3 }, ())
            });
            graph.add_pass("HazardFinal", |builder| {
                builder.read_texture(color_v1);
                builder.mark_side_effect();
                (MockNode { tag: 4 }, ())
            });

            graph.compile_topology();
            black_box(&graph);
        });
    });

    group.finish();
}

/// Measures the exact production-shaped forwarding fast path: each pair has
/// one transient producer and one marked 1R/1W present node that contracts onto
/// its own DPE output root.
fn bench_pure_forwarding_fold(c: &mut Criterion) {
    const PAIR_COUNTS: &[usize] = &[1, 64, 256];

    let mut group = c.benchmark_group("PureForwardingFold");
    configure_high_cardinality_group(&mut group);

    for &pair_count in PAIR_COUNTS {
        group.throughput(Throughput::Elements((pair_count * 2) as u64));
        group.bench_with_input(
            BenchmarkId::new("build_and_compile", pair_count),
            &pair_count,
            |b, &count| {
                let mut storage = GraphStorage::new();
                let mut arena = FrameArena::new();

                b.iter(|| {
                    arena.reset();
                    let mut graph = RenderGraph::new(&mut storage, &arena);
                    for pair_index in 0..count {
                        let surface = graph.register_texture("Forward_Surface", bench_desc(), true);
                        let source = graph.add_pass("Forward_Producer", |builder| {
                            let output = builder.create_texture("Forward_Source", bench_desc());
                            (
                                MockNode {
                                    tag: pair_index as u32,
                                },
                                output,
                            )
                        });
                        graph.add_pass("Forward_Present", |builder| {
                            builder.read_texture(source);
                            let output =
                                builder.replace_texture(surface, "Forward_Surface_Present");
                            builder.mark_pure_forwarding();
                            (
                                MockNode {
                                    tag: pair_index as u32,
                                },
                                output,
                            )
                        });
                    }
                    graph.compile_topology();
                    black_box(&graph);
                });
            },
        );
    }

    group.finish();
}

// ═══════════════════════════════════════════════════════════════════════════
// Register all benchmark groups
// ═══════════════════════════════════════════════════════════════════════════

criterion_group!(
    benches,
    bench_linear_chain_build_and_compile,
    bench_fan_in_topology,
    bench_diamond_dag,
    bench_alias_relay_chain,
    bench_dead_pass_culling,
    bench_arena_allocation,
    bench_arena_borrowing_nodes,
    bench_multi_frame_capacity_reuse,
    bench_side_effect_passes,
    bench_high_fidelity_pipeline,
    bench_transparent_depth_access,
    bench_build_only,
    bench_compile_only,
    bench_asset_texture_resident_no_mip,
    bench_asset_texture_legacy_proxy_upload,
    bench_asset_texture_cold_mip,
    bench_asset_texture_dpe_live_ratio,
    bench_asset_texture_sparse_version_hazard,
    bench_pure_forwarding_fold,
);
criterion_main!(benches);
