# Render Graph: A Declarative, SSA-based Compiler

Modern graphics APIs give developers unprecedented control over GPU resources and synchronization. But that control comes at a price. Once a renderer needs to handle a chain of complex effects, it's easy to drown in managing resource lifetimes, memory barriers, and transient allocations.

One of Myth Engine's core strengths is a built-in **strict, declarative Render Dependency Graph (RDG) compiler based on SSA (Static Single Assignment)**.

## 1. Core Idea: A Strict SSA Architecture

A RenderGraph should not be just a HashMap for sharing textures; it should be a **compiler**.

Myth's RDG is rooted in **SSA** from compiler design: *each variable is assigned exactly once*. In traditional rendering, a pass might "bind a texture and draw into it in place." In Myth's SSA architecture, a logical resource (`TextureNodeId`) is strictly immutable.

**How do we handle Read-Modify-Write?**
We introduce the concept of **aliasing**:
when a pass needs to modify a texture, it consumes the previous logical version and produces a **new** logical version. The graph compiler understands this topological chain and guarantees that, at the physical level, **they point to the same physical GPU memory**.

```rust
// Load-preserving attachment update: the new version aliases the old backing.
let surface = graph.add_pass("Overlay", |builder| {
    let target = builder.mutate_texture(surface, "Surface_With_Overlay");
    (OverlayNode { target }, target)
});

// Sampled fullscreen transform: input and output must be distinct.
let post = graph.add_pass("Post_FX", |builder| {
    builder.read_texture(input);
    let output = builder.create_texture("Post_FX_Output", output_desc);
    (PostFxNode { input, output }, output)
});
```

`mutate_texture` declares the old-version read and new-version write and
inherits the descriptor and physical backing. `replace_texture` creates the
same explicit in-place alias but declares a complete overwrite with no logical
read of the old contents. Both chains must remain linear: every later operation
uses the newest returned handle, never a branch from an older version. A pass
that samples an input while writing a fullscreen result must create a distinct
output, as above; it must not sample and attach two versions of one backing.

## 2. Compile-Time Optimization and Materialization

Topology compilation and physical work are deliberately separate. The
renderer-managed frame lifecycle is:

```mermaid
flowchart LR
    A[Build graph<br/>built-ins + hooks] --> B[Compile topology<br/>fold / DPE / order / lifetimes]
    B --> C[Acquire and late-bind<br/>window or headless target]
    C --> D[Materialize<br/>DPE-live resources]
    D --> E[Prepare + finalize]
    E --> F[Record commands]
    F --> G[Queue submit]
    G --> H[Publish submitted state<br/>after_submit hooks]
    H --> I[Drop graph<br/>release window surface view]
    I --> J[Window present]
```

The topology barrier is CPU-only and runs before waiting for a swap-chain
image. If target acquisition fails, the attempt ends without transient
materialization, pass preparation, command recording, or submission. Headless
frames follow the same chain but have no final window-present operation.

After every late external placeholder has been bound, materialization allocates
only DPE-live transient roots and propagates each root allocation to its
explicit SSA versions. Live lazy scene, global, persistent, and asset imports
are also resolved on demand; only then are the surviving passes prepared.

`FrameComposer` owns the compile barrier for renderer-managed graphs. Custom
hooks may declare resources and passes, but calling a public compile method on
their graph view fails fast so later hooks and built-in passes cannot be
excluded. Low-level standalone graphs created with `GraphStorage`,
`FrameArena`, and `RenderGraph::new` retain public `compile_topology` and
`compile` authority; `compile` performs topology compilation plus transient
materialization, not queue submission. Compilation is a one-shot transition:
even a validation panic after entering the barrier makes that attempt terminal,
so callers must discard the graph rather than edit and retry it.

During graph setup, passes declare logical reads, writes, aliases, and resource
usages; topology compilation derives dependencies and execution order. Command
recording only encodes the compiled live passes. `wgpu` validates the actual
physical usages and performs backend-specific resource-state transitions.
Graph-aware prepare uploads first validate the `BufferNodeId` against its
logical descriptor; this layer does not hand-author Vulkan/D3D barriers.

Through this architecture, the engine can derive several low-level decisions automatically:

### Automatic Memory Aliasing

In a complex post-processing pipeline, logically distinct immutable resources
with compatible descriptors and non-overlapping lifetimes can share one
transient GPU allocation. This reduces peak transient VRAM; external,
incompatible, or simultaneously live resources remain separate.

`COPY_DST` is intentionally conservative. A transient allocation request with
that usage can reuse only a backing that was idle at frame start, so two
independent prepare-upload destinations cannot overwrite each other before
execution; cross-frame reuse remains enabled. A later GPU-only buffer request
may still reuse a compatible `COPY_DST`-capable backing after the uploaded
root's execution lifetime expires. Extra physical usage bits and power-of-two
padding never extend the later buffer's logical permissions or range. Explicit
`mutate` / `replace` SSA versions continue to share one backing and cannot be
prepare-upload destinations because all prepare copies precede execution.

### External Resources and Prepare Uploads

`import_external_texture` and `import_external_buffer` are non-owning imports.
Their descriptors are caller assertions about the physical backing, and the
referenced `Tracked` resource must outlive the graph. Import one canonical
logical root for each physical or overlapping backing and thread its SSA handle
through every access; unrelated imports hide hazards that the compiler cannot
infer. The window/headless output uses an internal late-bound variant: its
logical descriptor participates in topology compilation first, then the exact
frame view is attached after acquisition and before materialization.

Pass preparation uploads RDG buffers through the ID-addressed
`PrepareContext::write_buffer` / `with_buffer_write` methods. They require the
current pass to be the version-0 logical node's producer and validate logical
`COPY_DST`, alignment, and range before resolving its physical backing.
`RdgQueueWrites` remains the owner-thread-only transactional escape hatch for
unmanaged physical buffers; it validates only the physical destination.
Prepare-time raw resolution of RDG buffers is crate-private, so public custom
passes cannot compose that escape hatch with pooled graph memory. Normally both
paths encode staging copies into the graph's command buffer and discard them
with an abandoned attempt. WebGPU applications on WebKit defer the uploads in
CPU memory and issue ordered queue writes immediately before submission, after
preflight succeeds. To diagnose a WebGPU upload issue in a browser, set
`myth_upload_backend` in the app URL to `queue`, `staging` or `auto`. The
renderer reads this option when it initializes its upload backend.

`BufferUploadContext` warms persistent caches. Its writes may survive an
aborted graph. Choose one of these upload paths for a given physical resource
during a frame attempt.

### Dead Pass Elimination (DPE)

Configuration-disabled features are normally omitted while the graph is built.
DPE additionally removes passes that were declared but cannot reach the latest
terminal external output and were not marked with `mark_side_effect`, together
with dependencies that serve only those dead branches. Culled work receives no
physical transient allocation, preparation, or GPU command recording.

### Capacity-Reusing Per-Frame Compilation

Myth opts for a **per-frame rebuild** strategy.
`FrameArena` stores pass payloads, while retained `Vec` and `BinaryHeap`
capacity reduces steady-state allocator traffic. `compile_topology` performs
DPE, a priority-queue topological sort, demand collection, and lifetime
analysis; physical pool acquisition happens later during materialization. A
larger frame may still grow retained storage, and the conservative topology
bound includes an $O(V \log V)$ priority-queue term.

Each `RenderGraph<'frame>` is a borrowed view over exactly one frame attempt.
Every `ResourceNodeId` carries that attempt's identity and must never be cached
for a later frame. Starting the next graph clears the prior attempt and assigns
a new identity while retaining `GraphStorage` capacities. `FrameArena` does not
run destructors for pass payloads, so a `PassNode` may contain frame borrows and
`Copy`/no-`Drop` data, but not values that require destruction.

### Diagnose missing work and measure frame cost

After a render attempt, inspect `Renderer::latest_rdg_diagnostics()`. Record
`attempt_id()`, `outcome()`, `phase()`, `live_passes()`, and
`queue_submitted()` together. Zero-sized and uninitialized renderer calls
leave the previous snapshot in place. For a window, `presented()` records a
separate surface operation. GPU completion requires separate GPU timing or
readback evidence.

- A declared pass that was removed by DPE needs a consumer of its output or
  a real externally observable effect declared with `mark_side_effect`.
  `prepare` and `execute` run only for live passes.
- An application hook that depends on submitted work can use
  `after_submit`. Queue acceptance is irreversible. When the outcome is
  `PostSubmitPublicationFailed`, GPU work already ran or is queued while the
  affected logical history or cache may need recovery.
- When comparing GPU-driven variants, log which submission family actually
  used which backend. `GpuDrivenMode::Off` is the default CPU-direct path.
  `Auto` can choose different backends for different cohorts and views, and
  `Required` reports unsupported cases as failed attempts.

For profiling builds, enable `rdg_bench_support`. Compare CPU phase times
from `phase_elapsed_ns()` separately from the asynchronous device timestamp
samples in `latest_rdg_gpu_timings()`. GPU sampling is disabled by default
and depends on adapter support. Match samples by their frame identity and
record skipped attempts separately from completed frames. Keep settings,
scene, resolution, and device fixed when comparing revisions.

## 3. Inspecting the current topology

Call `Renderer::dump_graph_mermaid()` after rendering to get a compact graph
for that frame. Use `dump_graph_mermaid_with_mode(MermaidDumpMode::Full)` to
inspect every logical resource edge. Compact mode groups the lazy asset
textures used by each pass.

In this simplified example, tone mapping writes the first surface version.
The overlay pass loads that version and produces a new version of the same
backing. Single arrows show data dependencies. Double arrows show explicit
in-place aliases. The diagram tracks logical versions and their dependencies.

```mermaid
flowchart LR
    Shade["Opaque shading"] -->|"HDR scene color"| ToneMap["Tone mapping"]
    ToneMap ==>|"Surface version"| Overlay["Overlay"]
    Overlay -->|"Latest surface version"| Output["Window output"]
```
