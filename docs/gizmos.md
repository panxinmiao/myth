# Native helpers and gizmos

## Contract

`myth::gizmos` is a generic, platform-independent engine facility, not a
Gaussian/Platform special case. `myth_gizmos` depends only on math and POD
types. `myth_scene` owns transient helper batches; `myth_render` draws them
with the current unjittered camera in a terminal overlay. No DOM/CSS camera
polling is involved.

The initial deliverable includes thick line/point helpers, axes, oriented
bounds, circles, grids and camera frusta, plus translation (axes and planes),
rotation rings, positive uniform scale and six-face box editing. Selection
IDs, node hierarchy, undo history and serialization stay with the host.

Input uses physical viewport pixels, with an explicit pixels-per-point style
factor. Hit testing and rendering use the same clipped primitives. A drag
freezes its reference view/target and emits start-relative deltas; begin,
update, commit and cancel are separate. The host consumes input before Orbit
and cancels on focus loss, content replacement, pointer cancellation and
resize. Idle drawing always uses the camera of the frame being rendered.

Always-visible helper overlay is intentional in this first version. It is not
a collision mesh, does not write scene depth, and does not pretend to solve
partial Gaussian occlusion. The one-shot frame capture branches before helpers;
direct headless `readback_pixels()` intentionally reads the displayed surface
and includes helpers. Disable/clear batches for a clean direct export. Helpers
never enter temporal history. Native/WASM share geometry and interaction.

## Minimal drawing

```rust,no_run
use myth::gizmos::HelperBatch;
use myth::math::{Mat4, Vec3, Vec4};

let mut helpers = HelperBatch::default();
helpers.axes(Mat4::IDENTITY, 1.0, 2.0);
helpers.wire_box(-Vec3::ONE, Vec3::ONE, Mat4::IDENTITY,
    Vec4::new(1.0, 0.7, 0.1, 1.0), 2.0);
// scene.replace_helper_batches(vec![helpers]);
```

Colors are linear straight-alpha RGBA, clamped to [0,1]. Draw intent is
transient, separate from scene mutation/history. Empty, disabled and fully
clipped batches allocate no GPU resources. The combined per-view budget is
131,072 primitives (six vertices each); excess input is deterministically
omitted. CPU buffers use the common upload coordinator, retaining the WebKit
Queue compatibility path.

## Interaction ownership

Construct `GizmoConfig` with an application ID, tool mode, world/local axes,
positive-scale TRS, an explicit world-space pivot, optional local bounds and
`GizmoStyle`. Use a content-bounds center for a centered editing pivot; it
need not be the resource origin.

Call `Gizmo::begin` with the last successfully presented unjittered
`HelperView`. A successful Begin consumes the press. Feed the same pointer's
positions into `update`, and apply each delta to the host's frozen snapshot,
not its previous preview. Release commits one history item. `finish(false)`
restores identity/original bounds. Mode/target replacement is rejected while
dragging: the host must explicitly finish or cancel first. Drawing uses the
current render view, with a retained preview delta, rather than a sampled
asynchronous camera.

Translation includes axes and plane handles. Rotation accumulates across the
±π seam and supports multiple turns. Uniform scale remains positive. Bounds
editing accounts for target rotation and non-uniform scale, and cannot cross
the opposite face. Mirroring, shearing, per-axis scaling and scene hierarchy
policy are deliberately not implicitly invented by the tool.

The example demonstrates input arbitration, focus/resize cancellation and
host-owned undo. A raw tool deliberately knows nothing about window focus,
pointer IDs or database persistence; adapters must maintain those lifetimes.

## Verification and integration

Run the dependency-free Mesh example:

```powershell
cargo run --example gizmo_helpers --no-default-features --features winit
```

W/E/R/B select translate/rotate/uniform scale/bounds; L switches world/local,
Shift snaps, Escape cancels, Ctrl+Z/Y undo/redo. Empty-space drags orbit. The B
tool changes host-owned box bounds and maps a Mesh into them; it does not
pretend to implement arbitrary Mesh topology cropping.

Verification: 34 math/geometry/interaction integration tests, three example
history tests, Scene mutation-isolation test, and three real-GPU renderer tests
cover same-frame camera/jitter behavior, buffer growth, clean capture and
empty visibility. HighFidelity MSAA and TAA paths are exercised. An existing
BasicForward 4× MSAA color/depth sample-count mismatch occurs before helpers;
the BasicForward example and helper tests use its supported single-sample path.
All 700 renderer library tests with the `3dgs` feature pass. Review regressions
cover thick strokes at viewport edges and edge-on planes stealing axis hits.
`HelperView` keeps its matrix/inverse immutable as one validated snapshot.
Platform integration separately exercises streamed Gaussian crop and authoring
transactions. No cloud rollout is implied by the engine change alone.
