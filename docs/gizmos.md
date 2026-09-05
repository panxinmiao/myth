# Native helpers and gizmos

## Contract

`myth::gizmos` is a generic, platform-independent engine facility, not a
Gaussian/Platform special case. `myth_gizmos` depends only on math and POD
types. `myth_scene` owns transient helper batches; `myth_render` draws them
with the current unjittered camera in a terminal overlay. No DOM/CSS camera
polling is involved.

The initial deliverable includes thick line/point helpers, filled quads, axes, oriented
bounds, circles, grids and camera frusta, plus translation (axes and planes),
rotation rings, positive uniform scale and six-face box editing. Selection
IDs, node hierarchy, undo history and serialization stay with the host.

Input uses physical viewport pixels, with an explicit pixels-per-point style
factor. Hit testing and rendering use the same clipped primitives. A drag
freezes its reference view/target and emits start-relative deltas; begin,
update, commit and cancel are separate. The host consumes input before Orbit
and cancels on focus loss, content replacement, pointer cancellation and
resize. Idle drawing always uses the camera of the frame being rendered.

Helpers do not write scene depth or pretend to solve partial Gaussian occlusion.
`HelperDepthMode::Overlay` remains always visible. `Surface` uses private helper
depth to suppress rear-layer transparency, independent of scene depth.
The one-shot frame capture branches before helpers;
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
transient, separate from scene mutation/history. Empty, disabled and trivially
culled batches allocate no GPU resources. The combined per-view budget is
131,072 primitives (six vertices each); excess input is deterministically
omitted. CPU buffers use the common upload coordinator, retaining the WebKit
Queue compatibility path.

## Filled bounds faces

`HelperBatch::quad([Vec3; 4], color)` draws a double-sided, convex planar face
with perimeter-ordered world corners. Invalid/non-planar/concave/degenerate
faces fail closed during tessellation. Fills retain homogeneous clip-space W:
the GPU clips the two triangles at the near/eye planes and viewport, even if
all corners individually fail point projection. They still use six vertices
per primitive; no unbounded clipped-polygon expansion or new upload path is
introduced. Generic callers order transparent fills back-to-front, then submit
their outlines and handles. Quad fills alone never create a gizmo hit region.

The Bounds tool now draws all six transformed faces with a subdued common tint.
`GizmoStyle::bounds_face_opacity` defaults to `[0.04, 0.12, 0.18]` for idle,
hovered and dragged faces. Values must be finite within `[0,1]`; zero can disable
a fill without changing its handle. Hovering a center handle highlights that
whole face and thickens its four edges. Drag takes priority over hover; preview
bounds move the faces immediately and cancellation restores the original box.
Convex-box exit/back faces precede entry/front faces for the current unjittered
perspective or orthographic view (center-depth sorting alone fails on elongated
boxes), with reverse-Z depth as a stable secondary key. Fills draw before
all edges and center handles. Only center handles claim Bounds gestures, leaving
face interiors available to Orbit. This remains Overlay, not scene-depth/XRay.

## Surface overviews

Set `HelperBatch::depth_mode` to `HelperDepthMode::Surface` for a translucent
nearest-shell overview. All Surface batches share a private reverse-Z depth
prepass, then blend only depth-equal fragments. They render before Overlay
batches, so handles stay accessible. Coplanar caller duplicates still blend:
callers should deduplicate geometry. This is self-occlusion, **not** scene-depth
testing, Gaussian visibility, or an XRay mode. No surface geometry means no
private depth attachment. Both layers share the existing primitive ceiling.

`box_union_surface(cells, max_faces)` removes internal faces of non-overlapping
AABBs in the same exact coordinate grid, including partial coarse/fine
interfaces, then merges adjacent coplanar rectangles. At most 4,096 cells and
16,384 faces/intermediate fragments are admitted; invalid, overlapping or
excessive inputs return `None`. Callers can fall back to wire boxes. Build this
geometry when data changes, not every frame. Mixed/conservative proxy cells
must not be presented as occupied solid surfaces. `helper_surface_color`
provides optional fixed-world directional contrast, not scene lighting.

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

Verification: 41 math/geometry/interaction integration tests, three example
history tests, Scene mutation-isolation test, and four real-GPU renderer tests
cover same-frame camera/jitter behavior, buffer growth, clean capture and
empty visibility. HighFidelity MSAA and TAA paths are exercised. An existing
BasicForward 4× MSAA color/depth sample-count mismatch occurs before helpers;
the BasicForward example and helper tests use its supported single-sample path.
The renderer library contains 701 tests with the `3dgs` feature. Review regressions
cover thick strokes at viewport edges and edge-on planes stealing axis hits.
`HelperView` keeps its matrix/inverse immutable as one validated snapshot.
Platform integration separately exercises streamed Gaussian crop and authoring
transactions. No cloud rollout is implied by the engine change alone.
