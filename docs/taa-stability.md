# TAA stability contracts

TAA resolves opaque surfaces and the background before CAS, world markers,
Gaussian splats and transparent geometry. The latter layers use a separate
unjittered opaque depth raster. The original jittered depth remains the source
for temporal history and the screen-space passes that run before TAA.
CPU and GPU culling use a conservative frustum enclosing both raster grids so
the extra pass cannot lose thin objects at viewport edges.

## Reprojection

- Motion XY is current minus previous **unjittered** UV. Motion Z is the
  previous device depth of the same surface, including previous rigid, skin and
  morph transforms. W records validity. The texture is `Rgba16Float`.
- Reject invalid clip positions before perspective division. Other consumers
  reading only XY receive a finite out-of-screen sentinel for invalid motion.
- For a selected raster candidate at `u`, raw depth history is queried at
  `u - velocity - current_jitter_uv + previous_jitter_uv`. Resolved color
  history uses `output_uv - velocity`.
- Predict and reconstruct depth in the **previous** camera using its inverse
  view-projection. Comparing current and previous camera depth directly would
  reject valid camera/object movement. Test the 2x2 footprint without filtering
  unrelated depths; account for quantization on both sides of the half-float
  predicted depth, including values rounded to the near plane.
- Preserve the center candidate on depth ties and clamp integer neighborhood
  coordinates explicitly. Background pixels use their own reprojection and
  reject previous geometry instead of inheriting a nearby object's motion.
- Perspective world skies use a direction transform with camera translation
  removed. Planar and solid backgrounds use screen coordinates. Orthographic
  world skies conservatively use current color; they do not yet accumulate
  directional history.

## Color and coverage

History remains linear HDR. Catmull-Rom reconstruction runs in HDR and
is bounded by the sampled range before compression. Compression, inversion and
the half-float output share a finite domain through 65504. The YCoCg clip uses
positive divisors, including constant black and grayscale neighborhoods.
Neighborhood moments use offsets from the center color to avoid cancellation
and near-one summation errors; bright compression uses the complementary form
`1 - 1 / (1 + c)` to reduce GPU reciprocal-multiply rounding before inversion.

Valid moving history keeps at least `min(feedback_weight, 0.8)` history weight.
Depth/viewport/camera-cut rejection is independent of this setting. Defaults
remain feedback 0.90 and CAS intensity 0.5; set sharpening to zero while
evaluating temporal artifacts. CAS's existing HDR response is unchanged.

Built-in masked Physical, Phong and Unlit materials share base-map UV selection,
UV transformation, material alpha, vertex alpha, texture alpha and opacity with
the depth and shadow shaders. Non-masked Unlit retains its existing behavior.
Custom geometry displacement or custom material coverage still needs a matching
depth/shadow implementation.

## Regression commands

```text
cargo test -p myth_render --lib taa_ -- --test-threads=1
cargo test -p myth_render --lib material_coverage_tests
cargo test --test screen_space_headless -- --test-threads=1
cargo test --test taa_headless -- --test-threads=1
```

The crate-local tests run the actual WGSL on a headless GPU, including production
half-float attachments. They check the `[0,100,100,100]` red HDR edge, highlights
through 65000, grayscale, clipping domain, viewport edges, camera cuts,
disocclusion, differing current/previous depth, jitter offsets, background
reprojection and orthographic near-plane quantization. CPU matrix tests check
camera translation, rotation, projection changes and uniform packing. Material
tests validate the generated main/depth/shadow shader variants.

The full-engine coverage fixture holds a transparent plane against an opaque
sloped plane and compares 16 jittered frames to an unjittered reference. It
exercises CPU and Auto GPU submission. Another fixture checks masked material,
vertex and opacity factors together with transformed UV1 sampling, so incorrect
depth writes cannot be hidden by a discarded color fragment.

For visual acceptance, compare CAS off and the configured intensity in the
same scene: slowly pan HDR emitters and reflective edges; move a foreground
object across a detailed background; render masked foliage with UV1, transformed
UVs and vertex alpha; hold a glass/opaque intersection still over the jitter
cycle; rotate a high-contrast sky. Also resize, switch cameras and alternate
views. Synthetic contracts do not establish perceptual quality in every scene,
and shading animation without matching geometric motion can still leave trails.

## Cost

The motion payload adds four bytes per pixel. A live unjittered depth prepass adds
a depth target and another opaque geometry raster, while reusing GPU culling and
indirect argument streams. CPU, GPU and hybrid submission paths use the same
unjittered projection and retain masked-material coverage. Its depth becomes the
late-layer and post-process depth; the earlier jittered Hi-Z is not published
alongside that replacement. History color and depth retain their existing commit
and isolation rules. Measure the complete frame on representative scenes before
claiming a performance improvement.


## Follow-up: shared screen-space contracts

See [screen-space stability](screen-space-stability.md) for SSR/SSGI material,
projection, reduced-resolution sampling and Hi-Z conventions.

Post-TAA depth is now requested by visible transparency, laid-out markers,
Gaussian rendering, scene-depth helpers, depth debug views, or custom hooks.
Single-sample empty transparency returns the original handles; empty MSAA
transparency retains its final resolve. Existing `add_custom_pass` hooks keep
output-grid depth. Color-only hooks may use `add_custom_pass_with_depth` with
`HookDepthRequirement::None` and must not sample scene depth.

With CAS enabled, TAA returns its clean history to CAS as a read-only input.
CAS writes a separate output, removing the intermediate full-size color copy.
Without CAS the isolation copy remains, protecting history from late in-place
writes. Depth archival and successful-submit publication are unchanged.
