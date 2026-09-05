# Retained helper surfaces

`RetainedHelperMesh::new(Vec<HelperMeshFace>)` validates and owns immutable
world-space quad geometry. Share its `Arc` in `HelperMeshInstance`s attached to
`HelperBatch::meshes`; update instance TRS, linear color, opacity and line width
without recreating the mesh. Normal transforms support non-uniform scale.

The renderer clips chunk AABBs and admits at most 80,000 faces per frame. Each
resident mesh/instance pair owns one immutable GPU geometry buffer; only a
224-byte parameter buffer changes each frame. Uploads go through the shared
upload coordinator, including the WebKit deferred Queue compatibility path.
Hidden/culled geometry is released from this cache and uploaded again if it
returns; this is bounded residency, not an unbounded historical cache.

Filled meshes use a private reverse-Z nearest-surface prepass and one alpha
color pass. `wireframe` renders only quad perimeters (no triangle diagonal),
without scene occlusion. Both modes are double-sided terminal overlays and are
excluded from clean captures, post-processing and temporal history. Immediate
interactive gizmos draw above these surfaces. This first retained backend does
not implement scene-depth-tested or X-ray depth-faded geometry.

Regression coverage in `myth_render::renderer::tests` checks both render paths,
filled/wire pixels, immutable CPU/GPU stamps across style/TRS updates, capture
exclusion, and cache release. Geometry is display-only; physics, authoring,
collision extraction and cache persistence belong to callers.
