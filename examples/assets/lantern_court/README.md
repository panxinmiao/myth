# Lantern Court runtime assets

`lantern_court.glb` is an original Myth Engine scene, authored in Blender 5.2.1. It contains the architecture, twenty-eight named light anchors, twenty-eight independently controlled diffusers, and embedded original basalt roughness/normal textures. Runtime lighting comes from `examples/support/lantern_court.rs`.

The shared `myth_orrery/studio.hdr` is original Myth studio lighting. No third-party assets or lighting bakes are used. Assets follow the repository's MIT OR Apache-2.0 licensing.

`asset_manifest.json` records provenance, SHA-256, geometry counts, light positions and rendering budgets. Editable Blender sources and the deterministic generator remain in the local Git-ignored `.local-showcase/lantern_court/` authoring directory.
