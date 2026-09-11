# Lumen Tides — original architecture

Original architecture modelled for Myth Engine in Blender 5.2.1: nine twisting
porcelain ribs, an uninterrupted S-shaped nacre bridge, jointed obsidian paving,
bronze details, and a fractured sun at the end of the nave.

`lumen_tides.glb` contains geometry and PBR materials. It uses metres and glTF's
Y-up convention. The model requires `EXT_meshopt_compression`; the showcase
package enables Myth's `gltf-meshopt` feature.

The moving light field is created by the adjacent showcase implementation, not
stored as thousands of GLB light nodes. A shared WGSL function determines the
positions and colours of both GPU-generated point lights and visible motes.
There are no baked illumination maps. The ceramic sun aperture has an emissive
material; real local illumination comes from the GPU light field.

Gallery covers and media are rendered with Myth Engine.

Author: Myth Engine contributors. Original geometry and material values are
dedicated under **CC0-1.0**. No external models or textures were used.
`asset_manifest.json` records geometry statistics and the exported GLB SHA-256.
