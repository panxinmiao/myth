# Bistro exterior runtime assets

Prepared from NVIDIA ORCA's official Amazon Lumberyard Bistro v5.2 archive.
See [ATTRIBUTION.md](ATTRIBUTION.md), [SOURCE_README.txt](SOURCE_README.txt), and
[SOURCE_LICENSE.txt](SOURCE_LICENSE.txt) for the original source and license.

The 352 MiB `bistro_exterior.glb` is tracked with **Git LFS**, scoped to this
file. After cloning or switching to the `bistro` branch, use `git lfs pull` if
the working copy contains a small LFS pointer instead of the model. The recipe
below is also available to rebuild it from the pinned official source archive.

- `bistro_exterior.glb`: full exterior geometry, 132 PBR materials, 172 shared
  embedded PNG images. Geometry is in metres, right-handed, Y up.
- `environment.hdr`: the archive's HDRI Haven environment resized to 1024 x 512,
  retaining linear HDR radiance for low-intensity night IBL.
- `scene_manifest.json`: the reconstructed reference-facing camera, the original
  source camera, and lights derived from connected emissive mesh components.
  Awning/cornice fixtures use downward spotlights aimed from area-weighted
  source surface normals; small decorative bulbs use short-range point lights.
  Three emissive glass panes in each hanging lantern share one point light.
  The source's separate pole/glass emitter meshes are matched only for the
  audited streetlamp material pair within 0.5 m; 28 duplicate analytic lights
  are removed, with aliases retained for provenance. String bulbs stay separate.
  Building-mounted lamps use local downward spots while freestanding lamps
  retain omnidirectional light. The pharmacy sign and pink string bulbs use
  saturated green/magenta night emission matching the reference direction.
- `conversion_report.json`: archive/runtime SHA-256 hashes, actual triangle
  counts, and explicit normal, alpha and occlusion conversion policies.

The source README declares 2,832,120 exterior triangles. Blender imports
2,829,226; independent GLB index/node counts match that imported total exactly.
The recipe retains all geometry imported by Blender and does not decimate it.

Source BC5 normal maps contain only X/Y: the conversion flips DirectX green,
reconstructs positive Z, and stores linear RGB normals. Source `Specular` G/B
become roughness/metalness. Its universally zero R channel is treated as unset
AO, preserving neutral occlusion rather than turning the scene black. Exterior
glazing retains its source opaque appearance; cutout foliage, letters, curtains
and lamp surfaces use alpha masking. This is a raster night adaptation, with
analytic local lights in addition to visible emissive surfaces.

To rebuild, put the official archive at
`.local-showcase/bistro/Bistro_v5_2.zip` after downloading from
<https://developer.nvidia.com/bistro>. The recipe verifies the pinned archive and
FBX hashes. Use Blender 5.2.1 LTS and Python with Pillow and NumPy:

```powershell
python scripts/prepare-bistro-assets.py --blender E:\blender\blender.exe
```

To update only the analytical light rig after a recipe change, preserving the
existing calibrated camera and all GLB/HDR/texture outputs:

```powershell
python scripts/prepare-bistro-assets.py --manifest-only
```

On this Windows workstation, the verified Python containing Pillow and NumPy
is the bundled workspace runtime (the system Python does not contain Pillow):

```powershell
& 'C:\Users\Panxm\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe' scripts/prepare-bistro-assets.py --blender E:\blender\blender.exe
```

The default texture maximum is 1024 pixels, approximately 1.13 GiB decoded RGBA
with mipmaps for all nonconstant maps. Raw 2k source textures and intermediate
geometry stay in the ignored `.local-showcase/bistro` directory. For a deliberate
texture-quality variant, pass `--max-texture-size 2048`; this increases decoded
image memory substantially. `--skip-textures` reuses only caches matching the
current normal-conversion recipe and requested texture-size limit.
