# Bistro exterior runtime assets

Prepared from NVIDIA ORCA's official Amazon Lumberyard Bistro v5.2 archive.
See [ATTRIBUTION.md](ATTRIBUTION.md), [SOURCE_README.txt](SOURCE_README.txt), and
[SOURCE_LICENSE.txt](SOURCE_LICENSE.txt) for the original source and license.

The 352 MiB `bistro_exterior.glb` and `environment.hdr` are external runtime
assets, excluded from Git and Git LFS. The repository keeps the conversion recipe,
source notices, checksums, camera/light metadata and lighting presets. A fresh
checkout needs the runtime assets installed locally before the Bistro viewer runs.
Existing local copies can stay in this directory; Git ignores them.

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

The default output is this local directory. To prepare a complete package outside
the repository, give the **Bistro directory** as `--output-dir`:

```powershell
python scripts/prepare-bistro-assets.py --blender E:\blender\blender.exe --output-dir E:/MythAssets/bistro
cargo run -p showcase --bin bistro --release -- --assets E:/MythAssets
```

The viewer's `--assets` value is the **parent** of `bistro`. The resulting layout is:

```text
E:/MythAssets/bistro/
  bistro_exterior.glb
  environment.hdr
  scene_manifest.json
  conversion_report.json
  lighting/scheme-1.json
  lighting/scheme-2.json
  ATTRIBUTION.md
  SOURCE_README.txt
  SOURCE_LICENSE.txt
  SOURCE_CHANGELOG.txt
```

For a new external package, preparation seeds the camera metadata and both lighting
presets from the repository. Existing camera calibration and lighting preset files
are preserved. The generated manifest and conversion report describe the prepared
outputs. All Blender workers receive the same output directory. When installing
an already prepared package, keep these small files alongside its GLB and HDR;
copying only the two binary files does not provide the full scene configuration.


To update only the analytical light rig after a recipe change, preserving the
existing calibrated camera and all GLB/HDR/texture outputs:

```powershell
python scripts/prepare-bistro-assets.py --manifest-only
# Add --output-dir E:/MythAssets/bistro to update an external package.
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
