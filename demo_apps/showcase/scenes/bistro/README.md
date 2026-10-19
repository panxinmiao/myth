# Bistro Night

Desktop Myth viewer for the Amazon Lumberyard Bistro exterior. The converted
asset, source-derived fixture positions, reference camera and low-intensity HDR
environment are loaded from `examples/assets/bistro/`.

![Bistro Night with explicitly enabled TAA, rendered by Myth in a native desktop window](preview-temporal.png)

From the repository root:

```powershell
cargo run -p showcase --bin bistro --release
```

Normal startup uses **FXAA**. TAA is an explicit comparison with `--aa taa`;
the preview above shows that optional TAA path.

## Saved lighting schemes

![Scheme 1 (left) and scheme 2 (right), same native camera and default FXAA](preview-lighting-schemes.jpg)

Startup selects **scheme 1**, the preserved original night lighting. The native
window has a small selector at the bottom left. Click **方案一 / 方案二**, or press
**1 / 2**; **H** hides or shows the panel. Switching keeps the camera and AA mode.
Pointer or keyboard input owned by the panel pauses free-flight camera input.

**Scheme 2** approaches the supplied Filament reference image: darker upper
facades, less colored spill and lantern emission, localized street illumination,
and warm haze that fades in beyond the foreground. It is an image-based lighting
study, not a reconstruction of Filament's original renderer settings.

The complete presets are saved in `examples/assets/bistro/lighting/scheme-1.json`
and `scheme-2.json`. Each stores absolute light intensities, shadows, environment,
sky, tone mapping, screen-space effects, bloom, height haze, and emissive material
values. `source_light_scale` records provenance; it is already included in the
saved fixture intensities. Materials restore from the first loaded original and
lights reuse their named nodes, so repeated switches do not accumulate edits.

```powershell
cargo run -p showcase --bin bistro --release -- --lighting 2
```

`--lighting-dir PATH` selects a different directory containing the same two file
names. Explicit lighting CLI overrides apply to both in-memory schemes without
rewriting the saved files. `--light-scale 0.5` is the original calibration; other
values scale the saved fixture intensities relative to that calibration.
The +/- exposure adjustment is temporary and selecting another scheme restores
that scheme's saved exposure. An explicit TAA camera cut rejects the previous
lighting history on a scheme change.

Scene PNG captures contain the final scene before the UI overlay, for clean
lighting comparisons. Capture JSON snapshots the selected scheme, actual lights,
camera and fog before GPU submission, including when readback completes later.

To verify repeated native switches with a fixed camera and default FXAA:

```powershell
.\target\release\bistro.exe --warmup-frames 128 --capture-frames 160 --capture-step 1 --motion-test --motion-start 1000 --lighting-switch-test --capture target/bistro-captures/lighting-repro/frame.png --exit-after-capture
python scripts/compare-bistro-lighting.py --sequence target/bistro-captures/lighting-repro --output target/bistro-captures/lighting-repro/report.json
```

The diagnostic alternates schemes every 32 rendered capture frames, using the
same apply function as the selector. The report checks consecutive submissions,
stable camera/AA, named node reuse, bounded scene growth and state restoration,
and measures image differences after repeated switches. This is an application
switching harness; native button input is verified separately.

On 2026-10-20, 160 consecutive native 1600×1020 FXAA captures verified the five
scheme blocks above, with 128 warmup frames. Camera and AA stayed unchanged;
the fixture pool stabilized at 149 nodes after the first scheme-2 switch.
Returning to scheme 1 differed by 0.00043 mean RGB display codes out of 255;
the two settled scheme-2 windows were pixel-identical. A real scene/material
state test also verified stable light IDs, absolute emissive restoration and
correct downward spotlight directions over repeated switches.

An additional 96 native TAA captures checked the 1→2→1 transition. The first
switched frames were much closer to the new scheme's FXAA image than the old
one, and inspection found no obvious retained old lighting. This is a history
invalidation smoke check, not a zero-ghosting or general TAA quality claim.
Actual desktop input verified both buttons, 1/2, H, F12 and Escape. The final
UI shows only the AA mode name; the scene capture excludes the overlay.

Evidence is under `target/bistro-captures/lighting-schemes/`:
`validation-final.json`, `validation-fxaa.json`, `validation-taa.json`,
`validation-fxaa-contact-sheet.png`, `ui-scheme-2.jpg`, and the two native
frame directories. Scheme 2 remains an approximation: cafe window warmth and
the lantern emission shape still differ from the supplied reference.

The initial camera is authored to approach the supplied reference: cafe on the
right, pharmacy farther down the street, and a warm foreground against a cool
night sky. `scene_manifest.json` also retains the original source camera.
Four approximate image landmarks (streetlamp top/base, menu board and Vespa)
determine the reference pose; a half-metre advance clears an original metal
trim immediately in front of the fitted camera.

Hold the right mouse button to look around. WASD moves, Space/Q rises/lowers,
Shift moves faster, and Ctrl moves slower. R restores the reference camera;
plus/minus adjusts exposure; P prints the current camera; F12 saves a PNG and
capture metadata to `target/bistro-captures/`; Escape closes the viewer. Free
flight is unconstrained by geometry.

## Reproducible native capture

```powershell
cargo run -p showcase --bin bistro --release -- --width 1280 --height 816 --capture target/bistro-captures/native.png --exit-after-capture
```

The native application loads the full model and dependent textures, waits for
the environment to be published, warms 48 frames, then requests an asynchronous
readback of the next successfully submitted final-LDR frame. It closes only
after the PNG and adjacent JSON have been saved. Loading errors, a 300-second
loading deadline, readback errors, and closing before capture completion make
the command fail. The JSON records the actual image dimensions, source mode,
camera pose, settings and submitted frame.

The same scene and rendering code can be used offscreen for quick iterations:

```powershell
cargo run -p showcase --bin bistro --release -- --headless --width 960 --height 612 --capture target/bistro-captures/iteration.png
```

Offscreen images are labeled `headless-final-ldr` in their metadata. They are
additional rendering evidence; the native capture command runs a real desktop
window.

Use `--help` for all options. Camera and lighting can be tuned without rebuilding:
`--eye x,y,z`, `--target x,y,z`, `--fov DEGREES`, `--exposure VALUE`,
`--environment-intensity VALUE`, `--light-scale VALUE`, `--moon-intensity VALUE`,
`--fog-density VALUE`, `--fog-ground METERS`, `--no-ssao`, `--no-ssr`, and
`--ssgi`. SSGI is an optional comparison and is disabled in the reference preset.
`--aa taa|fxaa|none`, `--taa-feedback VALUE`, and `--taa-sharpen VALUE`
allow antialiasing comparisons. FXAA remains the default; explicitly selected
TAA uses history weight 0.95 and CAS 0.5. The engine's general `TaaSettings`
default remains 0.9. `--bloom-strength 0` isolates luminous surfaces from bloom.
`--light-step-test` disables fixture lights on capture frames 16–47, then
restores them, for a controlled history-invalidation check.
`--distance-decay 0` compares range-only illumination with the preset's
inverse-square point/spot lights (`2`). The default 1280×816 logical window
closely matches the reference aspect; native screenshots use physical pixels.

## Optional TAA and continuous-frame verification

The remaining thin bright feature was a narrow lit wire near a distant bulb,
not the bulb itself or a moving-camera trail. Its raster coverage could vanish
at some jitter phases, so a single previous depth sample could not establish
the same foreground surface. Increasing the search footprint or removing
bloom did not resolve that missing coverage.

For a conservatively supported static scene, the resolve now waits for nine
stable frames, then accumulates fixed-grid point history in linear HDR with a
256-sample budget. Eligibility requires an unchanged camera and CPU scene
content, including geometry, material uniforms, image/texture versions,
lighting, environment and renderer settings. Any camera or content change
immediately invalidates this static accumulation and returns to ordinary TAA.
Unsupported dynamic features and custom producers retain the ordinary path.
Trusted shader templates and matching prepared asset evidence are required;
authored SceneFrame contents must remain immutable during publication.

The ordinary path retains sharp current reconstruction, conservative depth
rejection, tighter clipping during motion, and eight frames of detail recovery
after camera motion. The static path addresses missing subpixel coverage
without borrowing a background surface's depth or applying fullscreen blur.

On 2026-10-19, 608 native captures covered two static camera poses, motion,
light changes, free flight and default FXAA. Static comparisons used
1600×1020 output, 256 ready-frame warmup and 32 consecutive frames. Both sides
explicitly used TAA 0.95 / CAS 0.5; the baseline is the previous repaired TAA,
not the original implementation from the first investigation.

| Static comparison | Temporal luma std reduction | Adjacent-frame change reduction | Mean-image detail/brightness |
| --- | ---: | ---: | --- |
| Endpoint, whole image | 84.458% | 94.369% | Spatial gradient ratio 1.04866 |
| Endpoint thin-wire ROI `(943,394,9,9)` | 98.952% | 99.632% | Mean display luma +2.202% |
| Reference camera, whole image | 84.388% | See reference report | See reference report |

Luma measurements use display-encoded PNG values. The ROI did not achieve
stability by simply dimming the wire, but these measurements do not prove
scene-linear energy conservation. Spatial gradient is only a detail proxy.
An independent finite 2× endpoint reference, downsampled in linear sRGB,
reduced image RMSE from 5.752334 to 5.629800 display codes and gradient RMSE
from 6.731307 to 6.533768. Finite sampling limits the accuracy of this detail
reference.

A separate 128-frame sequence contains 17 stationary, 47 moving and 64
stopped frames. Moving frames are excluded from flicker statistics. The first
64 stopped frames include convergence: temporal std was 1.46% above baseline,
while adjacent-frame change fell 30.19%. This is not a zero-flicker claim.
The final 16 stopped frames improved against the independent endpoint detail
reference. An 80-frame light-step sequence switched fixtures off on frames
16–47, then restored them; the first off-frame wire peak differed from the
settled off-state by 0.298 display codes. Authored emissive surfaces and
post-TAA haze remain present, so this tests invalidation rather than a complete
lights-out scene. A separate 32-frame free-flight capture had zero pose drift,
and a 32-frame default launch confirmed that FXAA remains selected.
An additional 80-frame baseline light-step capture confirms the prior TAA also
recovers brightness gradually after fixtures return: the first restored frame
means are 43.269 before and 43.303 after, versus approximately 52 once mature.
This response delay remains; the static flicker improvement does not imply
instant convergence after lighting or camera changes.

41 distinct related checks passed: 39 selected by `taa_`, one additional
history-domain transition check and one camera interpolation check. One opt-in
GPU timestamp benchmark remained ignored. Current evidence is under
`target/bistro-captures/taa-emissive/`:

- `validation-final.json`: consolidated measurements, checks and hashes.
- `endpoint-validation.json`, `reference-validation.json` and
  `reference-detail-validation.json`: stationary and approximate detail checks.
- `motion-validation.json`, `light-step-validation.json`,
  `freeflight-validation.json` and `fxaa-default-validation.json`: behavior checks.
- `thin-wire-comparison.mp4`, `native-endpoint-comparison.mp4`,
  `native-motion-comparison.mp4`, `native-light-step.mp4` and
  `native-light-step-comparison.mp4`: visual comparisons;
  encoded playback is not a runtime FPS measurement.

Earlier results remain in `target/bistro-captures/taa-fix/validation-final.json`
and `target/bistro-captures/flicker/`; they describe earlier resolves and are
not mixed into the percentages above.

To reproduce the endpoint comparison after building the release viewer, use
these PowerShell commands. The locally retained baseline shader is
`target/bistro-captures/taa-emissive/before.wgsl`. New `temporal-repro` folders
preserve the recorded evidence.

```powershell
$common = @('--aa', 'taa', '--taa-feedback', '0.95', '--taa-sharpen', '0.5', '--width', '1280', '--height', '816', '--warmup-frames', '256', '--capture-step', '1', '--exit-after-capture')
$locked = @('--capture-frames', '32', '--motion-test', '--motion-start', '1000')
$endpoint = @('--eye', '-19.8638,4.1275,4.939', '--target', '-8.2838,4.3958,-11.3653', '--fov', '43.7059')
& .\target\release\bistro.exe @common @locked @endpoint --taa-shader target/bistro-captures/taa-emissive/before.wgsl --capture target/bistro-captures/temporal-repro/endpoint-before/frame.png
& .\target\release\bistro.exe @common @locked @endpoint --capture target/bistro-captures/temporal-repro/endpoint-after/frame.png

$motion = @('--capture-frames', '128', '--motion-test', '--motion-start', '16', '--motion-frames', '48', '--motion-offset', '0.25,0,0')
& .\target\release\bistro.exe @common @motion --taa-shader target/bistro-captures/taa-emissive/before.wgsl --capture target/bistro-captures/temporal-repro/motion-before/frame.png
& .\target\release\bistro.exe @common @motion --capture target/bistro-captures/temporal-repro/motion-after/frame.png
& .\target\release\bistro.exe @common @endpoint --capture-frames 80 --motion-test --motion-start 1000 --light-step-test --capture target/bistro-captures/temporal-repro/light-step/frame.png
```

`--capture-step 1` waits for asynchronous readback without rendering another
view, then captures the next rendered frame. PNG/JSON sidecars record actual
submitted frames and camera poses. The 1280×816 logical native window produced
1600×1020 images at 125% desktop scaling; the ROI coordinates above apply to
that physical size. Motion and light steps use rendered frame counts rather
than wall-clock timing. Headless mode shares this logic but is labeled
separately in capture metadata.

Recheck with Python containing Pillow and NumPy:

```powershell
python scripts/compare-bistro-temporal.py --before target/bistro-captures/temporal-repro/endpoint-before --after target/bistro-captures/temporal-repro/endpoint-after --roi thin-wire:943,394,9,9 --roi bulb-and-wire:939,390,45,30 --output target/bistro-captures/temporal-repro/endpoint-validation.json
python scripts/compare-bistro-temporal.py --before target/bistro-captures/temporal-repro/motion-before --after target/bistro-captures/temporal-repro/motion-after --output target/bistro-captures/temporal-repro/motion-validation.json
```

The script checks matching poses, dimensions, lighting/fog settings, ready
assets, warmup and consecutive submissions, and records PNG/JSON SHA256 values.
It excludes moving frames and reports ROIs separately. Light-step captures
require their dedicated segmented analysis and are rejected by this stationary
comparison script. Different loading times can start runs at different Halton
phases, so stationary comparisons cover complete 16-frame cycles.

## Rendering scope

The viewer uses the HighFidelity pipeline, clustered local lights, a directional
moon light, physical materials, HDR environment lighting, default FXAA
(optional TAA), SSAO, SSR, ACES tone mapping and bloom. Local fixture positions,
colors and downward store spotlight directions come from the asset preparation manifest. At most
six local lights cast shadows. Visible luminous diffusers do not shadow their
own interior light source. The atmospheric pass integrates height fog with a
bounded set of unshadowed local scattering lights; it is an approximation and
does not provide volumetric shadowing. SSR and SSGI use screen-space evidence.

## Asset credit

Amazon Lumberyard Bistro, Amazon Lumberyard, provided through
[NVIDIA ORCA](https://developer.nvidia.com/orca/amazon-lumberyard-bistro), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The asset preparation
converts the exterior to glTF, resizes textures and the environment, and authors
the night camera and lighting. See `examples/assets/bistro/` for the source
license, attribution and conversion manifest.
