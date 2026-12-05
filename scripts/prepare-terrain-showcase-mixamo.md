# Local Mixamo FBX preparation

`prepare-terrain-showcase-mixamo.py` imports files obtained by the user from their
own Mixamo account. It does not access accounts or download assets. It requires
Blender **5.2.1 LTS** and Python's standard library. Output must be outside the
repository or in `.local-showcase`; it grants no asset redistribution rights.

Download one **With Skin** FBX for the chosen character as the canonical model.
Keep that character selected for every animation download. Motion-only FBXs
must have exactly the same bones, parent hierarchy, rest transforms, armature
object transforms, units and coordinate metadata. Matching `mixamorig` names
alone is insufficient. Incompatible files are rejected instead of retargeted.
The canonical FBX's original skin and rest skeleton remain in use.

Run from the repository root. Set `$blender` to the executable found on `PATH`
or its installed path.

```powershell
python scripts/prepare-terrain-showcase-mixamo.py --example-manifest
python scripts/prepare-terrain-showcase-mixamo.py --example-manifest --six-roles
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-manifest.json --validate-manifest
$blender = (Get-Command blender -CommandType Application).Source
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-manifest.json --blender $blender --output-dir .local-showcase/characters/mixamo
```

Templates print to stdout and contain placeholders, not real asset identities.
Save the selected template locally, fill every placeholder, and use actual file
SHA-256 values. Relative paths are resolved against the manifest directory.
`--validate-manifest` checks the schema and local file hashes only; its output
explicitly says that FBX compatibility and animation quality remain unverified.

For each source, record the exact imported armature object, source FPS and action
name. Import uses the installed **legacy FBX importer** with `anim_offset=0`,
automatic bone orientation disabled and no added/deleted bones. Action frame
ranges refer to that timeline, including fractional frames if present. A
multi-slot action also requires its exact `slot` identifier. Error messages list
imported action names and slots when selection is ambiguous. Native FPS is read
by Blender from the FBX and checked against the declaration; it is never assumed
to be 24 FPS. Uniform baking changes sample density, not clip duration. The
exported GLB duration is checked before publishing.
Fractional source FPS is conservatively rejected because the pinned legacy
importer's fractional timebase needs separate verification; normal integer
Mixamo download rates are supported.

`normalization` is one constant parent transform. Declare the forward axis in
the **imported Blender Z-up scene**, the meters per imported Blender unit and
the bone used for horizontal centering. The importer already honors FBX unit
metadata; the additional scale is commonly 1, but must be checked against the
actual imported asset. Rest-pose mesh floor becomes zero and glTF export
produces Y-up, +Z-forward coordinates. No bones or vertices are re-authored to
achieve this normalization.

Ground clips support two horizontal policies:

- `in_place`: retain the complete native pelvis sway and bounce; reject more
  than 3 cm of endpoint travel after unit conversion.
- `remove_linear_horizontal`: remove only the line between the root's first
  and last horizontal positions. Cyclic sway remains. Curved travel needs
  separate preparation; this option is not a general root-motion extractor.
- Air/landing segments can explicitly use `preserve` for audited non-travelling
  horizontal pelvis balance over planted feet. Subtracting that balance as if
  it were locomotion would introduce sole sliding.

The selected root-motion bone must be a root bone. There is no per-frame floor
clamp, IK, automatic rest-pose conversion or inferred mapping. Walk/run stride
distance and left-contact phase must be measured for these exact clips and
entered under `gait`, with the measurement description. These inputs still need
speed/foot-slide calibration in the engine. The profile's walk/run movement
speeds equal the measured stride divided by the original cycle duration, so
native-rate gait review does not force every source to run at 4.2 m/s.

Source skin vertices must have at most four nonzero bone influences and weights
already summing to one within 1e-4. Unsupported inputs are rejected instead of
truncated or reweighted. This verifies preparation preconditions; final glTF
weight encoding/normalization equivalence still needs source-vs-export checking.
Profile mesh counts include every primitive of every instantiated mesh node;
the runtime bone count refers to the first exported skin palette. The audit
lists all palette sizes and explicitly reports if they differ.

An optional `foot_contact` object can request exact support samples of the first
exported garment mesh: `mesh_index: 0` and `foot_joint_names` with explicit
`left` / `right` bone-name arrays. The selected mesh must contain both weighted
feet, use the shared skin palette, and fit the runtime's 8192-point limit. Every
vertex of that mesh is included; no sparse support approximation is introduced.
The resulting SHA-bound `foot-contact.json` explicitly covers that complete
garment/boot mesh, not every mesh of the avatar. Other body parts and native
source/export contact still require independent review.

Jump/air/land are enabled only when **all six roles** are supplied. Every air
segment needs explicit event boundaries: `takeoff` / `airborne_begin`,
`stable_begin` / `stable_end`, or `contact` / `recovered`. Each pair must match
its selected range. The current controller starts physics immediately, so
`jump_start` starts at takeoff rather than playing a long crouch after liftoff.
The profile sets `animation.native_timing=true`: takeoff and full landing
recovery play at their native duration, up to 2 seconds. The final authored
`animation.landing_blend_out_seconds` portion fades into the next gait. Set
`clips.airborne.loop` explicitly: a real closed falling-idle cycle may loop;
a selected portion of a complete jump must use `false` to play once and hold,
instead of replaying the takeoff. An unsupported longer source is rejected
rather than compressed. Source event labels still need real pose review.
No absent air role is synthesized or borrowed from another animation library.

Air segments must declare vertical mode `in_place` (an explicit assertion that
the source has no global flight trajectory), or `remove_trajectory`. The latter
requires `samples_frame_height_m: [[frame, height], ...]`, increasing and covering
the entire segment. These are measured global flight heights relative to the
canonical floor, not arbitrary per-frame hip heights; removing an entire pelvis
track would destroy local compression and bounce. The declared envelope is
interpolated and subtracted while physics owns world flight. Ground clips can
use `preserve`. Automatic ballistic fitting is intentionally absent.
Declared in-place takeoff/air loops are rejected if the sampled root has more
than 5 cm vertical excursion or 1 cm endpoint drift. This is a conservative
guard, not a proof of root-motion semantics. A measured decomposition must
record the inferred flight envelope and retain local residual motion; a
zero-height envelope after established contact preserves native landing
compression and recovery.

The resulting GLB, profile, source manifest, audit and asset lock are prepared in
an isolated directory, then published without overwriting conflicting files.
The audit records direct same-rig matrix comparisons, unit normalization and
removed root motion. It does **not** establish FBX-vs-export skin accuracy,
transition quality, correct loop seams, GPU rendering or native input acceptance.
Those require the real downloaded FBXs and actual Myth comparison/operation.
The synthetic API smoke fixture is not a Mixamo motion or a visual acceptance
result.
