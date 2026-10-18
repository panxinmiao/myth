#!/usr/bin/env python3
"""Prepare the CC0 Mudeater traveler with baked, in-place locomotion.

Requires Blender 5.2.1 LTS for byte-reproducible export. No add-ons, accounts or
external Python packages are required. Sources and derived output are pinned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "examples/assets/characters/mudeater-traveler"
MODEL = "Traveler-locomotion.glb"
SOURCE_URL = "https://opengameart.org/sites/default/files/mudeater.blend"
SOURCE_PAGE = "https://opengameart.org/content/mudeater-animated"
SOURCE_SHA = "7811ebdf63ab96baeba03d427376005008d0949af8014a3e4e57d2daa9e71b3a"
ANIMATION_URL = "https://opengameart.org/sites/default/files/universal_animation_librarystandard.zip"
ANIMATION_PAGE = "https://opengameart.org/content/universal-animation-library"
ANIMATION_SHA = "18ff1a7215f4852b320203e8aaf02a1578b5c8eef9027fbaedfcedc7b85a3ac2"
ANIMATION_MEMBER = "Animation Library[Standard]/Godot/AnimationLibrary_Godot_Standard.glb"
ANIMATION_GLB_SHA = "1b7bf67866360665426bb99e4c71bd619f19b408453c24e30f0c3071601eee5c"
PREPARED_SHA = "abe5779e8d4ccaf0e1edf14d7b8ebd8092194b7318549631e75ae2d82c2069e0"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fetch(url, path, expected, local=None):
    if local:
        data = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read(32 * 1024 * 1024 + 1)
    require(len(data) <= 32 * 1024 * 1024, f"Source exceeds 32 MiB: {url}")
    require(sha(data) == expected, f"Source hash mismatch: {url}")
    path.write_bytes(data)


def publish(path, data):
    """Atomically create a new file; never replace an existing different file."""
    if path.exists():
        require(path.is_file() and path.read_bytes() == data, f"Conflicting output preserved: {path}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".myth-traveler-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            if os.name == "nt":
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        except FileExistsError:
            require(path.is_file() and path.read_bytes() == data, f"Conflicting output preserved: {path}")
    finally:
        temporary.unlink(missing_ok=True)


def blender_worker(args):
    import bpy
    from mathutils import Matrix, Vector

    require(bpy.app.version == (5, 2, 1), "Rebuild requires Blender 5.2.1 LTS")
    require(sha(args.source.read_bytes()) == SOURCE_SHA, "Mudeater source hash mismatch")
    require(sha(args.animation_source.read_bytes()) == ANIMATION_GLB_SHA, "Animation library GLB hash mismatch")
    bpy.ops.wm.open_mainfile(filepath=str(args.source.resolve()))
    scene = bpy.context.scene
    scene.render.fps = 24
    scene.render.fps_base = 1.0
    original = bpy.data.objects["Armature"]
    meshes = [bpy.data.objects[n] for n in ("Body", "Cloth1", "Cloth2", "Eyes", "Hair")]
    bones = list(original.data.bones)
    rest = {b.name: b.matrix_local.copy() for b in bones}
    parents = {b.name: b.parent.name if b.parent else None for b in bones}
    # The source uses detached IK foot chains. A clean FK hierarchy keeps feet
    # attached to the shins after retargeting; native baked matrices are preserved.
    for side in ("L", "R"):
        parents[f"foot_{side}"] = f"lowerleg_{side}"
    weighted = {g.name for o in meshes for g in o.vertex_groups if g.name in parents}
    retained = set(weighted)
    for name in list(retained):
        while parents[name]:
            name = parents[name]
            retained.add(name)
    retained.discard("leg_L")
    retained.discard("leg_R")
    ordered = []
    def order(name):
        if name not in retained or name in ordered:
            return
        if parents[name]:
            order(parents[name])
        ordered.append(name)
    for b in bones:
        order(b.name)

    def action_set(rig, action):
        rig.animation_data_create()
        rig.animation_data.action = action
        if action.slots:
            rig.animation_data.action_slot = action.slots[0]
        for track in rig.animation_data.nla_tracks:
            track.mute = True

    native_samples = {}
    for output, source in (("Idle", "Idle.Submissive.000"), ("Walking_A", "Walk.Male.L")):
        action = bpy.data.actions[source]
        action_set(original, action)
        samples = []
        for frame in range(round(action.frame_range[0]), round(action.frame_range[1]) + 1):
            scene.frame_set(frame)
            bpy.context.view_layer.update()
            samples.append({n: original.pose.bones[n].matrix.copy() for n in ordered})
        native_samples[output] = samples

    data = bpy.data.armatures.new("TravelerSkeleton")
    rig = bpy.data.objects.new("Traveler", data)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    for name in ordered:
        source = original.data.bones[name]
        b = data.edit_bones.new(name)
        b.head = source.head_local
        b.tail = source.tail_local
        b.matrix = source.matrix_local
        if parents[name]:
            b.parent = data.edit_bones[parents[name]]
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in meshes:
        o.parent = rig
        for m in o.modifiers:
            if m.type == "ARMATURE":
                m.object = rig

    # Blender 2.7 texture slots do not survive as usable glTF material nodes.
    # Reconnect the packed author textures to plain metallic/roughness PBR.
    configs = {
        "MmudeaterSkin.001": ("caucasian-male-young.png.001", "Normal", .82, False),
        "Bags": ("Bags", "Bags-normal.png", .9, False),
        "MmudeaterShortsleeveMat": ("shirt", "shirt-normal.png", .88, False),
        "Hair": ("hair-color.png.001", None, .9, True),
    }
    for name, (color, normal, roughness, hair) in configs.items():
        material = bpy.data.materials[name]
        material.use_nodes = True
        material.node_tree.nodes.clear()
        nodes = material.node_tree.nodes
        links = material.node_tree.links
        out = nodes.new("ShaderNodeOutputMaterial")
        pbr = nodes.new("ShaderNodeBsdfPrincipled")
        pbr.inputs["Metallic"].default_value = 0.0
        pbr.inputs["Roughness"].default_value = roughness
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images[color]
        links.new(tex.outputs["Color"], pbr.inputs["Base Color"])
        if normal:
            ntex = nodes.new("ShaderNodeTexImage")
            ntex.image = bpy.data.images[normal]
            ntex.image.colorspace_settings.name = "Non-Color"
            nmap = nodes.new("ShaderNodeNormalMap")
            links.new(ntex.outputs["Color"], nmap.inputs["Color"])
            links.new(nmap.outputs["Normal"], pbr.inputs["Normal"])
        if hair:
            mask = nodes.new("ShaderNodeTexImage")
            mask.image = bpy.data.images["hair.png.001"]
            links.new(mask.outputs["Color"], pbr.inputs["Alpha"])
            material.surface_render_method = "DITHERED"
            material.use_transparency_overlap = False
        material.use_backface_culling = False
        links.new(pbr.outputs["BSDF"], out.inputs["Surface"])

    def set_global_sample(sample):
        for n in ordered:
            b = rig.pose.bones[n]
            parent = parents[n]
            kwargs = dict(parent_matrix=sample[parent], parent_matrix_local=rest[parent]) if parent else {}
            b.matrix_basis = b.bone.convert_local_to_pose(sample[n], rest[n], invert=True, **kwargs)
        bpy.context.view_layer.update()

    # A fixed model transform gives a 1.8 m adult, with the idle soles on Y=0
    # after glTF axis conversion. No runtime rescaling contract is necessary.
    set_global_sample(native_samples["Idle"][0])
    def bounds():
        graph = bpy.context.evaluated_depsgraph_get()
        points = []
        for o in meshes:
            evaluated = o.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            points.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
            evaluated.to_mesh_clear()
        return [min(p[i] for p in points) for i in range(3)], [max(p[i] for p in points) for i in range(3)]
    low, high = bounds()
    scale = 1.8 / (high[2] - low[2])
    root = bpy.data.objects.new("TravelerMeters", None)
    scene.collection.objects.link(root)
    root.scale = (scale, scale, scale)
    root.location = (0, -1.25534 * scale, -low[2] * scale)
    rig.parent = root
    # Native master horizontal translation is animation-local, not controller travel.
    for samples in native_samples.values():
        first = samples[0]["master"].translation.copy()
        for sample in samples:
            delta = sample["master"].translation - first
            for matrix in sample.values():
                matrix.translation.x -= delta.x
                matrix.translation.y -= delta.y

    before_import = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(args.animation_source.resolve()))
    source_rig = next(o for o in set(bpy.data.objects) - before_import if o.type == "ARMATURE")
    source_rest = {b.name: b.matrix_local.copy() for b in source_rig.data.bones}
    # The library binds in an A pose, whereas Mudeater binds in a T pose.
    # Its authored T-pose action is the shared calibration, not the bind pose.
    action_set(source_rig, bpy.data.actions["A_TPose"])
    scene.frame_set(0)
    bpy.context.view_layer.update()
    source_reference = {b.name: b.matrix.copy() for b in source_rig.pose.bones}
    mapping = {"spine1": "DEF-hips", "spine2": "DEF-spine.001", "spine3": "DEF-spine.002", "spine4": "DEF-spine.003", "neck": "DEF-neck", "head": "DEF-head"}
    for side in ("L", "R"):
        mapping.update({f"shoulder_{side}": f"DEF-shoulder.{side}", f"upperarm_{side}": f"DEF-upper_arm.{side}", f"forearm_{side}": f"DEF-forearm.{side}", f"hand_{side}": f"DEF-hand.{side}", f"upperleg_{side}": f"DEF-thigh.{side}", f"lowerleg_{side}": f"DEF-shin.{side}", f"foot_{side}": f"DEF-foot.{side}", f"toe_{side}": f"DEF-toe.{side}"})
        for target_finger, source_finger in (("index", "f_index"), ("middle", "f_middle"), ("ring", "f_ring"), ("pinky", "f_pinky"), ("thumb", "thumb")):
            for index in range(1, 4):
                mapping[f"{target_finger}_{index}_{side}"] = f"DEF-{source_finger}.{index:02d}.{side}"
    source_leg = (source_rest["DEF-thigh.L"].translation - source_rest["DEF-foot.L"].translation).length
    target_leg = (rest["upperleg_L"].translation - rest["foot_L"].translation).length
    ratio = target_leg / source_leg
    retargeted = {}
    retarget_recipe = (("Running_A", "Jog_Fwd_Loop", 0.0, None, None), ("Jump_Start", "Jump_Start", .4, None, .3), ("Jump_Idle", "Jump_Loop", 0.0, None, None), ("Jump_Land", "Jump_Land", 0.0, None, .4))
    for clip, source_clip, source_start, source_end, output_duration in retarget_recipe:
        action = bpy.data.actions[source_clip]
        action_set(source_rig, action)
        source_end = source_end if source_end is not None else float(action.frame_range[1]) / 24
        duration = output_duration if output_duration is not None else source_end - source_start
        count = max(2, round(duration * 30) + 1)
        samples = []
        for f in range(count):
            time = source_start + (source_end - source_start) * f / (count - 1)
            frame = time * 24
            scene.frame_set(math.floor(frame), subframe=frame % 1)
            bpy.context.view_layer.update()
            hips = source_rig.pose.bones["DEF-hips"].matrix.translation
            sample = {}
            for name in ordered:
                parent = parents[name]
                matrix = sample[parent] @ rest[parent].inverted() @ rest[name] if parent else rest[name].copy()
                source_name = mapping.get(name)
                if source_name:
                    delta = source_rig.pose.bones[source_name].matrix.to_quaternion() @ source_reference[source_name].to_quaternion().inverted()
                    rotation = delta @ rest[name].to_quaternion()
                    matrix = Matrix.LocRotScale(matrix.translation, rotation, Vector((1, 1, 1)))
                if name == "master":
                    matrix.translation.z += (hips.z - source_reference["DEF-hips"].translation.z) * ratio
                sample[name] = matrix
            samples.append(sample)
        retargeted[clip] = (samples, duration)

    # Retargeting between different leg/foot proportions needs a sole correction.
    # Keep grounded soles at the controller's support plane. In the airborne loop
    # the soles stay 5 cm above the capsule base. This removes authored jump travel
    # and avoids a second vertical-motion authority; limb articulation is retained.
    sole_corrections = {}
    all_samples = dict(native_samples)
    all_samples.update({name: item[0] for name, item in retargeted.items()})
    for name, samples in all_samples.items():
        corrections = []
        target_sole = .05 if name == "Jump_Idle" else 0.0
        for sample in samples:
            set_global_sample(sample)
            min_bounds, _ = bounds()
            correction = target_sole - min_bounds[2]
            for matrix in sample.values():
                matrix.translation.z += correction / scale
            corrections.append(correction)
        sole_corrections[name] = [min(corrections), max(corrections)]

    # Export only one skeleton and the five character meshes; no source cameras,
    # lights, custom rig shapes, floor or animation-source geometry is retained.
    keep = set(meshes + [rig, root])
    for obj in list(bpy.data.objects):
        if obj not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)
    for a in list(bpy.data.actions):
        bpy.data.actions.remove(a)
    rig.animation_data_create()
    scene.render.fps = 30
    clip_info = []
    for name in ("Idle", "Walking_A", "Running_A", "Jump_Start", "Jump_Idle", "Jump_Land"):
        if name in native_samples:
            samples = native_samples[name]
            duration = (len(samples) - 1) / 24
        else:
            samples, duration = retargeted[name]
        action = bpy.data.actions.new(name)
        action_set(rig, action)
        for index, sample in enumerate(samples):
            set_global_sample(sample)
            frame = duration * 30 * index / (len(samples) - 1)
            for bone in rig.pose.bones:
                bone.rotation_mode = "QUATERNION"
                bone.keyframe_insert(data_path="location", frame=frame)
                bone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
                bone.keyframe_insert(data_path="scale", frame=frame)
        for layer in action.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"
        rig.animation_data.action = None
        track = rig.animation_data.nla_tracks.new()
        track.name = name
        track.strips.new(name, 0, action)
        track.mute = False
        clip_info.append(dict(name=name, duration_seconds=duration, samples=len(samples), source="Mudeater original" if name in native_samples else "Quaternius Universal Animation Library rest-pose world rotation retarget"))
    for track in rig.animation_data.nla_tracks:
        track.mute = False
    scene.frame_set(0)
    for o in bpy.data.objects:
        o.select_set(o in keep)
    bpy.context.view_layer.objects.active = rig
    scene.frame_start = 0
    scene.frame_end = 150
    bpy.ops.export_scene.gltf(filepath=str(args.output_dir / MODEL), export_format="GLB", use_selection=True, export_animations=True, export_animation_mode="NLA_TRACKS", export_force_sampling=True, export_frame_range=False, export_nla_strips=True, export_optimize_animation_size=True, export_anim_single_armature=True, export_skins=True, export_all_influences=False, export_yup=True, export_cameras=False, export_lights=False, export_extras=False, export_image_format="AUTO", export_apply=False)
    audit = dict(blender=bpy.app.version_string, blender_build=bpy.app.build_hash.decode(), source_sha256=SOURCE_SHA, animation_archive_sha256=ANIMATION_SHA, model_height_m=1.8, preparation_scale=scale, source_idle_bounds=[low, high], root_translation=list(root.location), up_axis="+Y", forward_axis="+Z", runtime_scale=1.0, skeleton_joints=len(ordered), mesh_nodes=len(meshes), raw_triangles=sum(sum(len(p.vertices)-2 for p in o.data.polygons) for o in meshes), retarget_map=mapping, retarget_translation_ratio=ratio, retarget_clip_recipe=retarget_recipe, sole_correction_m=sole_corrections, clips=clip_info)
    (args.output_dir / "preparation-audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--animation-archive", type=Path)
    parser.add_argument("--animation-source", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--blender-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if args.blender_worker:
        blender_worker(args)
        return
    require(args.blender and args.blender.is_file(), "Pass --blender with a Blender 5.2.1 executable")
    with tempfile.TemporaryDirectory(prefix="myth-traveler-") as scratch:
        scratch = Path(scratch)
        source = scratch / "mudeater.blend"
        animation = scratch / "AnimationLibrary.glb"
        archive = scratch / "animations.zip"
        fetch(SOURCE_URL, source, SOURCE_SHA, args.source)
        fetch(ANIMATION_URL, archive, ANIMATION_SHA, args.animation_archive)
        with zipfile.ZipFile(archive) as bundle:
            animation.write_bytes(bundle.read(ANIMATION_MEMBER))
        subprocess.run([str(args.blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blender-worker", "--source", str(source), "--animation-source", str(animation), "--output-dir", str(scratch)], check=True)
        data = (scratch / MODEL).read_bytes()
        json_size = struct.unpack_from("<I", data, 12)[0]
        document = json.loads(data[20:20 + json_size])
        document["asset"]["copyright"] = "Mudeater by CDmir and TinyWorlds; animations by Quaternius and Gonzalo Furnier. CC0 1.0. Prepared for Myth Engine."
        for material in document["materials"]:
            if material["name"] == "Hair":
                material["alphaMode"] = "MASK"
                material["alphaCutoff"] = .45
        encoded = json.dumps(document, separators=(",", ":"), ensure_ascii=True).encode()
        encoded += b" " * (-len(encoded) % 4)
        binary_chunk = data[20 + json_size:]
        data = struct.pack("<III", 0x46546C67, 2, 20 + len(encoded) + len(binary_chunk)) + struct.pack("<II", len(encoded), 0x4E4F534A) + encoded + binary_chunk
        (scratch / MODEL).write_bytes(data)
        require(sha(data) == PREPARED_SHA, "Prepared model hash mismatch; do not silently replace the pinned asset")
        audit = json.loads((scratch / "preparation-audit.json").read_text(encoding="utf-8"))
        profile = dict(name="Mudeater Traveler", scale=1.0, height_m=1.8, up_axis="+Y", forward_axis="+Z", verification=dict(skin_mesh_count=5, bone_count=59, mesh_count=5), clips=dict(idle="Idle", walk="Walking_A", run="Running_A", jump_start="Jump_Start", airborne="Jump_Idle", land="Jump_Land"), durations_seconds={a["name"]: max(document["accessors"][s["input"]]["max"][0] for s in a["samplers"]) for a in document["animations"]})
        (scratch / "character-profile.json").write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        with zipfile.ZipFile(archive) as bundle:
            (scratch / "LICENSE-ANIMATIONS.txt").write_bytes(bundle.read("Animation Library[Standard]/License.txt"))
        license_notice = f"""Mudeater character by CDmir and TinyWorlds, created for Kelgar.
Source: {SOURCE_PAGE}
Original source file: {SOURCE_URL}
The original author publishes this model and its packed textures as CC0.

Retargeted running and jump animations by Quaternius (Universal Animation
Library, Standard edition). Gonzalo Furnier is credited on the creator's pack
page for animation work. The original animation license is preserved in
LICENSE-ANIMATIONS.txt.
Source: {ANIMATION_PAGE}
Creator: https://quaternius.com/packs/universalanimationlibrary.html

Both sources are licensed CC0 1.0 Universal (public domain dedication):
https://creativecommons.org/publicdomain/zero/1.0/
https://creativecommons.org/publicdomain/zero/1.0/legalcode

Preparation changes: clean FK rig and animation baking; in-place locomotion;
T-pose calibrated retarget; sole-height correction; shortened start/land clips;
fixed scale and origin; source textures reconnected as PBR; cutout hair; top-four
normalized joint weights for the engine's skinning vertex format. No KayKit
geometry, animation, textures or other assets are included in this derivative.

The preparation changes are also dedicated to the public domain under CC0 1.0.
Attribution is retained as provenance although CC0 does not require it.
"""
        (scratch / "LICENSE.txt").write_text(license_notice, encoding="utf-8")
        readme = f"""# Mudeater traveler

A normal-proportion human traveler/peasant for the CedarCrossing showcase, by
**CDmir and TinyWorlds**, originally made for Kelgar. The model and packed source
textures are **CC0 1.0** on the [creator's OpenGameArt page]({SOURCE_PAGE}).
Running and jump articulation is retargeted from **Quaternius Universal Animation
Library Standard**, also [published by its creator under CC0]({ANIMATION_PAGE}).
The creator credits Gonzalo Furnier for animation work on the pack.

`{MODEL}` is a self-contained GLB: {len(data):,} bytes, SHA-256
`{PREPARED_SHA}`. It has five skinned mesh nodes, one 59-joint skin, 4,272
triangles, four materials and seven embedded PNG images (skin/clothing/bags
diffuse and normal maps, plus combined cutout hair). There are no external
resources or required glTF extensions. It is an older game asset with realistic
proportions and cloth/skin texture detail, not a scanned AAA character.

The embedded `TravelerMeters` transform fixes height at **1.8 m**. Runtime scale
is **1.0**, glTF **+Y up / +Z forward**, and grounded soles rest on Y=0. The
profile is in `character-profile.json`; the previous KayKit character remains a
separate fallback. All external root transforms are constant across all clips.

| Runtime clip | Source | Serialized duration |
| --- | --- | --- |
| Idle | Mudeater Idle.Submissive.000 | 5 s |
| Walking_A | Mudeater Walk.Male.L | 1.933333 s |
| Running_A | Quaternius Jog_Fwd_Loop | 0.933333 s |
| Jump_Start | Quaternius Jump_Start, source 0.4 to 1.333333 s | 0.3 s |
| Jump_Idle | Quaternius Jump_Loop | 2.5 s |
| Jump_Land | Quaternius Jump_Land | 0.4 s |

Preparation bakes native IK motion to one clean FK hierarchy and reconnects the
author's packed diffuse/normal maps to metallic/roughness PBR. Source normals,
UVs, geometry and textures remain; skinning retains and normalizes the strongest
four influences to fit Myth's vertex format. Finger joints receive the real
corresponding animation when retargeted. Grounded clips receive a sole-height
correction for the source/target leg proportions. Airborne soles sit 5 cm above
the capsule base. Authored jump travel is removed, so collision-controlled motion
is the only source of travel. Limb poses, crouch and extension remain animated.
Jump start is cropped past the older pack's slow anticipation prefix and
retimed to 0.3 s; landing recovery is retimed to 0.4 s. These are distinct source
animations, not a faster walk relabeled as a run. No runtime foot IK is implied.

Full provenance, hashes, bone mappings, source sampling and correction ranges
are in `asset-lock.json` and `preparation-audit.json`. Both creator license
notices are included. Source files themselves need not be included at runtime.

Rebuild with Python's standard library and **Blender 5.2.1 LTS**:

```powershell
python scripts/prepare-terrain-showcase-traveler.py --blender "<Blender 5.2.1 executable>"
```

The script downloads only the two hash-pinned author files, extracts one known
ZIP member, exports without add-ons and verifies the derived GLB hash. It reuses
matching outputs and refuses conflicting files. Use `--output-dir` for another
destination, or `--source <mudeater.blend> --animation-archive <zip>` for a
hash-verified offline rebuild. Blender version/build and exact source recipe
are recorded; byte-reproduction requires the pinned Blender exporter version.

File-level checks and CPU pose sampling are preparation checks. Acceptance still
requires the actual Myth importer, animation, material and GPU screenshot tests.
"""
        (scratch / "README.md").write_text(readme, encoding="utf-8")
        outputs = [MODEL, "preparation-audit.json", "character-profile.json", "LICENSE.txt", "LICENSE-ANIMATIONS.txt", "README.md"]
        lock = dict(schema=1, license="CC0-1.0", creators=["CDmir", "TinyWorlds", "Quaternius", "Gonzalo Furnier (animation pack credit)"], sources=[dict(url=SOURCE_URL, creator_page=SOURCE_PAGE, sha256=SOURCE_SHA, bytes=source.stat().st_size), dict(url=ANIMATION_URL, creator_page=ANIMATION_PAGE, sha256=ANIMATION_SHA, bytes=archive.stat().st_size, member=ANIMATION_MEMBER, member_sha256=ANIMATION_GLB_SHA)], outputs=[dict(file=n, bytes=(scratch/n).stat().st_size, sha256=sha((scratch/n).read_bytes())) for n in outputs], recipe=audit)
        (scratch / "asset-lock.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
        outputs.append("asset-lock.json")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in outputs:
            target = args.output_dir / name
            require(not target.exists() or target.read_bytes() == (scratch / name).read_bytes(), f"Refusing to overwrite conflicting output: {target}")
        for name in outputs:
            target = args.output_dir / name
            publish(target, (scratch / name).read_bytes())
        print(json.dumps(dict(output=str(args.output_dir / MODEL), bytes=len(data), sha256=sha(data)), indent=2))


if __name__ == "__main__":
    main()
