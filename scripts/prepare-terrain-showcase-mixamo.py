#!/usr/bin/env python3
"""Prepare user-owned, same-character Mixamo FBX files for terrain_showcase.

No downloads, automatic retargeting, replacement weights, floor clamping or
invented jump clips are performed. Files stay outside the public asset tree.
Start with --example-manifest, replace every placeholder using the actual local
downloads, and run --validate-manifest. --six-roles adds explicit jump segments.

All frame ranges refer to the FBX timeline with importer anim_offset=0. Native
FPS is checked against the FBX header. In-place clips retain pelvis sway/bounce;
remove_linear_horizontal removes only endpoint travel, not per-frame hip sway.
Jump segments require authored event frames and an explicit vertical policy.
This preparer does not establish animation quality or Myth runtime acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
MODEL = "Mixamo-locomotion.glb"
GROUND = ("idle", "walk", "run")
AIR = ("jump_start", "airborne", "land")
NAMES = dict(zip(GROUND + AIR, ("Idle", "Walk", "Run", "Jump_Start", "Jump_Idle", "Jump_Land")))
MATRIX_EPSILON = 1e-5


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def number(value, label, low=-1e9, high=1e9):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high, f"Invalid {label}: {value!r}")
    return float(value)


def text(value, label):
    require(isinstance(value, str) and value.strip() and "<" not in value,
            f"Missing or placeholder {label}")
    return value


def source(entry, base, label):
    require(isinstance(entry, dict), f"Missing {label} source")
    path = Path(text(entry.get("path"), f"{label}.path"))
    path = (path if path.is_absolute() else base / path).resolve()
    sha = entry.get("sha256")
    require(isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha),
            f"{label}.sha256 must be the actual 64-digit SHA-256")
    require(path.suffix.lower() == ".fbx" and path.is_file(), f"Missing local FBX: {path}")
    require(digest(path) == sha.lower(), f"SHA-256 mismatch: {path}")
    text(entry.get("armature"), f"{label}.armature")
    fps = number(entry.get("fps"), f"{label}.fps", 1, 240)
    require(fps.is_integer(), f"{label}: fractional FPS needs separately verified legacy-importer timebase handling")
    return dict(entry, path=str(path), sha256=sha.lower())


def load_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    require(isinstance(data, dict) and data.get("schema") == 1, "Expected manifest schema 1")
    text(data.get("character"), "character")
    data["canonical"] = source(data.get("canonical"), path.parent, "canonical")
    norm = data.get("normalization", {})
    require(norm.get("forward_axis") in ("+X", "-X", "+Y", "-Y"),
            "normalization.forward_axis must describe the imported Blender Z-up scene")
    number(norm.get("meters_per_imported_unit"), "normalization.meters_per_imported_unit", .0001, 100)
    text(norm.get("origin_bone"), "normalization.origin_bone")
    bake_fps = data.get("bake_fps", 120)
    require(isinstance(bake_fps, int) and 30 <= bake_fps <= 240, "bake_fps must be an integer in 30..240")
    data["bake_fps"] = bake_fps
    animation = data.setdefault("animation", {})
    require(animation.get("native_timing", True) is True, "This native FBX recipe requires animation.native_timing=true")
    animation["native_timing"] = True
    clips = data.get("clips", {})
    require(isinstance(clips, dict) and set(clips) in (set(GROUND), set(GROUND + AIR)),
            "Supply exactly idle/walk/run, or all six roles; incomplete jump roles are refused")
    for role, clip in clips.items():
        require(isinstance(clip, dict), f"Invalid clips.{role}")
        clip["source"] = source(clip.get("source"), path.parent, f"clips.{role}")
        text(clip.get("action"), f"clips.{role}.action")
        if "slot" in clip:
            text(clip["slot"], f"clips.{role}.slot")
        frames = clip.get("range_frames")
        require(isinstance(frames, list) and len(frames) == 2, f"clips.{role}.range_frames must contain start/end")
        start, end = [number(f, f"clips.{role}.range_frames") for f in frames]
        require(end > start, f"clips.{role} has an empty or reversed frame range")
        duration = (end - start) / clip["source"]["fps"]
        require(.03 <= duration <= 120, f"clips.{role} duration outside .03..120 seconds")
        motion = clip.get("root_motion", {})
        text(motion.get("bone"), f"clips.{role}.root_motion.bone")
        require(motion.get("horizontal") in ("in_place", "remove_linear_horizontal", "preserve"),
                f"clips.{role}: declare in_place, remove_linear_horizontal or explicit balance-motion preserve")
        require(motion["horizontal"] != "preserve" or role in AIR,
                f"clips.{role}: horizontal preserve is reserved for audited non-travelling air/landing balance motion")
        vertical = motion.get("vertical", {})
        require(vertical.get("mode") in ("preserve", "in_place", "remove_trajectory"),
                f"clips.{role}: declare the vertical root-motion policy")
        if vertical["mode"] == "remove_trajectory":
            samples = vertical.get("samples_frame_height_m")
            require(isinstance(samples, list) and len(samples) >= 2, f"clips.{role}: missing vertical trajectory")
            previous = -math.inf
            for row in samples:
                require(isinstance(row, list) and len(row) == 2, f"clips.{role}: invalid trajectory sample")
                frame = number(row[0], "trajectory frame")
                number(row[1], "trajectory height_m", -100, 100)
                require(frame > previous, f"clips.{role}: trajectory frames must increase")
                previous = frame
            require(samples[0][0] == start and samples[-1][0] == end,
                    f"clips.{role}: trajectory must cover exactly the declared frame range")
        if role in AIR:
            require(vertical["mode"] != "preserve", f"clips.{role}: explicitly declare in_place or a measured flight trajectory")
            events = clip.get("events_frames", {})
            expected = {"jump_start": ("takeoff", "airborne_begin"),
                        "airborne": ("stable_begin", "stable_end"), "land": ("contact", "recovered")}[role]
            require(isinstance(events, dict) and set(events) == set(expected),
                    f"clips.{role}: required event split is {expected}")
            require(number(events[expected[0]], f"{role}.{expected[0]}") == start
                    and number(events[expected[1]], f"{role}.{expected[1]}") == end,
                    f"clips.{role}: event frames must match both segment boundaries")
            if role == "jump_start":
                require(.03 <= duration <= 2, "Native takeoff segment must be .03..2 seconds; do not compress a longer source segment")
            if role == "land":
                require(.1 <= duration <= 2, "Native full landing recovery must be .10..2 seconds; do not truncate recovery")
            if role == "airborne":
                require(isinstance(clip.get("loop"), bool), "clips.airborne.loop must declare whether the source segment is a real closed loop")
        if role in ("walk", "run"):
            gait = clip.get("gait", {})
            number(gait.get("meters_per_cycle"), f"clips.{role}.gait.meters_per_cycle", .2, 6 if role == "walk" else 8)
            number(gait.get("left_contact_phase"), f"clips.{role}.gait.left_contact_phase", 0, 1)
            text(gait.get("measurement"), f"clips.{role}.gait.measurement")
    if set(clips) == set(GROUND + AIR):
        blend_out = number(animation.get("landing_blend_out_seconds"), "animation.landing_blend_out_seconds", .05, .4)
        land = clips["land"]
        require(blend_out <= (land["range_frames"][1]-land["range_frames"][0])/land["source"]["fps"],
                "Landing blend-out cannot be longer than the full recovery clip")
    return data


def example(six_roles=False):
    def src():
        return dict(path="<local same-character FBX path>", sha256="<actual SHA-256>",
                    armature="<actual imported armature object>", fps=None)
    clips = {}
    for role in GROUND + (AIR if six_roles else ()):
        clip = dict(source=src(), action="<actual Blender-imported action name>", range_frames=[None, None],
                    root_motion=dict(bone="<actual root bone>", horizontal="in_place",
                                     vertical=dict(mode="in_place" if role in AIR else "preserve")))
        if role in ("walk", "run"):
            clip["gait"] = dict(meters_per_cycle=None, left_contact_phase=None,
                                measurement="<measured from this source clip; validate in Myth>")
        if role in AIR:
            keys = {"jump_start": ("takeoff", "airborne_begin"),
                    "airborne": ("stable_begin", "stable_end"), "land": ("contact", "recovered")}[role]
            clip["events_frames"] = dict.fromkeys(keys)
            if role == "airborne":
                clip["loop"] = None
        clips[role] = clip
    return dict(schema=1, character="<actual downloaded character>", canonical=src(), bake_fps=120,
                animation=dict(native_timing=True, **({"landing_blend_out_seconds": .18} if six_roles else {})),
                normalization=dict(forward_axis="<+X/-X/+Y/-Y after FBX import>",
                                   meters_per_imported_unit=None, origin_bone="<actual root bone>"), clips=clips)


def plain_path(path):
    for part in (path, *path.parents):
        try:
            metadata = part.lstat()
        except FileNotFoundError:
            continue
        require(not part.is_symlink() and not (getattr(metadata, "st_file_attributes", 0) & 0x400),
                f"Refusing output through link/reparse point: {part}")


def output_path(path):
    path = Path(path).absolute()
    plain_path(path)
    path = path.resolve()
    require(not path.is_relative_to(REPO) or path.is_relative_to(REPO / ".local-showcase"),
            "Mixamo assets must stay outside the repository or under .local-showcase")
    return path


def glb_document(path):
    raw = path.read_bytes()
    require(len(raw) >= 28 and struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw)), "Invalid exported GLB")
    size, kind = struct.unpack_from("<II", raw, 12)
    require(kind == 0x4E4F534A and 20 + size <= len(raw), "Invalid exported GLB JSON")
    return json.loads(raw[20:20 + size])


def contact_contract(path, settings):
    """Exact support samples of one explicitly selected complete garment mesh.

    This is not a sparse full-avatar support approximation. The chosen mesh
    must itself contain both feet; other avatar meshes are outside this claim.
    """
    require(settings.get("mesh_index") == 0, "Current showcase contact contract supports mesh_index=0 only")
    document = glb_document(path)
    require(len(document["skins"]) == 1 and all(node.get("skin", 0) == 0 for node in document["nodes"]),
            "Contact requires one shared exported skin palette")
    names = [document["nodes"][i]["name"] for i in document["skins"][0]["joints"]]
    feet = settings.get("foot_joint_names", {})
    require(set(feet) == {"left", "right"}, "Contact needs explicit left/right foot_joint_names")
    indices = {}
    for side, joints in feet.items():
        require(isinstance(joints, list) and joints and all(name in names for name in joints),
                f"Unknown {side} contact foot joint")
        indices[side] = {names.index(name) for name in joints}
    raw = path.read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    bin_size, bin_kind = struct.unpack_from("<II", raw, 20+size)
    require(bin_kind == 0x004E4942, "Missing GLB BIN for contact")
    binary = raw[28+size:28+size+bin_size]
    formats = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
    widths = {"VEC3": 3, "VEC4": 4}

    def value(index, vertex):
        accessor = document["accessors"][index]
        require("sparse" not in accessor and "bufferView" in accessor, "Unsupported sparse contact accessor")
        view = document["bufferViews"][accessor["bufferView"]]
        kind, size = formats[accessor["componentType"]]
        count = widths[accessor["type"]]
        offset = view.get("byteOffset", 0)+accessor.get("byteOffset", 0)+vertex*view.get("byteStride", count*size)
        row = list(struct.unpack_from("<"+kind*count, binary, offset))
        if accessor.get("normalized") and kind != "f":
            row = [x/((1 << (size*8))-1) for x in row]
        return row

    points = []
    counts = dict.fromkeys(feet, 0)
    for primitive_index, primitive in enumerate(document["meshes"][0]["primitives"]):
        attributes = primitive["attributes"]
        for vertex in range(document["accessors"][attributes["POSITION"]]["count"]):
            position = value(attributes["POSITION"], vertex)
            joints = value(attributes["JOINTS_0"], vertex)
            weights = value(attributes["WEIGHTS_0"], vertex)
            require(all(math.isfinite(x) and abs(x) <= 10 for x in position)
                    and abs(sum(weights)-1) <= 1e-5, "Unsupported contact coordinate/weight range")
            for side, members in indices.items():
                counts[side] += sum(w for j,w in zip(joints, weights) if j in members) >= .2
            points.append(dict(primitive_index=primitive_index, vertex_index=vertex,
                               position=position, joints=joints, weights=weights))
    require(8 <= len(points) <= 8192, "Full selected contact mesh exceeds the runtime 8192-point limit")
    require(all(count >= 16 for count in counts.values()), "Selected contact mesh does not contain both weighted feet")
    return dict(schema=1, model_sha256=digest(path), skin_index=0, mesh_index=0, joint_names=names,
                source_point_count=len(points), point_count=len(points), points=points,
                max_support_error_mm=0, max_ground_normal_tilt_degrees=45,
                coverage=dict(mesh_name=document["meshes"][0].get("name"),
                              all_vertices_of_declared_mesh=True, all_avatar_meshes=False,
                              weighted_foot_vertex_counts=counts),
                validation=dict(method="Every exported vertex of the declared garment mesh; no sparse selection.",
                                selection_error_mm=0,
                                scope="Exact support of this complete garment/boot mesh only; source/export skin fidelity and native visual contact require separate validation."))


def worker(manifest, directory):
    import bpy
    from mathutils import Matrix, Vector
    from io_scene_fbx import parse_fbx

    require(bpy.app.version == (5, 2, 1), "This recipe requires Blender 5.2.1 LTS")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1

    def frame(value):
        scene.frame_set(math.floor(value), subframe=value % 1)
        bpy.context.view_layer.update()

    def matrix_values(matrix):
        values = [float(value) for row in matrix for value in row]
        require(all(math.isfinite(value) for value in values), "Non-finite source transform")
        return values

    def matrix_error(a, b):
        return max(abs(x - y) for x, y in zip(matrix_values(a), matrix_values(b)))

    def metadata(path):
        root, version = parse_fbx.parse(path)
        settings = next((e for e in root.elems if e.id == b"GlobalSettings"), None)
        require(settings is not None, "FBX has no GlobalSettings")
        props = next((e for e in settings.elems if e.id == b"Properties70"), None)
        require(props is not None, "FBX has no GlobalSettings/Properties70")
        values = {}
        for item in props.elems:
            if item.id == b"P" and item.props:
                key = item.props[0].decode("utf-8")
                if key in ("UnitScaleFactor", "OriginalUnitScaleFactor", "UpAxis", "UpAxisSign",
                           "FrontAxis", "FrontAxisSign", "CoordAxis", "CoordAxisSign"):
                    values[key] = item.props[-1]
        require(all(key in values for key in ("UnitScaleFactor", "UpAxis", "FrontAxis", "CoordAxis")),
                "FBX unit/axis metadata is incomplete")
        return dict(version=version, coordinates=values)

    def imported(entry, animations):
        before_objects, before_actions = set(bpy.data.objects), set(bpy.data.actions)
        header = metadata(entry["path"])
        result = bpy.ops.import_scene.fbx(filepath=entry["path"], use_anim=animations, anim_offset=0,
                                          global_scale=1, use_manual_orientation=False,
                                          automatic_bone_orientation=False, force_connect_children=False,
                                          ignore_leaf_bones=False, use_prepost_rot=True)
        require(result == {"FINISHED"}, f"FBX import failed: {entry['path']}")
        objects = set(bpy.data.objects) - before_objects
        rigs = [o for o in objects if o.type == "ARMATURE"]
        require(len(rigs) == 1 and rigs[0].name == entry["armature"],
                f"Expected one armature {entry['armature']!r}; found {[o.name for o in rigs]}")
        actual_fps = scene.render.fps / scene.render.fps_base
        require(abs(actual_fps - entry["fps"]) <= 1e-5,
                f"FBX FPS {actual_fps} differs from manifest {entry['fps']}: {entry['path']}")
        rig = rigs[0]
        require(not rig.constraints and all(not b.constraints for b in rig.pose.bones),
                "Only baked FK source armatures are supported; constraints are refused")
        return objects, set(bpy.data.actions) - before_actions, rig, header

    def fingerprint(rig):
        chain = []
        current = rig
        while current is not None:
            chain.append(dict(type=current.type, matrix_local=matrix_values(current.matrix_local)))
            current = current.parent
        return dict(chain=chain, bones={bone.name: dict(parent=bone.parent.name if bone.parent else None,
                                                        rest=matrix_values(bone.matrix_local)) for bone in rig.data.bones})

    def compare_rig(expected, actual, header):
        require(header == canonical_header, "FBX unit/axis/version metadata differs from canonical; no implicit retargeting")
        require(set(actual["bones"]) == set(expected["bones"]),
                f"Bone sets differ: missing={sorted(set(expected['bones'])-set(actual['bones']))}; "
                f"extra={sorted(set(actual['bones'])-set(expected['bones']))}")
        require(len(actual["chain"]) == len(expected["chain"]), "Armature object ancestor chains differ")
        pairs = []
        for a, b in zip(expected["chain"], actual["chain"]):
            require(a["type"] == b["type"], "Armature ancestor types differ")
            pairs.append(("object transform", a["matrix_local"], b["matrix_local"]))
        for name, bone in expected["bones"].items():
            require(actual["bones"][name]["parent"] == bone["parent"], f"Bone parent differs: {name}")
            pairs.append((name, bone["rest"], actual["bones"][name]["rest"]))
        for label, a, b in pairs:
            require(max(abs(x-y) for x, y in zip(a, b)) <= MATRIX_EPSILON,
                    f"Canonical rest/object matrix mismatch: {label}; direct Action sharing refused")

    def attach(rig, action, slot):
        rig.animation_data_create()
        for track in rig.animation_data.nla_tracks:
            track.mute = True
        rig.animation_data.action = action
        rig.animation_data.action_slot = slot

    canonical_objects, _, rig, canonical_header = imported(manifest["canonical"], False)
    require(1 <= len(rig.data.bones) <= 512, "Canonical skeleton outside runtime joint limit")
    meshes = [o for o in canonical_objects if o.type == "MESH"]
    require(meshes, "Canonical With Skin FBX has no meshes")
    require(any(any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers) for o in meshes),
            "Canonical FBX has no mesh skinned to its armature")
    for obj in meshes:
        modifiers = [m for m in obj.modifiers if m.type == "ARMATURE"]
        require(not modifiers or (len(modifiers) == 1 and modifiers[0].object == rig), "Foreign/multiple skin modifiers refused")
        require(all(m.type == "ARMATURE" for m in obj.modifiers), "Non-armature modifiers need explicit asset preparation")
        if modifiers:
            for vertex in obj.data.vertices:
                weights = [g.weight for g in vertex.groups if g.weight > 0 and obj.vertex_groups[g.group].name in rig.data.bones]
                require(1 <= len(weights) <= 4 and abs(sum(weights)-1) <= 1e-4,
                        f"Source skin requires weight editing/truncation: {obj.name} vertex {vertex.index}")
    canonical = fingerprint(rig)
    norm = manifest["normalization"]
    require(norm["origin_bone"] in rig.data.bones, "Unknown normalization origin bone")
    rig.data.pose_position = "REST"
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    bounds = []
    for obj in meshes:
        evaluated = obj.evaluated_get(graph)
        mesh = evaluated.to_mesh()
        bounds.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
        evaluated.to_mesh_clear()
    require(bounds, "Canonical mesh has no vertices")
    scale = norm["meters_per_imported_unit"]
    height = (max(v.z for v in bounds) - min(v.z for v in bounds)) * scale
    require(1 <= height <= 2.5, f"Declared unit scale gives implausible humanoid rest height {height:.4f} m")
    origin = rig.matrix_world @ rig.data.bones[norm["origin_bone"]].matrix_local.translation
    floor = min(v.z for v in bounds)
    rig.data.pose_position = "POSE"
    for obj in canonical_objects:
        obj.name = "__MYTH_CANONICAL__" + obj.name
    audits = []
    actions = []
    for role, clip in manifest["clips"].items():
        objects, candidates, donor, header = imported(clip["source"], True)
        compare_rig(canonical, fingerprint(donor), header)
        matches = [a for a in candidates if a.name == clip["action"]]
        require(len(matches) == 1, f"Action {clip['action']!r} missing; imported actions: {sorted(a.name for a in candidates)}")
        action = matches[0]
        slots = [s for s in action.slots if "slot" not in clip or s.identifier == clip["slot"]]
        require(len(slots) == 1, f"Specify an unambiguous slot for {action.name}: {[s.identifier for s in action.slots]}")
        slot = slots[0]
        start, end = clip["range_frames"]
        require(action.frame_range[0] - 1e-4 <= start < end <= action.frame_range[1] + 1e-4,
                f"Range {start}..{end} exceeds action {tuple(action.frame_range)}")
        for target_rig in (rig, donor):
            target_rig.animation_data_clear()
            for bone in target_rig.pose.bones:
                bone.matrix_basis = Matrix.Identity(4)
        attach(donor, action, slot)
        attach(rig, action, slot)
        root_name = clip["root_motion"]["bone"]
        require(root_name in rig.data.bones and rig.data.bones[root_name].parent is None,
                f"{role}: root-motion bone must be an existing root bone")
        fps = clip["source"]["fps"]
        duration = (end-start) / fps
        count = math.ceil(duration * manifest["bake_fps"]) + 1
        samples = []
        max_error = 0.
        root_positions = []
        rig_world = rig.matrix_world.copy()
        for i in range(count):
            frame(start + (end-start) * i / (count-1))
            require(matrix_error(rig.matrix_world, rig_world) <= MATRIX_EPSILON
                    and matrix_error(donor.matrix_world, rig_world) <= MATRIX_EPSILON,
                    f"{role}: animated armature/object transforms are unsupported")
            for bone in rig.pose.bones:
                max_error = max(max_error, matrix_error(bone.matrix, donor.pose.bones[bone.name].matrix))
            require(max_error <= MATRIX_EPSILON, f"{role}: same-rig direct Action transfer changed evaluated bone matrices")
            root_positions.append(rig.matrix_world @ rig.pose.bones[root_name].matrix.translation)
            samples.append({b.name: b.matrix_basis.copy() for b in rig.pose.bones})
        displacement = root_positions[-1] - root_positions[0]
        root_vertical_span = (max(p.z for p in root_positions)-min(p.z for p in root_positions))*scale
        horizontal = Vector((displacement.x, displacement.y, 0))
        if clip["root_motion"]["horizontal"] == "in_place":
            require(horizontal.length * scale <= .03, f"{role}: declared in-place clip drifts {horizontal.length*scale:.4f} m")
        trajectory = clip["root_motion"]["vertical"]
        if role in ("jump_start", "airborne") and trajectory["mode"] == "in_place":
            require(root_vertical_span <= .05 and abs(displacement.z)*scale <= .01,
                    f"{role}: declared in-place air source has {root_vertical_span:.4f}m vertical span; supply flight-envelope removal")
        for i, sample in enumerate(samples):
            source_frame = start + (end-start) * i / (count-1)
            removed = horizontal * (i/(count-1)) if clip["root_motion"]["horizontal"] == "remove_linear_horizontal" else Vector()
            if trajectory["mode"] == "remove_trajectory":
                keys = trajectory["samples_frame_height_m"]
                for (a, ha), (b, hb) in zip(keys, keys[1:]):
                    if a <= source_frame <= b:
                        removed.z = (ha + (hb-ha)*(source_frame-a)/(b-a)) / scale
                        break
            frame(source_frame)
            target = rig.pose.bones[root_name].matrix.copy()
            target.translation -= rig.matrix_world.inverted().to_3x3() @ removed
            sample[root_name] = rig.data.bones[root_name].convert_local_to_pose(
                target, rig.data.bones[root_name].matrix_local, invert=True)
        rig.animation_data_clear()
        for obj in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for candidate in candidates:
            # The FBX importer marks actions with fake users. Retaining them
            # would add .001 suffixes on the next import of the same take.
            bpy.data.actions.remove(candidate, do_unlink=True)
        scene.render.fps = manifest["bake_fps"]
        scene.render.fps_base = 1
        baked = bpy.data.actions.new("__MYTH_BAKED__" + role)
        rig.animation_data_create()
        rig.animation_data.action = baked
        previous = {}
        for i, sample in enumerate(samples):
            output_frame = duration * manifest["bake_fps"] * i/(count-1)
            for name, basis in sample.items():
                bone = rig.pose.bones[name]
                location, rotation, bone_scale = basis.decompose()
                require(matrix_error(basis, Matrix.LocRotScale(location, rotation, bone_scale)) <= MATRIX_EPSILON,
                        f"{role}: bone {name} contains shear which TRS baking cannot preserve")
                if name in previous and previous[name].dot(rotation) < 0:
                    rotation.negate()
                previous[name] = rotation.copy()
                bone.rotation_mode = "QUATERNION"
                bone.location, bone.rotation_quaternion, bone.scale = location, rotation, bone_scale
                for channel in ("location", "rotation_quaternion", "scale"):
                    bone.keyframe_insert(data_path=channel, frame=output_frame)
        for layer in baked.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for curve in bag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = "LINEAR"
        actions.append((role, baked))
        audits.append(dict(role=role, action=clip["action"], source=clip["source"], frames=[start, end],
                           source_fps=fps, duration_seconds=duration, samples=count,
                           source_root_displacement_imported_units=list(displacement),
                           source_root_vertical_span_m=root_vertical_span,
                           direct_action_max_matrix_error=max_error, root_motion=clip["root_motion"],
                           events_frames=clip.get("events_frames")))
    rig.animation_data_clear()
    rig.animation_data_create()
    for role, action in actions:
        track = rig.animation_data.nla_tracks.new()
        track.name = NAMES[role]
        track.strips.new(NAMES[role], 0, action)
    wrapper = bpy.data.objects.new("MythCharacterMeters", None)
    scene.collection.objects.link(wrapper)
    for obj in canonical_objects:
        if obj.parent not in canonical_objects:
            world = obj.matrix_world.copy()
            obj.parent = wrapper
            obj.matrix_world = world
    heading = {"+X": -math.pi/2, "-X": math.pi/2, "+Y": math.pi, "-Y": 0}[norm["forward_axis"]]
    wrapper.matrix_world = (Matrix.Rotation(heading, 4, "Z") @ Matrix.Scale(scale, 4)
                            @ Matrix.Translation((-origin.x, -origin.y, -floor)))
    bpy.ops.object.select_all(action="DESELECT")
    for obj in canonical_objects | {wrapper}:
        obj.select_set(True)
    scene.render.fps = manifest["bake_fps"]
    scene.render.fps_base = 1
    result = bpy.ops.export_scene.gltf(filepath=str(directory / MODEL), export_format="GLB", use_selection=True,
                                        export_yup=True, export_animations=True, export_animation_mode="NLA_TRACKS",
                                        export_force_sampling=False, export_frame_range=False,
                                        export_optimize_animation_size=False, export_rest_position_armature=True,
                                        export_def_bones=False, export_all_influences=False)
    require(result == {"FINISHED"}, "glTF export failed")
    audit = dict(schema=1, blender=bpy.app.version_string, blender_build=bpy.app.build_hash.decode(),
                 canonical_fbx=manifest["canonical"], canonical_header=canonical_header,
                 canonical_rig=canonical, normalization=dict(input=norm, rest_height_m=height,
                                                             wrapper_matrix=matrix_values(wrapper.matrix_world)),
                 bones_rebuilt=False, weights_edited=False, per_frame_floor_clamp=False,
                 weights_scope="Recipe does not edit weights and rejects >4 influences/non-normalized inputs; exported encoding/normalization equivalence is not verified.",
                 exported_skin_weight_equivalence_verified=False,
                 retargeting=False, duration_scaling=False, clips=audits,
                 verification_scope="Imported same-rig matrix compatibility and file export only; source-vs-export skin and native Myth appearance/operation remain unverified.")
    (directory / "preparation-audit.json").write_bytes(encoded(audit))


def publish(path, payload):
    if path.exists():
        require(path.is_file() and path.read_bytes() == payload, f"Conflicting output preserved: {path}")
        return
    descriptor, name = tempfile.mkstemp(prefix=".myth-mixamo-", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            os.rename(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, help="Explicit local source/action/clip metadata JSON")
    parser.add_argument("--example-manifest", action="store_true", help="Print placeholders; does not create assets")
    parser.add_argument("--six-roles", action="store_true", help="Include explicit jump/air/land splits in the example")
    parser.add_argument("--validate-manifest", action="store_true", help="Validate schema, file existence and hashes only; no FBX/pose acceptance")
    parser.add_argument("--blender", type=Path, help="Blender 5.2.1 LTS executable")
    parser.add_argument("--output-dir", type=Path, help="External directory or .local-showcase; conflicts preserved")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else None)
    if args.example_manifest:
        print(encoded(example(args.six_roles)).decode("utf-8"), end="")
        return
    if args.manifest is None:
        parser.error("--manifest is required; --example-manifest prints a template")
    data = load_manifest(args.manifest)
    if args.validate_manifest:
        print(json.dumps(dict(manifest_valid=True, sources_hash_verified=True, clips=list(data["clips"]),
                              fbx_compatibility_verified=False, animation_quality_verified=False), indent=2))
        return
    if args.worker:
        require(args.output_dir is not None, "Worker needs its scratch directory")
        worker(data, output_path(args.output_dir))
        return
    if args.blender is None or args.output_dir is None:
        parser.error("Preparation requires --blender and --output-dir")
    require(args.blender.is_file(), f"Missing Blender executable: {args.blender}")
    output = output_path(args.output_dir)
    require(all(not Path(s["path"]).is_relative_to(output) for s in [data["canonical"]] + [c["source"] for c in data["clips"].values()]),
            "Output directory must not contain source files")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="myth-mixamo-", dir=output.parent) as temporary:
        scratch = Path(temporary)
        subprocess.run([str(args.blender.resolve()), "--background", "--factory-startup", "--python-exit-code", "1",
                        "--python", str(Path(__file__).resolve()), "--", "--worker", "--manifest",
                        str(args.manifest.resolve()), "--output-dir", str(scratch)], check=True)
        document = glb_document(scratch / MODEL)
        require({a.get("name") for a in document.get("animations", [])} == {NAMES[r] for r in data["clips"]},
                "Exported animation names differ from the requested roles")
        require(document.get("skins") and all(len(s["joints"]) <= 512 for s in document["skins"]), "Missing/oversized exported skins")
        require(not any(b.get("uri") for b in document.get("buffers", []))
                and not any(i.get("uri") for i in document.get("images", [])), "Export has external resources")
        durations = {r: (c["range_frames"][1]-c["range_frames"][0])/c["source"]["fps"] for r,c in data["clips"].items()}
        for clip in document["animations"]:
            role = next(r for r in data["clips"] if NAMES[r] == clip["name"])
            extent = max(document["accessors"][s["input"]]["max"][0] for s in clip["samplers"])
            require(abs(extent-durations[role]) <= 1e-4,
                    f"Export changed the duration of {role}: {extent} != {durations[role]}")
        animation = {}
        animation["native_timing"] = True
        for role in ("walk", "run"):
            gait = data["clips"][role]["gait"]
            animation[f"{role}_meters_per_cycle"] = gait["meters_per_cycle"]
            animation[f"{role}_phase_offset"] = gait["left_contact_phase"]
        if "jump_start" in data["clips"]:
            animation.update(takeoff_seconds=durations["jump_start"],
                             landing_min_seconds=durations["land"], landing_max_seconds=durations["land"])
            animation.update(landing_blend_out_seconds=data["animation"]["landing_blend_out_seconds"],
                             airborne_loop=data["clips"]["airborne"]["loop"])
        audit = json.loads((scratch / "preparation-audit.json").read_bytes())
        mesh_instances = [node for node in document["nodes"] if "mesh" in node]
        primitive_count = lambda nodes: sum(len(document["meshes"][node["mesh"]]["primitives"]) for node in nodes)
        skin_palettes = [[document["nodes"][joint].get("name") for joint in skin["joints"]]
                         for skin in document["skins"]]
        audit["exported_skin_palette_counts"] = [len(palette) for palette in skin_palettes]
        audit["runtime_bone_count_scope"] = "First exported skin palette; multiple differing palettes require native runtime review."
        audit["exported_skin_palettes_match"] = all(palette == skin_palettes[0] for palette in skin_palettes)
        (scratch / "preparation-audit.json").write_bytes(encoded(audit))
        profile = dict(name=data["character"], scale=1, up_axis="+Y", forward_axis="+Z",
                       height_m=audit["normalization"]["rest_height_m"],
                       verification=dict(skin_mesh_count=primitive_count([node for node in mesh_instances if "skin" in node]),
                                         bone_count=len(document["skins"][0]["joints"]),
                                         mesh_count=primitive_count(mesh_instances),
                                         gltf_mesh_count=len(document["meshes"])),
                       movement=dict(walk_speed_mps=data["clips"]["walk"]["gait"]["meters_per_cycle"]/durations["walk"],
                                     run_speed_mps=data["clips"]["run"]["gait"]["meters_per_cycle"]/durations["run"]),
                       clips={role: NAMES[role] for role in data["clips"]},
                       durations_seconds={NAMES[r]: duration for r,duration in durations.items()}, animation=animation)
        (scratch / "character-profile.json").write_bytes(encoded(profile))
        (scratch / "source-manifest.json").write_bytes(encoded(data))
        (scratch / "PROVENANCE.txt").write_text("Local user-owned Mixamo input. Original rights unchanged. This recipe grants no raw-asset redistribution permission.\n", encoding="utf-8")
        names = [MODEL, "character-profile.json", "source-manifest.json", "preparation-audit.json", "PROVENANCE.txt"]
        if "foot_contact" in data:
            contract = contact_contract(scratch / MODEL, data["foot_contact"])
            (scratch / "foot-contact.json").write_bytes(encoded(contract))
            names.append("foot-contact.json")
        lock = dict(schema=1, recipe="prepare-terrain-showcase-mixamo.py", sources=data,
                    recipe_sha256=digest(Path(__file__).resolve()),
                    source_manifest_sha256=digest(args.manifest),
                    outputs=[dict(file=n, sha256=digest(scratch/n), bytes=(scratch/n).stat().st_size) for n in names])
        (scratch / "asset-lock.json").write_bytes(encoded(lock))
        names.append("asset-lock.json")
        require(load_manifest(args.manifest) == data, "Source manifest changed during preparation")
        for name in names:
            target = output/name
            require(not target.exists() or target.is_file() and target.read_bytes() == (scratch/name).read_bytes(),
                    f"Conflicting output preserved: {target}")
        output.mkdir(parents=True, exist_ok=True)
        for name in names:
            publish(output/name, (scratch/name).read_bytes())
        print(json.dumps(dict(output=str(output/MODEL), sha256=digest(output/MODEL), clips=list(data["clips"]),
                              native_engine_verified=False, source_vs_export_skin_verified=False), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Mixamo preparation failed: {error}", file=sys.stderr)
        sys.exit(1)
