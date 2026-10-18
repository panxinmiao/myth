#!/usr/bin/env python3
"""Prepare a user-supplied Soldier GLB as a local Myth compatibility fixture.

The Soldier source is deliberately not downloaded or relicensed. Its original
Idle/Walk/Run are preserved by default. Explicit --legacy-quaternius enables
the previous cross-library jump experiment, solely for comparison.
Output belongs outside the repository.
Requires Blender 5.2.1 LTS; all other operations use Python's standard library.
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
import zipfile

MODEL = "Soldier-locomotion.glb"
SOURCE_SHA = "dfb230fc1f942f259dd00281a1186953ad602fc5d69067ce63e24b2aa439736b"
ANIMATION_URL = "https://opengameart.org/sites/default/files/universal_animation_librarystandard.zip"
ANIMATION_PAGE = "https://opengameart.org/content/universal-animation-library"
ANIMATION_SHA = "18ff1a7215f4852b320203e8aaf02a1578b5c8eef9027fbaedfcedc7b85a3ac2"
ANIMATION_MEMBER = "Animation Library[Standard]/Godot/AnimationLibrary_Godot_Standard.glb"
ANIMATION_GLB_SHA = "1b7bf67866360665426bb99e4c71bd619f19b408453c24e30f0c3071601eee5c"
NATIVE_ROLES = ("Idle", "Walk", "Run")
ROLES = NATIVE_ROLES + ("Jump_Start", "Jump_Idle", "Jump_Land")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_bytes(value):
    return (json.dumps(value, indent=2) + "\n").encode("utf-8")


def publish(path, data):
    """Publish atomically, retaining existing identical files and all conflicts."""
    if path.exists():
        require(path.is_file() and path.read_bytes() == data, f"Conflicting output preserved: {path}")
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".myth-soldier-", suffix=".tmp", dir=path.parent)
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


def read_glb(data):
    require(data[:4] == b"glTF" and struct.unpack_from("<I", data, 4)[0] == 2, "Expected glTF 2.0 GLB")
    require(struct.unpack_from("<I", data, 8)[0] == len(data), "GLB length mismatch")
    document = None
    binary = None
    offset = 12
    while offset < len(data):
        size, kind = struct.unpack_from("<II", data, offset)
        chunk = data[offset + 8:offset + 8 + size]
        require(len(chunk) == size, "Truncated GLB chunk")
        if kind == 0x4E4F534A:
            document = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        offset += 8 + size
    require(document is not None and binary is not None, "Missing GLB JSON/BIN chunk")
    return document, binary


def contact_contract(data):
    """Keep every exported vertex: an exact, bounded full-mesh support fixture.

    This small Soldier has fewer than 8192 exported vertices. Unlike production
    sparse support samples, keeping all of them has no selection approximation
    error and needs no assumed stance, bind-height filter or statistical audit.
    The runtime still evaluates these exact positions with its actual skin pose.
    """
    document, binary = read_glb(data)
    require(len(document["skins"]) == 1 and len(document["meshes"]) == 1,
            "Contact fixture requires one shared skin and one glTF mesh")
    skin = document["skins"][0]
    formats = {5121: ("B", 1), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
    widths = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}

    def value(index, vertex):
        accessor = document["accessors"][index]
        require("sparse" not in accessor and "bufferView" in accessor, "Unsupported contact accessor")
        view = document["bufferViews"][accessor["bufferView"]]
        kind, size = formats[accessor["componentType"]]
        count = widths[accessor["type"]]
        stride = view.get("byteStride", count * size)
        offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0) + vertex * stride
        require(0 <= vertex < accessor["count"], "Contact vertex out of bounds")
        row = list(struct.unpack_from("<" + kind * count, binary, offset))
        if accessor.get("normalized") and kind != "f":
            row = [x / ((1 << (size * 8)) - 1) for x in row]
        return row

    points = []
    for primitive_index, primitive in enumerate(document["meshes"][0]["primitives"]):
        attributes = primitive["attributes"]
        for vertex in range(document["accessors"][attributes["POSITION"]]["count"]):
            position = value(attributes["POSITION"], vertex)
            weights = value(attributes["WEIGHTS_0"], vertex)
            require(all(math.isfinite(x) and abs(x) <= 10 for x in position), "Contact vertex outside runtime range")
            require(abs(sum(weights) - 1) <= .00001, "Contact weights are not normalized")
            points.append(dict(primitive_index=primitive_index, vertex_index=vertex,
                               position=position, joints=value(attributes["JOINTS_0"], vertex), weights=weights))
    require(8 <= len(points) <= 8192, "Full-mesh contact fixture exceeds the runtime 8192-point limit")
    return dict(schema=1, model_sha256=sha(data), skin_index=0, mesh_index=0,
                joint_names=[document["nodes"][i]["name"] for i in skin["joints"]],
                source_point_count=len(points), point_count=len(points), max_support_error_mm=0,
                max_ground_normal_tilt_degrees=45,
                spaces=dict(position="Exact exported glTF POSITION mesh-local coordinates, w=1.",
                            joints="Indices into the skin palette, not glTF node indices.",
                            world_position_formula="sum(weight * bone_world * inverse_bind * vec4(position,1)); no second mesh-world transform."),
                validation=dict(method="Exhaustive inclusion of every exported mesh vertex; no sparse approximation.",
                                all_exported_vertices_included=True,
                                selection_error_mm=0,
                                scope="Exact support sampling for the local import fixture; does not prove importer, GPU, slope or gameplay acceptance."),
                points=points)


def source_weight_summary(data):
    """Disclose source weight repair separately from articulation fidelity."""
    document, binary = read_glb(data)
    totals = []
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            accessor = document["accessors"][primitive["attributes"]["WEIGHTS_0"]]
            require(accessor["componentType"] == 5126 and accessor["type"] == "VEC4",
                    "Unexpected Soldier source skin weights")
            view = document["bufferViews"][accessor["bufferView"]]
            offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            stride = view.get("byteStride", 16)
            totals.extend(sum(struct.unpack_from("<4f", binary, offset + index * stride))
                          for index in range(accessor["count"]))
    require(all(math.isfinite(total) and total > 0 for total in totals), "Invalid source skin weights")
    return dict(vertices=len(totals), minimum_sum=min(totals), maximum_sum=max(totals),
                nonunit_sum_over_1e_5=sum(abs(total - 1) > .00001 for total in totals),
                policy="Blender and output normalize every vertex's four weights. Source-fidelity skin comparisons must report raw and normalized source interpretations separately.")


def worker(args):
    import bpy
    from mathutils import Matrix, Vector

    require(bpy.app.version == (5, 2, 1), "Requires Blender 5.2.1 LTS")
    require(sha(args.source.read_bytes()) == SOURCE_SHA, "Unexpected user-supplied Soldier source")
    if not args.native_only:
        require(sha(args.animation_source.read_bytes()) == ANIMATION_GLB_SHA, "Animation library hash mismatch")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.import_scene.gltf(filepath=str(args.source.resolve()))
    scene = bpy.context.scene
    # Import at the same 24 fps used by the glTF importer when constructing its
    # action curves, then sample by source seconds and export uniformly at 120 Hz.
    scene.render.fps = 24
    scene.render.fps_base = 1
    original = next(o for o in scene.objects if o.type == "ARMATURE")
    meshes = [o for o in scene.objects if o.type == "MESH"
              and any(modifier.type == "ARMATURE" and modifier.object == original for modifier in o.modifiers)]
    require(len(meshes) == 2 and len(original.data.bones) == 49, "Unexpected Soldier skeleton/mesh layout")
    native_actions = {name: bpy.data.actions[name] for name in ("Idle", "Walk", "Run", "TPose")}

    def action_set(rig, action):
        rig.animation_data_create()
        rig.animation_data.action = action
        if action.slots:
            rig.animation_data.action_slot = action.slots[0]
        for track in rig.animation_data.nla_tracks:
            track.mute = True

    def set_time(seconds):
        frame = seconds * scene.render.fps
        scene.frame_set(math.floor(frame), subframe=frame % 1)
        bpy.context.view_layer.update()

    def evaluated_points(objects):
        graph = bpy.context.evaluated_depsgraph_get()
        points = []
        for obj in objects:
            evaluated = obj.evaluated_get(graph)
            mesh = evaluated.to_mesh()
            points.extend(evaluated.matrix_world @ v.co for v in mesh.vertices)
            evaluated.to_mesh_clear()
        return points

    def rigid(matrix):
        # Importer's centimeter scale lives on the original armature object.
        # Geometry is baked into meters; retaining that scale in new bone pose
        # matrices would scale the already-baked skin a second time.
        return Matrix.LocRotScale(matrix.translation, matrix.to_quaternion(), Vector((1, 1, 1)))

    action_set(original, native_actions["TPose"])
    set_time(0)
    rest_world = {b.name: original.matrix_world @ b.matrix_local for b in original.data.bones}
    target_reference = {b.name: original.matrix_world @ b.matrix for b in original.pose.bones}
    toe_direction = sum((target_reference[f"mixamorig:{side}ToeBase"].translation
                         - target_reference[f"mixamorig:{side}Foot"].translation
                         for side in ("Left", "Right")), Vector())
    require(toe_direction.xy.length > .01, "Cannot infer Soldier forward from the anatomical feet")
    heading = -math.pi / 2 - math.atan2(toe_direction.y, toe_direction.x)
    points = evaluated_points(meshes)
    low = [min(p[i] for p in points) for i in range(3)]
    high = [max(p[i] for p in points) for i in range(3)]
    scale = 1.8 / (high[2] - low[2])
    normalization = Matrix.Translation((0, 0, -low[2] * scale)) @ Matrix.Rotation(heading, 4, "Z") @ Matrix.Scale(scale, 4)
    rest = {name: rigid(normalization @ matrix) for name, matrix in rest_world.items()}
    reference = {name: rigid(normalization @ matrix) for name, matrix in target_reference.items()}
    parents = {b.name: b.parent.name if b.parent else None for b in original.data.bones}
    ordered = list(parents)
    hips_name = "mixamorig:Hips"
    samples_by_clip = {}
    durations = {}
    for name in ("Idle", "Walk", "Run"):
        action = native_actions[name]
        action_set(original, action)
        duration = float(action.frame_range[1] - action.frame_range[0]) / 24
        count = round(duration * 120) + 1
        samples = []
        for index in range(count):
            set_time(float(action.frame_range[0]) / 24 + duration * index / (count - 1))
            samples.append({bone.name: rigid(normalization @ original.matrix_world @ bone.matrix) for bone in original.pose.bones})
        # Author locomotion stays native; controller placement alone owns travel.
        origin = samples[0][hips_name].translation.copy()
        for sample in samples:
            delta = sample[hips_name].translation - origin
            for matrix in sample.values():
                matrix.translation.x -= delta.x
                matrix.translation.y -= delta.y
        samples_by_clip[name] = samples
        durations[name] = duration

    # Bake transforms into one meter-space FK rig. Both original mesh parts
    # attach to the same complete palette instead of the visor's tiny source skin.
    data = bpy.data.armatures.new("SoldierSkeletonMeters")
    rig = bpy.data.objects.new("SoldierMeters", data)
    scene.collection.objects.link(rig)
    bpy.ops.object.select_all(action="DESELECT")
    rig.select_set(True)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    for name in ordered:
        bone = data.edit_bones.new(name)
        # A new EditBone has zero length. Assigning its matrix before giving it
        # a direction loses that direction when Blender later sets its length.
        bone.length = max(.001, original.data.bones[name].length * scale * original.matrix_world.to_scale().x)
        bone.matrix = rest[name]
        if parents[name]:
            bone.parent = data.edit_bones[parents[name]]
    bpy.ops.object.mode_set(mode="OBJECT")
    constructed_rest_error = max(abs(a - b)
                                 for name in ordered
                                 for row_a, row_b in zip(rest[name], data.bones[name].matrix_local)
                                 for a, b in zip(row_a, row_b))
    require(constructed_rest_error < .00002, "Reconstructed rest bones changed source axes")
    # convert_local_to_pose must use the actual Blender rest matrices, including
    # its small orthogonalization differences from our requested transforms.
    rest = {bone.name: bone.matrix_local.copy() for bone in data.bones}
    for obj in meshes:
        matrix = normalization @ obj.matrix_world
        obj.parent = None
        obj.animation_data_clear()
        obj.data = obj.data.copy()
        obj.data.transform(matrix)
        obj.matrix_world = Matrix.Identity(4)
        obj.parent = rig
        for modifier in obj.modifiers:
            if modifier.type == "ARMATURE":
                modifier.object = rig
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.join()
    mesh = meshes[0]
    mesh.name = "SoldierBodyAndVisor"
    meshes = [mesh]
    # The runtime has four skin influences. glTF already supplies four; normalize
    # after Blender joins the original independently paletted visor/body groups.
    for vertex in mesh.data.vertices:
        influences = sorted(((g.group, g.weight) for g in vertex.groups if g.weight > 0), key=lambda item: -item[1])[:4]
        total = sum(weight for _, weight in influences)
        require(total > 0, "Unweighted Soldier vertex")
        for group in list(vertex.groups):
            mesh.vertex_groups[group.group].remove([vertex.index])
        for group, weight in influences:
            mesh.vertex_groups[group].add([vertex.index], weight / total, "REPLACE")

    def set_global_sample(sample):
        for name in ordered:
            bone = rig.pose.bones[name]
            parent = parents[name]
            kwargs = dict(parent_matrix=sample[parent], parent_matrix_local=rest[parent]) if parent else {}
            bone.matrix_basis = bone.bone.convert_local_to_pose(sample[name], rest[name], invert=True, **kwargs)
        bpy.context.view_layer.update()

    mapping = {}
    ratio = None
    source_heading = None
    recipe = ()
    if not args.native_only:
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=str(args.animation_source.resolve()))
        source_rig = next(obj for obj in set(bpy.data.objects) - before if obj.type == "ARMATURE")
        action_set(source_rig, bpy.data.actions["A_TPose"])
        set_time(0)
        source_reference = {bone.name: source_rig.matrix_world @ bone.matrix for bone in source_rig.pose.bones}
        source_direction = sum((source_reference[f"DEF-toe.{side}"].translation - source_reference[f"DEF-foot.{side}"].translation
                                for side in ("L", "R")), Vector())
        source_heading = -math.pi / 2 - math.atan2(source_direction.y, source_direction.x)
        source_align = Matrix.Rotation(source_heading, 4, "Z").to_quaternion()
        mapping = {"mixamorig:Hips": "DEF-hips", "mixamorig:Spine": "DEF-spine.001",
                   "mixamorig:Spine1": "DEF-spine.002", "mixamorig:Spine2": "DEF-spine.003",
                   "mixamorig:Neck": "DEF-neck", "mixamorig:Head": "DEF-head"}
        for side, suffix in (("Left", "L"), ("Right", "R")):
            for target, source in (("Shoulder", "shoulder"), ("Arm", "upper_arm"), ("ForeArm", "forearm"),
                                   ("Hand", "hand"), ("UpLeg", "thigh"), ("Leg", "shin"), ("Foot", "foot"), ("ToeBase", "toe")):
                mapping[f"mixamorig:{side}{target}"] = f"DEF-{source}.{suffix}"
            for finger, source in (("Thumb", "thumb"), ("Index", "f_index"), ("Middle", "f_middle"), ("Ring", "f_ring"), ("Pinky", "f_pinky")):
                for index in range(1, 4):
                    target = f"mixamorig:{side}Hand{finger}{index}"
                    if target in parents:
                        mapping[target] = f"DEF-{source}.{index:02d}.{suffix}"
        target_leg = (reference["mixamorig:LeftUpLeg"].translation - reference["mixamorig:LeftFoot"].translation).length
        source_leg = (source_reference["DEF-thigh.L"].translation - source_reference["DEF-foot.L"].translation).length
        ratio = target_leg / source_leg
        recipe = (("Jump_Start", "Jump_Start", .4, None, .2),
                  ("Jump_Idle", "Jump_Loop", 0, None, None),
                  ("Jump_Land", "Jump_Land", 0, None, .4))
        for name, source_name, start, end, output_duration in recipe:
            action = bpy.data.actions[source_name]
            action_set(source_rig, action)
            end = float(action.frame_range[1]) / 24 if end is None else end
            duration = output_duration if output_duration is not None else end - start
            samples = []
            count = round(duration * 120) + 1
            for index in range(count):
                set_time(start + (end - start) * index / (count - 1))
                source_pose = {bone.name: source_rig.matrix_world @ bone.matrix for bone in source_rig.pose.bones}
                sample = {}
                for name_bone in ordered:
                    parent = parents[name_bone]
                    matrix = sample[parent] @ rest[parent].inverted() @ rest[name_bone] if parent else rest[name_bone].copy()
                    source = mapping.get(name_bone)
                    if source:
                        delta = source_pose[source].to_quaternion() @ source_reference[source].to_quaternion().inverted()
                        delta = source_align @ delta @ source_align.inverted()
                        rotation = delta @ reference[name_bone].to_quaternion()
                        matrix = Matrix.LocRotScale(matrix.translation, rotation, Vector((1, 1, 1)))
                    if name_bone == hips_name:
                        matrix.translation.z += (source_pose["DEF-hips"].translation.z - source_reference["DEF-hips"].translation.z) * ratio
                    sample[name_bone] = matrix
                samples.append(sample)
            samples_by_clip[name] = samples
            durations[name] = duration

    # Preserve the source's relative vertical motion, including the native Run
    # flight phase. One constant baseline clears the deepest native sole pose;
    # individual samples are never clamped to the ground or independently moved.
    native_sole_bounds = {}
    native_pose_error = 0.
    for name in NATIVE_ROLES:
        lows = []
        for sample in samples_by_clip[name]:
            set_global_sample(sample)
            native_pose_error = max(native_pose_error,
                                    max((rig.pose.bones[bone].matrix.translation - sample[bone].translation).length
                                        for bone in ordered))
            lows.append(min(point.z for point in evaluated_points(meshes)))
        native_sole_bounds[name] = [min(lows), max(lows)]
    require(native_pose_error < .00002, "Native FK pose changed during rig reconstruction")
    baseline = .002 - min(bounds[0] for bounds in native_sole_bounds.values())
    corrections = {}
    gait = {}
    for name, samples in samples_by_clip.items():
        foot_tracks = {side: [] for side in ("Left", "Right")}
        for sample in samples:
            for matrix in sample.values():
                matrix.translation.z += baseline
            for side in foot_tracks:
                foot_tracks[side].append(sample[f"mixamorig:{side}Foot"].translation.copy())
        corrections[name] = [baseline, baseline]
        if name in ("Walk", "Run"):
            velocities = []
            dt = durations[name] / (len(samples) - 1)
            for track in foot_tracks.values():
                cutoff = min(point.z for point in track) + .04
                for previous, point in zip(track, track[1:]):
                    # Forward is Blender -Y, so a planted in-place foot travels
                    # toward +Y relative to the moving body. Reject swing phase.
                    velocity = (point.y - previous.y) / dt
                    if max(previous.z, point.z) < cutoff and velocity > .02:
                        velocities.append(velocity)
            require(velocities, f"No stance samples for native {name}")
            velocities.sort()
            cadence_speed = velocities[len(velocities) // 2]
            left_track = foot_tracks["Left"]
            contact_index = min(range(len(left_track)), key=lambda index: left_track[index].z)
            gait[name] = dict(stance_speed_mps=cadence_speed, meters_per_cycle=cadence_speed * durations[name],
                              left_contact_phase=contact_index / (len(left_track) - 1), stance_samples=len(velocities),
                              method="Median backward low-ankle stance velocity; exact boot support is separate full-mesh contract.")

    keep = {rig, mesh}
    for obj in list(bpy.data.objects):
        if obj not in keep:
            bpy.data.objects.remove(obj, do_unlink=True)
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)
    rig.animation_data_clear()
    rig.animation_data_create()
    scene.render.fps = 120
    info = []
    roles = NATIVE_ROLES if args.native_only else ROLES
    for name in roles:
        samples = samples_by_clip[name]
        duration = durations[name]
        action = bpy.data.actions.new(name)
        action_set(rig, action)
        for index, sample in enumerate(samples):
            set_global_sample(sample)
            frame = duration * 120 * index / (len(samples) - 1)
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
        info.append(dict(name=name, duration_seconds=duration, samples=len(samples),
                         source="User-supplied Soldier native animation" if name in ("Idle", "Walk", "Run") else "Quaternius Universal Animation Library CC0"))
    for track in rig.animation_data.nla_tracks:
        track.mute = False
    scene.frame_set(0)
    for obj in bpy.data.objects:
        obj.select_set(obj in keep)
    bpy.context.view_layer.objects.active = rig
    scene.frame_start = 0
    scene.frame_end = 600
    bpy.ops.export_scene.gltf(filepath=str(args.output_dir / MODEL), export_format="GLB", use_selection=True,
                              export_animations=True, export_animation_mode="NLA_TRACKS", export_force_sampling=True,
                              export_frame_range=False, export_nla_strips=True, export_optimize_animation_size=True,
                              export_anim_single_armature=True, export_skins=True, export_all_influences=False,
                              export_yup=True, export_cameras=False, export_lights=False, export_extras=False,
                              export_image_format="AUTO", export_apply=False)
    audit = dict(blender=bpy.app.version_string, blender_build=bpy.app.build_hash.decode(),
                 source_sha256=SOURCE_SHA, animation_member_sha256=None if args.native_only else ANIMATION_GLB_SHA,
                 source_tpose_bounds=[low, high], normalization_scale=scale, normalization_yaw_radians=heading,
                 height_m=1.8, up_axis="+Y", forward_axis="+Z", runtime_scale=1,
                 joints=len(ordered), source_meshes=2, output_meshes=1,
                 triangles=sum(len(p.vertices) - 2 for p in mesh.data.polygons),
                 animation_mode="native-only" if args.native_only else "legacy-quaternius",
                 native_fk_max_joint_position_error_m=native_pose_error,
                 reconstructed_rest_max_matrix_error=constructed_rest_error,
                 native_sole_bounds_before_baseline_m=native_sole_bounds,
                 constant_sole_baseline_m=baseline,
                 sole_policy="One constant baseline across every clip; native per-frame height and flight are preserved.",
                 source_weight_normalization=source_weight_summary(args.source.read_bytes()),
                 retarget_map=mapping, retarget_translation_ratio=ratio, retarget_source_alignment_radians=source_heading,
                 retarget_recipe=recipe, sole_correction_m=corrections, gait=gait, clips=info,
                 authority="All character/armature outer transforms are constant; only the host controller translates through the world.")
    (args.output_dir / "preparation-audit.json").write_bytes(json_bytes(audit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="User-authorized local Soldier.glb; never modified")
    parser.add_argument("--animation-source", type=Path, help="Hash-pinned Quaternius AnimationLibrary.glb for offline preparation")
    parser.add_argument("--animation-archive", type=Path, help="Hash-pinned Quaternius Standard ZIP (alternative to --animation-source)")
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="Local output outside the repository or under its ignored .local-showcase directory")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--native-only", dest="native_only", action="store_true", default=True,
                       help="Default: preserve only the source Idle/Walk/Run; no cross-library jump motions")
    modes.add_argument("--legacy-quaternius", dest="native_only", action="store_false",
                       help="Explicit comparison only: append the earlier Quaternius jump experiment")
    parser.add_argument("--blender-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else None)
    if args.blender_worker:
        worker(args)
        return
    require(args.blender and args.blender.is_file(), "Pass a Blender 5.2.1 LTS executable")
    require(args.source.is_file() and sha(args.source.read_bytes()) == SOURCE_SHA, "Unexpected Soldier source; expected user-authorized pinned local asset")
    repo = Path(__file__).resolve().parents[1]
    output = args.output_dir.resolve()
    require(not output.is_relative_to(repo) or output.is_relative_to(repo / ".local-showcase"),
            "Soldier fixture output must stay outside the repository or under ignored .local-showcase")
    if not args.native_only:
        require(bool(args.animation_source) != bool(args.animation_archive), "Legacy mode requires exactly one offline animation source or archive")
    else:
        require(not args.animation_source and not args.animation_archive,
                "Native-only mode does not use an external animation source")
    with tempfile.TemporaryDirectory(prefix="myth-soldier-") as directory:
        scratch = Path(directory)
        animation = scratch / "AnimationLibrary.glb"
        worker_command = [str(args.blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(Path(__file__).resolve()), "--", "--blender-worker", "--source", str(args.source.resolve()), "--output-dir", str(scratch)]
        if not args.native_only:
            if args.animation_source:
                animation_data = args.animation_source.read_bytes()
            else:
                archive_data = args.animation_archive.read_bytes()
                require(sha(archive_data) == ANIMATION_SHA, "Animation archive hash mismatch")
                with zipfile.ZipFile(args.animation_archive) as archive:
                    animation_data = archive.read(ANIMATION_MEMBER)
            require(sha(animation_data) == ANIMATION_GLB_SHA, "Animation library GLB hash mismatch")
            animation.write_bytes(animation_data)
            worker_command += ["--legacy-quaternius", "--animation-source", str(animation)]
        else:
            worker_command += ["--native-only"]
        subprocess.run(worker_command, check=True)
        data = (scratch / MODEL).read_bytes()
        document, _ = read_glb(data)
        roles = NATIVE_ROLES if args.native_only else ROLES
        require({clip["name"] for clip in document["animations"]} == set(roles), "Prepared asset does not contain the expected actual animation clips")
        require(not document.get("extensionsRequired"), "Prepared GLB requires unsupported extensions")
        require(all("uri" not in image for image in document.get("images", [])), "Prepared GLB contains external images")
        contract = contact_contract(data)
        (scratch / "foot-contact.json").write_bytes(json_bytes(contract))
        audit = json.loads((scratch / "preparation-audit.json").read_bytes())
        primitive_count = len(document["meshes"][0]["primitives"])
        profile = dict(name="Soldier local compatibility fixture", scale=1, height_m=1.8, up_axis="+Y", forward_axis="+Z",
                       verification=dict(skin_mesh_count=primitive_count, bone_count=len(document["skins"][0]["joints"]),
                                         mesh_count=primitive_count, gltf_mesh_count=1),
                       clips=dict(idle="Idle", walk="Walk", run="Run", **({} if args.native_only else dict(jump_start="Jump_Start", airborne="Jump_Idle", land="Jump_Land"))),
                       durations_seconds={animation["name"]: max(document["accessors"][sampler["input"]]["max"][0] for sampler in animation["samplers"]) for animation in document["animations"]},
                       animation=dict(walk_meters_per_cycle=audit["gait"]["Walk"]["meters_per_cycle"],
                                      run_meters_per_cycle=audit["gait"]["Run"]["meters_per_cycle"],
                                      walk_phase_offset=audit["gait"]["Walk"]["left_contact_phase"],
                                      run_phase_offset=audit["gait"]["Run"]["left_contact_phase"],
                                      takeoff_seconds=.2, landing_min_seconds=.25, landing_max_seconds=.45))
        profile["animation"]["native_walk_speed_mps"] = audit["gait"]["Walk"]["stance_speed_mps"]
        profile["animation"]["native_run_speed_mps"] = audit["gait"]["Run"]["stance_speed_mps"]
        profile["animation"]["native_playback_scale"] = 1
        profile["animation"]["controller_speed_policy"] = "Match controller speed to measured native stance speed before rescaling clip playback."
        native_durations = {clip["name"]: clip["duration_seconds"] for clip in audit["clips"]}
        profile["movement"] = dict(walk_speed_mps=audit["gait"]["Walk"]["meters_per_cycle"] / native_durations["Walk"],
                                   run_speed_mps=audit["gait"]["Run"]["meters_per_cycle"] / native_durations["Run"])
        if args.native_only:
            for key in ("takeoff_seconds", "landing_min_seconds", "landing_max_seconds"):
                del profile["animation"][key]
        (scratch / "character-profile.json").write_bytes(json_bytes(profile))
        notice = f"""LOCAL COMPATIBILITY FIXTURE — SOURCE RIGHTS ARE NOT CHANGED

Soldier source: supplied by the user from their local pygfx examples data.
Source SHA-256: {SOURCE_SHA}
The source GLB has an empty copyright field. This script does not infer a
license from that field, the pygfx project license, or the fact that it is local.
Model geometry, textures, and original Idle/Walk/Run remain subject to their
original rights. No permission to redistribute them is asserted here.
Do not add this GLB or its source to the Myth repository without verifying rights.

"""
        if not args.native_only:
            notice += f"""Added Jump_Start / Jump_Idle / Jump_Land articulation:
Quaternius Universal Animation Library Standard, CC0 1.0.
Creator page: {ANIMATION_PAGE}
Archive URL: {ANIMATION_URL}
Archive SHA-256: {ANIMATION_SHA}
Extracted GLB SHA-256: {ANIMATION_GLB_SHA}
Creator credits Gonzalo Furnier for animation work on this library.
CC0 legal text: https://creativecommons.org/publicdomain/zero/1.0/legalcode

CC0 applies to these added source motions, not to the Soldier model or its
native animations. The resulting combined fixture is not declared CC0.
"""
        (scratch / "PROVENANCE.txt").write_text(notice, encoding="utf-8")
        readme = f"""# Soldier local import fixture

`{MODEL}` is a local compatibility fixture, not the selected fantasy archer and
not a redistributable showcase replacement. It derives from the user-authorized
local Soldier source, SHA-256 `{SOURCE_SHA}`. See `PROVENANCE.txt` for rights.

Native Idle, Walk and Run remain at their original durations. The default
native-only mode contains no jump/air/landing clips and claims no such coverage.
The explicit legacy mode appends the earlier CC0 Quaternius jump experiment.
Geometry and textures remain native.
The source has {audit['source_weight_normalization']['nonunit_sum_over_1e_5']}
vertices with nonunit four-weight sums. Output skin weights are normalized;
raw-weight and normalized-weight source comparisons must be reported separately.
The body and visor share one 49-joint palette after export. A fixed preparation
transform normalizes the character to 1.8 m, glTF +Y up and +Z forward. Horizontal
root travel is removed. One constant {audit['constant_sole_baseline_m']:.9f} m
vertical baseline clears the deepest native pose by 2 mm. The original relative
pelvis bounce and Run flight phase remain; no per-frame sole flattening occurs.
Controller physics owns all world travel.

The generic `character-profile.json` maps {len(roles)} roles and measured native
stance speeds/cadences. Match controller speeds to those native speeds before
changing playback. `foot-contact.json` includes **all {len(contract['points'])} exported
vertices**, giving zero support-selection error for every evaluated pose and
direction. This intentionally costs more CPU than a production sparse foot set.
It proves exhaustive sample coverage, not runtime importer or GPU correctness.
Any runtime contact correction is a separate presentation adjustment; it must
be disabled for source-pose fidelity comparison and reviewed independently.

Exact source hashes, retargeting, normalization and sole corrections are in
`asset-lock.json` and `preparation-audit.json`. This script never edits its inputs
and refuses different existing output files. Rebuild offline with Blender 5.2.1:

```powershell
python scripts/prepare-terrain-showcase-soldier.py --native-only --blender "E:/blender/blender.exe" --source "D:/pygfx/examples/data/Soldier.glb" --output-dir "<outside repository or .local-showcase/characters/soldier>"
```

Actual Myth native-window operation, transitions, collisions and rendered
appearance still require runtime validation. The Soldier's modern equipment is
only an import/animation compatibility fallback, not the fantasy art direction.
"""
        (scratch / "README.md").write_text(readme, encoding="utf-8")
        outputs = [MODEL, "character-profile.json", "foot-contact.json", "preparation-audit.json", "PROVENANCE.txt", "README.md"]
        manifest = dict(schema=1, purpose="User-authorized local compatibility fixture only", license="Original Soldier rights unchanged" + ("; added motions CC0-1.0" if not args.native_only else ""),
                        sources=[dict(path=str(args.source.resolve()), sha256=SOURCE_SHA, bytes=args.source.stat().st_size,
                                      origin="User-supplied local file", redistribution_permission_asserted=False)] +
                                ([] if args.native_only else [dict(creator_page=ANIMATION_PAGE, url=ANIMATION_URL, archive_sha256=ANIMATION_SHA,
                                      member=ANIMATION_MEMBER, member_sha256=ANIMATION_GLB_SHA, license="CC0-1.0")]),
                        outputs=[dict(file=name, bytes=(scratch / name).stat().st_size, sha256=sha((scratch / name).read_bytes())) for name in outputs],
                        recipe=audit)
        (scratch / "asset-lock.json").write_bytes(json_bytes(manifest))
        outputs.append("asset-lock.json")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for name in outputs:
            target = args.output_dir / name
            require(not target.exists() or target.read_bytes() == (scratch / name).read_bytes(), f"Conflicting output preserved: {target}")
        for name in outputs:
            publish(args.output_dir / name, (scratch / name).read_bytes())
        require(sha(args.source.read_bytes()) == SOURCE_SHA, "User source changed during preparation")
        print(json.dumps(dict(output=str(args.output_dir / MODEL), bytes=len(data), sha256=sha(data),
                              clips=list(roles), support_points=len(contract["points"]), verification=profile["verification"]), indent=2))


if __name__ == "__main__":
    main()
