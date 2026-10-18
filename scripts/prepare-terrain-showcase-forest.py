"""Prepare four authenticated CC0 tree families for terrain_showcase.

Run the normal asset preparation once for rocks/grass/fern, then:
  blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-forest.py -- CACHE

An optional --baseline-runtime PATH selects a preserved previous runtime.json.
Source files and content-addressed outputs are immutable. Only runtime.json is
published atomically after all families and their cutout checks succeed.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import struct
import sys

import bpy
import numpy as np
from mathutils import Vector


SPECS = [
    ("fir-sapling-a", "fir_sapling_medium", "fir_sapling_medium_a_LOD1", "fir_sapling_medium_branches"),
    ("fir-mature-b", "fir_tree_01", "fir_tree_01_b_LOD1", "fir_tree_01_trunk_b"),
    ("fir-mature-c", "fir_tree_01", "fir_tree_01_c_LOD1", "fir_tree_01_trunk_c"),
    ("broadleaf-small-a", "tree_small_02", "tree_small_02_LOD1", "tree_small_02_trunk"),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def triangles(mesh):
    return sum(len(p.vertices) - 2 for p in mesh.polygons)


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for material in list(bpy.data.materials):
        if material.users == 0:
            bpy.data.materials.remove(material)
    for image in list(bpy.data.images):
        if image.users == 0:
            bpy.data.images.remove(image)


def canonical_name(name):
    # Only Blender's duplicate datablock suffix, never an authored species name.
    return name.rsplit(".", 1)[0] if len(name) > 4 and name[-4] == "." and name[-3:].isdigit() else name


def source_texture(root, asset, basename, role):
    folder = root / "source" / asset / "textures"
    matches = [folder / f"{basename}_{role}_1k.{ext}" for ext in ("png", "jpg", "exr")]
    matches = [path for path in matches if path.exists()]
    if len(matches) != 1:
        raise ValueError(f"Expected one authenticated texture: {asset}/{basename}/{role}")
    return matches[0]


def adapt_material(material, root, runtime, asset, helper):
    """Explicit source-image glTF PBR subset; source UV coordinates survive.

    Retain image-vector links (including author mapping); procedural bark mixes,
    translucency and displacement are not baked into source photographs.
    """
    name = canonical_name(material.name)
    if name == "fir_sapling_medium_branches_dead":
        basename = "fir_sapling_medium_branches"
    elif name == "fir_tree_01_dead_branches":
        basename = "fir_tree_01_bark"
    elif name == "tree_small_02_branches":
        basename = "tree_small_02_branch"
    elif name == "tree_small_02_trunk":
        basename = "tree_small_02"
    else:
        basename = name
    tree = material.node_tree
    if tree is None:
        raise ValueError(f"Missing source node material: {name}")
    shader = next((n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if shader is None:
        # Some author leaf materials mix Diffuse/Translucent nodes instead of
        # Principled. The declared source-image PBR subset remains the same.
        shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    images = {}
    texture_records = {}
    for role, color_space in (("diff", "sRGB"), ("nor_gl", "Non-Color"), ("rough", "Non-Color")):
        path = source_texture(root, asset, basename, role)
        node = next((n for n in tree.nodes if n.type == "TEX_IMAGE" and n.image is not None
                     and canonical_name(n.image.name).startswith(basename + "_" + role)), None)
        if node is None:
            node = tree.nodes.new("ShaderNodeTexImage")
        node.image = bpy.data.images.load(str(path), check_existing=True)
        node.image.colorspace_settings.name = color_space
        images[role] = node
        texture_records[role] = path.relative_to(root).as_posix()
    cutout = name.endswith("_twigs") or name.endswith("_twig") or name.endswith("_leaves")
    packed_record = None
    if cutout:
        alpha = source_texture(root, asset, basename, "alpha")
        images["diff"].image, packed_record = helper.pack_source_cutout(
            root, runtime, asset, source_texture(root, asset, basename, "diff"), alpha)
        tree.links.new(images["diff"].outputs["Alpha"], shader.inputs["Alpha"])
        material.surface_render_method = "DITHERED"
        texture_records["alpha"] = alpha.relative_to(root).as_posix()
    else:
        for link in list(shader.inputs["Alpha"].links):
            tree.links.remove(link)
        shader.inputs["Alpha"].default_value = 1.0
    tree.links.new(images["diff"].outputs["Color"], shader.inputs["Base Color"])
    tree.links.new(images["rough"].outputs["Color"], shader.inputs["Roughness"])
    normal = tree.nodes.new("ShaderNodeNormalMap")
    normal.inputs["Strength"].default_value = 1.0
    tree.links.new(images["nor_gl"].outputs["Color"], normal.inputs["Color"])
    tree.links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    shader.inputs["Metallic"].default_value = 0.0
    outputs = [node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output]
    if len(outputs) != 1:
        raise ValueError(f"Expected one active material output: {name}")
    tree.links.new(shader.outputs["BSDF"], outputs[0].inputs["Surface"])
    return cutout, packed_record, texture_records


def trunk_section(mesh, material_index, height):
    points = []
    for polygon in mesh.polygons:
        if polygon.material_index != material_index:
            continue
        for a, b in polygon.edge_keys:
            va, vb = mesh.vertices[a].co, mesh.vertices[b].co
            if (va.z <= height < vb.z) or (vb.z <= height < va.z):
                points.append(va.lerp(vb, (height - va.z) / (vb.z - va.z)))
    return points


def trunk_origin(obj, name):
    mesh = obj.data
    index = next(i for i, material in enumerate(mesh.materials) if canonical_name(material.name) == name)
    vertex_ids = {v for p in mesh.polygons if p.material_index == index for v in p.vertices}
    bottom = min(mesh.vertices[i].co.z for i in vertex_ids)
    # A fixed 5 cm section above the live trunk's lowest point excludes the
    # canopy and dead-branch material. Log this exact plane for reproduction.
    plane = bottom + 0.05
    points = trunk_section(mesh, index, plane)
    if not points:
        raise ValueError(f"No live-trunk base section: {name}")
    origin = Vector(((min(v.x for v in points) + max(v.x for v in points)) * 0.5,
                     (min(v.y for v in points) + max(v.y for v in points)) * 0.5, bottom))
    sections = []
    for h in (0.05, 0.2, 0.5, 1.0, 1.3):
        p = trunk_section(mesh, index, bottom + h)
        if p:
            sections.append({"height_m": h, "width_x_m": max(v.x for v in p) - min(v.x for v in p),
                             "width_y_m": max(v.y for v in p) - min(v.y for v in p)})
    return origin, {"method": "live trunk base-section XY bounding centre; live trunk minimum Z",
                    "source_pivot_m": list(origin), "base_section_height_m": 0.05,
                    "material": name, "sections": sections}


def mesh_arrays(mesh):
    mesh.calc_loop_triangles()
    vertices = np.empty(len(mesh.vertices) * 3, np.float32)
    mesh.vertices.foreach_get("co", vertices)
    vertices = vertices.reshape(-1, 3)
    indices = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("vertices", indices)
    loops = np.empty(len(mesh.loop_triangles) * 3, np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    uv = np.empty(len(mesh.loops) * 2, np.float32)
    mesh.uv_layers.active.data.foreach_get("uv", uv)
    return vertices[indices.reshape(-1, 3)], uv.reshape(-1, 2)[loops.reshape(-1, 3)]


def projected_mask(positions, uv, alpha, angle, bounds):
    """CPU-only alpha-aware orthographic coverage sampling, shared view bounds.

    Samples are deterministic with at least 16 samples per projected pixel of
    triangle area. This is an approximate binary coverage audit, not a render
    or a proof of visual equivalence; overlaps only occupy one mask pixel.
    """
    direction = np.array([math.cos(angle), math.sin(angle), 0.0])
    x = positions @ direction
    z = positions[:, :, 2]
    left, right, bottom, top = bounds
    width, height = 256, 512
    xy = np.stack(((x - left) / (right - left) * (width - 1),
                   (z - bottom) / (top - bottom) * (height - 1)), axis=2)
    edge_a, edge_b = xy[:, 1] - xy[:, 0], xy[:, 2] - xy[:, 0]
    area = np.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0]) * 0.5
    samples = np.maximum(4, np.ceil(area * 16)).astype(np.int32)
    mask = np.zeros((height, width), dtype=np.bool_)
    for count in (4, 16, 64, 256, 1024, 4096, 16384):
        previous = count // 4 if count > 4 else 0
        selected = np.flatnonzero((samples > previous) & (samples <= count) & (area > 1e-7))
        # Bound temporary arrays to approximately one million samples.
        for start in range(0, len(selected), max(1, 1000000 // count)):
            ids = selected[start:start + max(1, 1000000 // count)]
            t = np.arange(count, dtype=np.float32) + 0.5
            a = np.sqrt(t / count)
            b = np.mod(t * 0.61803398875, 1.0)
            bary = np.stack((1 - a, a * (1 - b), a * b), axis=1)
            p = np.einsum("sk,nkd->nsd", bary, xy[ids]).reshape(-1, 2)
            tex = np.einsum("sk,nkd->nsd", bary, uv[ids]).reshape(-1, 2)
            tx = np.floor(np.mod(tex[:, 0], 1.0) * alpha.shape[1]).astype(np.int32).clip(0, alpha.shape[1] - 1)
            ty = np.floor((1 - np.mod(tex[:, 1], 1.0)) * alpha.shape[0]).astype(np.int32).clip(0, alpha.shape[0] - 1)
            covered = alpha[ty, tx] >= 0.28
            p = np.rint(p[covered]).astype(np.int32)
            inside = (p[:, 0] >= 0) & (p[:, 0] < width) & (p[:, 1] >= 0) & (p[:, 1] < height)
            p = p[inside]
            mask[p[:, 1], p[:, 0]] = True
    if np.any(samples > 16384):
        raise ValueError("Coverage audit triangle exceeds deterministic sample budget")
    return mask


def coverage_views(arrays, alpha):
    positions, uv = arrays
    masks = []
    for angle in np.arange(8) * math.tau / 8:
        x = positions @ np.array([math.cos(angle), math.sin(angle), 0.0])
        bounds = (float(x.min()) - 0.01, float(x.max()) + 0.01,
                  float(positions[:, :, 2].min()) - 0.01, float(positions[:, :, 2].max()) + 0.01)
        masks.append((angle, bounds, projected_mask(positions, uv, alpha, angle, bounds)))
    return masks


def simplify(obj, budget, hard_limit=None):
    # Blender's collapse target is approximate for disconnected/non-manifold
    # source geometry. Inspect the actual result and bound any small overshoot.
    for _ in range(3):
        before = triangles(obj.data)
        if before <= budget:
            return
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        modifier = obj.modifiers.new("Material-specific showcase budget", "DECIMATE")
        modifier.ratio = max(0.0001, (budget * 0.99 - 1) / before)
        modifier.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier=modifier.name)
    if triangles(obj.data) > budget:
        if hard_limit is not None and triangles(obj.data) <= hard_limit:
            # Disconnected branch patches have a topology floor. Preserve
            # those components instead of deleting them to force a soft goal.
            return
        raise ValueError(f"Simplification exceeded material budget: {obj.name}: {triangles(obj.data)} > {budget}")


def simplify_broadleaf(obj, alpha, runtime, variant):
    original = obj.data.copy()
    before = triangles(original)
    source_arrays = mesh_arrays(original)
    masks = coverage_views(source_arrays, alpha)
    experiments = []
    for budget in (30000, 45000, 60000):
        obj.data = original.copy()
        simplify(obj, budget)
        arrays = mesh_arrays(obj.data)
        views = []
        for angle, bounds, reference in masks:
            actual = projected_mask(*arrays, alpha, angle, bounds)
            intersection = np.count_nonzero(reference & actual)
            union = np.count_nonzero(reference | actual)
            views.append({"azimuth_degrees": round(math.degrees(angle)),
                          "source_covered_pixels": int(reference.sum()),
                          "candidate_covered_pixels": int(actual.sum()),
                          "source_recall": intersection / max(1, int(reference.sum())),
                          "intersection_over_union": intersection / max(1, union)})
        row = {"budget": budget, "triangles": triangles(obj.data), "views": views}
        experiments.append(row)
        print(f"Broadleaf coverage budget {budget}: minimum source recall {min(v['source_recall'] for v in views):.4f}", flush=True)
        # Selecting geometry by a declared coverage budget does not grant visual
        # acceptance. Actual Myth screenshots remain the acceptance evidence.
        if min(v["source_recall"] for v in views) >= 0.96:
            break
    record = {"method": "deterministic CPU alpha-aware surface sampling; 256x512; eight side azimuths; shared source bounds; >=16 samples per projected triangle pixel",
              "limitations": "Approximate projected coverage, not a rendered lighting/normal/depth/wind comparison. No top-down view. Engine screenshot review is still required.",
              "source_triangles": before, "selected_triangles": triangles(obj.data),
              "target_min_source_recall": 0.96,
              "selected_min_source_recall": min(v["source_recall"] for v in experiments[-1]["views"]),
              "coverage_target_met": min(v["source_recall"] for v in experiments[-1]["views"]) >= 0.96,
              "experiments": experiments}
    (runtime / f"{variant}-foliage-coverage.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def publish_glb(obj, runtime, slot, cutout, packed_sha256=None):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    obj.name = slot
    temporary = runtime / f"{slot}.pending.glb"
    bpy.ops.export_scene.gltf(filepath=str(temporary), export_format="GLB", use_selection=True,
                             export_apply=True, export_animations=False, export_cameras=False, export_lights=False)
    data = temporary.read_bytes()
    length = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20:20 + length])
    for material in gltf.get("materials", []):
        material["alphaMode"] = "MASK" if cutout else "OPAQUE"
        if cutout:
            material["alphaCutoff"] = 0.28
            image_id = gltf["textures"][material["pbrMetallicRoughness"]["baseColorTexture"]["index"]]["source"]
            image = gltf["images"][image_id]
            view = gltf["bufferViews"][image["bufferView"]]
            offset = 28 + length + view.get("byteOffset", 0)
            header = data[offset:offset + 26]
            if image.get("mimeType") != "image/png" or header[:8] != b"\x89PNG\r\n\x1a\n" or header[24:26] != bytes((16, 6)):
                raise ValueError(f"Export omitted authenticated RGBA coverage: {slot}")
            embedded = data[offset:offset + view["byteLength"]]
            if not packed_sha256 or hashlib.sha256(embedded).hexdigest() != packed_sha256:
                raise ValueError(f"Export changed source-encoded cutout bytes: {slot}")
    encoded = json.dumps(gltf, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 4)
    tail = data[20 + length:]
    temporary.write_bytes(struct.pack("<III", 0x46546C67, 2, 20 + len(encoded) + len(tail))
                          + struct.pack("<II", len(encoded), 0x4E4F534A) + encoded + tail)
    digest = sha(temporary)
    path = runtime / f"{slot}-{digest}.glb"
    if path.exists():
        if sha(path) != digest:
            raise ValueError(f"Conflicting immutable runtime file: {path}")
        temporary.unlink()
    else:
        temporary.rename(path)
    return path, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--baseline-runtime", type=Path)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    root = args.directory.resolve()
    spec = importlib.util.spec_from_file_location("showcase_source_helpers", Path(__file__).with_name("prepare-terrain-showcase-assets.py"))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    source_lock_sha = helper.verify_sources(root)
    baseline_path = args.baseline_runtime or (root / "runtime-baseline.json" if (root / "runtime-baseline.json").exists() else root / "runtime.json")
    if not baseline_path.exists():
        raise ValueError("Prepare the normal showcase assets first, or pass --baseline-runtime to its preserved manifest")
    baseline = json.loads(baseline_path.read_text())
    models = [m for m in baseline["models"] if m["kind"] != "tree"]
    if {m["kind"] for m in models} != {"rock", "grass", "fern"}:
        raise ValueError("Baseline must contain authenticated rock, grass and fern runtime models")
    for model in models:
        relative = Path(model["file"])
        if relative.is_absolute() or ".." in relative.parts or sha(root / relative) != model["sha256"]:
            raise ValueError(f"Missing or changed unchanged-runtime model: {model['slot']}")
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    packed = [p for p in baseline.get("packed_cutouts", []) if "fir_sapling_medium" not in p["source_rgb"]]
    for record in packed:
        relative = Path(record["file"])
        if relative.is_absolute() or ".." in relative.parts or sha(root / relative) != record["sha256"]:
            raise ValueError(f"Missing or changed unchanged-runtime cutout: {record['file']}")
    audits = []
    for variant, asset, object_name, trunk_material in SPECS:
        clear_scene()
        source_file = root / "source" / asset / f"{asset}.blend"
        with bpy.data.libraries.load(str(source_file), link=False) as (source, destination):
            if object_name not in source.objects:
                raise ValueError(f"Missing pinned author object: {object_name}")
            destination.objects = [object_name]
        obj = destination.objects[0]
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        lo = [min(v.co[i] for v in obj.data.vertices) for i in range(3)]
        hi = [max(v.co[i] for v in obj.data.vertices) for i in range(3)]
        origin, trunk_audit = trunk_origin(obj, trunk_material)
        for vertex in obj.data.vertices:
            vertex.co -= origin
        obj.location = (0, 0, 0)
        source_count = triangles(obj.data)
        material_records = {}
        alpha = None
        for material in obj.data.materials:
            name = canonical_name(material.name)
            cutout, record, textures = adapt_material(material, root, runtime, asset, helper)
            material_records[name] = (cutout, textures, record)
            if record:
                packed.append(record)
                if asset == "tree_small_02":
                    alpha = helper.encoded_source_pixels(root / record["source_alpha"])[:, :, 0] / 65535.0
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="MATERIAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        parts = sorted((o for o in bpy.context.scene.objects if o.type == "MESH"),
                       key=lambda o: canonical_name(o.data.materials[0].name))
        family = {"variant": variant, "asset": asset, "source_object": object_name,
                  "source_extent_m": [hi[i] - lo[i] for i in range(3)], "source_triangles": source_count,
                  "trunk": trunk_audit, "parts": []}
        for index, part in enumerate(parts):
            material = canonical_name(part.data.materials[0].name)
            is_trunk = material == trunk_material
            slot = f"tree-{variant}-trunk" if is_trunk else f"tree-{variant}-{index}"
            cutout, textures, packed_record = material_records[material]
            before = triangles(part.data)
            coverage = None
            if asset == "tree_small_02" and cutout:
                coverage = simplify_broadleaf(part, alpha, runtime, variant)
                budget = coverage["experiments"][-1]["budget"]
            elif cutout:
                budget = before  # Preserve every author's needle-card triangle.
            else:
                budget = 4500 if is_trunk else (1500 if "dead" in material else (6000 if asset == "tree_small_02" else 2500))
                simplify(part, budget, hard_limit=6000)
            path, digest = publish_glb(part, runtime, slot, cutout,
                                       packed_record["sha256"] if packed_record else None)
            row = {"slot": slot, "kind": "tree", "variant": variant,
                   "file": path.relative_to(root).as_posix(), "sha256": digest,
                   "triangles": triangles(part.data), "source": asset, "source_object": object_name,
                   "source_triangles": source_count, "source_extent_m": family["source_extent_m"],
                   "source_material": material, "material_source_triangles": before,
                   "material_triangle_target": budget,
                   "material_triangle_budget": budget if cutout else 6000, "source_textures": textures,
                   "trunk": trunk_audit if is_trunk else None,
                   "foliage_geometry_preserved": cutout and asset != "tree_small_02"}
            models.append(row)
            family["parts"].append({"slot": slot, "source_material": material, "source_triangles": before,
                                    "runtime_triangles": row["triangles"], "target": budget,
                                    "hard_budget": row["material_triangle_budget"]})
            if coverage:
                family["foliage_coverage"] = coverage
        family["runtime_triangles"] = sum(p["runtime_triangles"] for p in family["parts"])
        audits.append(family)
        print(f"Prepared {variant}: {family['runtime_triangles']} triangles", flush=True)
    manifest = {"schema": 1, "preparation_version": 3, "blender_version": bpy.app.version_string,
                "source_lock_sha256": source_lock_sha, "models": models,
                "packed_cutouts": list({p["sha256"]: p for p in packed}.values()), "forest_families": audits,
                "derivation": "Four explicit CC0 tree families from authenticated Poly Haven author LOD1 data. Live-trunk base section defines the pivot. Split by material before bounded simplification; preserve all fir alpha-card geometry. Broadleaf leaf geometry has an eight-view CPU alpha coverage audit, requiring actual engine screenshot review. Source-image glTF PBR subset retains source RGB, normal, roughness, UV mapping and sidedness; procedural bark mixing, translucency and displacement are not baked. RGB and separate linear alpha are prepacked losslessly as 16-bit RGBA, MASK cutoff 0.28. Rocks/grass/fern retain verified prior immutable runtime bytes."}
    pending = root / "runtime.pending.json"
    with pending.open("w", encoding="utf-8") as output:
        output.write(json.dumps(manifest, indent=2) + "\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(pending, root / "runtime.json")


if __name__ == "__main__":
    main()
