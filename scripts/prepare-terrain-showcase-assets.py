"""Build deterministic runtime LODs from the downloaded CC0 models using Blender.

Run with Blender, without opening a window:
  blender --background --factory-startup --disable-autoexec --python scripts/prepare-terrain-showcase-assets.py -- CACHE

Tree geometry uses the author's preserved alpha-card LOD1; other models use
bounded geometry simplification. This is not a runtime LOD selection system.
The original photographs, meshes, materials and attribution remain in the cache.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

import bpy
from mathutils import Vector


def verify_sources(root):
    """Authenticate current bytes before Blender can import any source data."""
    lock_bytes = (root / "sources.lock.json").read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("schema") != 1 or not lock.get("files"):
        raise ValueError("Missing or unsupported source asset lock")
    locked_paths = {entry["file"] for entry in lock["files"]}
    required_alpha = {
        f"source/{asset}/textures/{asset}_alpha_1k.png"
        for asset in ("grass_medium_01", "fern_02")
    }
    if not required_alpha.issubset(locked_paths):
        raise ValueError("The source lock must authenticate separate grass and fern alpha maps; rerun the fetch script")
    for entry in lock["files"]:
        relative = Path(entry["file"])
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
            raise ValueError(f"Unsafe source asset path: {relative}")
        if path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Source byte length mismatch: {relative}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                digest.update(chunk)
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Source SHA256 mismatch: {relative}")
    return hashlib.sha256(lock_bytes).hexdigest()


def restore_separate_alpha(obj, root, asset):
    """Pack authenticated RGB + linear alpha using the same source UV mapping.

    The official grass/fern glTF files name their diffuse image "diff-alpha"
    but actually reference RGB JPEGs. AlphaMode by itself cannot recover the
    missing mask. Blender's glTF exporter composes the untouched base RGB and
    this explicit red-channel mask into a single RGBA PNG in the runtime GLB.
    """
    if asset not in {"grass_medium_01", "fern_02"}:
        return
    alpha = bpy.data.images.load(str(root / "source" / asset / "textures" / f"{asset}_alpha_1k.png"), check_existing=True)
    alpha.colorspace_settings.name = "Non-Color"
    for material in obj.data.materials:
        if material is None or not material.use_nodes:
            raise ValueError(f"Expected a source PBR node material: {asset}")
        tree = material.node_tree
        shaders = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]
        if len(shaders) != 1 or not shaders[0].inputs["Base Color"].is_linked:
            raise ValueError(f"Expected one directly textured PBR shader: {asset}")
        shader = shaders[0]
        base = shader.inputs["Base Color"].links[0].from_node
        if base.type != "TEX_IMAGE" or base.image is None or tuple(base.image.size) != tuple(alpha.size):
            raise ValueError(f"Source diffuse/alpha dimensions or mapping differ: {asset}")
        mask = tree.nodes.new("ShaderNodeTexImage")
        mask.label = "Authenticated source alpha (linear)"
        mask.image = alpha
        mask.extension = base.extension
        mask.interpolation = base.interpolation
        if base.inputs["Vector"].is_linked:
            tree.links.new(base.inputs["Vector"].links[0].from_socket, mask.inputs["Vector"])
        separate = tree.nodes.new("ShaderNodeSeparateColor")
        separate.mode = "RGB"
        tree.links.new(mask.outputs["Color"], separate.inputs["Color"])
        tree.links.new(separate.outputs["Red"], shader.inputs["Alpha"])


def main():
    root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    source_lock_sha256 = verify_sources(root)
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    result = []
    for kind, asset, triangle_budget in [
        ("tree", "fir_sapling_medium", None),
        ("rock", "rock_moss_set_01", 3000),
        ("grass", "grass_medium_01", 2500),
        ("fern", "fern_02", 3500),
    ]:
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.object.delete(use_global=False)
        if kind == "tree":
            # The official glTF exports only LOD0's individual needle geometry.
            # The pinned .blend contains the author's coverage-preserving cards.
            # Append one exact data object; never open/evaluate source scripts.
            object_name = "fir_sapling_medium_a_LOD1"
            with bpy.data.libraries.load(str(root / "source" / asset / f"{asset}.blend"), link=False) as (source, destination):
                if object_name not in source.objects:
                    raise ValueError(f"Pinned author LOD is missing: {object_name}")
                destination.objects = [object_name]
            bpy.context.scene.collection.objects.link(destination.objects[0])
            for image in bpy.data.images:
                if image.source == "FILE" and asset in image.name:
                    image.filepath = str(root / "source" / asset / "textures" / Path(bpy.path.basename(image.filepath)).name)
                    image.reload()
        else:
            bpy.ops.import_scene.gltf(filepath=str(root / "source" / asset / f"{asset}.gltf"))
        meshes = sorted((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: o.name)
        if not meshes:
            raise ValueError(f"No meshes in {asset}")
        selected = meshes[0]
        for obj in list(bpy.context.scene.objects):
            if obj != selected:
                bpy.data.objects.remove(obj, do_unlink=True)
        selected.select_set(True)
        bpy.context.view_layer.objects.active = selected
        restore_separate_alpha(selected, root, asset)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
        coordinates = [vertex.co for vertex in selected.data.vertices]
        lo = Vector([min(v[i] for v in coordinates) for i in range(3)])
        hi = Vector([max(v[i] for v in coordinates) for i in range(3)])
        center = Vector(((lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5, lo.z))
        for vertex in selected.data.vertices:
            vertex.co -= center
        selected.location = (0, 0, 0)
        original_triangles = sum(len(p.vertices) - 2 for p in selected.data.polygons)
        # Split before simplification. Global collapse prioritizes the broad
        # bark surfaces while deleting tiny needle surfaces, destroying crown
        # coverage and turning branches into large spikes.
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.mesh.separate(type="MATERIAL")
        bpy.ops.object.mode_set(mode="OBJECT")
        parts = sorted((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: o.name)
        for index, obj in enumerate(parts):
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            obj.name = f"{kind}-{index}"
            part_triangles = sum(len(p.vertices) - 2 for p in obj.data.polygons)
            if triangle_budget is not None and part_triangles > triangle_budget:
                decimate = obj.modifiers.new("Showcase material-aware runtime budget", "DECIMATE")
                decimate.ratio = triangle_budget / part_triangles
                decimate.use_collapse_triangulate = True
                bpy.ops.object.modifier_apply(modifier=decimate.name)
            temporary = runtime / f"{kind}-{index}.pending.glb"
            bpy.ops.export_scene.gltf(filepath=str(temporary), export_format="GLB", use_selection=True, export_apply=True, export_animations=False, export_cameras=False, export_lights=False)
            if kind in {"tree", "grass", "fern"}:
                # Vegetation uses cutouts with depth writes/shadows, not blended
                # surface ordering. Keep upstream image alpha and UVs intact.
                data = temporary.read_bytes()
                json_length = struct.unpack_from("<I", data, 12)[0]
                gltf = json.loads(data[20:20 + json_length])
                if kind in {"grass", "fern"}:
                    # AlphaMode alone is not evidence that image alpha exists.
                    # Reject an exporter result that drops the repaired mask
                    # before publishing any new runtime manifest.
                    for material in gltf.get("materials", []):
                        texture_index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
                        image = gltf["images"][gltf["textures"][texture_index]["source"]]
                        view = gltf["bufferViews"][image["bufferView"]]
                        image_start = 28 + json_length + view.get("byteOffset", 0)
                        header = data[image_start:image_start + 26]
                        if image.get("mimeType") != "image/png" or header[:8] != b"\x89PNG\r\n\x1a\n" or header[25] != 6:
                            raise ValueError(f"Runtime cutout image must contain RGBA alpha: {asset}")
                for material in gltf.get("materials", []):
                    if material.get("alphaMode") in {"BLEND", "MASK"}:
                        material["alphaMode"] = "MASK"
                        material["alphaCutoff"] = 0.28
                encoded = json.dumps(gltf, separators=(",", ":")).encode()
                encoded += b" " * (-len(encoded) % 4)
                tail = data[20 + json_length:]
                temporary.write_bytes(struct.pack("<III", 0x46546c67, 2, 20 + len(encoded) + len(tail)) + struct.pack("<II", len(encoded), 0x4e4f534a) + encoded + tail)
            digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
            path = runtime / f"{kind}-{index}-{digest}.glb"
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Conflicting immutable runtime file: {path}")
                temporary.unlink()
            else:
                temporary.rename(path)
            result.append({"slot": obj.name, "kind": kind, "file": path.relative_to(root).as_posix(), "triangles": sum(len(p.vertices) - 2 for p in obj.data.polygons), "sha256": digest, "source": asset, "source_object": "fir_sapling_medium_a_LOD1" if kind == "tree" else "first model variant", "source_triangles": original_triangles, "source_extent_m": list(hi - lo)})
    manifest = {"schema": 1, "blender_version": bpy.app.version_string, "source_lock_sha256": source_lock_sha256, "models": result, "derivation": "Exact author object fir_sapling_medium_a_LOD1, retain full author alpha-card geometry. Other models use first variant and material split before simplification (3000 rock, 2500 grass, 3500 fern triangles). Grass/fern source RGB plus separate linear alpha are packed to RGBA using the same source UVs. Recenter base; vegetation BLEND or MASK is normalized to MASK 0.28 without changing source alpha or sidedness. Source files authenticated by sources.lock.json."}
    with (root / "runtime.pending.json").open("w", encoding="utf-8") as output:
        output.write(json.dumps(manifest, indent=2) + "\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(root / "runtime.pending.json", root / "runtime.json")


if __name__ == "__main__":
    main()
