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
import zlib

import bpy
import numpy as np
from mathutils import Vector


def verify_sources(root):
    """Authenticate current bytes before Blender can import any source data."""
    lock_bytes = (root / "sources.lock.json").read_bytes()
    lock = json.loads(lock_bytes)
    if lock.get("schema") != 1 or not lock.get("files"):
        raise ValueError("Missing or unsupported source asset lock")
    locked_paths = {entry["file"] for entry in lock["files"]}
    required_cutouts = {
        f"source/{asset}/textures/{asset}_{role}_1k.{extension}"
        for asset in ("grass_medium_01", "fern_02")
        for role, extension in (("diff", "jpg"), ("alpha", "png"))
    }
    required_cutouts.update(
        f"source/fir_sapling_medium/textures/fir_sapling_medium_twigs_{role}_1k.png"
        for role in ("diff", "alpha")
    )
    if not required_cutouts.issubset(locked_paths):
        raise ValueError("The source lock must authenticate tree, grass and fern color/alpha maps; rerun the fetch script")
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


def encoded_source_pixels(path):
    """Read encoded channels, without sRGB decoding or alpha premultiplication.

    This temporary image never participates in shading. Non-Color is required
    here because source tree PNGs contain 16-bit sRGB samples: reading those as
    sRGB image.pixels returns scene-linear RGB, whereas JPEG pixels stay byte
    encoded. CHANNEL_PACKED also preserves RGB under transparent source pixels.
    """
    image = bpy.data.images.load(str(path), check_existing=False)
    try:
        image.colorspace_settings.name = "Non-Color"
        image.alpha_mode = "CHANNEL_PACKED"
        image.reload()
        width, height = image.size
        pixels = np.empty(width * height * 4, np.float32)
        image.pixels.foreach_get(pixels)
        return np.rint(pixels.reshape(height, width, 4)[::-1] * 65535).clip(0, 65535).astype(np.uint16)
    finally:
        bpy.data.images.remove(image)


def pack_source_cutout(root, runtime, asset, base_path, alpha_path):
    """Write source-encoded RGB + linear coverage directly to a 16-bit PNG.

    Blender 5.2's multi-image glTF packing path copies linearized 16-bit sRGB
    image.pixels into a temporary byte image. That made the exported tree's
    foliage RGB roughly 23/21/8 instead of the source 88/85/51. Prepacking one
    authenticated RGBA image makes glTF copy its original PNG bytes directly.
    No gamma curve, artistic tint, exposure or render color transform is baked.
    """
    rgba = encoded_source_pixels(base_path)
    alpha = encoded_source_pixels(alpha_path)
    if rgba.shape != alpha.shape:
        raise ValueError(f"Source diffuse/alpha dimensions differ: {asset}")
    rgba[:, :, 3] = alpha[:, :, 0]
    height, width, _ = rgba.shape

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)

    rows = rgba.astype(">u2").tobytes()
    stride = width * 8
    scanlines = b"".join(b"\0" + rows[start:start + stride] for start in range(0, len(rows), stride))
    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(scanlines, 9))
           + chunk(b"IEND", b""))
    digest = hashlib.sha256(png).hexdigest()
    path = runtime / f"{asset}-source-cutout-{digest}.png"
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Conflicting immutable runtime image: {path}")
    else:
        temporary = runtime / f"{asset}-source-cutout.pending.png"
        temporary.write_bytes(png)
        os.replace(temporary, path)
    image = bpy.data.images.load(str(path), check_existing=True)
    image.colorspace_settings.name = "sRGB"
    image.alpha_mode = "STRAIGHT"
    return image, {"source_rgb": base_path.relative_to(root).as_posix(), "source_alpha": alpha_path.relative_to(root).as_posix(), "file": path.relative_to(root).as_posix(), "sha256": digest, "rgb_encoding": "source sRGB", "alpha_encoding": "source linear coverage", "channel_bits": 16}


def restore_source_cutouts(obj, root, runtime, asset):
    """Adapt the authenticated color and coverage images to glTF PBR cutouts.

    Grass/fern glTF files name RGB JPEGs "diff-alpha" but omit the separate
    alpha map. The author's tree material has a procedural Blender shader;
    its translucency cannot be represented by the current glTF PBR adapter.
    Keep the source RGB/normal/roughness, UV mapping and material sidedness,
    and provide explicit unmodified coverage to the existing cutout renderer.
    """
    if asset not in {"fir_sapling_medium", "grass_medium_01", "fern_02"}:
        return []
    packed = []
    for material in obj.data.materials:
        if material is None or not material.use_nodes:
            raise ValueError(f"Expected a source PBR node material: {asset}")
        if asset == "fir_sapling_medium" and material.name != "fir_sapling_medium_twigs":
            continue
        tree = material.node_tree
        shaders = [node for node in tree.nodes if node.type == "BSDF_PRINCIPLED"]
        if len(shaders) != 1 or not shaders[0].inputs["Base Color"].is_linked:
            raise ValueError(f"Expected one source PBR shader: {asset}")
        shader = shaders[0]
        if asset == "fir_sapling_medium":
            basename = "fir_sapling_medium_twigs"
            candidates = [node for node in tree.nodes if node.type == "TEX_IMAGE" and node.image is not None and "twigs_diff" in node.image.name]
            if len(candidates) != 1:
                raise ValueError("Expected one authenticated tree foliage color texture")
            base = candidates[0]
        else:
            basename = asset
            base = shader.inputs["Base Color"].links[0].from_node
        if base.type != "TEX_IMAGE" or base.image is None:
            raise ValueError(f"Source color texture or mapping differs: {asset}")
        textures = root / "source" / asset / "textures"
        diffuse = textures / f"{basename}_diff_1k.{'png' if asset == 'fir_sapling_medium' else 'jpg'}"
        alpha = textures / f"{basename}_alpha_1k.png"
        base.image, record = pack_source_cutout(root, runtime, asset, diffuse, alpha)
        tree.links.new(base.outputs["Color"], shader.inputs["Base Color"])
        tree.links.new(base.outputs["Alpha"], shader.inputs["Alpha"])
        outputs = [node for node in tree.nodes if node.type == "OUTPUT_MATERIAL" and node.is_active_output]
        if len(outputs) != 1:
            raise ValueError(f"Expected one material output: {asset}")
        tree.links.new(shader.outputs["BSDF"], outputs[0].inputs["Surface"])
        material.surface_render_method = "DITHERED"
        packed.append(record)
    if not packed:
        raise ValueError(f"Missing authenticated source cutout: {asset}")
    return packed


def main():
    root = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
    source_lock_sha256 = verify_sources(root)
    runtime = root / "runtime"
    runtime.mkdir(exist_ok=True)
    result = []
    packed_cutouts = []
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
        packed_cutouts.extend(restore_source_cutouts(selected, root, runtime, asset))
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
                if kind in {"grass", "fern"} or (kind == "tree" and index == 2):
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
    manifest = {"schema": 1, "preparation_version": 2, "blender_version": bpy.app.version_string, "source_lock_sha256": source_lock_sha256, "models": result, "packed_cutouts": packed_cutouts, "derivation": "Exact author object fir_sapling_medium_a_LOD1, retain full author alpha-card geometry. Other models use first variant and material split before simplification (3000 rock, 2500 grass, 3500 fern triangles). Tree foliage/grass/fern source-encoded RGB and separate linear coverage are prepacked losslessly into one 16-bit RGBA PNG before glTF export, avoiding Blender's multi-image packing of linearized 16-bit sRGB into byte RGB. Preserve source normal/roughness/ARM and UV mapping. Tree foliage uses the explicit source-image glTF PBR subset; author procedural tint/translucent shaders are not baked. Recenter base; vegetation BLEND or MASK is normalized to MASK 0.28 without changing source coverage or sidedness. Source files authenticated by sources.lock.json."}
    with (root / "runtime.pending.json").open("w", encoding="utf-8") as output:
        output.write(json.dumps(manifest, indent=2) + "\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(root / "runtime.pending.json", root / "runtime.json")


if __name__ == "__main__":
    main()
