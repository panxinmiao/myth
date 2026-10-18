#!/usr/bin/env python3
"""Prepare the pinned CC0 KayKit Knight with three locomotion clips.

Uses Python's standard library; no Blender or animation retargeting is required.
Downloads only the creator's pinned source GLB and license. Existing matching
outputs are reused; conflicting files are never overwritten. Use --output-dir
to choose a different destination, or --source and --source-license for verified
local copies of the two pinned downloads.
"""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import urllib.request


REPOSITORY = "https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0"
COMMIT = "672074b73ba276876a19e8816ecdc5241817ab47"
RAW = f"https://raw.githubusercontent.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0/{COMMIT}"
SOURCE_PATH = "addons/kaykit_character_pack_adventures/Characters/gltf/Knight.glb"
SOURCE_SHA = "60428e3abc09ba83e595d256e3af8c5c976b46cdae599f0802fc82b4a3445168"
LICENSE_SHA = "ae322141814056dda0deea7540d74c41d87aee1da319977cd1bd84ee5a923629"
PREPARED_SHA = "aa46570c5af1280c96e6452e04b5fe4255d00b183d51e82ebd5562aab12092f3"
CLIPS = ("Idle", "Walking_A", "Running_A")
MODEL_FILE = "Knight-locomotion.glb"
MAX_DOWNLOAD_BYTES = 8 * 1024 * 1024
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "examples/assets/characters/kaykit-knight"

README = f"""# KayKit Knight locomotion character

Original character: **Knight**, by **Kay Lousberg**, from KayKit Adventurers Character Pack 1.0. Licensed **CC0 1.0 Universal**; the original license is included as `LICENSE.txt`. Credit is recorded for provenance and is not required by the creator.

- Official repository: {REPOSITORY}
- Fixed revision: `{COMMIT}`
- Original license: {REPOSITORY}/blob/{COMMIT}/LICENSE.txt
- Creator's pack page: https://kaylousberg.itch.io/kaykit-adventurers

`{MODEL_FILE}` is a prepared subset, 399,576 bytes, SHA-256 `{PREPARED_SHA}`. The original GLB SHA-256 is `{SOURCE_SHA}`.

Preparation retains `Idle`, `Walking_A` and `Running_A`; detaches seven optional weapon/shield meshes; keeps the helmet, cape and six skinned body parts; and removes unused meshes, accessors and buffer views. Retained vertex/index data, transforms, joint indices, skin weights, inverse bind matrices and animation samples are byte-identical to the original. The original PNG remains embedded. No Blender conversion, new animation or retargeting is involved.

There is one skin with 41 joints, eight visible mesh nodes, 4,276 vertices and 4,712 triangles. Clip durations are 1.0666667 s (`Idle`), 1.0666667 s (`Walking_A`) and 0.8 s (`Running_A`). Walk/run root XZ displacement is zero; the movement controller supplies travel.

glTF Y is up. The character faces +Z, inferred from toe joints extending forward from the feet; confirm orientation in the engine. Rest-pose height including the helmet is approximately 2.46658 m. Uniform scale `0.729756` gives approximately 1.8 m. The root is essentially at ground level.

The GLB contains its buffer and image data and requires no external textures or glTF extensions. Reproduce it from the repository root with `python scripts/prepare-terrain-showcase-character.py`. The script uses only Python's standard library, verifies pinned download hashes and retained accessor bytes, and refuses to overwrite conflicting outputs. `--output-dir` selects another destination; `--source` and `--source-license` accept hash-verified local source files.

This is a stylized demonstration character. File-level preparation does not replace engine animation and rendering validation.
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def lock_document():
    return {
        "schema": 1,
        "creator": "Kay Lousberg",
        "license": "CC0-1.0",
        "repository": REPOSITORY,
        "commit": COMMIT,
        "sources": [
            {"url": f"{RAW}/{SOURCE_PATH}", "bytes": 3659532, "sha256": SOURCE_SHA,
             "git_blob_sha1": "717b56ca2b5ff5392679774725201ba03a3eefab"},
            {"url": f"{RAW}/LICENSE.txt", "bytes": 891, "sha256": LICENSE_SHA,
             "git_blob_sha1": "877e44735b5869c10e17a59e3b757905aa390626"},
        ],
        "outputs": [
            {"file": MODEL_FILE, "bytes": 399576, "sha256": PREPARED_SHA},
            {"file": "LICENSE.txt", "bytes": 891, "sha256": LICENSE_SHA},
            {"file": "README.md", "sha256": sha256(README.encode("utf-8"))},
        ],
        "recipe": {
            "version": 1,
            "clips": list(CLIPS),
            "source_clip_count": 76,
            "keep_static_meshes": ["Knight_Helmet", "Knight_Cape"],
            "keep_skinned_meshes": True,
            "keep_all_nodes_and_joint_indices": True,
            "compact_unreferenced_meshes_accessors_buffer_views": True,
            "retained_accessor_and_buffer_view_bytes": "exact",
            "embedded_source_png": "unchanged",
            "animation_retargeting": False,
        },
        "runtime": {
            "skins": 1, "joints": 41, "mesh_nodes": 8,
            "vertices": 4276, "triangles": 4712,
            "up_axis": "+Y", "forward_axis": "+Z",
            "forward_evidence": "rest-pose toes extend along +Z from foot joints; verify in-engine",
            "rest_height_with_helmet_m": 2.466578698986808,
            "scale_for_1_8m": 0.7297557546975423,
            "root_xz_motion": "none; controller supplies travel",
            "clip_durations_s": {"Idle": 1.0666667222976685, "Walking_A": 1.0666667222976685, "Running_A": 0.800000011920929},
            "external_dependencies": [],
        },
    }


def plain_path(path):
    """Reject links/junctions before creating or writing the selected target."""
    for component in reversed((path, *path.parents)):
        try:
            metadata = component.lstat()
        except FileNotFoundError:
            continue
        require(not component.is_symlink() and not (getattr(metadata, "st_file_attributes", 0) & 0x400),
                f"Refusing link or reparse point: {component}")


def authenticate(data, expected, label):
    require(sha256(data) == expected, f"SHA-256 mismatch for {label}")
    return data


def source_bytes(url, expected, local):
    if local is not None:
        return authenticate(Path(local).read_bytes(), expected, local)
    request = urllib.request.Request(url, headers={"User-Agent": "MythTerrainCharacter/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        require(response.geturl().startswith("https://raw.githubusercontent.com/"), "Unexpected download redirect")
        data = response.read(MAX_DOWNLOAD_BYTES + 1)
    require(len(data) <= MAX_DOWNLOAD_BYTES, "Source download exceeds the fixed size limit")
    return authenticate(data, expected, url)


def parse_glb(data):
    require(len(data) >= 28, "Truncated GLB")
    require(struct.unpack_from("<4sII", data) == (b"glTF", 2, len(data)), "Invalid GLB header")
    json_size, json_kind = struct.unpack_from("<II", data, 12)
    require(json_kind == 0x4E4F534A and json_size % 4 == 0, "Invalid GLB JSON chunk")
    end = 20 + json_size
    require(end + 8 <= len(data), "Missing GLB BIN chunk")
    bin_size, bin_kind = struct.unpack_from("<II", data, end)
    require(bin_kind == 0x004E4942 and end + 8 + bin_size == len(data), "Invalid GLB BIN chunk")
    return json.loads(data[20:end]), data[end + 8:]


def accessor_bytes(document, binary, index):
    accessor = document["accessors"][index]
    require("sparse" not in accessor, "Sparse source accessors are unsupported")
    view = document["bufferViews"][accessor["bufferView"]]
    components = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[accessor["type"]]
    width = {5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[accessor["componentType"]] * components
    stride = view.get("byteStride", width)
    start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    require(stride >= width, "Invalid source accessor stride")
    end = start + (accessor["count"] - 1) * stride + width
    require(start >= 0 and end <= view.get("byteOffset", 0) + view["byteLength"] <= len(binary),
            "Accessor exceeds its buffer view")
    return b"".join(binary[offset:offset + width] for offset in range(start, start + accessor["count"] * stride, stride))


def prepare(data):
    original, binary = parse_glb(data)
    require(len(original["buffers"]) == 1 and not any("uri" in entry for entry in original["buffers"]), "Expected embedded source buffer")
    require(not any("uri" in entry for entry in original["images"]), "Expected embedded source images")
    require(not original.get("extensionsRequired"), "Unexpected required source extensions")
    require(len(original["animations"]) == 76 and len(original["skins"]) == 1 and len(original["skins"][0]["joints"]) == 41,
            "Unexpected source animation or rig layout")
    document = copy.deepcopy(original)
    document["animations"] = [animation for animation in document["animations"] if animation["name"] in CLIPS]
    require({animation["name"] for animation in document["animations"]} == set(CLIPS), "Missing locomotion clips")
    for node in document["nodes"]:
        if "mesh" in node and "skin" not in node and node.get("name") not in ("Knight_Helmet", "Knight_Cape"):
            del node["mesh"]
    mesh_ids = sorted({node["mesh"] for node in document["nodes"] if "mesh" in node})
    meshes = {old: new for new, old in enumerate(mesh_ids)}
    document["meshes"] = [document["meshes"][old] for old in mesh_ids]
    for node in document["nodes"]:
        if "mesh" in node:
            node["mesh"] = meshes[node["mesh"]]

    accessor_ids = set()
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            accessor_ids.update(primitive["attributes"].values())
            if "indices" in primitive:
                accessor_ids.add(primitive["indices"])
            for target in primitive.get("targets", []):
                accessor_ids.update(target.values())
    for skin in document["skins"]:
        if "inverseBindMatrices" in skin:
            accessor_ids.add(skin["inverseBindMatrices"])
    for animation in document["animations"]:
        for sampler in animation["samplers"]:
            accessor_ids.update((sampler["input"], sampler["output"]))
    accessor_ids = sorted(accessor_ids)
    accessors = {old: new for new, old in enumerate(accessor_ids)}
    document["accessors"] = [document["accessors"][old] for old in accessor_ids]
    for mesh in document["meshes"]:
        for primitive in mesh["primitives"]:
            primitive["attributes"] = {name: accessors[index] for name, index in primitive["attributes"].items()}
            if "indices" in primitive:
                primitive["indices"] = accessors[primitive["indices"]]
            for target in primitive.get("targets", []):
                for name, index in target.items():
                    target[name] = accessors[index]
    for skin in document["skins"]:
        if "inverseBindMatrices" in skin:
            skin["inverseBindMatrices"] = accessors[skin["inverseBindMatrices"]]
    for animation in document["animations"]:
        for sampler in animation["samplers"]:
            sampler["input"] = accessors[sampler["input"]]
            sampler["output"] = accessors[sampler["output"]]

    view_ids = sorted({accessor["bufferView"] for accessor in document["accessors"]} |
                      {image["bufferView"] for image in document["images"]})
    views = {old: new for new, old in enumerate(view_ids)}
    packed = bytearray()
    rewritten_views = []
    for old in view_ids:
        view = copy.deepcopy(original["bufferViews"][old])
        packed.extend(b"\0" * (-len(packed) % 4))
        start = view.get("byteOffset", 0)
        end = start + view["byteLength"]
        require(0 <= start <= end <= len(binary), "Invalid source buffer view")
        view["byteOffset"] = len(packed)
        view["buffer"] = 0
        packed.extend(binary[start:end])
        rewritten_views.append(view)
    document["bufferViews"] = rewritten_views
    for accessor in document["accessors"]:
        accessor["bufferView"] = views[accessor["bufferView"]]
    for image in document["images"]:
        image["bufferView"] = views[image["bufferView"]]
    document["buffers"] = [{"byteLength": len(packed)}]
    document["asset"]["copyright"] = "Kay Lousberg (CC0 1.0 Universal); locomotion subset prepared for Myth."

    for old, new in accessors.items():
        require(accessor_bytes(original, binary, old) == accessor_bytes(document, packed, new), "Retained accessor data changed")
    for old, new in views.items():
        before, after = original["bufferViews"][old], document["bufferViews"][new]
        require(binary[before.get("byteOffset", 0):before.get("byteOffset", 0) + before["byteLength"]] ==
                packed[after["byteOffset"]:after["byteOffset"] + after["byteLength"]], "Retained buffer view data changed")
    description = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    description += b" " * (-len(description) % 4)
    packed += b"\0" * (-len(packed) % 4)
    total = 12 + 8 + len(description) + 8 + len(packed)
    output = (struct.pack("<4sII", b"glTF", 2, total) + struct.pack("<II", len(description), 0x4E4F534A) +
              description + struct.pack("<II", len(packed), 0x004E4942) + packed)
    return authenticate(output, PREPARED_SHA, "prepared Knight GLB")


def check_existing(path, expected):
    plain_path(path)
    if path.exists():
        require(path.is_file() and sha256(path.read_bytes()) == expected,
                f"Conflicting output preserved: {path}. Choose a new --output-dir.")
        return True
    return False


def publish(path, data):
    """Atomically create a new file without a replace/overwrite race."""
    expected = sha256(data)
    if check_existing(path, expected):
        return
    descriptor, temporary = tempfile.mkstemp(prefix=".myth-character-", suffix=".tmp", dir=path.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        plain_path(path)
        try:
            if os.name == "nt":
                # Windows rename fails if the destination already exists.
                os.rename(temporary, path)
            else:
                os.link(temporary, path)
        except FileExistsError:
            check_existing(path, expected)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--source", type=Path, help="Existing pinned original Knight.glb (read-only)")
    parser.add_argument("--source-license", type=Path, help="Existing pinned original LICENSE.txt (read-only)")
    args = parser.parse_args()
    output = args.output_dir.expanduser().absolute()
    plain_path(output)
    require(not output.exists() or output.is_dir(), "Output directory is not a directory")
    readme = README.encode("utf-8")
    lock = (json.dumps(lock_document(), indent=2) + "\n").encode("utf-8")
    expected = {MODEL_FILE: PREPARED_SHA, "LICENSE.txt": LICENSE_SHA,
                "README.md": sha256(readme), "asset-lock.json": sha256(lock)}
    present = {name: check_existing(output / name, digest) for name, digest in expected.items()}
    if all(present.values()):
        print(f"Reused verified character assets: {output}")
        return
    original = source_bytes(f"{RAW}/{SOURCE_PATH}", SOURCE_SHA, args.source)
    license_data = source_bytes(f"{RAW}/LICENSE.txt", LICENSE_SHA, args.source_license)
    prepared = prepare(original)
    files = {MODEL_FILE: prepared, "LICENSE.txt": license_data, "README.md": readme, "asset-lock.json": lock}
    # Validate every payload and every existing destination before publishing.
    for name, data in files.items():
        authenticate(data, expected[name], name)
        check_existing(output / name, expected[name])
    output.mkdir(parents=True, exist_ok=True)
    plain_path(output)
    for name, data in files.items():
        publish(output / name, data)
    print(f"Prepared verified character: {output / MODEL_FILE} ({len(prepared)} bytes, SHA-256 {PREPARED_SHA})")


if __name__ == "__main__":
    main()
