#!/usr/bin/env python3
"""Fetch CC0 source assets from Poly Haven, verify upstream MD5, and record SHA256.

The cache is separate from the repository. Only files listed by the official API
are downloaded. A complete provenance manifest accompanies every local source.
Run prepare-terrain-showcase-assets.py afterward to build runtime model LODs.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import time
import urllib.request

TEXTURES = ["aerial_rocks_02", "leafy_grass", "rocky_gravel", "brown_mud_leaves_01", "castle_wall_varriation"]
MODELS = ["fir_sapling_medium", "fir_tree_01", "tree_small_02", "rock_moss_set_01", "grass_medium_01", "fern_02"]
BLEND_MODELS = {"fir_sapling_medium", "fir_tree_01", "tree_small_02"}
# Upstream glTF files reference RGB JPEG diffuse images even when their
# materials request alpha masking. Keep the separately published alpha sources
# so preparation can pack the original RGB and linear mask into actual RGBA.
SEPARATE_ALPHA_MODELS = {"grass_medium_01", "fern_02"}
ENVIRONMENT = "kloofendal_48d_partly_cloudy_puresky"


def request(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "MythTerrainShowcase/1.0"}), timeout=90)


def metadata(asset, category):
    with request(f"https://api.polyhaven.com/{category}/{asset}") as response:
        return json.load(response)


def file_digest(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_file(task):
    destination, entry, asset = task
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size != entry["size"] or file_digest(destination, "md5") != entry["md5"].zfill(32):
        temporary = destination.with_suffix(destination.suffix + ".partial")
        for attempt in range(4):
            try:
                digest = hashlib.md5()
                with request(entry["url"]) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                        digest.update(chunk)
                if temporary.stat().st_size != entry["size"] or digest.hexdigest() != entry["md5"].zfill(32):
                    raise ValueError(f"Upstream size/checksum mismatch: {entry['url']}")
                temporary.replace(destination)
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1 + attempt)
    sha256 = file_digest(destination, "sha256")
    if entry.get("sha256") and sha256 != entry["sha256"]:
        raise ValueError(f"Pinned SHA256 mismatch: {destination}")
    print(f"Verified {destination.name}: {destination.stat().st_size:,} bytes", flush=True)
    return {"asset": asset, "file": str(destination), "url": entry["url"], "bytes": destination.stat().st_size, "sha256": sha256, "upstream_md5": entry["md5"].zfill(32)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--refresh-metadata", action="store_true", help="Opt in to current upstream metadata instead of the checked-in asset lock")
    args = parser.parse_args()
    root = args.directory.resolve()
    root.mkdir(parents=True, exist_ok=True)
    tasks, credits = [], []
    lock_path = Path(__file__).resolve().parent.parent / "examples/terrain_showcase_support/assets.lock.json"
    if lock_path.exists() and not args.refresh_metadata:
        locked = json.loads(lock_path.read_text(encoding="utf-8-sig"))
        for item in locked["files"]:
            relative = Path(item["file"])
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe asset lock path")
            tasks.append((root / relative, {"url": item["url"], "size": item["bytes"], "md5": item["upstream_md5"], "sha256": item["sha256"]}, item["asset"]))
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch_file, tasks))
        (root / "sources.lock.json").write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
        return
    for asset in TEXTURES + MODELS + [ENVIRONMENT]:
        files, info = metadata(asset, "files"), metadata(asset, "info")
        (root / f"{asset}-files.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
        credits.append({"id": asset, "page": f"https://polyhaven.com/a/{asset}", "license": "CC0-1.0", "license_url": "https://polyhaven.com/license", "authors": info.get("authors", {}), "name": info.get("name", asset)})
        if asset in TEXTURES:
            for channel, key in [("diff", "Diffuse"), ("nor_gl", "nor_gl"), ("arm", "arm")]:
                tasks.append((root / "textures" / f"{asset}_{channel}_2k.jpg", files[key]["2k"]["jpg"], asset))
        elif asset in MODELS:
            kind = "blend" if asset in BLEND_MODELS else "gltf"
            entry = files[kind]["1k"][kind]
            tasks.append((root / "source" / asset / f"{asset}.{kind}", entry, asset))
            for relative, dependency in entry["include"].items():
                path = Path(relative)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError("Unsafe upstream dependency path")
                tasks.append((root / "source" / asset / path, dependency, asset))
            if asset in SEPARATE_ALPHA_MODELS:
                tasks.append((root / "source" / asset / "textures" / f"{asset}_alpha_1k.png", files["Alpha"]["1k"]["png"], asset))
        else:
            tasks.append((root / "environment.hdr", files["hdri"]["4k"]["hdr"], asset))
    print(f"Source payload: {sum(t[1]['size'] for t in tasks) / (1024 ** 2):.1f} MiB", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        downloaded = list(pool.map(fetch_file, tasks))
    for entry in downloaded:
        entry["file"] = Path(entry["file"]).relative_to(root).as_posix()
    (root / "sources.lock.json").write_text(json.dumps({"schema": 1, "provider": "Poly Haven", "license": "CC0-1.0", "assets": credits, "files": downloaded}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
