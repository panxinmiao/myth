"""Verify a real 160-frame native Bistro --lighting-switch-test capture.

Requires Pillow and NumPy. Schemes alternate every 32 frames, starting at 1.
Metadata invariants are strict; image restoration differences are measured,
without an invented pass/fail threshold. Original captures are never changed.

Example:
  python scripts/compare-bistro-lighting.py --sequence CAPTURE_DIRECTORY \
      --output target/bistro-captures/lighting-verification.json \
      --reference path/to/reference.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


FRAME_NAME = re.compile(r"frame-(\d+)\.png\Z")
CAMERA_TOLERANCE = 1e-6
SETTLED_WINDOWS = {1: [(24, 31), (88, 95), (152, 159)], 2: [(56, 63), (120, 127)]}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def vector(value: object, label: str) -> np.ndarray:
    require(
        isinstance(value, list) and len(value) == 3
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value),
        f"{label}: expected three finite coordinates",
    )
    return np.asarray(value, dtype=np.float64)


def scalar(value: object, label: str) -> float:
    require(isinstance(value, (int, float)) and math.isfinite(value), f"{label}: expected a finite number")
    return float(value)


@dataclass
class Frame:
    png: Path
    sidecar: Path
    index: int
    metadata: dict


def load_frames(directory: Path) -> list[Frame]:
    require(directory.is_dir(), f"Capture directory does not exist: {directory}")
    numbered = []
    for png in directory.glob("frame-*.png"):
        match = FRAME_NAME.fullmatch(png.name)
        require(match is not None, f"Invalid sequence filename: {png.name}")
        numbered.append((int(match.group(1)), png))
    numbered.sort()
    require(len(numbered) == 160, f"Expected exactly 160 captures; found {len(numbered)}")
    require([index for index, _ in numbered] == list(range(160)), "Expected frame-0000.png through frame-0159.png without gaps")
    frames = []
    for index, png in numbered:
        sidecar = png.with_suffix(".json")
        require(sidecar.is_file(), f"Missing metadata: {sidecar}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        require(isinstance(metadata, dict), f"{sidecar}: expected an object")
        require(metadata.get("assets_ready") is True, f"{sidecar}: assets were not ready")
        require(metadata.get("capture_source") == "native-window-final-ldr", f"{sidecar}: expected a native-window final LDR capture")
        require(metadata.get("renderer_path") == "HighFidelity", f"{sidecar}: unexpected renderer path")
        require(metadata.get("lighting_switch_test") is True, f"{sidecar}: --lighting-switch-test was not active")
        motion = metadata.get("motion_test")
        require(motion is None or (isinstance(motion, dict)
                and motion.get("phase") == "before-motion" and motion.get("progress") == 0),
                f"{sidecar}: the camera-motion diagnostic was moving")
        require(metadata.get("light_step_test") is None, f"{sidecar}: a light-step diagnostic was active")
        require(metadata.get("capture_step") == 1, f"{sidecar}: expected capture_step=1")
        ready = metadata.get("ready_rendered_frames")
        require(type(ready) is int and ready >= 128, f"{sidecar}: at least 128 warmed render frames are required")
        submitted = metadata.get("submitted_frame")
        require(type(submitted) is int, f"{sidecar}: submitted_frame is missing")
        if frames:
            require(submitted == frames[-1].metadata["submitted_frame"] + 1, f"{sidecar}: submitted frames are not consecutive")
        size = metadata.get("size")
        require(isinstance(size, list) and len(size) == 2 and all(type(v) is int and v > 0 for v in size), f"{sidecar}: invalid size")
        with Image.open(png) as image:
            require(image.format == "PNG" and list(image.size) == size, f"{png}: image dimensions/format do not match metadata")
            image.verify()
        frames.append(Frame(png.resolve(), sidecar.resolve(), index, metadata))
    return frames


def verify_runtime(frames: list[Frame]) -> dict:
    first = frames[0].metadata
    first_camera = first.get("camera")
    require(isinstance(first_camera, dict), "Initial camera metadata is missing")
    initial_pose = np.concatenate([vector(first_camera.get(key), f"camera.{key}") for key in ("position", "forward")])
    minimum_pose, maximum_pose = initial_pose.copy(), initial_pose.copy()
    aa = first.get("rig", {}).get("anti_aliasing")
    require(isinstance(aa, str) and aa.startswith("FXAA("), "The switch test must keep FXAA enabled")
    schemes = {}
    named_nodes = {}
    initial_nodes = None
    stable_pool = None
    stable_scene_nodes = None
    evidence = []
    for frame in frames:
        meta = frame.metadata
        label = f"Frame {frame.index}"
        for key in ("size", "capture_source", "renderer_path", "asset", "manifest", "source", "taa_shader"):
            require(meta.get(key) == first.get(key), f"{label}: {key} changed")
        camera = meta.get("camera")
        require(isinstance(camera, dict) and camera.keys() == first_camera.keys(), f"{label}: camera fields changed")
        pose = np.concatenate([vector(camera.get(key), f"{label} camera.{key}") for key in ("position", "forward")])
        minimum_pose, maximum_pose = np.minimum(minimum_pose, pose), np.maximum(maximum_pose, pose)
        require(float((maximum_pose - minimum_pose).max()) <= CAMERA_TOLERANCE, f"{label}: camera moved")
        for key in camera.keys() - {"position", "forward"}:
            require(camera[key] == first_camera[key], f"{label}: camera {key} changed")
        rig = meta.get("rig")
        lighting = meta.get("lighting")
        require(isinstance(rig, dict) and rig.get("anti_aliasing") == aa, f"{label}: FXAA settings changed")
        require(isinstance(lighting, dict), f"{label}: runtime lighting snapshot is missing")
        selected = 1 + (frame.index // 32) % 2
        require(lighting.get("selected") == selected, f"{label}: wrong lighting scheme (expected {selected})")
        require(lighting.get("switch_count") == frame.index // 32, f"{label}: wrong switch count")
        require(scalar(lighting.get("fixture_factor"), f"{label} fixture_factor") == 1.0, f"{label}: fixture factor changed")
        config = lighting.get("configuration")
        require(isinstance(config, dict) and config.get("id") == selected, f"{label}: configuration id does not match the selected scheme")
        require(meta.get("fog") == config.get("fog"), f"{label}: rendered fog does not match the active scheme")
        scheme_rig = rig.get("lighting_scheme")
        require(isinstance(scheme_rig, dict) and scheme_rig.get("id") == selected, f"{label}: rig selected scheme differs")
        require(scheme_rig.get("name") == config.get("name"), f"{label}: rig/configuration names differ")
        fixtures = config.get("fixtures")
        active = lighting.get("active_lights")
        require(isinstance(fixtures, list) and isinstance(active, list), f"{label}: fixture snapshots are missing")
        authored = {fixture["name"]: fixture for fixture in fixtures}
        require(len(authored) == len(fixtures), f"{label}: duplicate configured fixture names")
        actual = {}
        for light in active:
            require(isinstance(light, dict) and isinstance(light.get("name"), str), f"{label}: unnamed runtime light")
            name, node = light["name"], light.get("node")
            require(name not in actual and isinstance(node, str) and bool(node), f"{label}: duplicate light name or invalid node handle")
            require(name in authored, f"{label}: unexpected runtime fixture {name}")
            require(abs(scalar(light.get("intensity"), f"{label} intensity") - scalar(authored[name].get("intensity"), f"{label} authored intensity")) <= 1e-6, f"{label}: runtime intensity differs for {name}")
            require(float(np.abs(vector(light.get("color"), f"{label} color") - vector(authored[name].get("color"), f"{label} authored color")).max()) <= 1e-6, f"{label}: runtime color differs for {name}")
            require(name not in named_nodes or named_nodes[name] == node, f"{label}: node handle changed for {name}")
            named_nodes[name] = node
            actual[name] = light
        require(actual.keys() == authored.keys(), f"{label}: active fixture set differs from its configuration")
        require(len({light["node"] for light in active}) == len(active), f"{label}: different named fixtures share a node handle")
        pooled = scheme_rig.get("pooled_fixtures")
        nodes = lighting.get("scene_nodes")
        require(type(pooled) is int and pooled == len(named_nodes), f"{label}: pooled fixture count differs from the observed named-node union")
        require(type(nodes) is int and nodes >= pooled, f"{label}: invalid scene node count")
        if frame.index == 0:
            initial_nodes = nodes
        elif frame.index < 32:
            require(nodes == initial_nodes, f"{label}: nodes grew before the first switch")
        if frame.index == 32:
            stable_pool, stable_scene_nodes = pooled, nodes
        elif frame.index > 32:
            require(pooled == stable_pool and nodes == stable_scene_nodes, f"{label}: pooled nodes did not stabilize after the first scheme-2 switch")
        invariant_rig = dict(rig)
        invariant_rig["lighting_scheme"] = {
            key: value for key, value in scheme_rig.items() if key != "pooled_fixtures"
        }
        repeated_state = {"configuration": config, "fog": meta["fog"], "rig": invariant_rig, "active_lights": actual, "config_path": lighting.get("config_path")}
        if selected not in schemes:
            schemes[selected] = repeated_state
        else:
            require(repeated_state == schemes[selected], f"{label}: repeated scheme configuration, runtime lights, rig, or fog changed")
        evidence.append({
            "sequence_index": frame.index,
            "submitted_frame": meta["submitted_frame"],
            "scheme": selected,
            "switch_count": lighting["switch_count"],
            "pooled_fixtures": pooled,
            "scene_nodes": nodes,
            "png": str(frame.png), "png_sha256": digest(frame.png),
            "metadata": str(frame.sidecar), "metadata_sha256": digest(frame.sidecar),
        })
    return {
        "checks": {"consecutive_native_frames": True, "camera_unchanged": True, "fxaa_unchanged": True, "32_frame_alternation": True, "named_fixture_handles_unchanged": True, "runtime_intensity_and_color_match_configuration": True, "pool_stable_after_first_scheme_2": True, "repeated_scheme_configuration_and_fog_unchanged": True},
        "camera_absolute_tolerance": CAMERA_TOLERANCE,
        "camera_max_component_span": float((maximum_pose - minimum_pose).max()),
        "anti_aliasing": aa,
        "scene_nodes_initial": initial_nodes,
        "scene_nodes_after_first_scheme_2": stable_scene_nodes,
        "pooled_fixtures_after_first_scheme_2": stable_pool,
        "named_fixture_nodes": named_nodes,
        "schemes": {str(key): value for key, value in schemes.items()},
        "frames": evidence,
    }


def rgb(frame: Frame) -> np.ndarray:
    with Image.open(frame.png) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0


def luma(image: np.ndarray) -> np.ndarray:
    return image[..., 0] * 0.2126 + image[..., 1] * 0.7152 + image[..., 2] * 0.0722


def measure_images(frames: list[Frame]) -> dict:
    windows = {}
    for scheme, ranges in SETTLED_WINDOWS.items():
        for start, end in ranges:
            samples = []
            for index in range(start, end + 1):
                image = rgb(frames[index])
                encoded_luma = luma(image)
                samples.append({"frame": index, "display_luma_mean": float(encoded_luma.mean(dtype=np.float64)), "display_luma_peak": float(encoded_luma.max())})
            values = [sample["display_luma_mean"] for sample in samples]
            windows[f"{start}-{end}"] = {"scheme": scheme, "frame_range_inclusive": [start, end], "display_luma_mean": math.fsum(values) / len(values), "frame_mean_min_max": [min(values), max(values)], "frames": samples}
    comparisons = []
    for scheme, ranges in SETTLED_WINDOWS.items():
        first_start, first_end = ranges[0]
        for repeat_start, repeat_end in ranges[1:]:
            pairs = []
            for left_index, right_index in zip(range(first_start, first_end + 1), range(repeat_start, repeat_end + 1)):
                left, right = rgb(frames[left_index]), rgb(frames[right_index])
                left_luma, right_luma = luma(left), luma(right)
                pairs.append({"first_frame": left_index, "repeat_frame": right_index, "rgb_mae": float(np.abs(left - right).mean(dtype=np.float64)), "display_luma_mae": float(np.abs(left_luma - right_luma).mean(dtype=np.float64))})
            first_mean = windows[f"{first_start}-{first_end}"]["display_luma_mean"]
            repeat_mean = windows[f"{repeat_start}-{repeat_end}"]["display_luma_mean"]
            comparisons.append({"scheme": scheme, "first_range_inclusive": [first_start, first_end], "repeat_range_inclusive": [repeat_start, repeat_end], "rgb_mae_mean": math.fsum(pair["rgb_mae"] for pair in pairs) / len(pairs), "display_luma_mae_mean": math.fsum(pair["display_luma_mae"] for pair in pairs) / len(pairs), "display_luma_repeat_over_first": repeat_mean / first_mean if first_mean > 0 else None, "pairs": pairs})
    return {"settled_windows": windows, "restoration_comparisons": comparisons}


def contact_sheet(frames: list[Frame], output: Path, reference: Path | None) -> dict:
    panels = [("Scheme 1 - frame 0031", frames[31].png), ("Scheme 2 - frame 0063", frames[63].png)]
    if reference is not None:
        require(reference.is_file(), f"Reference image does not exist: {reference}")
        panels.insert(0, ("Reference", reference))
    panel_width = 1600 // len(panels)
    images = []
    for label, path in panels:
        with Image.open(path) as source:
            original_size = list(source.size)
            image = source.convert("RGB")
            height = max(1, round(image.height * panel_width / image.width))
            image = image.resize((panel_width, height), Image.Resampling.LANCZOS)
            images.append((label, path, original_size, image))
    sheet = Image.new("RGB", (panel_width * len(panels), max(image.height for _, _, _, image in images) + 42), (18, 20, 24))
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", 20)
    except OSError:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(sheet)
    for index, (label, _, _, image) in enumerate(images):
        draw.text((index * panel_width + 12, 9), label, font=font, fill=(235, 237, 240))
        sheet.paste(image, (index * panel_width, 42))
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    return {"path": str(output.resolve()), "sha256": digest(output), "size": list(sheet.size), "resized_for_review": True, "panels": [{"label": label, "original": str(path.resolve()), "original_size": size} for label, path, size, _ in images]}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    frames = load_frames(args.sequence.resolve())
    output = args.output.resolve()
    sheet_path = output.with_name(output.stem + "-contact-sheet.png")
    inputs = {path for frame in frames for path in (frame.png, frame.sidecar)}
    if args.reference is not None:
        args.reference = args.reference.resolve()
        inputs.add(args.reference)
    require(output not in inputs and sheet_path not in inputs, "Output paths must not overwrite original captures or the reference")
    runtime = verify_runtime(frames)
    measurements = measure_images(frames)
    sheet = contact_sheet(frames, sheet_path, args.reference)
    report = {
        "schema_version": 1,
        "status": "metadata_validated_with_image_measurements",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_command": [sys.executable, *sys.argv],
        "analysis_script_sha256": digest(Path(__file__)),
        "sequence_directory": str(frames[0].png.parent),
        "frame_count": len(frames),
        "submitted_frame_range": [frames[0].metadata["submitted_frame"], frames[-1].metadata["submitted_frame"]],
        "measurement_notes": {"brightness": "Display-encoded sRGB luma weighted by [0.2126, 0.7152, 0.0722], normalized to 0..1; not scene-linear radiance or energy.", "restoration": "Compare corresponding offsets within the last eight frames of repeated 32-frame scheme blocks. MAE is measured without a visual acceptance threshold; review the actual native frames.", "runtime_scope": "Named active fixture node handles, active intensity/color and serialized scheme/fog are verified from submitted-frame snapshots. This does not independently inspect every material uniform or inactive pooled light component.", "contact_sheet": "Resized labeled originals for visual review. Full-resolution native PNG files are preserved and separately hashed."},
        "runtime": runtime,
        "images": measurements,
        "contact_sheet": sheet,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "contact_sheet": sheet["path"], "frame_count": len(frames), "restoration": [{key: entry[key] for key in ("scheme", "first_range_inclusive", "repeat_range_inclusive", "rgb_mae_mean", "display_luma_mae_mean")} for entry in measurements["restoration_comparisons"]]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError, json.JSONDecodeError) as failure:
        print(f"Bistro lighting verification failed: {failure}", file=sys.stderr)
        raise SystemExit(2)
