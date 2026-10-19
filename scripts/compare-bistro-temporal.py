"""Compare captured Bistro render sequences without conflating motion and flicker.

Requires Pillow and NumPy. Both directories must contain frame-NNNN.png with
matching JSON sidecars, at least 16 frames and at least 128 warmed render frames.
The script only reads images; it never generates or modifies image files.

Example:
  python scripts/compare-bistro-temporal.py --before BEFORE --after AFTER \
      --output target/bistro-captures/temporal-comparison.json \
      --roi distant-bulb:920,370,64,64 --roi foliage:80,220,200,400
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
from PIL import Image


FRAME_NAME = re.compile(r"frame-(\d+)\.png\Z")
STATIONARY_PHASES = {"static", "before-motion", "stopped"}
CAMERA_ABSOLUTE_TOLERANCE = 1e-6
PER_FRAME_METADATA = {
    "camera",
    "motion_test",
    "requested_frame",
    "submitted_frame",
    "completed_frame",
    "ready_rendered_frames",
    "captured_ready_render_frame",
}


def require(condition: bool, message: str) -> None:
    # Explicit checks continue working when Python runs with -O.
    if not condition:
        raise ValueError(message)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def finite_vector(value: object, label: str) -> None:
    require(
        isinstance(value, list)
        and len(value) == 3
        and all(isinstance(v, (int, float)) and math.isfinite(v) for v in value),
        f"{label}: expected three finite coordinates",
    )


def phase(metadata: dict) -> str:
    motion = metadata.get("motion_test")
    if motion is None:
        return "static"
    require(isinstance(motion, dict), "motion_test must be an object or null")
    result = motion.get("phase")
    require(
        result in {"before-motion", "moving", "stopped"},
        f"Unrecognized motion_test phase: {result!r}",
    )
    return result


@dataclass
class CapturedFrame:
    png: Path
    sidecar: Path
    index: int
    metadata: dict

    def evidence(self) -> dict:
        result = {
            "png": str(self.png),
            "png_sha256": sha256(self.png),
            "metadata": str(self.sidecar),
            "metadata_sha256": sha256(self.sidecar),
            "sequence_index": self.index,
        }
        result.update({k: v for k, v in self.metadata.items() if k in PER_FRAME_METADATA})
        return result


@dataclass(frozen=True)
class RegionOfInterest:
    name: str
    x: int
    y: int
    width: int
    height: int

    def rectangle(self) -> list[int]:
        return [self.x, self.y, self.width, self.height]

    def crop(self, luma: np.ndarray) -> np.ndarray:
        return luma[self.y:self.y + self.height, self.x:self.x + self.width]


def parse_roi(value: str) -> RegionOfInterest:
    name, separator, coordinates = value.partition(":")
    match = re.fullmatch(r"(\d+),(\d+),(\d+),(\d+)", coordinates)
    if not separator or not name.strip() or match is None:
        raise argparse.ArgumentTypeError("ROI must be NAME:X,Y,W,H with nonnegative integer coordinates")
    x, y, width, height = map(int, match.groups())
    if width == 0 or height == 0:
        raise argparse.ArgumentTypeError("ROI width and height must be positive")
    return RegionOfInterest(name.strip(), x, y, width, height)


def validate_rois(rois: list[RegionOfInterest], size: list[int]) -> None:
    require(len({roi.name for roi in rois}) == len(rois), "ROI names must be unique")
    width, height = size
    for roi in rois:
        require(
            roi.x + roi.width <= width and roi.y + roi.height <= height,
            f"ROI {roi.name!r} {roi.rectangle()} lies outside the {width}x{height} image",
        )


def load_sequence(directory: Path, label: str) -> list[CapturedFrame]:
    require(directory.is_dir(), f"{label}: directory does not exist: {directory}")
    numbered = []
    for path in directory.glob("frame-*.png"):
        match = FRAME_NAME.fullmatch(path.name)
        require(match is not None, f"{label}: invalid sequence filename: {path.name}")
        numbered.append((int(match.group(1)), path))
    numbered.sort()
    require(len(numbered) >= 16, f"{label}: at least 16 frame-NNNN.png files are required")
    first_index = numbered[0][0]
    frames = []
    for offset, (index, png) in enumerate(numbered):
        require(index == first_index + offset, f"{label}: missing or duplicate frame index {index}")
        sidecar = png.with_suffix(".json")
        require(sidecar.is_file(), f"{label}: missing sidecar: {sidecar}")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        require(isinstance(metadata, dict), f"{sidecar}: expected a metadata object")
        require(
            metadata.get("light_step_test") is None,
            f"{sidecar}: dynamic light_step_test captures require dedicated segmented analysis, not stationary flicker statistics",
        )
        require(metadata.get("assets_ready") is True, f"{sidecar}: assets were not ready")
        ready_frames = metadata.get("ready_rendered_frames")
        require(
            isinstance(ready_frames, int) and ready_frames >= 128,
            f"{sidecar}: ready_rendered_frames must be at least 128",
        )
        submitted = metadata.get("submitted_frame")
        require(isinstance(submitted, int), f"{sidecar}: submitted_frame is missing")
        if frames:
            previous = frames[-1].metadata["submitted_frame"]
            require(
                submitted == previous + 1,
                f"{sidecar}: nonconsecutive submitted_frame {previous} -> {submitted}",
            )
        size = metadata.get("size")
        require(
            isinstance(size, list)
            and len(size) == 2
            and all(isinstance(v, int) and v > 0 for v in size),
            f"{sidecar}: invalid image dimensions",
        )
        camera = metadata.get("camera")
        require(isinstance(camera, dict), f"{sidecar}: camera metadata is missing")
        finite_vector(camera.get("position"), f"{sidecar}: camera.position")
        finite_vector(camera.get("forward"), f"{sidecar}: camera.forward")
        require(isinstance(metadata.get("rig"), dict), f"{sidecar}: rig metadata is missing")
        require("anti_aliasing" in metadata["rig"], f"{sidecar}: rig.anti_aliasing is missing")
        require(isinstance(metadata.get("fog"), dict), f"{sidecar}: fog metadata is missing")
        require(
            isinstance(metadata.get("capture_source"), str),
            f"{sidecar}: capture_source is missing",
        )
        phase(metadata)
        if frames:
            for key in ("size", "capture_source", "renderer_path", "asset", "manifest", "rig", "fog", "source", "taa_shader"):
                require(
                    metadata.get(key) == frames[0].metadata.get(key),
                    f"{sidecar}: configuration field {key!r} changed within the sequence",
                )
        frames.append(CapturedFrame(png.resolve(), sidecar.resolve(), index, metadata))
    return frames


def camera_component_difference(left: dict, right: dict) -> dict:
    require(left.keys() == right.keys(), "Camera metadata fields do not match")
    for key in left.keys() - {"position", "forward"}:
        require(left[key] == right[key], f"Camera metadata field {key!r} does not match")
    differences = {
        f"{key}_max_component_difference": float(
            np.abs(np.asarray(left[key], dtype=np.float64) - np.asarray(right[key], dtype=np.float64)).max()
        )
        for key in ("position", "forward")
    }
    differences["max_component_difference"] = max(differences.values())
    return differences


def stationary_camera_variation(frames: list[CapturedFrame], label: str) -> dict:
    camera = frames[0].metadata["camera"]
    differences = {}
    for key in ("position", "forward"):
        values = np.asarray([frame.metadata["camera"][key] for frame in frames], dtype=np.float64)
        # Peak-to-peak bounds every pair, rather than allowing two samples on
        # opposite sides of the first pose to differ by twice the tolerance.
        differences[f"{key}_max_component_difference"] = float(np.ptp(values, axis=0).max())
    differences["max_component_difference"] = max(differences.values())
    require(
        differences["max_component_difference"] <= CAMERA_ABSOLUTE_TOLERANCE,
        f"{label}: camera moved in a stationary phase ({differences})",
    )
    for frame in frames:
        camera_component_difference(camera, frame.metadata["camera"])
    return differences


def validate_pairs(before: list[CapturedFrame], after: list[CapturedFrame], allow_aa: bool) -> dict:
    require(len(before) == len(after), "Before and after sequences must have the same frame count")
    camera_validation = {
        "absolute_tolerance": CAMERA_ABSOLUTE_TOLERANCE,
        "relative_tolerance": 0.0,
        "position_max_component_difference": 0.0,
        "forward_max_component_difference": 0.0,
        "max_component_difference": 0.0,
    }
    for left, right in zip(before, after):
        require(left.index == right.index, "Before and after sequence indices do not match")
        a, b = left.metadata, right.metadata
        for key in ("size", "capture_source", "renderer_path", "asset", "manifest", "fog", "source", "motion_test"):
            require(
                a.get(key) == b.get(key),
                f"Frame {left.index}: before/after {key!r} mismatch",
            )
        differences = camera_component_difference(a["camera"], b["camera"])
        require(
            differences["max_component_difference"] <= CAMERA_ABSOLUTE_TOLERANCE,
            f"Frame {left.index}: before/after camera mismatch ({differences})",
        )
        for key, value in differences.items():
            camera_validation[key] = max(camera_validation[key], value)
        rig_a = {k: v for k, v in a["rig"].items() if k != "anti_aliasing"}
        rig_b = {k: v for k, v in b["rig"].items() if k != "anti_aliasing"}
        require(rig_a == rig_b, f"Frame {left.index}: before/after light rig mismatch")
        if not allow_aa:
            require(
                a["rig"]["anti_aliasing"] == b["rig"]["anti_aliasing"],
                f"Frame {left.index}: AA settings changed; use --allow-aa-settings-change explicitly",
            )
    return camera_validation


def load_luma(frame: CapturedFrame) -> np.ndarray:
    with Image.open(frame.png) as image:
        require(
            list(image.size) == frame.metadata["size"],
            f"{frame.png}: PNG dimensions do not match the sidecar",
        )
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    # These are display-encoded sRGB values, not scene-linear radiance.
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722) / 255.0


class StaticStatistics:
    """Streaming per-pixel population variance and adjacent-frame difference."""

    def __init__(self) -> None:
        self.count = 0
        self.mean = None
        self.m2 = None
        self.previous = None
        self.adjacent_delta_sum = 0.0

    def add(self, luma: np.ndarray) -> None:
        self.count += 1
        if self.mean is None:
            self.mean = luma.astype(np.float64)
            self.m2 = np.zeros_like(self.mean)
        else:
            delta = luma - self.mean
            self.mean += delta / self.count
            self.m2 += delta * (luma - self.mean)
            self.adjacent_delta_sum += float(np.abs(luma - self.previous).mean(dtype=np.float64))
        self.previous = luma

    def report(self) -> dict:
        deviation = np.sqrt(np.maximum(self.m2 / self.count, 0.0))
        dx = np.abs(np.diff(self.mean, axis=1))
        dy = np.abs(np.diff(self.mean, axis=0))
        return {
            "frame_count": self.count,
            "covers_at_least_one_16_frame_cycle": self.count >= 16,
            "luma_temporal_std_mean": float(deviation.mean()),
            "luma_temporal_std_p99": float(np.percentile(deviation, 99)),
            "luma_mean_adjacent_delta": self.adjacent_delta_sum / (self.count - 1) if self.count > 1 else None,
            "mean_image_luma_mean": float(self.mean.mean()),
            "mean_image_spatial_gradient_mean": float((dx.sum() + dy.sum()) / (dx.size + dy.size)),
            "mean_image_gradient_x_mean": float(dx.mean()),
            "mean_image_gradient_y_mean": float(dy.mean()),
        }


class RoiStatistics(StaticStatistics):
    """Keep cropped moments and scalar frame samples, never an image stack."""

    def __init__(self) -> None:
        super().__init__()
        self.frames = []

    def add_frame(self, luma: np.ndarray, frame: CapturedFrame) -> None:
        # Own the small crop instead of keeping a view into a full input image.
        super().add(luma.copy())
        self.frames.append({
            "sequence_index": frame.index,
            "submitted_frame": frame.metadata["submitted_frame"],
            "roi_mean": float(luma.mean(dtype=np.float64)),
            "roi_peak": float(luma.max()),
            "roi_display_luma_sum": float(luma.sum(dtype=np.float64)),
        })

    def report(self) -> dict:
        if min(self.mean.shape) > 1:
            result = super().report()
        else:
            # A one-pixel-wide ROI is useful for thin wires and small bulbs.
            # An axis without pixel neighbors contributes no gradient samples.
            deviation = np.sqrt(np.maximum(self.m2 / self.count, 0.0))
            dx = np.abs(np.diff(self.mean, axis=1))
            dy = np.abs(np.diff(self.mean, axis=0))
            neighbor_count = dx.size + dy.size
            result = {
                "frame_count": self.count,
                "covers_at_least_one_16_frame_cycle": self.count >= 16,
                "luma_temporal_std_mean": float(deviation.mean()),
                "luma_temporal_std_p99": float(np.percentile(deviation, 99)),
                "luma_mean_adjacent_delta": self.adjacent_delta_sum / (self.count - 1) if self.count > 1 else None,
                "mean_image_luma_mean": float(self.mean.mean()),
                "mean_image_spatial_gradient_mean": float((dx.sum() + dy.sum()) / neighbor_count) if neighbor_count else 0.0,
                "mean_image_gradient_x_mean": float(dx.mean()) if dx.size else 0.0,
                "mean_image_gradient_y_mean": float(dy.mean()) if dy.size else 0.0,
            }
        for field in ("roi_mean", "roi_peak", "roi_display_luma_sum"):
            values = [frame[field] for frame in self.frames]
            result[f"{field}_frame_mean"] = math.fsum(values) / self.count
            result[f"{field}_frame_min_max"] = [min(values), max(values)]
            result[f"{field}_frame_peak_to_peak"] = max(values) - min(values)
        result["frames"] = self.frames
        return result


def safe_ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0.0 else None


def compare_static(before: dict, after: dict) -> dict:
    result = {}
    for metric in ("luma_temporal_std_mean", "luma_temporal_std_p99", "luma_mean_adjacent_delta"):
        if before[metric] is None or after[metric] is None:
            result[f"{metric}_reduction_fraction"] = None
        else:
            ratio = safe_ratio(after[metric], before[metric])
            result[f"{metric}_reduction_fraction"] = None if ratio is None else 1.0 - ratio
    result["mean_image_spatial_gradient_after_over_before"] = safe_ratio(
        after["mean_image_spatial_gradient_mean"], before["mean_image_spatial_gradient_mean"]
    )
    return result


def evaluate_segments(
    before: list[CapturedFrame],
    after: list[CapturedFrame],
    rois: list[RegionOfInterest] | None = None,
) -> list[dict]:
    rois = rois or []
    validate_rois(rois, before[0].metadata["size"])
    boundaries = [0]
    for index in range(1, len(before)):
        if phase(before[index].metadata) != phase(before[index - 1].metadata):
            boundaries.append(index)
    boundaries.append(len(before))
    reports = []
    for start, end in zip(boundaries, boundaries[1:]):
        label = phase(before[start].metadata)
        stationary = label in STATIONARY_PHASES
        if stationary:
            camera_validation = {
                "absolute_tolerance": CAMERA_ABSOLUTE_TOLERANCE,
                "relative_tolerance": 0.0,
                "before": stationary_camera_variation(before[start:end], f"Before {label} segment {start}:{end}"),
                "after": stationary_camera_variation(after[start:end], f"After {label} segment {start}:{end}"),
            }
        left_stats = StaticStatistics() if stationary else None
        right_stats = StaticStatistics() if stationary else None
        roi_stats = {roi.name: (RoiStatistics(), RoiStatistics()) for roi in rois} if stationary else {}
        for left, right in zip(before[start:end], after[start:end]):
            left_luma = load_luma(left)
            right_luma = load_luma(right)
            if stationary:
                left_stats.add(left_luma)
                right_stats.add(right_luma)
                for roi in rois:
                    left_roi, right_roi = roi_stats[roi.name]
                    left_roi.add_frame(roi.crop(left_luma), left)
                    right_roi.add_frame(roi.crop(right_luma), right)
        report = {
            "phase": label,
            "frame_range_inclusive": [before[start].index, before[end - 1].index],
            "frame_count": end - start,
            "before_submitted_frame_range": [before[start].metadata["submitted_frame"], before[end - 1].metadata["submitted_frame"]],
            "after_submitted_frame_range": [after[start].metadata["submitted_frame"], after[end - 1].metadata["submitted_frame"]],
            "stationary": stationary,
            "camera_start": before[start].metadata["camera"],
            "camera_end": before[end - 1].metadata["camera"],
        }
        if stationary:
            report["stationary_camera_validation"] = camera_validation
            report["before"] = left_stats.report()
            report["after"] = right_stats.report()
            report["comparison"] = compare_static(report["before"], report["after"])
            report["comparison"]["mean_image_luma_absolute_difference_mean"] = float(
                np.abs(left_stats.mean - right_stats.mean).mean()
            )
            if rois:
                report["rois"] = {}
                for roi in rois:
                    left_roi, right_roi = roi_stats[roi.name]
                    left_roi_report, right_roi_report = left_roi.report(), right_roi.report()
                    comparison = compare_static(left_roi_report, right_roi_report)
                    comparison["mean_image_luma_absolute_difference_mean"] = float(
                        np.abs(left_roi.mean - right_roi.mean).mean()
                    )
                    for field in ("roi_mean", "roi_peak", "roi_display_luma_sum"):
                        metric = f"{field}_frame_mean"
                        comparison[f"{metric}_after_over_before"] = safe_ratio(
                            right_roi_report[metric], left_roi_report[metric]
                        )
                    report["rois"][roi.name] = {
                        "rectangle_xywh": roi.rectangle(),
                        "pixel_count": roi.width * roi.height,
                        "before": left_roi_report,
                        "after": right_roi_report,
                        "comparison": comparison,
                    }
        else:
            report["temporal_statistics"] = None
            report["reason"] = "Camera motion is not treated as temporal flicker; inspect the actual motion frames separately."
        reports.append(report)
    return reports


def sequence_evidence(frames: list[CapturedFrame]) -> dict:
    return {
        "directory": str(frames[0].png.parent),
        "frame_count": len(frames),
        "submitted_frames_contiguous": True,
        "submitted_frame_range": [frames[0].metadata["submitted_frame"], frames[-1].metadata["submitted_frame"]],
        "minimum_ready_rendered_frames": min(f.metadata["ready_rendered_frames"] for f in frames),
        # This preserves source attribution, the shader override path and any
        # capture command/build metadata provided by the capture producer.
        "capture_configuration": {k: v for k, v in frames[0].metadata.items() if k not in PER_FRAME_METADATA},
        "frames": [frame.evidence() for frame in frames],
    }


def whole_report(segments: list[dict]) -> dict:
    stationary = [segment for segment in segments if segment["stationary"]]
    static_count = sum(segment["frame_count"] for segment in stationary)
    moving_count = sum(segment["frame_count"] for segment in segments if not segment["stationary"])
    result = {
        "frame_count": static_count + moving_count,
        "stationary_frame_count": static_count,
        "moving_frame_count": moving_count,
        "stationary_segment_count": len(stationary),
        "whole_sequence_is_stationary": moving_count == 0 and len(segments) == 1,
    }
    if result["whole_sequence_is_stationary"]:
        for key in ("before", "after", "comparison"):
            result[key] = segments[0][key]
    elif static_count:
        # Different fixed poses are intentionally not combined into one
        # per-pixel variance. Summarize their already-separated statistics.
        result["summary_method"] = "Frame-count-weighted stationary-segment metrics; moving frames excluded."
        for side in ("before", "after"):
            result[side] = {
                key: sum(s[side][key] * s["frame_count"] for s in stationary) / static_count
                for key in (
                    "luma_temporal_std_mean",
                    "luma_temporal_std_p99",
                    "luma_mean_adjacent_delta",
                    "mean_image_spatial_gradient_mean",
                )
                if all(s[side][key] is not None for s in stationary)
            }
        if "luma_mean_adjacent_delta" in result["before"]:
            result["comparison"] = compare_static(result["before"], result["after"])
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-aa-settings-change", action="store_true")
    parser.add_argument(
        "--roi", type=parse_roi, action="append", default=[], metavar="NAME:X,Y,W,H",
        help="Repeat to measure named image regions in every stationary segment; origin is the upper-left pixel.",
    )
    args = parser.parse_args()
    before = load_sequence(args.before.resolve(), "before")
    after = load_sequence(args.after.resolve(), "after")
    camera_validation = validate_pairs(before, after, args.allow_aa_settings_change)
    segments = evaluate_segments(before, after, args.roi)
    report = {
        "schema_version": 1,
        "status": "validated",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_command": [sys.executable, *sys.argv],
        "analysis_script_sha256": sha256(Path(__file__)),
        "allow_aa_settings_change": args.allow_aa_settings_change,
        "camera_pair_validation": camera_validation,
        "measurement": {
            "luma": "Display-encoded sRGB RGB weighted by [0.2126, 0.7152, 0.0722], normalized to 0..1; not linear radiance.",
            "temporal_std": "Population standard deviation per pixel over each stationary segment, then spatial mean/p99.",
            "mean_adjacent_delta": "Mean absolute luma difference of consecutive captured rendered frames within each stationary segment.",
            "spatial_gradient": "Mean absolute horizontal/vertical neighbor difference of the temporal mean image; a detail proxy, not a perceptual no-blur or no-ghosting guarantee.",
            "motion": "Compared camera.position/forward components must match frame by frame within absolute 1e-6, relative tolerance 0. Stationary segments obey the same peak-to-peak component bound. Moving segments are listed but excluded from flicker statistics.",
            "cycle_alignment": "Each input covers consecutive submitted frames; starting TAA phase may differ between runs. Full 16-frame cycles reduce phase-selection bias.",
        },
        "whole": whole_report(segments),
        "segments": segments,
        "before": sequence_evidence(before),
        "after": sequence_evidence(after),
    }
    if args.roi:
        report["requested_rois"] = {roi.name: roi.rectangle() for roi in args.roi}
        report["measurement"]["roi"] = (
            "Identical named rectangles, in full-resolution pixels from the upper-left origin, "
            "are measured separately in each stationary segment. Each side includes per-frame roi_mean, "
            "roi_peak and roi_display_luma_sum, their temporal means and min/max ranges. "
            "roi_display_luma_sum is the sum of display-encoded luma samples, not scene-linear energy. "
            "Mean ratios divide the after temporal mean by the before temporal mean; a zero denominator "
            "produces null. Spatial gradients use only within-ROI neighbors; an axis with no neighbors "
            "has gradient zero. Moving segments are excluded. No image stack is retained."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "whole": report["whole"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, json.JSONDecodeError) as failure:
        print(f"Bistro temporal comparison failed: {failure}", file=sys.stderr)
        raise SystemExit(2)
