#!/usr/bin/env python3
"""Reduce P9 terrain_scale evidence; only standard library is required.

Usage: python scripts/analyze-terrain-scale.py RUN_DIR... --output REPORT_DIR
Optional Pillow enables fixed-frame pixel comparisons. No OS cache or physical
I/O claim is inferred from application reader counters.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path


def distribution(values):
    values = sorted(float(v) for v in values if v is not None and math.isfinite(float(v)))
    if not values:
        return {"count": 0, "p50": None, "p95": None, "p99": None, "max": None}
    def percentile(p):
        index = (len(values) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] * (hi - index) + values[hi] * (index - lo) if lo != hi else values[lo]
    return {"count": len(values), "p50": percentile(.5), "p95": percentile(.95), "p99": percentile(.99), "max": values[-1]}


def maximum(frames, field, default=0):
    return max((f.get("terrain", {}).get(field, default) for f in frames), default=default)


def verify_published_cover(snapshot, expected_bounds):
    bounds = {key: int(value) for key, value in snapshot["root_bounds"].items()}
    assert bounds == {key: int(value) for key, value in expected_bounds.items()}, "published root differs"
    rectangles = []
    area = 0
    for page in snapshot["pages"]:
        lod, x, z = int(page["lod"]), int(page["x"]), int(page["z"])
        span = 1 << lod
        x0, z0 = max(x * span, bounds["min_x"]), max(z * span, bounds["min_z"])
        x1, z1 = min((x + 1) * span, bounds["max_x_exclusive"]), min((z + 1) * span, bounds["max_z_exclusive"])
        assert x0 < x1 and z0 < z1, "published page is outside root"
        for other_lod, a0, b0, a1, b1 in rectangles:
            overlap_x, overlap_z = x0 < a1 and a0 < x1, z0 < b1 and b0 < z1
            assert not (overlap_x and overlap_z), "published cut overlaps"
            if ((x0 == a1 or x1 == a0) and overlap_z) or ((z0 == b1 or z1 == b0) and overlap_x):
                assert abs(lod - other_lod) <= 1, "published cut is not 2:1 balanced"
        area += (x1 - x0) * (z1 - z0)
        rectangles.append((lod, x0, z0, x1, z1))
    assert area == (bounds["max_x_exclusive"] - bounds["min_x"]) * (bounds["max_z_exclusive"] - bounds["min_z"]), "published cover has gaps"


def verify_visual_points(snapshot, points, required_lod0):
    assert points["generation"] == snapshot["generation"]
    for key in ("target", "camera", "walk", "fixture_hole"):
        x, z = points[key]["position_m"]
        matches = [page for page in snapshot["pages"]
            if int(page["x"]) * (256 << page["lod"]) <= x < (int(page["x"]) + 1) * (256 << page["lod"])
            and int(page["z"]) * (256 << page["lod"]) <= z < (int(page["z"]) + 1) * (256 << page["lod"])]
        assert len(matches) == 1 and matches[0] == points[key]["page"], "local visual page claim differs from published cut"
        if key in required_lod0:
            assert matches[0]["lod"] == 0, f"local visual detail is not LOD0: {key}"
    # The fixed authored hole [784, 800)^2 aligns with all coverage grids
    # through LOD4. Requiring a distant LOD0 page would reject exact coverage.
    hole_lod = int(points["fixture_hole"]["page"]["lod"])
    assert 0 <= hole_lod <= 4, "fixture hole exceeds its exact coverage LOD"
    step = 1 << hole_lod
    assert 784 % step == 0 and 800 % step == 0 and 16 % step == 0, "fixture hole cuts a coverage cell"


def reduce_run(path, long_ms):
    data = json.loads((path / "validation.json").read_text(encoding="utf-8-sig"))
    frames = data.get("frames")
    if frames is None:
        frames = [json.loads(line) for line in (path / "frames.jsonl").read_text(encoding="utf-8-sig").splitlines()]
    assert frames, f"no frame evidence: {path}"
    by_renderer = {f["renderer_frame"]: f for f in frames if f.get("renderer_frame") is not None}
    samples = {}
    unmatched = []
    for arrival in frames:
        sample = arrival.get("gpu_sample")
        if sample is None:
            continue
        renderer_frame = sample["renderer_frame"]
        if renderer_frame in by_renderer:
            samples[renderer_frame] = sample
        else:
            unmatched.append(renderer_frame)
    grouped = defaultdict(list)
    event_groups = defaultdict(list)
    long_frames = []
    for frame in frames:
        grouped[frame["phase"]].append(frame)
        read, upload = frame.get("read_bytes_delta", 0), frame.get("upload_bytes", 0)
        event = "read+upload" if read and upload else "read" if read else "upload" if upload else "neither"
        event_groups[event].append(frame["update_render_ms"])
        sample = samples.get(frame.get("renderer_frame"))
        if frame["update_render_ms"] > long_ms or (sample is not None and sample["total_ms"] > long_ms):
            long_frames.append({"renderer_frame": frame.get("renderer_frame"), "phase": frame["phase"],
                "phase_frame": frame["phase_frame"], "cpu_ms": frame["update_render_ms"],
                "gpu_ms": sample["total_ms"] if sample else None, "read_bytes": read,
                "requests": frame.get("read_requests_delta", 0), "upload_bytes": upload,
                "decode_ms": frame.get("payload_decode_ms_delta", 0), "event": event,
                "capture_requested": frame.get("capture_requested", False)})
    phases = {}
    for phase, rows in grouped.items():
        stable = [f for f in rows if f.get("stable") and not f.get("capture_requested")]
        gpu = [samples[f["renderer_frame"]] for f in rows if f.get("renderer_frame") in samples]
        steady_gpu = [samples[f["renderer_frame"]] for f in stable if f.get("renderer_frame") in samples]
        pass_names = sorted({p["name"] for s in steady_gpu for p in s["passes"]})
        phases[phase] = {
            "frames": len(rows), "stable_frames": len(stable),
            "cpu_update_render_ms": distribution(f["update_render_ms"] for f in rows),
            "cpu_stable_ms": distribution(f["update_render_ms"] for f in stable),
            "render_submit_ms": distribution(f["render_submit_ms"] for f in rows),
            "frame_interval_ms": distribution(f["frame_interval_ms"] for f in rows),
            "gpu_queue_wait_ms": distribution(f.get("gpu_queue_wait_ms", 0) for f in rows),
            "gpu_ms": distribution(s["total_ms"] for s in gpu),
            "gpu_sample_lag_frames": distribution(s.get("lag") for s in gpu),
            "gpu_stable_ms": distribution(s["total_ms"] for s in steady_gpu),
            "gpu_stable_sample_fraction": len(steady_gpu) / len(stable) if stable else None,
            "gpu_upload_prefix_ms": distribution(s["upload_prefix_ms"] for s in gpu),
            "gpu_stable_pass_ms": {name: distribution(p["ms"] for s in steady_gpu for p in s["passes"] if p["name"] == name) for name in pass_names},
            "rdg_cpu_phase_ms": {name: distribution(f.get("rdg_cpu_ms", {}).get(name) for f in rows) for name in sorted({name for f in rows for name in f.get("rdg_cpu_ms", {})})},
            "read_bytes": sum(f.get("read_bytes_delta", 0) for f in rows),
            "read_requests": sum(f.get("read_requests_delta", 0) for f in rows),
            "upload_bytes": sum(f.get("upload_bytes", 0) for f in rows),
            "payload_decode_ms": sum(f.get("payload_decode_ms_delta", 0) for f in rows),
            "long_cpu_frames": sum(f["update_render_ms"] > long_ms for f in rows),
            "long_gpu_samples": sum(s["total_ms"] > long_ms for s in gpu),
        }
    runtime_rows = [r for f in frames for key in ("runtime", "retiring_runtime") for r in f.get("terrain", {}).get(key, [])]
    max_runtime = lambda key: max((r.get(key, 0) for r in runtime_rows), default=0)
    geometry = lambda f: sum(f["terrain"].get(k, 0) for k in ("active_gpu_bytes", "staged_gpu_bytes", "retired_gpu_bytes"))
    textures = lambda f: sum(f["terrain"].get(k, 0) for k in ("active_texture_bytes", "staged_texture_bytes", "retired_texture_bytes"))
    highwaters = {
        "gpu_geometry_bytes": max(geometry(f) for f in frames),
        "gpu_textures_bytes": max(textures(f) for f in frames),
        "gpu_materials_bytes": maximum(frames, "gpu_material_bytes"),
        "gpu_total_accounted_bytes": max(geometry(f) + textures(f) + f["terrain"].get("gpu_material_bytes", 0) for f in frames),
        "gpu_retired_geometry_bytes": maximum(frames, "retired_gpu_bytes"),
        "gpu_retired_texture_bytes": maximum(frames, "retired_texture_bytes"),
        "cpu_working_bytes": max_runtime("cpu_high_water_bytes"),
        "cpu_page_bytes": max_runtime("cpu_page_bytes"),
        "cpu_geometry_bytes": max_runtime("geometry_bytes"),
        "cpu_retained_cut_bytes": max_runtime("retained_cut_bytes"),
        "cpu_material_bytes": maximum(frames, "material_cpu_bytes"),
        "cpu_collision_bytes": max(f.get("collision", {}).get("resident_bytes", 0) for f in frames),
        "inflight_bytes": max_runtime("inflight_high_water_bytes"),
        "index_bytes": max_runtime("index_high_water_bytes"),
        "active_pages": maximum(frames, "active_pages"),
        "staged_pages": maximum(frames, "staged_pages"),
        "retiring_instances": maximum(frames, "retiring_instances"),
    }
    io = dict(frames[-1]["io"])
    io["metadata_amplification"] = io["bytes_read"] / io["payload_bytes_read"] if io.get("payload_bytes_read") else None
    io["decoded_to_stored_ratio"] = io["decoded_payload_bytes"] / io["payload_bytes_read"] if io.get("payload_bytes_read") else None
    unique = {}
    for frame in frames:
        for event in frame.get("read_events", []):
            if event["purpose"] not in ("root", "index"):
                unique[(event["uri"], event["offset"], event["length"])] = event["length"]
    trace_missing = sum(f.get("trace_missing_reads", 0) for f in frames)
    trace_available = all("read_events" in f for f in frames)
    unique_bytes = sum(unique.values()) if trace_available and not trace_missing else None
    io.update({"trace_missing_reads": trace_missing, "trace_complete": trace_available and not trace_missing,
        "unique_stored_payload_bytes": unique_bytes,
        "repeat_payload_amplification": io["payload_bytes_read"] / unique_bytes if unique_bytes else None,
        "total_to_unique_payload_amplification": io["bytes_read"] / unique_bytes if unique_bytes else None})
    checks = data["checks"]
    evidence_version = data.get("evidence_schema_version", 1)
    published_cover_verified = False
    if evidence_version >= 3:
        assert data["grid"]["tile_cells"] == 256 and data["grid"]["cell_size_m"] == [1., 1.]
        snapshots = [f["published_cut_snapshot"] for f in frames if f.get("published_cut_snapshot")]
        assert len(snapshots) == checks["published_cut_checks"] and snapshots
        for snapshot in snapshots:
            verify_published_cover(snapshot, data["tile_bounds"])
        for observation in data["observations"]:
            if observation["phase"] in ("disabled-drained", "owner-removed"):
                assert not observation["published_cuts"], "published cut remained after drain"
                continue
            assert len(observation["published_cuts"]) == 1
            snapshot = observation["published_cuts"][0]
            verify_published_cover(snapshot, data["tile_bounds"])
            required = set() if observation["phase"] == "request-churn" else {"target", "camera"}
            if observation["phase"] == "cross-tile-walk":
                required.add("walk")
            verify_visual_points(snapshot, observation["visual_points"], required)
        published_cover_verified = True
    post_clear_verified = False
    if evidence_version >= 2:
        post_clear_rows = [f for f in frames if f.get("walk", {}).get("post_clear_pending_this_frame")]
        assert checks.get("post_clear_pending", 0) > 0, f"no collision miss after clearing residency: {path}"
        assert len(post_clear_rows) == checks["post_clear_pending"], f"post-clear event trace differs from final count: {path}"
        assert all(f["phase"] == "cross-tile-walk" and f["walk"]["cleared"] for f in post_clear_rows)
        first_pending_steps = post_clear_rows[0]["walk"]["ready_steps"]
        assert any(f.get("walk", {}).get("recovered_after_clear")
            and f["walk"]["ready_steps"] > first_pending_steps for f in frames), f"no Ready progression after post-clear Pending: {path}"
        post_clear_verified = True
    performance_run = data.get("warmup_ms", 0) >= 12_000
    steady_phases = ("cold-runtime", "warm-resident", "cross-tile-walk", "route-distant",
        "churn-recovered", "warm-cache-reload", "disabled-drained", "owner-removed")
    map_errors = max((s["map_errors"] for s in samples.values()), default=0)
    gpu_quality = {"mode": "performance" if performance_run else "workflow",
        "map_errors": map_errors, "unmatched_samples": len(unmatched),
        "minimum_steady_samples": 60 if performance_run else None,
        "steady_sample_counts": {name: phases.get(name, {}).get("gpu_stable_ms", {}).get("count", 0) for name in steady_phases},
        "performance_verified": False}
    if performance_run:
        assert data.get("optimized"), f"performance report requires an optimized build: {path}"
        assert map_errors == 0, f"GPU timestamp mapping failed: {path}"
        assert not unmatched, f"GPU samples have no matching renderer frame: {path}"
        assert all(count >= 60 for count in gpu_quality["steady_sample_counts"].values()), f"insufficient steady GPU evidence: {path}: {gpu_quality}"
        gpu_quality["performance_verified"] = True
    # Match TerrainPage::decoded_bytes: i64 height ticks, one byte per
    # Coverage cell, u32 palette IDs, and u8 weights. The scale fixture has
    # exactly one registered layer, so every valid WGHT palette has one ID.
    root = json.loads(Path(data["root"]).read_text(encoding="utf-8-sig"))
    assert len(root["layers"]) == 1, "the fixed scale fixture must have one layer"
    n, w = data["grid"]["tile_cells"], data["grid"]["weight_cells"]
    page_payload_bytes = (n + 1) ** 2 * 8 + n ** 2 + 4 + (w + 1) ** 2
    bounds = {key: int(value) for key, value in data["tile_bounds"].items()}
    total_pages = sum(((bounds["max_x_exclusive"] - 1) // (1 << lod) + 1 - bounds["min_x"] // (1 << lod))
        * ((bounds["max_z_exclusive"] - 1) // (1 << lod) + 1 - bounds["min_z"] // (1 << lod))
        for lod in range(data["grid"]["max_lod"] + 1))
    full_payload_bytes = total_pages * page_payload_bytes
    assert checks["fixed_budget"] and checks["gpu_drain"] and checks["collision_recovered"], f"failed workload check: {path}"
    assert checks["collision_pending_frames"] > 0 and checks["walk_steps"] >= 480
    assert highwaters["gpu_geometry_bytes"] <= data["budgets"]["gpu_geometry_bytes"]
    assert highwaters["gpu_textures_bytes"] <= data["budgets"]["gpu_texture_bytes"]
    assert highwaters["cpu_working_bytes"] <= data["budgets"]["cpu_bytes"]
    return {"path": str(path.resolve()), "world_tiles": data["tile_bounds"], "grid": data["grid"],
        "adapter": data["adapter"], "basic": data["basic"], "headless": data["headless"], "resolution": data["resolution"],
        "warmup_ms": data.get("warmup_ms", 0), "sleep_ms": data.get("sleep_ms", 2), "optimized": data.get("optimized"),
        "settled_frames": data.get("settled_frames"), "discard_frames": data.get("discard_frames"),
        "gpu_queue_policy": data.get("gpu_queue_policy", "unbounded"),
        "camera_profile": data.get("camera_profile"),
        "budgets": data["budgets"], "root_load_ms": data["root_load_ms"],
        "root_file_bytes": data["root_file_bytes"], "root_metadata_json_bytes": data["root_metadata_json_bytes"],
        "declared_container_bytes": data.get("declared_container_bytes"), "declared_index_bytes": data.get("declared_index_bytes"),
        "theoretical_full_runtime_payload": {"pages": total_pages, "bytes_per_page": page_payload_bytes,
            "bytes_all_lods": full_payload_bytes, "cpu_budget_ratio": full_payload_bytes / data["budgets"]["cpu_bytes"],
            "basis": "TerrainPage::decoded_bytes; single palette layer verified against root. Excludes geometry, root/index metadata, allocation overhead, and duplicated material copies."},
        "phases": phases, "highwaters": highwaters, "io": io, "checks": checks,
        "evidence_schema_version": evidence_version, "post_clear_collision_verified": post_clear_verified,
        "published_cover_and_local_detail_verified": published_cover_verified,
        "gpu_measurement_quality": gpu_quality,
        "lifetime_counter_maxima": {"cancelled_requests": max_runtime("cancelled_requests"), "stale_results": max_runtime("stale_results"),
            "budget_limited_refinements": max_runtime("budget_limited_refinements"),
            "stale_cuts_rejected": maximum(frames, "stale_cuts_rejected"), "cut_activations": maximum(frames, "cut_activations")},
        "gpu_samples": len(samples), "unmatched_gpu_samples": unmatched,
        "gpu_sample_fraction": len(samples) / len(by_renderer) if by_renderer else None,
        "gpu_sample_lag_frames": distribution(s.get("lag") for s in samples.values()),
        "dropped_gpu_samples_max": max((s["dropped_samples"] for s in samples.values()), default=0),
        "gpu_map_errors_max": map_errors,
        "cpu_by_loading_event_ms": {event: distribution(values) for event, values in event_groups.items()},
        "long_frame_threshold_ms": long_ms, "long_frames": long_frames,
        "observations": data["observations"]}


def image_comparisons(runs):
    try:
        from PIL import Image, ImageChops
    except ImportError:
        return {"available": False, "reason": "Pillow unavailable; screenshots remain available for review"}
    groups = defaultdict(list)
    for run in runs:
        key = (run["basic"], run["headless"], tuple(run["resolution"]), run["warmup_ms"], run["sleep_ms"],
            run["gpu_queue_policy"], json.dumps(run["camera_profile"], sort_keys=True), json.dumps(run["budgets"], sort_keys=True))
        groups[key].append(run)
    comparisons = []
    for group in groups.values():
        reference = group[0]
        for run in group[1:]:
            for phase in ("cold-runtime", "warm-resident", "cross-tile-walk", "route-distant", "warm-cache-reload"):
                ref_path = next(o["image"] for o in reference["observations"] if o["phase"] == phase)
                run_path = next(o["image"] for o in run["observations"] if o["phase"] == phase)
                a, b = Image.open(ref_path).convert("RGB"), Image.open(run_path).convert("RGB")
                assert a.size == b.size, "comparison resolutions differ"
                hist = ImageChops.difference(a, b).histogram()
                error_sum = sum((i % 256) * count for i, count in enumerate(hist))
                maximum_error = max(i % 256 for i, count in enumerate(hist) if count)
                comparisons.append({"reference": reference["path"], "run": run["path"], "phase": phase,
                    "mean_absolute_rgb": error_sum / (a.width * a.height * 3), "max_channel_error": maximum_error})
    return {"available": True, "comparisons": comparisons}


def fmt(value):
    return "n/a" if value is None else f"{value:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-frame-ms", type=float, default=1000 / 60)
    args = parser.parse_args()
    runs = [reduce_run(path, args.long_frame_ms) for path in args.runs]
    assert len({json.dumps(run["budgets"], sort_keys=True) for run in runs}) == 1, "scale comparison must use identical budgets"
    args.output.mkdir(parents=True, exist_ok=True)
    result = {"runs": runs, "images": image_comparisons(runs), "scope": [
        "Cold-runtime is fresh renderer/runtime state; OS filesystem cache is uncontrolled.",
        "Application read bytes are completed AssetReader responses, not physical disk/network traffic.",
        "GPU samples are attributed by renderer_frame; timestamps exclude queue-owned uploads outside the unified encoder.",
        "The probe records only the latest resolved GPU timing. Three-frame queue drains typically expose one sample per three rendered frames. GPU distributions and long-frame events describe observed samples, not every rendered frame.",
        "CPU update/render excludes evidence serialization, pacing, and explicit GPU queue waits. Queue wait is reported separately; frame interval includes it and native presentation.",
        "Runtime CPU/geometry/index counters are accounting categories, not allocator-exact process RSS. Their peaks may overlap and must not be summed as independent allocations.",
        "Counter maxima survive evidence aggregation; counters can reset after manager removal and are not lifetime totals.",
        "Long-frame association is observational, not a causal attribution. GPU/CPU distributions require a frozen device profile.",
        "Reports without evidence schema v2 do not prove a collision miss and subsequent recovery after residency was explicitly cleared.",
        "Reports without evidence schema v3 do not prove complete non-overlapping 2:1 published cuts or actual LOD0 at the camera, target and walking points. The authored 16m hole may use LOD0-4 only when its boundaries align exactly with that coverage grid. Budget-limited refinement counts describe explicitly reduced peripheral detail.",
        "Only optimized runs with at least 12 seconds of warmup, no GPU map errors or unmatched samples, and at least 60 steady GPU samples in each non-churn phase qualify as performance evidence. Short runs validate workflow only.",
    ]}
    (args.output / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    lines = ["# P9 固定预算规模验证", "", "各运行保留冷运行时、热驻留、卸载后重载三个独立阶段；未清理操作系统文件缓存。", "",
        "| 运行 | 根元数据 KiB | 数据包 MiB | 全页解码 MiB | CPU 工作集峰值 MiB | GPU 计入峰值 MiB | 访问索引 MiB | 读取 MiB | 元数据放大 | 重复载荷放大 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for run in runs:
        h, io = run["highwaters"], run["io"]
        lines.append(f"| {Path(run['path']).name} | {run['root_file_bytes']/1024:.1f} | {(run['declared_container_bytes'] or 0)/1048576:.1f} | {run['theoretical_full_runtime_payload']['bytes_all_lods']/1048576:.1f} | {h['cpu_working_bytes']/1048576:.1f} | {h['gpu_total_accounted_bytes']/1048576:.1f} | {h['index_bytes']/1048576:.2f} | {io['bytes_read']/1048576:.2f} | {fmt(io['metadata_amplification'])} | {fmt(io['repeat_payload_amplification'])} |")
    for run in runs:
        lines.extend(["", f"## {Path(run['path']).name}", "", f"设备：`{run['adapter']}`；分辨率：{run['resolution']}；检查：`{json.dumps(run['checks'], ensure_ascii=False)}`。",
            f"清空驻留后的碰撞缺页/恢复已证明：`{run['post_clear_collision_verified']}`；性能证据门槛通过：`{run['gpu_measurement_quality']['performance_verified']}`。",
            f"已发布cut完整覆盖、2:1及实际局部LOD0检查通过：`{run['published_cover_and_local_detail_verified']}`。",
            f"稳定窗口 {run['settled_frames']} 帧，丢弃前 {run['discard_frames']} 帧；各阶段实际 GPU 样本数：`{json.dumps(run['gpu_measurement_quality']['steady_sample_counts'])}`。",
            f"GPU 回压：{run['gpu_queue_policy']}；样本滞后帧数 p50/p95/max：{' / '.join(fmt(run['gpu_sample_lag_frames'][k]) for k in ('p50', 'p95', 'max'))}。", "",
            "| 阶段 | 帧数 | CPU p50/p95/p99 ms | 稳态 GPU p50/p95/p99 ms | 读取 MiB | 上传 MiB | CPU 长帧 |", "| --- | ---: | --- | --- | ---: | ---: | ---: |"])
        for phase, row in run["phases"].items():
            cpu, gpu = row["cpu_update_render_ms"], row["gpu_stable_ms"]
            lines.append(f"| {phase} | {row['frames']} | {' / '.join(fmt(cpu[k]) for k in ('p50','p95','p99'))} | {' / '.join(fmt(gpu[k]) for k in ('p50','p95','p99'))} | {row['read_bytes']/1048576:.2f} | {row['upload_bytes']/1048576:.2f} | {row['long_cpu_frames']} |")
        lines.extend(["", "### 最大长帧与同帧事件", "", "| 阶段/帧 | CPU ms | GPU ms | 读 MiB | 上传 MiB | 事件 |", "| --- | ---: | ---: | ---: | ---: | --- |"])
        for frame in sorted(run["long_frames"], key=lambda f: f["cpu_ms"], reverse=True)[:12]:
            lines.append(f"| {frame['phase']}/{frame['renderer_frame']} | {fmt(frame['cpu_ms'])} | {fmt(frame['gpu_ms'])} | {frame['read_bytes']/1048576:.2f} | {frame['upload_bytes']/1048576:.2f} | {frame['event']} |")
        lines.extend(["", f"解码耗时累计 {run['io'].get('payload_decode_ns', 0)/1e6:.3f} ms；索引解码 {run['io'].get('index_decode_ns', 0)/1e6:.3f} ms；读取等待 {run['io'].get('read_wait_ns', 0)/1e6:.3f} ms。计数器为并行后台工作累计，不能直接视作主线程卡顿。", f"取消/stale 最大计数：`{json.dumps(run['lifetime_counter_maxima'])}`；读事件追踪完整：`{run['io']['trace_complete']}`。"])
    lines.extend(["", "## 计量边界", ""] + [f"- {scope}" for scope in result["scope"]])
    (args.output / "analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(runs), "output": str(args.output.resolve()), "frames": sum(sum(p["frames"] for p in r["phases"].values()) for r in runs)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
