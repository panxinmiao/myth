"""Correlate terrain_ecosystem GPU samples with read-only NVIDIA telemetry.

Usage: python scripts/analyze-terrain-clocks.py RUN-DIRECTORY NVIDIA-CSV
The CSV must be from the same host/timezone as observed_unix_ms in validation.
This is a diagnostic correlation, not an exact GPU execution-time clock trace.
"""
import bisect
import csv
import datetime
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low = int(index)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def main():
    directory, csv_path = map(Path, sys.argv[1:3])
    data = json.loads((directory / "validation.json").read_text(encoding="utf-8"))
    clocks = []
    truncated_tail_rows = 0
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
        for index, row in enumerate(rows):
            # Stopping the read-only monitor can interrupt its final write.
            # Only an incomplete final row is recoverable; corrupt interior
            # samples must still fail rather than quietly losing evidence.
            if any(value is None for value in row.values()):
                if index != len(rows) - 1:
                    raise ValueError("Incomplete NVIDIA telemetry row before EOF")
                truncated_tail_rows += 1
                continue
            row = {k.strip(): v.strip() for k, v in row.items()}
            stamp = datetime.datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            clocks.append({"time_ms": stamp.timestamp() * 1000,
                           "pstate": row["pstate"],
                           "graphics_mhz": int(row["clocks.current.graphics [MHz]"].split()[0]),
                           "memory_mhz": int(row["clocks.current.memory [MHz]"].split()[0])})
    if not clocks:
        raise ValueError("No complete NVIDIA telemetry samples")
    times = [row["time_ms"] for row in clocks]
    transitions = [row for i, row in enumerate(clocks)
                   if i == 0 or (row["pstate"], row["memory_mhz"]) !=
                   (clocks[i - 1]["pstate"], clocks[i - 1]["memory_mhz"])]
    phases = {}
    grouped = {}
    for observation in data["observations"]:
        phase = observation["phase"]
        values = defaultdict(list)
        unmatched = 0
        for sample in observation["timings"]:
            stamp = sample.get("observed_unix_ms")
            if stamp is None:
                unmatched += 1
                continue
            index = bisect.bisect_left(times, stamp)
            candidates = [i for i in [index - 1, index] if 0 <= i < len(clocks)]
            index = min(candidates, key=lambda i: abs(times[i] - stamp)) if candidates else None
            if index is None or abs(times[index] - stamp) > 250:
                unmatched += 1
                continue
            # Async timestamp readbacks lag the CPU observation. Exclude transition
            # boundaries rather than attributing that sample to a guessed state.
            if any(abs(t["time_ms"] - stamp) < 250 for t in transitions):
                unmatched += 1
                continue
            clock = clocks[index]
            key = f'{clock["pstate"]}/{clock["graphics_mhz"]}/{clock["memory_mhz"]}'
            values[key].append(sample["total_ms"])
        grouped[phase] = values
        totals = [s["total_ms"] for s in observation["timings"]]
        phases[phase] = {"samples": len(totals), "gpu_p50_ms": percentile(totals, .5),
                         "gpu_p95_ms": percentile(totals, .95), "unmatched_or_transition": unmatched,
                         "clock_groups": {key: {"samples": len(samples),
                                                "gpu_p50_ms": statistics.median(samples),
                                                "gpu_p95_ms": percentile(samples, .95)}
                                          for key, samples in values.items()}}
    matched = {}
    for key in grouped.get("harvested", {}).keys() & grouped.get("reloaded-state", {}).keys():
        before, after = grouped["harvested"][key], grouped["reloaded-state"][key]
        if min(len(before), len(after)) >= 8:
            matched[key] = {"before_samples": len(before), "after_samples": len(after),
                            "before_p50_ms": statistics.median(before),
                            "after_p50_ms": statistics.median(after),
                            "reload_ratio": statistics.median(after) / statistics.median(before)}
    result = {"run": str(directory), "optimized": data.get("optimized"),
              "stationary": data.get("stationary"), "warmup_ms": data.get("warmup_ms", 0),
              "truncated_tail_rows": truncated_tail_rows,
              "clock_transitions": transitions, "phases": phases,
              "same_clock_reload_comparison": matched,
              "scope": "Same-host CPU-observation timestamps matched within 250 ms; boundaries excluded. No clock/power settings modified."}
    (directory / "clock-analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
