#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import math
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

FIELDS: list[str] = [
    "monotonic_seconds",
    "wall_time_utc",
    "phase",
    "sample_index",
    "gpu_index",
    "gpu_uuid",
    "memory_used_mib",
    "utilization_gpu_percent",
    "power_draw_watts",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample physical NVIDIA GPU residency")
    parser.add_argument("--gpu-ids", required=True, help="Comma-separated physical GPU indices")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--ready-file", required=True)
    parser.add_argument("--stop-file", required=True)
    parser.add_argument("--interval-seconds", type=float, default=0.25)
    parser.add_argument("--baseline-samples", type=int, default=4)
    parser.add_argument("--tail-samples", type=int, default=4)
    return parser.parse_args()


def parse_optional_float(value: str) -> float | None:
    normalized = value.strip()
    if normalized in {"", "N/A", "[N/A]"}:
        return None
    parsed = float(normalized)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite nvidia-smi value: {value!r}")
    return parsed


def snapshot(gpu_ids: str) -> list[dict[str, object]]:
    command = [
        "nvidia-smi",
        f"--id={gpu_ids}",
        "--query-gpu=index,uuid,memory.used,utilization.gpu,power.draw",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    rows = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 5:
            raise ValueError(f"unexpected nvidia-smi row: {line!r}")
        rows.append(
            {
                "gpu_index": int(parts[0]),
                "gpu_uuid": parts[1],
                "memory_used_mib": float(parts[2]),
                "utilization_gpu_percent": float(parts[3]),
                "power_draw_watts": parse_optional_float(parts[4]),
            }
        )
    expected = {int(value) for value in gpu_ids.split(",")}
    observed = {int(row["gpu_index"]) for row in rows}
    if observed != expected:
        raise ValueError(f"GPU identity mismatch: expected={sorted(expected)} observed={sorted(observed)}")
    return rows


def main() -> None:
    args = parse_args()
    if args.interval_seconds <= 0:
        raise ValueError("--interval-seconds must be positive")
    if args.baseline_samples < 1 or args.tail_samples < 0:
        raise ValueError("invalid baseline/tail sample count")

    output = Path(args.output_csv)
    ready = Path(args.ready_file)
    stop = Path(args.stop_file)
    for path in (output, ready, stop):
        path.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() or ready.exists() or stop.exists():
        raise FileExistsError("monitor output, ready file, and stop file must all be fresh")

    started = time.monotonic()
    sample_index = 0
    next_sample = started
    phase = "baseline"
    tail_remaining: int | None = None

    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        while True:
            now = time.monotonic()
            if now < next_sample:
                time.sleep(next_sample - now)
            captured = time.monotonic()
            wall_time = datetime.now(UTC).isoformat()
            for row in snapshot(args.gpu_ids):
                output_row: dict[str, object] = {
                    "monotonic_seconds": captured - started,
                    "wall_time_utc": wall_time,
                    "phase": phase,
                    "sample_index": sample_index,
                    **row,
                }
                writer.writerow(output_row)
            handle.flush()
            sample_index += 1

            if phase == "baseline" and sample_index >= args.baseline_samples:
                ready.touch(exist_ok=False)
                phase = "active"
            elif phase == "active" and stop.exists():
                phase = "tail"
                tail_remaining = args.tail_samples
                if tail_remaining == 0:
                    break
            elif phase == "tail":
                assert tail_remaining is not None
                tail_remaining -= 1
                if tail_remaining <= 0:
                    break

            next_sample = captured + args.interval_seconds


if __name__ == "__main__":
    main()
