#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

TIME_FIELDS = {
    "wall_seconds",
    "answer_prefill_seconds",
    "answer_generation_seconds",
    "answer_cache_rerank_seconds",
    "answer_cache_query_projection_seconds",
    "answer_backend_total_seconds",
    "answer_end_to_end_seconds",
    "answer_backend_ttft_seconds",
    "answer_end_to_first_token_seconds",
    "answer_decode_tpot_seconds",
    "wall_seconds_contract",
}
FRAME_STAGES = (
    "frame_vision_encode",
    "stream_process_features",
    "stream_admission",
    "stream_visual_selection",
    "stream_probe",
    "stream_keep_score",
    "stream_memory_update",
)
ANSWER_STAGES = (
    "answer_query_projection",
    "answer_cache_selection",
    "answer_backend",
    "answer_end_to_end",
)
ERROR_PATTERN = re.compile(
    r"traceback|cuda out of memory|runtimeerror|(?:^|\s)error:",
    re.IGNORECASE | re.MULTILINE,
)
SHARD_FILE_PATTERN = re.compile(r"optimized_shard\d+of\d+\.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and summarize the synchronized Qwen3-VL-8B B72 stage profile")
    parser.add_argument("--profile-run", required=True)
    parser.add_argument("--baseline-full", required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--prefix-csv", required=True)
    parser.add_argument("--stage-csv", required=True)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_env(path: Path) -> dict[str, str]:
    return {
        key: value
        for line in path.read_text(encoding="utf-8").splitlines()
        if "=" in line
        for key, value in [line.split("=", 1)]
    }


def load_run(directory: Path) -> dict[str, Any]:
    shards = sorted(
        path
        for path in directory.glob("optimized_shard*.json")
        if SHARD_FILE_PATTERN.fullmatch(path.name)
    )
    payloads: list[dict[str, Any]] = []
    records: dict[str, dict[str, Any]] = {}
    for shard in shards:
        payload = json.loads(shard.read_text(encoding="utf-8"))
        payloads.append(payload)
        for record in payload.get("records", []):
            question_id = str(record["question_id"])
            if question_id in records:
                raise ValueError(f"duplicate question ID {question_id}: {directory}")
            records[question_id] = record
    score_path = directory / "score.json"
    return {
        "directory": directory,
        "shards": shards,
        "payloads": payloads,
        "records": records,
        "score": json.loads(score_path.read_text(encoding="utf-8")) if score_path.is_file() else None,
        "env": read_env(directory / "run.env") if (directory / "run.env").is_file() else {},
    }


def normalize_record(record: dict[str, Any]) -> dict[str, Any]:
    def normalize(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: normalize(nested)
                for key, nested in value.items()
                if key not in TIME_FIELDS and not key.startswith("efficiency_")
            }
        if isinstance(value, list):
            return [normalize(nested) for nested in value]
        return value

    return normalize(record)


def differing_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if isinstance(left, dict) and isinstance(right, dict):
        paths = []
        for key in sorted(set(left) | set(right)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in left or key not in right:
                paths.append(path)
            else:
                paths.extend(differing_paths(left[key], right[key], path))
        return paths
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            return [prefix]
        return [
            path
            for index, (left_value, right_value) in enumerate(zip(left, right))
            for path in differing_paths(left_value, right_value, f"{prefix}[{index}]")
        ]
    return [] if left == right else [prefix]


def quantile(sorted_values: list[float], probability: float) -> float:
    position = (len(sorted_values) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def distribution(values: Iterable[float]) -> dict[str, int | float]:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("cannot summarize an empty distribution")
    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "p05": quantile(ordered, 0.05),
        "median": quantile(ordered, 0.50),
        "mean": statistics.mean(ordered),
        "p95": quantile(ordered, 0.95),
        "p99": quantile(ordered, 0.99),
        "maximum": ordered[-1],
    }


def linear_fit(xs: Iterable[float], ys: Iterable[float]) -> dict[str, float | int]:
    x_values = [float(value) for value in xs]
    y_values = [float(value) for value in ys]
    if len(x_values) != len(y_values) or len(x_values) < 2:
        raise ValueError("linear fit requires equal-length inputs with at least two observations")
    x_mean = statistics.mean(x_values)
    y_mean = statistics.mean(y_values)
    denominator = sum((value - x_mean) ** 2 for value in x_values)
    if denominator == 0:
        raise ValueError("linear fit requires nonconstant x values")
    slope = sum((x_value - x_mean) * (y_value - y_mean) for x_value, y_value in zip(x_values, y_values))
    slope /= denominator
    intercept = y_mean - slope * x_mean
    residual = sum(
        (y_value - (intercept + slope * x_value)) ** 2 for x_value, y_value in zip(x_values, y_values)
    )
    total = sum((value - y_mean) ** 2 for value in y_values)
    r_squared = 1.0 if total == 0 and residual == 0 else 1.0 - residual / total if total else 0.0
    return {
        "observations": len(x_values),
        "slope": slope,
        "intercept": intercept,
        "r_squared": r_squared,
    }


def latest_video_rows(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[(str(row["track"]), int(row["sample_id"]))].append(row)
    return sorted(
        (
            max(rows, key=lambda row: (float(row["timestamp_seconds"]), int(row["question_index"])))
            for rows in grouped.values()
        ),
        key=lambda row: (str(row["track"]), int(row["sample_id"])),
    )


def log_errors(directory: Path) -> list[str]:
    return [
        path.name
        for path in sorted((directory / "logs").glob("*.log"))
        if ERROR_PATTERN.search(path.read_text(encoding="utf-8", errors="replace"))
    ]


def profiler_numbers_are_finite(records: Iterable[dict[str, Any]]) -> tuple[bool, list[str]]:
    invalid: list[str] = []
    for record in records:
        question_id = str(record["question_id"])
        for key, value in record["streamingretake"].items():
            if key.startswith("efficiency_") and isinstance(value, (int, float)):
                numeric = float(value)
                if not math.isfinite(numeric) or numeric < 0:
                    invalid.append(f"{question_id}.streamingretake.{key}")
    return not invalid, invalid


def pooled_stage(terminal_rows: list[dict[str, Any]], stage: str) -> dict[str, int | float | str]:
    counts = [int(row["streamingretake"][f"efficiency_{stage}_count"]) for row in terminal_rows]
    totals = [float(row["streamingretake"][f"efficiency_{stage}_total_seconds"]) for row in terminal_rows]
    per_video_means_ms = [1000.0 * total / count for total, count in zip(totals, counts)]
    return {
        "stage": stage,
        "samples": sum(counts),
        "videos": len(terminal_rows),
        "total_seconds": sum(totals),
        "pooled_mean_ms": 1000.0 * sum(totals) / sum(counts),
        "per_video_mean_ms_median": float(distribution(per_video_means_ms)["median"]),
        "per_video_mean_ms_p95": float(distribution(per_video_means_ms)["p95"]),
        "per_video_reported_p95_ms_median": float(
            distribution(1000.0 * float(row["streamingretake"][f"efficiency_{stage}_p95_seconds"]) for row in terminal_rows)[
                "median"
            ]
        ),
        "per_video_reported_maximum_ms": float(
            max(1000.0 * float(row["streamingretake"][f"efficiency_{stage}_maximum_seconds"]) for row in terminal_rows)
        ),
    }


def unprofiled_throughput(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    terminal = latest_video_rows(records)
    source_seconds = [float(row["streamingretake"]["context_end"]) for row in terminal]
    wall_seconds = [float(row["streamingretake"]["wall_seconds"]) for row in terminal]
    frames = [int(row["streamingretake"]["frames"]) for row in terminal]
    return {
        "contract": "terminal record per video from unprofiled full run; two independent workers per H100",
        "videos": len(terminal),
        "sampled_frames_per_second": distribution(frame_count / wall for frame_count, wall in zip(frames, wall_seconds)),
        "realtime_factor_wall_over_source": distribution(wall / source for wall, source in zip(wall_seconds, source_seconds)),
        "source_seconds_per_wall_second": distribution(source / wall for source, wall in zip(source_seconds, wall_seconds)),
        "endpoint_source_deadline_misses": sum(wall > source for wall, source in zip(wall_seconds, source_seconds)),
        "aggregate_sampled_frames_per_second": sum(frames) / sum(wall_seconds),
        "aggregate_source_seconds_per_wall_second": sum(source_seconds) / sum(wall_seconds),
    }


def prefix_row(record: dict[str, Any]) -> dict[str, Any]:
    telemetry = record["streamingretake"]
    row: dict[str, Any] = {
        "question_id": record["question_id"],
        "sample_id": int(record["sample_id"]),
        "question_index": int(record["question_index"]),
        "source_seconds": float(record["timestamp_seconds"]),
        "frames": int(telemetry["frames"]),
        "profiled_wall_seconds": float(telemetry["wall_seconds"]),
        "total_cache_tokens": int(telemetry["total_cache_tokens"]),
        "long_kv_tokens": int(telemetry["long_kv_tokens"]),
        "answer_cache_tokens": int(telemetry["answer_cache_total_tokens"]),
        "answer_candidate_visual_tokens": int(telemetry["answer_cache_candidate_visual_tokens"]),
        "vision_total_seconds": float(telemetry["efficiency_frame_vision_encode_total_seconds"]),
        "stream_total_seconds": float(telemetry["efficiency_stream_process_features_total_seconds"]),
        "vision_mean_ms_per_frame": 1000.0 * float(telemetry["efficiency_frame_vision_encode_mean_seconds"]),
        "stream_mean_ms_per_frame": 1000.0 * float(telemetry["efficiency_stream_process_features_mean_seconds"]),
        "probe_mean_ms_per_frame": 1000.0 * float(telemetry["efficiency_stream_probe_mean_seconds"]),
        "query_projection_ms": 1000.0 * float(telemetry["efficiency_answer_query_projection_last_seconds"]),
        "cache_selection_ms": 1000.0 * float(telemetry["efficiency_answer_cache_selection_last_seconds"]),
        "backend_ms": 1000.0 * float(telemetry["answer_backend_total_seconds"]),
        "backend_ttft_ms": 1000.0 * float(telemetry["answer_backend_ttft_seconds"]),
        "end_to_first_token_ms": 1000.0 * float(telemetry["answer_end_to_first_token_seconds"]),
        "answer_end_to_end_ms": 1000.0 * float(telemetry["answer_end_to_end_seconds"]),
        "cuda_baseline_allocated_mib": float(telemetry["efficiency_cuda_baseline_allocated_mib"]),
        "cuda_peak_allocated_mib": float(telemetry["efficiency_cuda_peak_allocated_mib"]),
        "cuda_incremental_peak_allocated_mib": float(telemetry["efficiency_cuda_incremental_peak_allocated_mib"]),
        "cuda_peak_reserved_mib": float(telemetry["efficiency_cuda_peak_reserved_mib"]),
    }
    row["indexed_read_ms"] = float(row["query_projection_ms"]) + float(row["cache_selection_ms"])
    row["indexed_read_fraction_of_ttft"] = float(row["indexed_read_ms"]) / float(row["end_to_first_token_ms"])
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write an empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    profile_run = load_run(Path(args.profile_run))
    baseline_full = load_run(Path(args.baseline_full))
    registration_path = Path(args.registration)
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    expected_ids = [str(value) for value in registration["cohort"]["question_ids"]]
    expected_set = set(expected_ids)
    actual_set = set(profile_run["records"])
    baseline_set = set(baseline_full["records"])
    common_ids = sorted(expected_set & actual_set & baseline_set)

    mismatch_paths: dict[str, list[str]] = {}
    for question_id in common_ids:
        baseline_record = normalize_record(baseline_full["records"][question_id])
        profile_record = normalize_record(profile_run["records"][question_id])
        paths = differing_paths(baseline_record, profile_record)
        if paths:
            mismatch_paths[question_id] = paths

    records = [profile_run["records"][question_id] for question_id in sorted(actual_set)]
    terminal = latest_video_rows(records) if records else []
    finite, invalid_profiler_paths = profiler_numbers_are_finite(records)
    frame_count_exact = all(
        int(row["streamingretake"][f"efficiency_{stage}_count"]) == int(row["streamingretake"]["frames"])
        for row in records
        for stage in FRAME_STAGES
    )
    answer_count_exact = all(
        int(row["streamingretake"][f"efficiency_{stage}_count"]) == 1
        for row in records
        for stage in ANSWER_STAGES
    )
    direct_stage_exact = all(
        math.isclose(
            float(row["streamingretake"]["answer_end_to_end_seconds"]),
            float(row["streamingretake"]["efficiency_answer_end_to_end_last_seconds"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and math.isclose(
            float(row["streamingretake"]["answer_backend_total_seconds"]),
            float(row["streamingretake"]["efficiency_answer_backend_last_seconds"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        for row in records
    )
    prepare_lookahead_bounded = all(
        int(row["streamingretake"]["frames"])
        <= int(row["streamingretake"]["efficiency_frame_prepare_count"])
        <= int(row["streamingretake"]["frames"]) + int(registration["fixed_runtime"]["prefetch_frames"]) + 1
        for row in records
    )
    maximum_prepare_lookahead = max(
        int(row["streamingretake"]["efficiency_frame_prepare_count"]) - int(row["streamingretake"]["frames"])
        for row in records
    )
    payload_contract_exact = bool(profile_run["payloads"]) and all(
        payload.get("efficiency_profile") == "synchronized_wall_v1" for payload in profile_run["payloads"]
    )
    source_exact = (
        profile_run["env"].get("git_revision") == registration["source"]["runtime_revision"]
        and profile_run["env"].get("git_dirty") == "0"
    )
    cache_bounds_exact = all(
        int(row["streamingretake"]["long_kv_tokens"]) <= int(registration["fixed_runtime"]["kv_capacity"])
        and int(row["streamingretake"]["answer_cache_total_tokens"])
        <= int(registration["fixed_runtime"]["kv_capacity"])
        for row in records
    )

    gates = {
        "registered_source_revision_clean": source_exact,
        "four_complete_shards": len(profile_run["shards"]) == 4
        and (profile_run["directory"] / "completed_at_utc.txt").is_file(),
        "forty_unique_registered_ids": len(expected_ids) == len(expected_set) == 40 and actual_set == expected_set,
        "baseline_contains_every_registered_id": expected_set <= baseline_set,
        "predictions_and_non_time_records_exact": not mismatch_paths,
        "logs_error_free": not log_errors(profile_run["directory"]),
        "profile_contract_exact": payload_contract_exact,
        "profile_numbers_finite_nonnegative": finite,
        "causal_frame_stage_counts_exact": frame_count_exact,
        "asynchronous_prepare_queue_plus_inflight_bounded": prepare_lookahead_bounded,
        "one_answer_stage_sample_per_query": answer_count_exact,
        "direct_answer_fields_match_stage_samples": direct_stage_exact,
        "long_and_answer_cache_capacity_respected": cache_bounds_exact,
        "partial_pivots_zero": all(int(row["streamingretake"]["partial_pivots"]) == 0 for row in records),
    }
    valid = all(gates.values())

    prefix_rows = [prefix_row(row) for row in sorted(records, key=lambda item: (item["sample_id"], item["question_index"]))]
    stage_rows = [pooled_stage(terminal, stage) for stage in FRAME_STAGES] if terminal else []
    answer_fields = (
        "query_projection_ms",
        "cache_selection_ms",
        "indexed_read_ms",
        "backend_ms",
        "backend_ttft_ms",
        "end_to_first_token_ms",
        "answer_end_to_end_ms",
    )
    answer_summary = {
        field: distribution(float(row[field]) for row in prefix_rows) for field in answer_fields
    } if prefix_rows else {}
    regressions = {
        "vision_total_seconds_vs_frames": linear_fit(
            (row["frames"] for row in prefix_rows),
            (row["vision_total_seconds"] for row in prefix_rows),
        ),
        "stream_total_seconds_vs_frames": linear_fit(
            (row["frames"] for row in prefix_rows),
            (row["stream_total_seconds"] for row in prefix_rows),
        ),
        "query_projection_ms_vs_candidate_visual_tokens": linear_fit(
            (row["answer_candidate_visual_tokens"] for row in prefix_rows),
            (row["query_projection_ms"] for row in prefix_rows),
        ),
        "backend_ttft_ms_vs_answer_cache_tokens": linear_fit(
            (row["answer_cache_tokens"] for row in prefix_rows),
            (row["backend_ttft_ms"] for row in prefix_rows),
        ),
        "end_to_first_token_ms_vs_answer_cache_tokens": linear_fit(
            (row["answer_cache_tokens"] for row in prefix_rows),
            (row["end_to_first_token_ms"] for row in prefix_rows),
        ),
    } if prefix_rows else {}
    cuda_allocator = {
        field: distribution(float(row[field]) for row in prefix_rows)
        for field in (
            "cuda_baseline_allocated_mib",
            "cuda_peak_allocated_mib",
            "cuda_incremental_peak_allocated_mib",
            "cuda_peak_reserved_mib",
        )
    } if prefix_rows else {}

    result = {
        "schema_version": 1,
        "status": "completed_validated" if valid else "completed_invalid",
        "measurement_scope": {
            "model_configuration": "promoted Qwen3-VL-8B B72 event-refresh with indexed question-time reading",
            "profile_topology": "4 H100 80GB GPUs, one independent worker per GPU, synchronized stage boundaries",
            "throughput_topology": "4 H100 80GB GPUs, two independent workers per GPU, unprofiled full run",
            "cohort": "label-blind longest terminal video in each of eight modulo-8 shards; all 40 query prefixes",
            "stage_accounting": "parent stages contain child stages and are not summed across hierarchy levels",
            "prepare_lookahead": (
                "prefetch capacity bounds the completed queue; one additional frame may be in the producer transform"
            ),
        },
        "gates": gates,
        "violations": {
            "missing_profile_ids": sorted(expected_set - actual_set),
            "extra_profile_ids": sorted(actual_set - expected_set),
            "missing_baseline_ids": sorted(expected_set - baseline_set),
            "non_time_mismatch_paths": mismatch_paths,
            "invalid_profiler_paths": invalid_profiler_paths,
            "log_errors": log_errors(profile_run["directory"]),
        },
        "unprofiled_full_throughput": unprofiled_throughput(baseline_full["records"].values()),
        "profiled_frame_stage_breakdown": stage_rows,
        "profiled_answer_latency_ms": answer_summary,
        "profiled_indexed_read_fraction_of_ttft": distribution(
            float(row["indexed_read_fraction_of_ttft"]) for row in prefix_rows
        ) if prefix_rows else {},
        "prefix_scaling_descriptive_linear_fits": regressions,
        "cuda_allocator_mib": cuda_allocator,
        "cache_bounds": {
            "maximum_long_kv_tokens": max(int(row["streamingretake"]["long_kv_tokens"]) for row in records),
            "maximum_answer_cache_tokens": max(
                int(row["streamingretake"]["answer_cache_total_tokens"]) for row in records
            ),
            "maximum_total_tokens_including_recent": max(
                int(row["streamingretake"]["total_cache_tokens"]) for row in records
            ),
            "maximum_asynchronous_prepare_lookahead_frames": maximum_prepare_lookahead,
        } if records else {},
        "artifacts": {
            "profile_run": str(profile_run["directory"]),
            "baseline_full": str(baseline_full["directory"]),
            "registration": str(registration_path),
            "registration_sha256": sha256(registration_path),
            "profile_config_signature_sha256": sha256(profile_run["directory"] / "config.signature"),
            "profile_score_sha256": sha256(profile_run["directory"] / "score.json"),
            "prefix_csv": str(Path(args.prefix_csv)),
            "stage_csv": str(Path(args.stage_csv)),
        },
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(Path(args.prefix_csv), prefix_rows)
    write_csv(Path(args.stage_csv), stage_rows)
    print(json.dumps({"status": result["status"], "gates": gates, "output": str(output_json)}, indent=2))
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
