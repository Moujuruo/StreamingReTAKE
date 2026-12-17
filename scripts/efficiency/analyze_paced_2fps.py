#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

from analyze_stage_profile import (
    differing_paths,
    distribution,
    latest_video_rows,
    load_run,
    log_errors,
    normalize_record,
    sha256,
)

NUMERIC_EVENT_FIELDS = (
    "source_timestamp",
    "scheduled_seconds",
    "release_delay_seconds",
    "prepare_latency_seconds",
    "queue_wait_seconds",
    "start_backlog_seconds",
    "service_seconds",
    "end_to_end_seconds",
    "completion_lateness_seconds",
    "backlog_equivalent_frames",
    "answers",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit the source-paced Qwen3-VL-8B B72 long-video run")
    parser.add_argument("--paced-run", required=True)
    parser.add_argument("--unpaced-profile", required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--cohort-registration", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--event-csv", required=True)
    parser.add_argument("--video-csv", required=True)
    return parser.parse_args()


def load_traces(directory: Path) -> tuple[list[Path], dict[int, dict[str, Any]]]:
    paths = sorted(directory.glob("optimized_shard*_paced_trace.json"))
    videos: dict[int, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("contract") != "source_timestamp_wall_clock_v1":
            raise ValueError(f"unexpected paced trace contract: {path}")
        for video in payload.get("videos", []):
            sample_id = int(video["sample_id"])
            if sample_id in videos:
                raise ValueError(f"duplicate paced trace sample {sample_id}")
            videos[sample_id] = video
    return paths, videos


def result_video_summaries(run: dict[str, Any]) -> dict[int, dict[str, Any]]:
    summaries: dict[int, dict[str, Any]] = {}
    for payload in run["payloads"]:
        for summary in payload.get("paced_videos", []):
            sample_id = int(summary["sample_id"])
            if sample_id in summaries:
                raise ValueError(f"duplicate paced result summary for sample {sample_id}")
            summaries[sample_id] = summary
    return summaries


def event_rows(trace_videos: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for sample_id, video in sorted(trace_videos.items()):
        for event in video["events"]:
            rows.append(
                {
                    "sample_id": sample_id,
                    "frame_index": int(event["frame_index"]),
                    **{field: event[field] for field in NUMERIC_EVENT_FIELDS},
                    "deadline_missed": int(bool(event["deadline_missed"])),
                }
            )
    return rows


def video_row(video: dict[str, Any]) -> dict[str, Any]:
    summary = video["summary"]
    return {
        "sample_id": int(video["sample_id"]),
        "source_seconds": float(summary["source_span_seconds"]),
        "wall_seconds": float(summary["wall_span_seconds"]),
        "realtime_factor": float(summary["realtime_factor_wall_over_source"]),
        "frames": int(summary["frames"]),
        "answers": int(summary["answers"]),
        "deadline_misses": int(summary["deadline_misses"]),
        "deadline_miss_rate": float(summary["deadline_miss_rate"]),
        "maximum_backlog_frames": int(summary["maximum_backlog_equivalent_frames"]),
        "terminal_backlog_frames": int(summary["terminal_backlog_equivalent_frames"]),
        "longest_miss_streak": int(summary["longest_consecutive_deadline_misses"]),
        "end_to_end_p50_ms": 1000.0 * float(summary["end_to_end"]["p50_seconds"]),
        "end_to_end_p95_ms": 1000.0 * float(summary["end_to_end"]["p95_seconds"]),
        "end_to_end_p99_ms": 1000.0 * float(summary["end_to_end"]["p99_seconds"]),
        "end_to_end_maximum_ms": 1000.0 * float(summary["end_to_end"]["maximum_seconds"]),
    }


def finite_nonnegative_events(rows: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    invalid = []
    for row in rows:
        for field in NUMERIC_EVENT_FIELDS:
            value = float(row[field])
            if not math.isfinite(value) or value < 0:
                invalid.append(f"sample{row['sample_id']}.frame{row['frame_index']}.{field}")
    return not invalid, invalid


def reconstruct_summary(events: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "frames": len(events),
        "answers": sum(int(event["answers"]) for event in events),
        "deadline_misses": sum(bool(event["deadline_missed"]) for event in events),
        "maximum_backlog_equivalent_frames": max(int(event["backlog_equivalent_frames"]) for event in events),
        "terminal_backlog_equivalent_frames": int(events[-1]["backlog_equivalent_frames"]),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    paced = load_run(Path(args.paced_run))
    unpaced = load_run(Path(args.unpaced_profile))
    registration_path = Path(args.registration)
    registration = json.loads(registration_path.read_text(encoding="utf-8"))
    cohort_path = Path(args.cohort_registration)
    cohort = json.loads(cohort_path.read_text(encoding="utf-8"))
    expected_ids = {str(value) for value in cohort["cohort"]["question_ids"]}
    expected_samples = {int(value) for value in registration["cohort"]["sample_ids"]}
    paced_ids = set(paced["records"])
    unpaced_ids = set(unpaced["records"])
    trace_paths, traces = load_traces(paced["directory"])
    summaries = result_video_summaries(paced)
    events = event_rows(traces)
    videos = [video_row(video) for _, video in sorted(traces.items())]

    record_mismatches = {
        question_id: paths
        for question_id in sorted(expected_ids & paced_ids & unpaced_ids)
        if (
            paths := differing_paths(
                normalize_record(unpaced["records"][question_id]),
                normalize_record(paced["records"][question_id]),
            )
        )
    }
    terminal_by_sample = {
        int(row["sample_id"]): row for row in latest_video_rows(paced["records"].values())
    }
    trace_summary_mismatches = {
        sample_id: differing_paths(summaries[sample_id], trace["summary"])
        for sample_id, trace in traces.items()
        if sample_id in summaries and differing_paths(summaries[sample_id], trace["summary"])
    }
    reconstruction_mismatches = {}
    for sample_id, trace in traces.items():
        reconstructed = reconstruct_summary(trace["events"])
        mismatch = {
            key: {"recorded": trace["summary"].get(key), "reconstructed": value}
            for key, value in reconstructed.items()
            if trace["summary"].get(key) != value
        }
        if mismatch:
            reconstruction_mismatches[sample_id] = mismatch

    finite, invalid_event_paths = finite_nonnegative_events(events)
    chronological = all(
        [int(event["frame_index"]) for event in trace["events"]] == list(range(len(trace["events"])))
        and [float(event["source_timestamp"]) for event in trace["events"]]
        == sorted(float(event["source_timestamp"]) for event in trace["events"])
        for trace in traces.values()
    )
    trace_counts_exact = all(
        len(trace["events"]) == int(trace["summary"]["frames"])
        == int(terminal_by_sample[sample_id]["streamingretake"]["frames"])
        for sample_id, trace in traces.items()
        if sample_id in terminal_by_sample
    ) and set(traces) == set(terminal_by_sample)
    answer_counts_exact = all(
        sum(int(event["answers"]) for event in trace["events"]) == 5 for trace in traces.values()
    )
    miss_fields_exact = all(
        bool(event["deadline_missed"]) == (float(event["completion_lateness_seconds"]) > 0)
        for trace in traces.values()
        for event in trace["events"]
    )
    cache_bounds = all(
        int(row["streamingretake"]["long_kv_tokens"]) <= 4096 and int(row["streamingretake"]["partial_pivots"]) == 0
        for row in paced["records"].values()
    )
    gates = {
        "runtime_revision_clean": paced["env"].get("git_revision") == registration["source"]["runtime_revision"]
        and paced["env"].get("git_dirty") == "0",
        "four_complete_shards": len(paced["shards"]) == 4
        and (paced["directory"] / "completed_at_utc.txt").is_file(),
        "four_trace_files": len(trace_paths) == 4,
        "exact_registered_ids": paced_ids == expected_ids and expected_ids <= unpaced_ids and len(paced_ids) == 40,
        "exact_registered_videos": set(traces) == set(summaries) == expected_samples and len(traces) == 8,
        "predictions_and_non_time_records_exact": not record_mismatches,
        "result_and_trace_summaries_exact": not trace_summary_mismatches,
        "raw_trace_reconstructs_summary_counts": not reconstruction_mismatches,
        "trace_event_counts_match_terminal_frames": trace_counts_exact,
        "five_answers_assigned_per_video": answer_counts_exact,
        "chronological_frame_indices_and_timestamps": chronological,
        "deadline_flags_match_lateness": miss_fields_exact,
        "finite_nonnegative_pacing_values": finite,
        "cache_capacity_and_pivot_invariants": cache_bounds,
        "logs_error_free": not log_errors(paced["directory"]),
        "valid_predictions": paced["score"] is not None and int(paced["score"]["valid_predictions"]) == 40,
    }
    valid = all(gates.values())

    answer_events = [row for row in events if int(row["answers"]) > 0]
    nonanswer_events = [row for row in events if int(row["answers"]) == 0]
    first_events = [trace["events"][0] for trace in traces.values()]
    post_start_events = [event for trace in traces.values() for event in trace["events"][1:]]
    event_metrics = {
        field: distribution(float(row[field]) for row in events)
        for field in (
            "release_delay_seconds",
            "prepare_latency_seconds",
            "queue_wait_seconds",
            "start_backlog_seconds",
            "service_seconds",
            "end_to_end_seconds",
            "completion_lateness_seconds",
            "backlog_equivalent_frames",
        )
    }
    result = {
        "schema_version": 1,
        "status": "completed_validated" if valid else "completed_invalid",
        "scope": {
            "configuration": "promoted Qwen3-VL-8B B72 indexed-read configuration",
            "input": "actual wall-clock 2-FPS sampled stream",
            "topology": "4 H100 80GB GPUs, one independent causal stream per GPU",
            "videos": 8,
            "questions": 40,
            "frame_events": len(events),
        },
        "gates": gates,
        "violations": {
            "record_mismatch_paths": record_mismatches,
            "trace_summary_mismatch_paths": trace_summary_mismatches,
            "reconstruction_mismatches": reconstruction_mismatches,
            "invalid_event_paths": invalid_event_paths,
            "log_errors": log_errors(paced["directory"]),
        },
        "stability": {
            "keeps_up_every_video": all(
                float(row["realtime_factor"]) <= 1.0 and int(row["terminal_backlog_frames"]) == 0
                for row in videos
            ),
            "videos_with_zero_terminal_backlog": sum(
                int(row["terminal_backlog_frames"]) == 0 for row in videos
            ),
            "videos_with_realtime_factor_at_most_one": sum(float(row["realtime_factor"]) <= 1 for row in videos),
            "realtime_factor": distribution(float(row["realtime_factor"]) for row in videos),
            "maximum_backlog_frames": distribution(float(row["maximum_backlog_frames"]) for row in videos),
            "terminal_backlog_frames": distribution(float(row["terminal_backlog_frames"]) for row in videos),
            "aggregate_realtime_factor": sum(float(row["wall_seconds"]) for row in videos)
            / sum(float(row["source_seconds"]) for row in videos),
        },
        "deadlines": {
            "misses": sum(int(row["deadline_missed"]) for row in events),
            "frames": len(events),
            "miss_rate": sum(int(row["deadline_missed"]) for row in events) / len(events),
            "videos_with_any_miss": sum(int(row["deadline_misses"]) > 0 for row in videos),
            "longest_consecutive_miss_streak": max(int(row["longest_miss_streak"]) for row in videos),
        },
        "all_frame_metrics": event_metrics,
        "answer_event_end_to_end_seconds": distribution(float(row["end_to_end_seconds"]) for row in answer_events),
        "nonanswer_event_end_to_end_seconds": distribution(
            float(row["end_to_end_seconds"]) for row in nonanswer_events
        ),
        "cold_first_frame_end_to_end_seconds": distribution(
            float(row["end_to_end_seconds"]) for row in first_events
        ),
        "post_start_end_to_end_seconds": distribution(
            float(row["end_to_end_seconds"]) for row in post_start_events
        ),
        "per_video": videos,
        "artifacts": {
            "paced_run": str(paced["directory"]),
            "unpaced_profile": str(unpaced["directory"]),
            "registration": str(registration_path),
            "registration_sha256": sha256(registration_path),
            "cohort_registration": str(cohort_path),
            "config_signature_sha256": sha256(paced["directory"] / "config.signature"),
            "score_sha256": sha256(paced["directory"] / "score.json"),
            "trace_sha256": {path.name: sha256(path) for path in trace_paths},
            "event_csv": str(Path(args.event_csv)),
            "video_csv": str(Path(args.video_csv)),
        },
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_csv(Path(args.event_csv), events)
    write_csv(Path(args.video_csv), videos)
    print(json.dumps({"status": result["status"], "gates": gates, "output": str(output)}, indent=2))
    if not valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
