from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from .streamingbench import (
    DEFAULT_STREAMINGBENCH,
    DEFAULT_TRACKS,
    LOCAL_CSV_VARIANT,
    REALTIME_MANIFEST_VARIANT,
    TRACK_SPECS,
    file_sha256,
    load_evaluation_questions,
)


def load_records(
    paths: Iterable[str | Path],
    *,
    expected_benchmark_variant: str | None = None,
    expected_manifest_sha256: str | None = None,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    observed_contract: tuple[str, str | None] | None = None
    for path_value in paths:
        path = Path(path_value)
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("benchmark") != "StreamingBench":
            raise ValueError(f"not a StreamingBench result: {path}")
        variant = str(result.get("benchmark_variant", LOCAL_CSV_VARIANT))
        manifest_sha256 = result.get("benchmark_manifest_sha256")
        if manifest_sha256 is not None:
            manifest_sha256 = str(manifest_sha256)
        contract = (variant, manifest_sha256)
        if observed_contract is None:
            observed_contract = contract
        elif contract != observed_contract:
            raise ValueError(
                "mixed StreamingBench benchmark contracts: "
                f"first={observed_contract!r}, {path}={contract!r}"
            )
        if expected_benchmark_variant is not None and variant != expected_benchmark_variant:
            raise ValueError(
                f"StreamingBench result {path} has benchmark_variant={variant!r}, "
                f"expected {expected_benchmark_variant!r}"
            )
        if expected_manifest_sha256 is not None and manifest_sha256 != expected_manifest_sha256:
            raise ValueError(
                f"StreamingBench result {path} has benchmark_manifest_sha256={manifest_sha256!r}, "
                f"expected {expected_manifest_sha256!r}"
            )
        for record in result.get("records", []):
            question_id = str(record["question_id"])
            if question_id in seen:
                raise ValueError(f"duplicate StreamingBench question ID: {question_id}")
            seen.add(question_id)
            records.append(record)
    return records


def score_records(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(records)
    by_task: dict[str, list[bool]] = defaultdict(list)
    by_track: dict[str, list[bool]] = defaultdict(list)
    valid_predictions = 0
    for row in rows:
        prediction = str(row.get("prediction", ""))
        correct = prediction == str(row["answer"])
        valid_predictions += int(prediction in {"A", "B", "C", "D"})
        by_task[str(row["task_type"])].append(correct)
        by_track[str(row["track"])].append(correct)

    def summarize(values: list[bool]) -> dict[str, int | float]:
        correct = sum(values)
        return {"correct": correct, "count": len(values), "accuracy": correct / len(values) if values else 0.0}

    tasks = {name: summarize(values) for name, values in sorted(by_task.items())}
    tracks = {name: summarize(values) for name, values in sorted(by_track.items())}
    total_correct = sum(bool(row.get("prediction") == row.get("answer")) for row in rows)
    return {
        "questions": len(rows),
        "correct": total_correct,
        "valid_predictions": valid_predictions,
        "micro_accuracy": total_correct / len(rows) if rows else 0.0,
        "task_macro_accuracy": (
            sum(float(value["accuracy"]) for value in tasks.values()) / len(tasks) if tasks else 0.0
        ),
        "track_macro_accuracy": (
            sum(float(value["accuracy"]) for value in tracks.values()) / len(tracks) if tracks else 0.0
        ),
        "tasks": tasks,
        "tracks": tracks,
    }


def render_score(score: dict[str, Any]) -> str:
    lines: list[str] = []
    for name, value in score["tracks"].items():
        lines.append(
            f"track {name}: {100 * float(value['accuracy']):.2f} ({int(value['correct'])}/{int(value['count'])})"
        )
    for name, value in score["tasks"].items():
        lines.append(
            f"task {name}: {100 * float(value['accuracy']):.2f} ({int(value['correct'])}/{int(value['count'])})"
        )
    lines.extend(
        [
            (
                f"overall micro accuracy: {100 * float(score['micro_accuracy']):.2f} "
                f"({score['correct']}/{score['questions']})"
            ),
            f"task macro accuracy: {100 * float(score['task_macro_accuracy']):.2f}",
            f"track macro accuracy: {100 * float(score['track_macro_accuracy']):.2f}",
            f"valid option predictions: {score['valid_predictions']}/{score['questions']}",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score native or StreamingReTAKE Qwen3-VL StreamingBench result shards")
    parser.add_argument("result", nargs="+", help="one or more StreamingBench shard JSON files")
    parser.add_argument("--json-output", help="optional structured score output")
    parser.add_argument("--streamingbench-root", default=DEFAULT_STREAMINGBENCH)
    parser.add_argument("--manifest")
    parser.add_argument("--tracks", nargs="+", choices=tuple(TRACK_SPECS), default=list(DEFAULT_TRACKS))
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args(argv)
    if args.manifest and args.tracks != ["real"]:
        parser.error("--manifest requires exactly --tracks real")
    expected_variant = REALTIME_MANIFEST_VARIANT if args.manifest else None
    expected_manifest_sha256 = file_sha256(args.manifest) if args.manifest else None
    records = load_records(
        args.result,
        expected_benchmark_variant=expected_variant,
        expected_manifest_sha256=expected_manifest_sha256,
    )
    if args.require_complete:
        expected_ids = {
            row.question_id
            for row in load_evaluation_questions(
                args.streamingbench_root,
                args.tracks,
                args.manifest,
            )
        }
        actual_ids = {str(row["question_id"]) for row in records}
        if actual_ids != expected_ids:
            missing = sorted(expected_ids - actual_ids)
            extra = sorted(actual_ids - expected_ids)
            raise SystemExit(
                f"incomplete StreamingBench result: expected={len(expected_ids)} actual={len(actual_ids)} "
                f"missing={missing[:10]} extra={extra[:10]}"
            )
    score = score_records(records)
    print(render_score(score))
    if args.json_output:
        Path(args.json_output).write_text(json.dumps(score, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
