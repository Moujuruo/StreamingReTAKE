from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


GROUPS = {
    "backward": {"EPM", "ASI", "HLD"},
    "realtime": {"STU", "OJR", "ATR", "ACR", "OCR", "FPD"},
    "forward": {"REC", "SSR", "CRR"},
}


def score_results(results: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    per_task: dict[str, list[int]] = defaultdict(list)
    for group in ("backward", "realtime"):
        for record in results.get(group, []):
            response = record.get("response")
            correct = int(response is not None and record["ground_truth"] in str(response))
            per_task[record["task"]].append(correct)
    for record in results.get("forward", []):
        task = record["task"]
        for test in record["test_info"]:
            response = str(test.get("response", ""))
            if task == "REC":
                digits = "".join(re.findall(r"\d+", response))
                correct = int(digits == str(test["count"]))
            else:
                expected = "Yes" if int(test["type"]) else "No"
                correct = int(response == expected[0] or expected.lower() in response.lower())
            per_task[task].append(correct)

    task_scores = {
        task: {"correct": sum(values), "count": len(values), "accuracy": sum(values) / len(values)}
        for task, values in sorted(per_task.items())
        if values
    }
    group_scores = {}
    for group, tasks in GROUPS.items():
        available = [task_scores[task]["accuracy"] for task in sorted(tasks) if task in task_scores]
        if available:
            group_scores[group] = sum(available) / len(available)
    total = sum(group_scores.values()) / len(group_scores) if group_scores else 0.0
    return {"tasks": task_scores, "groups": group_scores, "total": total}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Score StreamingReTAKE's OVO-compatible JSON output")
    parser.add_argument("result", nargs="+", help="one or more shard result JSON files")
    args = parser.parse_args(argv)
    results: dict[str, list[dict[str, Any]]] = {"backward": [], "realtime": [], "forward": []}
    for result_path in args.result:
        shard = json.loads(Path(result_path).read_text(encoding="utf-8"))
        for group in results:
            results[group].extend(shard.get(group, []))
    scores = score_results(results)
    for task, score in scores["tasks"].items():
        print(f"{task}: {score['accuracy'] * 100:.2f} ({score['correct']}/{score['count']})")
    for group, score in scores["groups"].items():
        print(f"{group} macro average: {score * 100:.2f}")
    print(f"available-group macro average: {scores['total'] * 100:.2f}")


if __name__ == "__main__":
    main()
