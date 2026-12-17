#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamingretake.behavioral_read import cross_fitted_selections
from streamingretake.behavioral_read_budget import FRAME_BUDGETS, _video_metrics, uniform_temporal_frames
from streamingretake.lifecycle_analysis import canonical_sha256, load_manifest, sha256_file
from streamingretake.progressive_information import _atomic_write_json, _record_stem, flattened_prompts, load_prompt_registry

MODEL_LABELS = ("qwen3vl4b", "qwen3vl8b")
MODEL_DISPLAY = {"qwen3vl4b": "Qwen3-VL-4B", "qwen3vl8b": "Qwen3-VL-8B"}
METHODS = (
    "matched_excess_nll",
    "pooled_need_oracle_excess_nll",
    "other_need_excess_nll",
    "uniform_temporal_excess_nll",
)
METHOD_DISPLAY = {
    "matched_excess_nll": "Need-matched",
    "pooled_need_oracle_excess_nll": "Pooled-need oracle",
    "other_need_excess_nll": "Other need",
    "uniform_temporal_excess_nll": "Uniform temporal",
}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260904


def metric_seed(name: str) -> int:
    digest = hashlib.sha256(f"{BOOTSTRAP_SEED}\0{name}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def stratified_bootstrap(
    values: np.ndarray[Any, np.dtype[np.float64]],
    sources: list[str],
    *,
    seed: int,
) -> tuple[float, tuple[float, float]]:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(sources),) or not np.isfinite(values).all():
        raise ValueError("bootstrap values do not align with finite video observations")
    source_array = np.asarray(sources)
    strata = [np.flatnonzero(source_array == source) for source in sorted(set(sources))]
    if not strata or any(indices.size == 0 for indices in strata):
        raise ValueError("bootstrap source strata are empty")
    generator = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    for draw_index in range(BOOTSTRAP_RESAMPLES):
        sampled = [indices[generator.integers(0, indices.size, size=indices.size)] for indices in strata]
        draws[draw_index] = values[np.concatenate(sampled)].mean()
    low, high = np.quantile(draws, (0.025, 0.975))
    return float(values.mean()), (float(low), float(high))


def summarize_metric(values: list[float], sources: list[str], name: str) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64)
    mean, interval = stratified_bootstrap(array, sources, seed=metric_seed(name))
    source_array = np.asarray(sources)
    return {
        "mean": mean,
        "bootstrap_95_ci": list(interval),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "source_means": {
            source: float(array[source_array == source].mean()) for source in sorted(set(sources))
        },
        "videos": int(array.size),
    }


def _selection_hashes(influence: np.ndarray[Any, Any], prompts: list[dict[str, str]]) -> dict[str, str]:
    output = {}
    for budget in FRAME_BUDGETS:
        payload = []
        for selection in cross_fitted_selections(influence, prompts, budget):
            payload.append(
                {
                    "held_out_prompt_id": selection.held_out_prompt_id,
                    "matched_frames": list(selection.matched_frames),
                    "pooled_need_oracle_frames": list(selection.query_blind_frames),
                    "other_need_frames": {
                        key: list(frames) for key, frames in selection.mismatched_frames.items()
                    },
                }
            )
        output[str(budget)] = canonical_sha256(payload)
    return output


def _assert_array_equal(actual: np.ndarray[Any, Any], expected: np.ndarray[Any, Any], label: str) -> None:
    if not np.array_equal(actual, expected, equal_nan=True):
        raise ValueError(f"{label} differs from its frozen value")


def validate_model(
    model_dir: Path,
    base_model_dir: Path,
    label: str,
    manifest: dict[str, Any],
    prompts: list[dict[str, str]],
    *,
    expected_revision: str,
    expected_base_revision: str,
) -> list[dict[str, Any]]:
    if not (model_dir / "completed_at_utc.txt").is_file():
        raise ValueError(f"{label} budget sweep lacks a completion marker")
    config = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    signature = (model_dir / "config.signature").read_text(encoding="ascii").strip()
    base_config = json.loads((base_model_dir / "run.json").read_text(encoding="utf-8"))
    base_signature = (base_model_dir / "config.signature").read_text(encoding="ascii").strip()
    if canonical_sha256(config) != signature or canonical_sha256(base_config) != base_signature:
        raise ValueError(f"{label} run or base signature is invalid")
    required = {
        "source_revision": expected_revision,
        "source_dirty": False,
        "base_source_revision": expected_base_revision,
        "base_config_signature": base_signature,
        "manifest_identity_sha256": manifest["identity_sha256"],
        "frame_budgets": list(FRAME_BUDGETS),
        "model_evaluated_budgets": [3, 6, 18, 36],
        "reused_base_budget": 9,
        "full_history_budget": 90,
        "full_history_loss": "exact_zero_by_definition_from_saved_full_nll",
        "uniform_temporal_baseline": "center_frame_of_each_equal_width_temporal_bin",
        "uniform_evaluated_budgets": [3, 6, 9, 18, 36],
        "uses_streamingretake_query_attention_scorer": False,
        "uses_streamingretake_admission_or_eviction": False,
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
        "engineering_keys": [],
        "engineering_limit": 0,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"{label} changed registered setting {key}: {config.get(key)!r}")
    if base_config.get("source_revision") != expected_base_revision or base_config.get("frame_budget") != 9:
        raise ValueError(f"{label} base run differs from the completed B=9 study")

    expected_stems = {_record_stem(video["key"]): video for video in manifest["videos"]}
    actual_stems = {path.stem for path in (model_dir / "records").glob("*.json")}
    if actual_stems != set(expected_stems):
        raise ValueError(f"{label} budget-sweep record IDs differ from the manifest")
    categories = list(dict.fromkeys(prompt["category"] for prompt in prompts))
    category_column = {key: index for index, key in enumerate(categories)}
    rows = []
    for stem, video in expected_stems.items():
        metadata_path = model_dir / "records" / f"{stem}.json"
        arrays_path = model_dir / "records" / f"{stem}.npz"
        base_metadata_path = base_model_dir / "records" / f"{stem}.json"
        base_arrays_path = base_model_dir / "records" / f"{stem}.npz"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        base_metadata = json.loads(base_metadata_path.read_text(encoding="utf-8"))
        if (
            metadata.get("status") != "completed"
            or metadata.get("config_signature") != signature
            or metadata.get("arrays_sha256") != sha256_file(arrays_path)
        ):
            raise ValueError(f"{label}:{video['key']} budget record is incomplete or changed")
        if (
            base_metadata.get("status") != "completed"
            or base_metadata.get("config_signature") != base_signature
            or base_metadata.get("arrays_sha256") != sha256_file(base_arrays_path)
            or metadata.get("base_record", {}).get("arrays_sha256") != base_metadata["arrays_sha256"]
        ):
            raise ValueError(f"{label}:{video['key']} base record is incomplete or changed")
        if metadata.get("video", {}).get("key") != video["key"]:
            raise ValueError(f"{label}:{stem} video identity differs")
        checks = metadata.get("mechanical_checks", {})
        if checks.get("uses_query_attention_scorer") is not False:
            raise ValueError(f"{label}:{video['key']} used the forbidden query-attention scorer")
        if checks.get("visual_mask_preserves_all_control_tokens") is not True:
            raise ValueError(f"{label}:{video['key']} did not preserve controls")
        if float(checks.get("max_base_full_nll_replay_delta", math.inf)) > 1e-4:
            raise ValueError(f"{label}:{video['key']} failed the full-NLL replay gate")
        if metadata.get("frames") != 90 or metadata.get("control_tokens") != 180:
            raise ValueError(f"{label}:{video['key']} frame/control layout differs")
        for budget in FRAME_BUDGETS:
            expected_uniform = list(uniform_temporal_frames(90, budget))
            if metadata["uniform_temporal_frames"][str(budget)] != expected_uniform:
                raise ValueError(f"{label}:{video['key']} uniform frames differ at B={budget}")

        with np.load(arrays_path, allow_pickle=False) as saved:
            arrays = {key: np.asarray(saved[key]).copy() for key in saved.files}
        with np.load(base_arrays_path, allow_pickle=False) as saved:
            base = {key: np.asarray(saved[key]).copy() for key in saved.files}
        expected_shapes = {
            "frame_budgets": (6,),
            "replayed_full_nll": (18,),
            "matched_nll": (6, 18),
            "pooled_need_oracle_nll": (6, 18),
            "other_need_nll": (6, 18, 6),
            "uniform_temporal_nll": (6, 18),
        }
        for key, shape in expected_shapes.items():
            if arrays.get(key) is None or arrays[key].shape != shape:
                raise ValueError(f"{label}:{video['key']} array {key} has the wrong shape")
        if not np.array_equal(arrays["frame_budgets"], np.asarray(FRAME_BUDGETS)):
            raise ValueError(f"{label}:{video['key']} budget array differs")
        for key in ("replayed_full_nll", "matched_nll", "pooled_need_oracle_nll", "uniform_temporal_nll"):
            if not np.isfinite(arrays[key]).all():
                raise ValueError(f"{label}:{video['key']} array {key} is incomplete")
        for prompt_index, prompt in enumerate(prompts):
            for budget_index in range(len(FRAME_BUDGETS)):
                finite = set(np.flatnonzero(np.isfinite(arrays["other_need_nll"][budget_index, prompt_index])).tolist())
                if finite != set(range(6)) - {category_column[prompt["category"]]}:
                    raise ValueError(f"{label}:{video['key']} other-need coverage differs")

        index9 = FRAME_BUDGETS.index(9)
        index90 = FRAME_BUDGETS.index(90)
        _assert_array_equal(arrays["matched_nll"][index9], base["matched_nll"], "B=9 matched")
        _assert_array_equal(
            arrays["pooled_need_oracle_nll"][index9],
            base["query_blind_nll"],
            "B=9 pooled oracle",
        )
        _assert_array_equal(arrays["other_need_nll"][index9], base["mismatched_nll"], "B=9 other need")
        for key in ("matched_nll", "pooled_need_oracle_nll", "uniform_temporal_nll"):
            _assert_array_equal(arrays[key][index90], base["full_nll"], f"B=90 {key}")
        expected_other90 = np.full((18, 6), np.nan, dtype=np.float64)
        for prompt_index, prompt in enumerate(prompts):
            for key, column in category_column.items():
                if key != prompt["category"]:
                    expected_other90[prompt_index, column] = base["full_nll"][prompt_index]
        _assert_array_equal(arrays["other_need_nll"][index90], expected_other90, "B=90 other need")
        selection_hashes = _selection_hashes(base["influence"], prompts)
        if metadata.get("selection_sha256_by_budget") != selection_hashes:
            raise ValueError(f"{label}:{video['key']} selection hashes differ")
        recomputed = _video_metrics(arrays, base["full_nll"])
        for budget in FRAME_BUDGETS:
            for metric, value in recomputed[str(budget)].items():
                if not math.isclose(value, metadata["metrics"][str(budget)][metric], abs_tol=1e-10):
                    raise ValueError(f"{label}:{video['key']} metric differs at B={budget}:{metric}")
        rows.append(
            {
                "key": video["key"],
                "source": video["source"],
                "metrics": recomputed,
                "reference_truncation_fraction": float((base["reference_lengths"] == 16).mean()),
                "max_full_nll_replay_delta": float(
                    np.max(np.abs(arrays["replayed_full_nll"] - base["full_nll"]))
                ),
            }
        )
    return rows


def aggregate(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    sources = [row["source"] for row in rows]
    by_budget = {}
    for budget in FRAME_BUDGETS:
        metrics = {}
        for metric in (*METHODS, "pooled_minus_matched", "other_minus_matched"):
            metrics[metric] = summarize_metric(
                [float(row["metrics"][str(budget)][metric]) for row in rows],
                sources,
                f"{label}:B{budget}:{metric}",
            )
        by_budget[str(budget)] = metrics
    adjacent = {}
    for lower, upper in pairwise(FRAME_BUDGETS):
        pair = f"{lower}_to_{upper}"
        adjacent[pair] = {}
        for method in METHODS:
            values = [
                float(row["metrics"][str(lower)][method] - row["metrics"][str(upper)][method])
                for row in rows
            ]
            adjacent[pair][method] = summarize_metric(values, sources, f"{label}:{pair}:{method}")
    return {
        "by_budget": by_budget,
        "adjacent_budget_loss_reduction": adjacent,
        "reference_truncation_fraction": summarize_metric(
            [float(row["reference_truncation_fraction"]) for row in rows],
            sources,
            f"{label}:reference_truncation_fraction",
        ),
        "max_full_nll_replay_delta": max(float(row["max_full_nll_replay_delta"]) for row in rows),
    }


def plot_result(aggregates: dict[str, Any], output_png: Path, output_pdf: Path) -> None:
    colors = {
        "matched_excess_nll": "#2374AB",
        "pooled_need_oracle_excess_nll": "#2A9D55",
        "other_need_excess_nll": "#D1493F",
        "uniform_temporal_excess_nll": "#6C6577",
    }
    markers = {
        "matched_excess_nll": "o",
        "pooled_need_oracle_excess_nll": "s",
        "other_need_excess_nll": "^",
        "uniform_temporal_excess_nll": "D",
    }
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), sharey=True, constrained_layout=True)
    budgets = np.asarray(FRAME_BUDGETS, dtype=np.float64)
    for axis, label in zip(axes, MODEL_LABELS):
        for method in METHODS:
            summaries = [aggregates[label]["by_budget"][str(budget)][method] for budget in FRAME_BUDGETS]
            means = np.asarray([summary["mean"] for summary in summaries])
            lows = np.asarray([summary["bootstrap_95_ci"][0] for summary in summaries])
            highs = np.asarray([summary["bootstrap_95_ci"][1] for summary in summaries])
            axis.plot(
                budgets,
                means,
                color=colors[method],
                marker=markers[method],
                linewidth=1.8,
                markersize=4.5,
                label=METHOD_DISPLAY[method],
            )
            axis.fill_between(budgets, lows, highs, color=colors[method], alpha=0.12, linewidth=0)
        axis.axhline(0, color="#555555", linewidth=1, linestyle="--")
        axis.axvline(9, color="#777777", linewidth=1, linestyle=":")
        axis.set_xscale("log", base=2)
        axis.set_xticks(budgets, tuple(str(value) for value in FRAME_BUDGETS))
        axis.get_xaxis().set_major_formatter(ScalarFormatter())
        axis.set_title(MODEL_DISPLAY[label])
        axis.set_xlabel("Exposed frame groups (of 90)")
        axis.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Excess NLL to full-history 16-token prefix")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    figure.suptitle("Behavioral fidelity versus exposed history")
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=260, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and analyze behavioral fidelity budget sweeps")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--base-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-registry", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-base-revision", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    registry = load_prompt_registry(Path(args.prompt_registry))
    prompts = flattened_prompts(registry)
    input_root = Path(args.input_root)
    base_root = Path(args.base_root)
    rows = {
        label: validate_model(
            input_root / label,
            base_root / label,
            label,
            manifest,
            prompts,
            expected_revision=args.expected_revision,
            expected_base_revision=args.expected_base_revision,
        )
        for label in MODEL_LABELS
    }
    aggregates = {label: aggregate(rows[label], label) for label in MODEL_LABELS}
    output = Path(args.output)
    figure_dir = output / "figures"
    plot_result(
        aggregates,
        figure_dir / "behavioral_fidelity_budget.png",
        figure_dir / "behavioral_fidelity_budget.pdf",
    )
    result = {
        "schema_version": 1,
        "status": "completed_validated",
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "runtime_revision": args.expected_revision,
            "base_runtime_revision": args.expected_base_revision,
            "manifest_identity_sha256": manifest["identity_sha256"],
            "prompt_registry_sha256": sha256_file(Path(args.prompt_registry)),
        },
        "scope": {
            "models": list(MODEL_LABELS),
            "videos_per_model": len(manifest["videos"]),
            "videos_per_source": {
                source: sum(video["source"] == source for video in manifest["videos"])
                for source in sorted({video["source"] for video in manifest["videos"]})
            },
            "frame_budgets": list(FRAME_BUDGETS),
            "full_history_frames": 90,
            "response_prefix_tokens": 16,
            "uses_query_attention_scorer": False,
            "uses_benchmark_outcomes": False,
        },
        "aggregates": aggregates,
        "video_rows": rows,
        "interpretation_status": "requires_outcome_review_without_post_hoc_threshold",
        "artifacts": {
            "figure_png": str(figure_dir / "behavioral_fidelity_budget.png"),
            "figure_pdf": str(figure_dir / "behavioral_fidelity_budget.pdf"),
        },
    }
    _atomic_write_json(output / "result.json", result)
    summary = [
        "# Behavioral Fidelity Versus Exposed History",
        "",
        "Excess NLL is relative to the frozen full-history 16-token response prefix; lower is better.",
        "",
    ]
    for label in MODEL_LABELS:
        summary.extend(
            [
                f"## {MODEL_DISPLAY[label]}",
                "",
                "| Frames | Need-matched | Pooled-need oracle | Other need | Uniform temporal |",
                "| ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for budget in FRAME_BUDGETS:
            row = aggregates[label]["by_budget"][str(budget)]
            summary.append(
                f"| {budget} | {row['matched_excess_nll']['mean']:.4f} | "
                f"{row['pooled_need_oracle_excess_nll']['mean']:.4f} | "
                f"{row['other_need_excess_nll']['mean']:.4f} | "
                f"{row['uniform_temporal_excess_nll']['mean']:.4f} |"
            )
        summary.append("")
    summary.extend(
        [
            "The analyzer does not apply a post-hoc plateau threshold.",
            "The uniform baseline uses no prompts, influence scores, or StreamingReTake score.",
            "The B=9 matched, pooled, and other-need values are reused exactly from the completed study.",
            "The B=90 value is zero by definition because every visual frame group is exposed.",
        ]
    )
    (output / "summary.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (output / "completed_at_utc.txt").write_text(
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
        encoding="ascii",
    )
    print(json.dumps({"status": result["status"], "frame_budgets": list(FRAME_BUDGETS)}, indent=2))


if __name__ == "__main__":
    main()
