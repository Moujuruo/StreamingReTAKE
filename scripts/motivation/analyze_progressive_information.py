#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from streamingretake.lifecycle_analysis import canonical_sha256, change_statistics, load_manifest, sha256_file, tensor_sha256
from streamingretake.progressive_information import (
    BLIND_FRAME_FRACTIONS,
    FRAME_READ_FRACTIONS,
    HORIZONS,
    RETAIN_FRACTIONS,
    TEMPORAL_GAPS,
    TOKEN_READ_FRACTIONS,
    donor_mapping,
    flattened_prompts,
    load_prompt_registry,
    read_statistics,
    retain_statistics,
)

MODEL_LABELS = ("qwen3vl4b", "qwen3vl8b")
SOURCE_LABELS = ("collection_a", "collection_b")
BOOTSTRAP_SEED = 20260903
BOOTSTRAP_RESAMPLES = 10_000
PRIMARY_GAP = "0"
PRIMARY_HORIZON = "30"
PRIMARY_RETAIN_FRACTION = "0.2"
PRIMARY_FRAME_FRACTION = "0.1"
PRIMARY_TOKEN_FRACTION = "0.1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit and summarize final progressive-information analysis")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-registry", required=True)
    parser.add_argument("--registration", required=True)
    parser.add_argument("--run-4b", required=True)
    parser.add_argument("--run-8b", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--table-dir", required=True)
    parser.add_argument("--figure-dir", required=True)
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def seed_for(key: str) -> int:
    digest = hashlib.sha256(key.encode()).digest()
    return BOOTSTRAP_SEED + int.from_bytes(digest[:4], "big")


def stratified_bootstrap_mean(
    values: np.ndarray[Any, np.dtype[np.float64]],
    sources: Sequence[str],
    *,
    seed: int,
) -> tuple[float, list[float]]:
    if values.ndim != 1 or len(values) != len(sources) or not len(values):
        raise ValueError("bootstrap values and sources must be aligned nonempty vectors")
    if not np.isfinite(values).all():
        raise ValueError("bootstrap values contain non-finite entries")
    source_array = np.asarray(sources)
    rng = np.random.default_rng(seed)
    boot_sum = np.zeros(BOOTSTRAP_RESAMPLES, dtype=np.float64)
    total = 0
    for source in sorted(set(sources)):
        group = values[source_array == source]
        indices = rng.integers(0, len(group), size=(BOOTSTRAP_RESAMPLES, len(group)))
        boot_sum += group[indices].sum(axis=1)
        total += len(group)
    boot = boot_sum / total
    return float(values.mean()), [
        float(np.quantile(boot, 0.025)),
        float(np.quantile(boot, 0.975)),
    ]


def stratified_bootstrap_curve(
    curves: np.ndarray[Any, np.dtype[np.float64]],
    sources: Sequence[str],
    *,
    seed: int,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    if curves.ndim != 2 or curves.shape[0] != len(sources) or not curves.shape[0]:
        raise ValueError("bootstrap curves and sources must be aligned nonempty arrays")
    if not np.isfinite(curves).all():
        raise ValueError("bootstrap curves contain non-finite entries")
    source_array = np.asarray(sources)
    rng = np.random.default_rng(seed)
    boot_sum = np.zeros((BOOTSTRAP_RESAMPLES, curves.shape[1]), dtype=np.float64)
    total = 0
    for source in sorted(set(sources)):
        group = curves[source_array == source]
        indices = rng.integers(0, len(group), size=(BOOTSTRAP_RESAMPLES, len(group)))
        boot_sum += group[indices].sum(axis=1)
        total += len(group)
    boot = boot_sum / total
    return np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)


def summarize(
    records: list[dict[str, Any]],
    getter: Callable[[dict[str, Any]], float],
    key: str,
) -> dict[str, Any]:
    values = np.asarray([getter(record) for record in records], dtype=np.float64)
    mean, interval = stratified_bootstrap_mean(
        values,
        [str(record["source"]) for record in records],
        seed=seed_for(key),
    )
    return {
        "videos": len(records),
        "mean": mean,
        "median": float(np.median(values)),
        "minimum": float(values.min()),
        "maximum": float(values.max()),
        "bootstrap_95_ci": interval,
    }


def finite(value: Any) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    return True


def load_and_audit_run(
    label: str,
    run_dir: Path,
    manifest: dict[str, Any],
    prompts: list[dict[str, str]],
    registration: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    run = read_json(run_dir / "run.json")
    signature = (run_dir / "config.signature").read_text(encoding="ascii").strip()
    registered = registration["runs"][label]
    expected = {str(video["key"]): video for video in manifest["videos"]}
    expected_prompt_ids = [prompt["id"] for prompt in prompts]
    metadata_paths = sorted((run_dir / "records").glob("*.json"))
    seen: set[str] = set()
    duplicates: list[str] = []
    violations: dict[str, list[str]] = {}
    records: list[dict[str, Any]] = []
    for metadata_path in metadata_paths:
        metadata = read_json(metadata_path)
        key = str(metadata.get("video", {}).get("key", ""))
        row_violations: list[str] = []
        if key in seen:
            duplicates.append(key)
        seen.add(key)
        arrays_path = metadata_path.with_suffix(".npz")
        if not arrays_path.is_file():
            row_violations.append("missing_npz")
            violations[key] = row_violations
            continue
        if metadata.get("arrays_sha256") != sha256_file(arrays_path):
            row_violations.append("npz_sha256")
        with np.load(arrays_path, allow_pickle=False) as data:
            if set(data.files) != {"frame_prototypes", "timestamps", "frame_token_counts", "query_scores"}:
                row_violations.append("npz_schema")
            arrays = {name: data[name].copy() for name in data.files}
        if key not in expected or metadata.get("video") != expected.get(key):
            row_violations.append("video_identity")
        if arrays["frame_prototypes"].shape[0] != 90:
            row_violations.append("prototype_shape")
        if arrays["timestamps"].shape != (90,) or not np.all(np.diff(arrays["timestamps"]) > 0):
            row_violations.append("timestamps")
        counts = arrays["frame_token_counts"]
        if counts.shape != (90,) or np.any(counts <= 0) or len(set(counts.tolist())) != 1:
            row_violations.append("frame_token_count_invariant")
        expected_tokens = int(counts.sum())
        if arrays["query_scores"].shape != (18, expected_tokens):
            row_violations.append("query_score_shape")
        if not all(np.isfinite(array).all() for array in arrays.values()):
            row_violations.append("nonfinite_arrays")
        if metadata.get("frames") != 90 or metadata.get("visual_tokens") != expected_tokens:
            row_violations.append("metadata_counts")
        if metadata.get("query_ids") != expected_prompt_ids:
            row_violations.append("query_ids")
        score_hashes = {
            prompt["id"]: tensor_sha256(torch.from_numpy(arrays["query_scores"][index]))
            for index, prompt in enumerate(prompts)
        }
        if metadata.get("query_score_sha256") != score_hashes:
            row_violations.append("query_score_hash")
        telemetry = metadata.get("query_telemetry", {})
        for prompt in prompts:
            query_row = telemetry.get(prompt["id"], {})
            if query_row.get("answer_cache_query_attention_layers") != 11:
                row_violations.append(f"{prompt['id']}:layers")
            if query_row.get("answer_cache_query_attention_first_layer") != 25:
                row_violations.append(f"{prompt['id']}:first_layer")
            if query_row.get("answer_cache_query_attention_last_layer") != 35:
                row_violations.append(f"{prompt['id']}:last_layer")
        records.append(
            {
                "key": key,
                "source": str(metadata["video"]["source"]),
                "metadata_path": str(metadata_path),
                "arrays_path": str(arrays_path),
                "metadata": metadata,
                "arrays": arrays,
            }
        )
        if row_violations:
            violations[key] = sorted(set(row_violations))

    gates = {
        "run_directory_exact": str(run_dir.resolve()) == str(Path(registered["output"]).resolve()),
        "model_exact": run.get("model") == registered["model"],
        "model_label_exact": run.get("model_label") == label,
        "physical_gpu_exact": run.get("physical_gpu_id") == registered["physical_gpu_id"],
        "manifest_sha256_exact": run.get("manifest_sha256") == registration["manifest"]["sha256"],
        "manifest_identity_exact": run.get("manifest_identity_sha256") == registration["manifest"]["identity_sha256"],
        "prompt_registry_exact": run.get("prompt_registry_sha256") == registration["prompt_registry"]["sha256"],
        "query_prompts_exact": run.get("query_prompts") == prompts,
        "source_revision_exact": run.get("source_revision") == registration["source"]["required_revision"],
        "source_clean": run.get("source_dirty") is False,
        "configuration_exact": all(run.get(key) == value for key, value in registration["fixed_configuration"].items()),
        "annotation_free": run.get("uses_benchmark_questions_answers_labels_predictions_or_accuracy") is False,
        "streamingretake_policy_inactive": run.get("streamingretake_admission_or_eviction_active") is False,
        "config_signature_exact": signature == canonical_sha256(run),
        "completion_marker": (run_dir / "completed_at_utc.txt").is_file(),
        "exact_record_count": len(records) == len(expected),
        "exact_video_keys": seen == set(expected),
        "unique_video_keys": not duplicates,
        "all_record_gates": not violations,
    }
    return {
        "valid": all(gates.values()),
        "directory": str(run_dir),
        "gates": gates,
        "violations": {
            "duplicates": sorted(set(duplicates)),
            "missing": sorted(set(expected) - seen),
            "extra": sorted(seen - set(expected)),
            "records": violations,
        },
        "artifacts": {
            "run_json_sha256": sha256_file(run_dir / "run.json"),
            "config_signature_sha256": sha256_file(run_dir / "config.signature"),
        },
    }, records


def attach_metrics(
    records: list[dict[str, Any]],
    mapping: dict[str, str],
    prompts: list[dict[str, str]],
) -> None:
    by_key = {record["key"]: record for record in records}
    for record in records:
        donor_key = mapping[record["key"]]
        if donor_key not in by_key:
            raise ValueError(f"missing donor record: {donor_key}")
        prototypes = torch.from_numpy(record["arrays"]["frame_prototypes"]).float()
        donor = torch.from_numpy(by_key[donor_key]["arrays"]["frame_prototypes"]).float()
        query_scores = torch.from_numpy(record["arrays"]["query_scores"]).float()
        counts = record["arrays"]["frame_token_counts"].astype(np.int64).tolist()
        record["donor_key"] = donor_key
        record["metrics"] = {
            "write": change_statistics(prototypes, top_fraction=0.2),
            "retain": retain_statistics(prototypes, donor),
            "read": read_statistics(query_scores, counts, prompts),
        }


def selected_records(
    records: list[dict[str, Any]],
    source: str | None,
) -> tuple[list[dict[str, Any]], str]:
    if source is None:
        return records, "all"
    selected = [record for record in records if record["source"] == source]
    if not selected:
        raise ValueError(f"no records for source {source}")
    return selected, source


def aggregate_records(
    label: str,
    records: list[dict[str, Any]],
    source: str | None,
) -> dict[str, Any]:
    rows, scope = selected_records(records, source)
    result: dict[str, Any] = {
        "videos": len(rows),
        "write": {
            "top20_change_share": summarize(
                rows,
                lambda row: float(row["metrics"]["write"]["top_change_share"]),
                f"{label}:{scope}:write:top20",
            ),
            "gini": summarize(
                rows,
                lambda row: float(row["metrics"]["write"]["gini"]),
                f"{label}:{scope}:write:gini",
            ),
            "coefficient_of_variation": summarize(
                rows,
                lambda row: float(row["metrics"]["write"]["coefficient_of_variation"]),
                f"{label}:{scope}:write:cv",
            ),
        },
        "retain": {},
        "read": {
            "semantic_paraphrase_control": {},
            "frame_fractions": {},
            "blind_read": {},
            "token_fractions": {},
        },
        "mean_wall_seconds": float(np.mean([row["metadata"]["wall_seconds"] for row in rows])),
        "mean_visual_tokens": float(np.mean([row["metadata"]["visual_tokens"] for row in rows])),
    }
    for gap in TEMPORAL_GAPS:
        gap_key = str(gap)
        result["retain"][gap_key] = {}
        for horizon in HORIZONS:
            horizon_key = str(horizon)
            result["retain"][gap_key][horizon_key] = {}
            for fraction in RETAIN_FRACTIONS:
                fraction_key = f"{fraction:g}"
                result["retain"][gap_key][horizon_key][fraction_key] = {
                    branch: {
                        metric: summarize(
                            rows,
                            lambda row, branch=branch, metric=metric, gap_key=gap_key, horizon_key=horizon_key, fraction_key=fraction_key: (
                                float(
                                    row["metrics"]["retain"]["by_gap"][gap_key]["by_horizon"][horizon_key][branch][
                                        fraction_key
                                    ][metric]
                                )
                            ),
                            f"{label}:{scope}:retain:{gap_key}:{horizon_key}:{fraction_key}:{branch}:{metric}",
                        )
                        for metric in ("turnover", "frozen_write_regret")
                    }
                    for branch in ("real", "control", "real_minus_control")
                }
            for branch in ("real_decay", "control_decay"):
                result["retain"][gap_key][horizon_key][branch] = {
                    metric: summarize(
                        rows,
                        lambda row, branch=branch, metric=metric, gap_key=gap_key, horizon_key=horizon_key: float(
                            row["metrics"]["retain"]["by_gap"][gap_key]["by_horizon"][horizon_key][branch][metric]
                        ),
                        f"{label}:{scope}:retain:{gap_key}:{horizon_key}:{branch}:{metric}",
                    )
                    for metric in ("mean", "median")
                }
                result["retain"][gap_key][horizon_key][branch]["fraction_above"] = {
                    threshold: summarize(
                        rows,
                        lambda row, branch=branch, threshold=threshold, gap_key=gap_key, horizon_key=horizon_key: float(
                            row["metrics"]["retain"]["by_gap"][gap_key]["by_horizon"][horizon_key][branch][
                                "fraction_above"
                            ][threshold]
                        ),
                        f"{label}:{scope}:retain:{gap_key}:{horizon_key}:{branch}:above:{threshold}",
                    )
                    for threshold in ("0", "0.01", "0.05")
                }

    semantic = {
        metric: summarize(
            rows,
            lambda row, metric=metric: float(row["metrics"]["read"]["semantic_paraphrase_control"][metric]),
            f"{label}:{scope}:read:semantic:{metric}",
        )
        for metric in ("mean_within_jaccard", "mean_between_jaccard", "delta_jaccard")
    }
    result["read"]["semantic_paraphrase_control"] = semantic
    for fraction in FRAME_READ_FRACTIONS:
        fraction_key = f"{fraction:g}"
        result["read"]["frame_fractions"][fraction_key] = {
            metric: summarize(
                rows,
                lambda row, metric=metric, fraction_key=fraction_key: float(
                    row["metrics"]["read"]["frame_fractions"][fraction_key][metric]
                ),
                f"{label}:{scope}:read:frame:{fraction_key}:{metric}",
            )
            for metric in (
                "mean_pairwise_jaccard",
                "mean_replacement_fraction",
                "union_multiplier",
                "mean_mutation_regret",
            )
        }
    for fraction in BLIND_FRAME_FRACTIONS:
        fraction_key = f"{fraction:g}"
        result["read"]["blind_read"][fraction_key] = {
            metric: summarize(
                rows,
                lambda row, metric=metric, fraction_key=fraction_key: float(
                    row["metrics"]["read"]["blind_read"][fraction_key][metric]
                ),
                f"{label}:{scope}:read:blind:{fraction_key}:{metric}",
            )
            for metric in ("mean_relative_attention_mass", "mean_oracle_set_recall")
        }
        result["read"]["blind_read"][fraction_key]["selected_count"] = int(
            rows[0]["metrics"]["read"]["blind_read"][fraction_key]["selected_count"]
        )
        result["read"]["blind_read"][fraction_key]["effective_budget_multiplier"] = float(
            rows[0]["metrics"]["read"]["blind_read"][fraction_key]["effective_budget_multiplier"]
        )
    for fraction in TOKEN_READ_FRACTIONS:
        fraction_key = f"{fraction:g}"
        result["read"]["token_fractions"][fraction_key] = {
            metric: summarize(
                rows,
                lambda row, metric=metric, fraction_key=fraction_key: float(
                    row["metrics"]["read"]["token_fractions"][fraction_key][metric]
                ),
                f"{label}:{scope}:read:token:{fraction_key}:{metric}",
            )
            for metric in (
                "mean_pairwise_jaccard",
                "mean_replacement_fraction",
                "union_multiplier",
            )
        }
    return result


def mean_matrix(
    records: list[dict[str, Any]],
    path: Sequence[str],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    matrices = []
    for record in records:
        value: Any = record["metrics"]
        for key in path:
            value = value[key]
        matrices.append(np.asarray(value, dtype=np.float64))
    return np.stack(matrices).mean(axis=0)


def mean_frame_replacement_matrix(
    records: list[dict[str, Any]],
) -> np.ndarray[Any, np.dtype[np.float64]]:
    matrices = []
    for record in records:
        frame_result = record["metrics"]["read"]["frame_fractions"][PRIMARY_FRAME_FRACTION]
        category_keys = record["metrics"]["read"]["category_keys"]
        selections = {key: set(frame_result["selected_indices"][key]) for key in category_keys}
        matrix = np.zeros((len(category_keys), len(category_keys)), dtype=np.float64)
        for left_index, left in enumerate(category_keys):
            for right_index, right in enumerate(category_keys):
                count = len(selections[left])
                matrix[left_index, right_index] = 1.0 - len(selections[left] & selections[right]) / count
        matrices.append(matrix)
    return np.stack(matrices).mean(axis=0)


def claim_gates(aggregates: dict[str, dict[str, Any]]) -> dict[str, Any]:
    gates: dict[str, Any] = {}
    for label in MODEL_LABELS:
        pooled = aggregates[label]["all"]
        primary_retain = pooled["retain"][PRIMARY_GAP][PRIMARY_HORIZON][PRIMARY_RETAIN_FRACTION]
        gates[label] = {
            "write_concentration": pooled["write"]["top20_change_share"]["bootstrap_95_ci"][0] > 0.30,
            "retain_real_turnover": primary_retain["real"]["turnover"]["bootstrap_95_ci"][0] > 0.05,
            "retain_real_regret": primary_retain["real"]["frozen_write_regret"]["bootstrap_95_ci"][0] > 0.005,
            "retain_delta_turnover": primary_retain["real_minus_control"]["turnover"]["bootstrap_95_ci"][0] > 0.0,
            "retain_delta_regret": primary_retain["real_minus_control"]["frozen_write_regret"]["bootstrap_95_ci"][0]
            > 0.0,
            "read_semantic_delta": pooled["read"]["semantic_paraphrase_control"]["delta_jaccard"]["bootstrap_95_ci"][0]
            > 0.0,
            "read_mutation_regret": pooled["read"]["frame_fractions"][PRIMARY_FRAME_FRACTION]["mean_mutation_regret"][
                "bootstrap_95_ci"
            ][0]
            > 0.0,
        }
    return gates


def plot_main_figure(
    records: dict[str, list[dict[str, Any]]],
    aggregates: dict[str, dict[str, Any]],
    output_png: Path,
    output_pdf: Path,
) -> None:
    colors = {"qwen3vl4b": "#2374AB", "qwen3vl8b": "#D1493F"}
    display = {"qwen3vl4b": "Qwen3-VL-4B", "qwen3vl8b": "Qwen3-VL-8B"}
    short_display = {"qwen3vl4b": "4B", "qwen3vl8b": "8B"}
    figure = plt.figure(figsize=(14.4, 5.6), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=(0.22, 1.0), width_ratios=(1.05, 1.18, 1.0))
    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    positions = (0.16, 0.50, 0.84)
    states = (
        ("Past only", r"$H_t$", "Arrival-time allocation"),
        ("Future visual context", r"$H_T$", "Persistence revision"),
        ("Question available", r"$(H_T,q)$", "Need-specific access"),
    )
    for x, (title, symbol, decision) in zip(positions, states):
        header.text(x, 0.72, title, ha="center", va="center", fontsize=11)
        header.text(x, 0.42, symbol, ha="center", va="center", fontsize=13)
        header.text(x, 0.08, decision, ha="center", va="center", fontsize=12, fontweight="bold")
    for left, right in pairwise(positions):
        header.annotate(
            "",
            xy=(right - 0.105, 0.45),
            xytext=(left + 0.105, 0.45),
            arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 1.6},
        )

    axis_a = figure.add_subplot(grid[1, 0])
    annotation_offsets = {"qwen3vl4b": 0.04, "qwen3vl8b": -0.055}
    for label in MODEL_LABELS:
        curves = np.asarray(
            [record["metrics"]["write"]["cumulative_change_share"] for record in records[label]],
            dtype=np.float64,
        )
        x = np.asarray(records[label][0]["metrics"]["write"]["cumulative_frame_fraction"])
        lower, upper = stratified_bootstrap_curve(
            curves,
            [record["source"] for record in records[label]],
            seed=seed_for(f"{label}:all:write:cumulative_curve"),
        )
        axis_a.plot(x, curves.mean(axis=0), color=colors[label], linewidth=2.2, label=display[label])
        axis_a.fill_between(
            x,
            lower,
            upper,
            color=colors[label],
            alpha=0.14,
            linewidth=0,
        )
        share = aggregates[label]["all"]["write"]["top20_change_share"]["mean"]
        axis_a.scatter([0.2], [share], color=colors[label], s=24, zorder=3)
        axis_a.annotate(
            f"{100 * share:.1f}%",
            (0.2, share),
            xytext=(7, 8 if annotation_offsets[label] > 0 else -13),
            textcoords="offset points",
            color=colors[label],
            fontsize=8,
            fontweight="bold",
        )
    axis_a.plot((0, 1), (0, 1), color="#777777", linestyle="--", linewidth=1.2, label="Uniform")
    axis_a.axvline(0.2, color="#999999", linestyle=":", linewidth=1)
    axis_a.set(
        title="(a) Arrival-time innovation is concentrated",
        xlabel="Fraction of transitions, largest change first",
        ylabel="Cumulative causal-change share",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axis_a.legend(frameon=False, fontsize=8, loc="lower right")

    retain_grid = grid[1, 1].subgridspec(2, 1, hspace=0.12)
    retain_axes = [figure.add_subplot(retain_grid[index, 0]) for index in range(2)]
    retain_metrics = (
        ("turnover", "Top-K ranking turnover"),
        ("frozen_write_regret", "Frozen-ranking regret"),
    )
    for axis, (metric, ylabel) in zip(retain_axes, retain_metrics):
        for label in MODEL_LABELS:
            for branch, linestyle, marker, context_label in (
                ("real", "-", "o", "same-video"),
                ("control", "--", "s", "cross-video"),
            ):
                summaries = [
                    aggregates[label]["all"]["retain"]["0"][str(horizon)]["0.2"][branch][metric] for horizon in HORIZONS
                ]
                means = np.asarray([row["mean"] for row in summaries])
                lows = np.asarray([row["bootstrap_95_ci"][0] for row in summaries])
                highs = np.asarray([row["bootstrap_95_ci"][1] for row in summaries])
                axis.errorbar(
                    HORIZONS,
                    means,
                    yerr=(means - lows, highs - means),
                    color=colors[label],
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=1.6,
                    markersize=4,
                    capsize=2,
                    label=f"{short_display[label]} {context_label}",
                )
        axis.set_ylabel(ylabel, fontsize=8)
        axis.set_xticks(HORIZONS)
        axis.grid(axis="y", alpha=0.18)
        axis.set_ylim(bottom=0)
    retain_axes[0].set_title("(b) Future context revises earlier evidence")
    retain_axes[0].tick_params(labelbottom=False)
    retain_axes[1].set_xlabel("Future visual context (seconds)")
    retain_axes[0].legend(frameon=False, fontsize=6.6, ncol=2, loc="upper left")

    read_grid = grid[1, 2].subgridspec(2, 1, height_ratios=(0.34, 1.0), hspace=0.22)
    semantic_axis = figure.add_subplot(read_grid[0, 0])
    width = 0.34
    x = np.arange(2)
    for label_index, label in enumerate(MODEL_LABELS):
        within = aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_within_jaccard"]["mean"]
        between = aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_between_jaccard"]["mean"]
        semantic_axis.bar(
            x + (label_index - 0.5) * width,
            [within, between],
            width=width,
            color=colors[label],
            label=display[label],
            yerr=[
                [
                    within
                    - aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_within_jaccard"][
                        "bootstrap_95_ci"
                    ][0],
                    between
                    - aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_between_jaccard"][
                        "bootstrap_95_ci"
                    ][0],
                ],
                [
                    aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_within_jaccard"][
                        "bootstrap_95_ci"
                    ][1]
                    - within,
                    aggregates[label]["all"]["read"]["semantic_paraphrase_control"]["mean_between_jaccard"][
                        "bootstrap_95_ci"
                    ][1]
                    - between,
                ],
            ],
            capsize=2,
            error_kw={"linewidth": 0.8},
        )
    semantic_axis.set_xticks(x, ("Within paraphrase", "Between need"))
    semantic_axis.set_ylabel("Jaccard", fontsize=8)
    semantic_axis.set_title("(c) Revealed needs specialize historical access")
    semantic_axis.legend(frameon=False, fontsize=7, ncol=2)

    replacement_axis = figure.add_subplot(read_grid[1, 0])
    all_matrices = [mean_frame_replacement_matrix(records[label]) for label in MODEL_LABELS]
    replacement = np.stack(all_matrices).mean(axis=0)
    image = replacement_axis.imshow(
        replacement,
        vmin=0,
        vmax=max(0.1, float(replacement.max())),
        cmap="magma",
    )
    short = ("Objects", "Actions", "Text", "Spatial", "Attributes", "Changes")
    replacement_axis.set_xticks(range(6), short, rotation=42, ha="right", fontsize=7)
    replacement_axis.set_yticks(range(6), short, fontsize=7)
    replacement_axis.set_xlabel("Compared information need", fontsize=8)
    replacement_axis.set_ylabel("Information need", fontsize=8)
    replacement_axis.set_title("Selected-history replacement (mean across models)", fontsize=8)
    for row in range(6):
        for column in range(6):
            replacement_axis.text(
                column,
                row,
                f"{replacement[row, column]:.2f}",
                ha="center",
                va="center",
                color="white" if replacement[row, column] > replacement.max() * 0.48 else "black",
                fontsize=6,
            )
    colorbar = figure.colorbar(image, ax=replacement_axis, fraction=0.047, pad=0.03)
    colorbar.set_label("Selected-frame replacement", fontsize=8)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=260, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def plot_sensitivity_figure(
    aggregates: dict[str, dict[str, Any]],
    output_png: Path,
    output_pdf: Path,
) -> None:
    colors = {"qwen3vl4b": "#2374AB", "qwen3vl8b": "#D1493F"}
    display = {"qwen3vl4b": "Qwen3-VL-4B", "qwen3vl8b": "Qwen3-VL-8B"}
    figure, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), constrained_layout=True)
    for label in MODEL_LABELS:
        delta_turnover = [
            aggregates[label]["all"]["retain"][str(gap)]["30"]["0.2"]["real_minus_control"]["turnover"]["mean"]
            for gap in TEMPORAL_GAPS
        ]
        delta_regret = [
            aggregates[label]["all"]["retain"][str(gap)]["30"]["0.2"]["real_minus_control"]["frozen_write_regret"][
                "mean"
            ]
            for gap in TEMPORAL_GAPS
        ]
        axes[0].plot(TEMPORAL_GAPS, delta_turnover, marker="o", color=colors[label], label=display[label])
        axes[1].plot(TEMPORAL_GAPS, delta_regret, marker="o", color=colors[label], label=display[label])
        blind = aggregates[label]["all"]["read"]["blind_read"]
        multipliers = [blind[f"{fraction:g}"]["effective_budget_multiplier"] for fraction in BLIND_FRAME_FRACTIONS]
        recalls = [blind[f"{fraction:g}"]["mean_oracle_set_recall"]["mean"] for fraction in BLIND_FRAME_FRACTIONS]
        axes[2].plot(multipliers, recalls, marker="o", color=colors[label], label=display[label])
    axes[0].axhline(0, color="#777777", linewidth=1, linestyle="--")
    axes[1].axhline(0, color="#777777", linewidth=1, linestyle="--")
    axes[0].set(
        title="(a) Ranking turnover beyond control",
        xlabel="Excluded temporal gap (s)",
        ylabel="Delta turnover",
    )
    axes[1].set(
        title="(b) Frozen-ranking regret beyond control",
        xlabel="Excluded temporal gap (s)",
        ylabel="Delta regret",
    )
    axes[2].set(
        title="(c) Fixed query-blind capacity",
        xlabel="Budget multiplier over need-specific K",
        ylabel="Recall of need-specific top-K frames",
        ylim=(0, 1),
    )
    for axis in axes:
        axis.grid(alpha=0.18)
        axis.legend(frameon=False, fontsize=7)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=240, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def write_tables(
    aggregates: dict[str, dict[str, Any]],
    records: dict[str, list[dict[str, Any]]],
    mapping: dict[str, str],
    table_dir: Path,
) -> list[Path]:
    table_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    summary_path = table_dir / "progressive_information_primary.csv"
    summary_rows = []
    for label in MODEL_LABELS:
        for scope in ("all", *SOURCE_LABELS):
            row = aggregates[label][scope]
            retain = row["retain"]["0"]["30"]["0.2"]
            read = row["read"]
            summary_rows.append(
                {
                    "model": label,
                    "source": scope,
                    "videos": row["videos"],
                    "top20_change_share": row["write"]["top20_change_share"]["mean"],
                    "real_turnover": retain["real"]["turnover"]["mean"],
                    "control_turnover": retain["control"]["turnover"]["mean"],
                    "delta_turnover": retain["real_minus_control"]["turnover"]["mean"],
                    "real_regret": retain["real"]["frozen_write_regret"]["mean"],
                    "control_regret": retain["control"]["frozen_write_regret"]["mean"],
                    "delta_regret": retain["real_minus_control"]["frozen_write_regret"]["mean"],
                    "within_paraphrase_jaccard": read["semantic_paraphrase_control"]["mean_within_jaccard"]["mean"],
                    "between_category_jaccard": read["semantic_paraphrase_control"]["mean_between_jaccard"]["mean"],
                    "delta_jaccard": read["semantic_paraphrase_control"]["delta_jaccard"]["mean"],
                    "frame_replacement": read["frame_fractions"]["0.1"]["mean_replacement_fraction"]["mean"],
                    "frame_union_multiplier": read["frame_fractions"]["0.1"]["union_multiplier"]["mean"],
                    "mutation_regret": read["frame_fractions"]["0.1"]["mean_mutation_regret"]["mean"],
                    "token_jaccard": read["token_fractions"]["0.1"]["mean_pairwise_jaccard"]["mean"],
                    "token_union_multiplier": read["token_fractions"]["0.1"]["union_multiplier"]["mean"],
                }
            )
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)
    paths.append(summary_path)

    retain_path = table_dir / "progressive_information_retain_sensitivity.csv"
    retain_rows = []
    for label in MODEL_LABELS:
        for gap in TEMPORAL_GAPS:
            for horizon in HORIZONS:
                for fraction in RETAIN_FRACTIONS:
                    row = aggregates[label]["all"]["retain"][str(gap)][str(horizon)][f"{fraction:g}"]
                    retain_rows.append(
                        {
                            "model": label,
                            "gap_seconds": gap,
                            "horizon_seconds": horizon,
                            "budget_fraction": fraction,
                            **{
                                f"{branch}_{metric}": row[branch][metric]["mean"]
                                for branch in ("real", "control", "real_minus_control")
                                for metric in ("turnover", "frozen_write_regret")
                            },
                        }
                    )
    with retain_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(retain_rows[0]))
        writer.writeheader()
        writer.writerows(retain_rows)
    paths.append(retain_path)

    read_path = table_dir / "progressive_information_read_sensitivity.csv"
    read_rows = []
    for label in MODEL_LABELS:
        for fraction in FRAME_READ_FRACTIONS:
            row = aggregates[label]["all"]["read"]["frame_fractions"][f"{fraction:g}"]
            read_rows.append(
                {
                    "model": label,
                    "unit": "frame_group",
                    "fraction": fraction,
                    **{metric: value["mean"] for metric, value in row.items()},
                }
            )
        for fraction in TOKEN_READ_FRACTIONS:
            row = aggregates[label]["all"]["read"]["token_fractions"][f"{fraction:g}"]
            read_rows.append(
                {
                    "model": label,
                    "unit": "kv_token",
                    "fraction": fraction,
                    **{metric: value["mean"] for metric, value in row.items()},
                    "mean_mutation_regret": "",
                }
            )
    fieldnames = sorted(set().union(*(row.keys() for row in read_rows)))
    with read_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(read_rows)
    paths.append(read_path)

    donor_path = table_dir / "progressive_information_donor_mapping.csv"
    source_by_key = {record["key"]: record["source"] for label in MODEL_LABELS for record in records[label]}
    with donor_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("target", "donor", "source"))
        writer.writeheader()
        writer.writerows(
            {
                "target": target,
                "donor": donor,
                "source": source_by_key[target],
            }
            for target, donor in mapping.items()
        )
    paths.append(donor_path)

    decay_path = table_dir / "progressive_information_retain_decay.csv"
    decay_rows = []
    for label in MODEL_LABELS:
        for gap in TEMPORAL_GAPS:
            for horizon in HORIZONS:
                horizon_row = aggregates[label]["all"]["retain"][str(gap)][str(horizon)]
                for branch in ("real_decay", "control_decay"):
                    row = horizon_row[branch]
                    decay_rows.append(
                        {
                            "model": label,
                            "gap_seconds": gap,
                            "horizon_seconds": horizon,
                            "context": branch.removesuffix("_decay"),
                            "mean_decay": row["mean"]["mean"],
                            "mean_decay_ci_low": row["mean"]["bootstrap_95_ci"][0],
                            "mean_decay_ci_high": row["mean"]["bootstrap_95_ci"][1],
                            "median_decay": row["median"]["mean"],
                            **{
                                f"fraction_above_{threshold}": row["fraction_above"][threshold]["mean"]
                                for threshold in ("0", "0.01", "0.05")
                            },
                        }
                    )
    with decay_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(decay_rows[0]))
        writer.writeheader()
        writer.writerows(decay_rows)
    paths.append(decay_path)

    pairwise_path = table_dir / "progressive_information_read_pairwise.csv"
    pairwise_rows = []
    for label in MODEL_LABELS:
        for unit, fractions, result_key in (
            ("frame_group", FRAME_READ_FRACTIONS, "frame_fractions"),
            ("kv_token", TOKEN_READ_FRACTIONS, "token_fractions"),
        ):
            for fraction in fractions:
                fraction_key = f"{fraction:g}"
                template_pairs = records[label][0]["metrics"]["read"][result_key][fraction_key]["pairs"]
                for pair_index, pair in enumerate(template_pairs):
                    for record in records[label]:
                        current = record["metrics"]["read"][result_key][fraction_key]["pairs"][pair_index]
                        if (current["left"], current["right"]) != (pair["left"], pair["right"]):
                            raise AssertionError("read pair order changed across videos")
                    jaccard = summarize(
                        records[label],
                        lambda record, result_key=result_key, fraction_key=fraction_key, pair_index=pair_index: float(
                            record["metrics"]["read"][result_key][fraction_key]["pairs"][pair_index]["jaccard"]
                        ),
                        f"{label}:all:read:{unit}:{fraction_key}:{pair['left']}:{pair['right']}:jaccard",
                    )
                    replacement = summarize(
                        records[label],
                        lambda record, result_key=result_key, fraction_key=fraction_key, pair_index=pair_index: float(
                            record["metrics"]["read"][result_key][fraction_key]["pairs"][pair_index][
                                "replacement_fraction"
                            ]
                        ),
                        f"{label}:all:read:{unit}:{fraction_key}:{pair['left']}:{pair['right']}:replacement",
                    )
                    pairwise_rows.append(
                        {
                            "model": label,
                            "unit": unit,
                            "fraction": fraction,
                            "left_information_need": pair["left"],
                            "right_information_need": pair["right"],
                            "jaccard": jaccard["mean"],
                            "jaccard_ci_low": jaccard["bootstrap_95_ci"][0],
                            "jaccard_ci_high": jaccard["bootstrap_95_ci"][1],
                            "replacement_fraction": replacement["mean"],
                            "replacement_ci_low": replacement["bootstrap_95_ci"][0],
                            "replacement_ci_high": replacement["bootstrap_95_ci"][1],
                        }
                    )
    with pairwise_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pairwise_rows[0]))
        writer.writeheader()
        writer.writerows(pairwise_rows)
    paths.append(pairwise_path)

    mutation_path = table_dir / "progressive_information_mutation_matrix.csv"
    mutation_rows = []
    for label in MODEL_LABELS:
        category_keys = records[label][0]["metrics"]["read"]["category_keys"]
        for source_index, source_key in enumerate(category_keys):
            for target_index, target_key in enumerate(category_keys):
                capture = summarize(
                    records[label],
                    lambda record, source_index=source_index, target_index=target_index: float(
                        record["metrics"]["read"]["frame_fractions"][PRIMARY_FRAME_FRACTION]["mutation_capture_matrix"][
                            source_index
                        ][target_index]
                    ),
                    f"{label}:all:read:mutation:{source_key}:{target_key}:capture",
                )
                regret = summarize(
                    records[label],
                    lambda record, source_index=source_index, target_index=target_index: float(
                        record["metrics"]["read"]["frame_fractions"][PRIMARY_FRAME_FRACTION]["mutation_regret_matrix"][
                            source_index
                        ][target_index]
                    ),
                    f"{label}:all:read:mutation:{source_key}:{target_key}:regret",
                )
                mutation_rows.append(
                    {
                        "model": label,
                        "persistent_specialization": source_key,
                        "later_information_need": target_key,
                        "capture": capture["mean"],
                        "capture_ci_low": capture["bootstrap_95_ci"][0],
                        "capture_ci_high": capture["bootstrap_95_ci"][1],
                        "mutation_regret": regret["mean"],
                        "regret_ci_low": regret["bootstrap_95_ci"][0],
                        "regret_ci_high": regret["bootstrap_95_ci"][1],
                    }
                )
    with mutation_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(mutation_rows[0]))
        writer.writeheader()
        writer.writerows(mutation_rows)
    paths.append(mutation_path)

    semantic_path = table_dir / "progressive_information_semantic_control_pairs.csv"
    semantic_rows = []
    for label in MODEL_LABELS:
        semantic = records[label][0]["metrics"]["read"]["semantic_paraphrase_control"]
        for relation, pair_key in (("within", "within_pairs"), ("between", "between_pairs")):
            for pair_index, pair in enumerate(semantic[pair_key]):
                overlap = summarize(
                    records[label],
                    lambda record, pair_key=pair_key, pair_index=pair_index: float(
                        record["metrics"]["read"]["semantic_paraphrase_control"][pair_key][pair_index]["jaccard"]
                    ),
                    f"{label}:all:read:semantic_pair:{pair['left']}:{pair['right']}",
                )
                semantic_rows.append(
                    {
                        "model": label,
                        "relation": relation,
                        "left_prompt": pair["left"],
                        "right_prompt": pair["right"],
                        "left_category": pair["left_category"],
                        "right_category": pair["right_category"],
                        "jaccard": overlap["mean"],
                        "jaccard_ci_low": overlap["bootstrap_95_ci"][0],
                        "jaccard_ci_high": overlap["bootstrap_95_ci"][1],
                    }
                )
    with semantic_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(semantic_rows[0]))
        writer.writeheader()
        writer.writerows(semantic_rows)
    paths.append(semantic_path)

    blind_path = table_dir / "progressive_information_blind_read.csv"
    blind_rows = []
    for label in MODEL_LABELS:
        category_keys = records[label][0]["metrics"]["read"]["category_keys"]
        for fraction in BLIND_FRAME_FRACTIONS:
            fraction_key = f"{fraction:g}"
            for category_key in category_keys:
                relative_mass = summarize(
                    records[label],
                    lambda record, fraction_key=fraction_key, category_key=category_key: float(
                        record["metrics"]["read"]["blind_read"][fraction_key]["relative_attention_mass"][category_key]
                    ),
                    f"{label}:all:read:blind:{fraction_key}:{category_key}:mass",
                )
                recall = summarize(
                    records[label],
                    lambda record, fraction_key=fraction_key, category_key=category_key: float(
                        record["metrics"]["read"]["blind_read"][fraction_key]["oracle_set_recall"][category_key]
                    ),
                    f"{label}:all:read:blind:{fraction_key}:{category_key}:recall",
                )
                blind_rows.append(
                    {
                        "model": label,
                        "requested_fraction": fraction,
                        "selected_count": records[label][0]["metrics"]["read"]["blind_read"][fraction_key][
                            "selected_count"
                        ],
                        "effective_budget_multiplier": records[label][0]["metrics"]["read"]["blind_read"][fraction_key][
                            "effective_budget_multiplier"
                        ],
                        "information_need": category_key,
                        "attention_mass_relative_to_top_k": relative_mass["mean"],
                        "relative_mass_ci_low": relative_mass["bootstrap_95_ci"][0],
                        "relative_mass_ci_high": relative_mass["bootstrap_95_ci"][1],
                        "top_k_set_recall": recall["mean"],
                        "recall_ci_low": recall["bootstrap_95_ci"][0],
                        "recall_ci_high": recall["bootstrap_95_ci"][1],
                    }
                )
    with blind_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(blind_rows[0]))
        writer.writeheader()
        writer.writerows(blind_rows)
    paths.append(blind_path)
    return paths


def paper_summary(
    aggregates: dict[str, dict[str, Any]],
    gates: dict[str, Any],
) -> str:
    rows = []
    for label, display in (("qwen3vl4b", "Qwen3-VL-4B"), ("qwen3vl8b", "Qwen3-VL-8B")):
        row = aggregates[label]["all"]
        retain = row["retain"]["0"]["30"]["0.2"]
        read = row["read"]
        rows.append(
            f"| {display} | {100 * row['write']['top20_change_share']['mean']:.1f}% | "
            f"{100 * retain['real']['turnover']['mean']:.1f}% | "
            f"{100 * retain['real']['frozen_write_regret']['mean']:.1f}% | "
            f"{100 * retain['real_minus_control']['turnover']['mean']:.1f} pp | "
            f"{100 * retain['real_minus_control']['frozen_write_regret']['mean']:.1f} pp | "
            f"{read['semantic_paraphrase_control']['delta_jaccard']['mean']:.3f} | "
            f"{100 * read['frame_fractions']['0.1']['mean_replacement_fraction']['mean']:.1f}% | "
            f"{100 * read['frame_fractions']['0.1']['mean_mutation_regret']['mean']:.1f}% |"
        )
    gate_lines = [
        f"- {label}.{name}: {'pass' if passed else 'fail'}"
        for label in MODEL_LABELS
        for name, passed in gates[label].items()
    ]
    return (
        """# Decision-Relevant Information Arrives in Stages

The same frame groups are evaluated under three nested information states:
past-only H_t, future-informed H_T, and question-revealed (H_T, q). The study
uses 32 unlabeled 90-second videos, two frozen Qwen3-VL model sizes, complete
uncompressed causal histories, and no benchmark annotations or outcomes.

| Model | Top-20% change | Retain turnover | Frozen-write regret | Turnover over control | Regret over control | Within-between J | Read replacement | Mutation regret |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
        + "\n".join(rows)
        + """

## Registered claim gates

"""
        + "\n".join(gate_lines)
        + """

The measurements are representation-level. Causal change is not semantic
importance, uniqueness reduction is not semantic equivalence or deletion
safety, and query-key attention is not proof of causal necessity.
"""
    )


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest)
    prompt_path = Path(args.prompt_registry)
    registration_path = Path(args.registration)
    manifest = load_manifest(manifest_path)
    registry = load_prompt_registry(prompt_path)
    prompts = flattened_prompts(registry)
    registration = read_json(registration_path)
    mapping = donor_mapping(manifest)
    source = registration["source"]
    tag_revision = subprocess.check_output(
        [
            "git",
            "-c",
            "safe.directory=*",
            "-C",
            source["worktree"],
            "rev-list",
            "-n",
            "1",
            source["required_tag"],
        ],
        text=True,
    ).strip()
    source_status = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", source["worktree"], "status", "--porcelain"],
        text=True,
    )
    model_identity_gates = {}
    for label in MODEL_LABELS:
        model = registration["models"][label]
        model_root = Path(model["path"])
        model_identity_gates[label] = {
            "config_sha256": sha256_file(model_root / "config.json") == model["config_sha256"],
            "index_sha256": sha256_file(model_root / "model.safetensors.index.json")
            == model["safetensors_index_sha256"],
        }
    source_gates = {
        "tag_revision_exact": tag_revision == source["required_revision"],
        "runtime_worktree_clean": source_status == "",
        "manifest_sha256_exact": sha256_file(manifest_path) == registration["manifest"]["sha256"],
        "manifest_identity_exact": manifest["identity_sha256"] == registration["manifest"]["identity_sha256"],
        "prompt_registry_sha256_exact": sha256_file(prompt_path) == registration["prompt_registry"]["sha256"],
        "donor_mapping_exact": mapping == registration["donor_mapping"],
        "registration_preregistered": registration.get("status") == "preregistered",
        "model_identities_exact": all(all(values.values()) for values in model_identity_gates.values()),
    }
    run_dirs = {"qwen3vl4b": Path(args.run_4b), "qwen3vl8b": Path(args.run_8b)}
    audits: dict[str, Any] = {}
    records: dict[str, list[dict[str, Any]]] = {}
    for label in MODEL_LABELS:
        audits[label], records[label] = load_and_audit_run(
            label,
            run_dirs[label],
            manifest,
            prompts,
            registration,
        )
    for label in MODEL_LABELS:
        attach_metrics(records[label], mapping, prompts)
    aggregates = {
        label: {
            "all": aggregate_records(label, records[label], None),
            **{source_label: aggregate_records(label, records[label], source_label) for source_label in SOURCE_LABELS},
        }
        for label in MODEL_LABELS
    }
    gates = claim_gates(aggregates)
    mechanical_valid = (
        all(source_gates.values())
        and all(audit["valid"] for audit in audits.values())
        and all(
            all(record["metrics"]["read"]["sum_mean_top_set_equivalence"].values())
            for label in MODEL_LABELS
            for record in records[label]
        )
        and finite(aggregates)
    )
    story_supported = all(all(model_gates.values()) for model_gates in gates.values())

    table_paths = write_tables(aggregates, records, mapping, Path(args.table_dir))
    figure_dir = Path(args.figure_dir)
    main_png = figure_dir / "preliminary_progressive_information.png"
    main_pdf = figure_dir / "preliminary_progressive_information.pdf"
    sensitivity_png = figure_dir / "preliminary_progressive_sensitivity.png"
    sensitivity_pdf = figure_dir / "preliminary_progressive_sensitivity.pdf"
    plot_main_figure(records, aggregates, main_png, main_pdf)
    plot_sensitivity_figure(aggregates, sensitivity_png, sensitivity_pdf)
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(paper_summary(aggregates, gates), encoding="utf-8")

    mutation_matrices = {
        label: mean_matrix(
            records[label],
            ("read", "frame_fractions", PRIMARY_FRAME_FRACTION, "mutation_regret_matrix"),
        ).tolist()
        for label in MODEL_LABELS
    }
    result = {
        "schema_version": 1,
        "status": "completed_validated" if mechanical_valid else "completed_invalid",
        "story_status": ("all_registered_claim_gates_pass" if story_supported else "registered_claim_gate_failed"),
        "scope": {
            "models": list(MODEL_LABELS),
            "videos_per_model": len(manifest["videos"]),
            "frames_per_video": 90,
            "common_evidence_unit": "frame_group",
            "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
            "streamingretake_admission_or_eviction_active": False,
        },
        "source_gates": source_gates,
        "model_identity_gates": model_identity_gates,
        "run_audits": audits,
        "mechanical_valid": mechanical_valid,
        "claim_gates": gates,
        "all_claim_gates_pass": story_supported,
        "donor_mapping": mapping,
        "aggregates": aggregates,
        "mean_mutation_regret_matrices": mutation_matrices,
        "interpretation_boundaries": {
            "causal_change": "representation-level innovation, not semantic importance or future relevance",
            "retain_uniqueness": "representational uniqueness, not clarity, semantic equivalence, or deletion safety",
            "query_attention": "read specialization diagnostic, not causal necessity",
            "control": "matched candidate-pool expansion with source-matched unrelated frames",
            "sources": "replication strata, not benchmark comparison",
        },
        "artifacts": {
            "manifest": {"path": str(manifest_path), "sha256": sha256_file(manifest_path)},
            "prompt_registry": {"path": str(prompt_path), "sha256": sha256_file(prompt_path)},
            "registration": {
                "path": str(registration_path),
                "sha256": sha256_file(registration_path),
            },
            "summary": {"path": str(summary_path), "sha256": sha256_file(summary_path)},
            "tables": [{"path": str(path), "sha256": sha256_file(path)} for path in table_paths],
            "main_figure_png": {"path": str(main_png), "sha256": sha256_file(main_png)},
            "main_figure_pdf": {"path": str(main_pdf), "sha256": sha256_file(main_pdf)},
            "sensitivity_figure_png": {
                "path": str(sensitivity_png),
                "sha256": sha256_file(sensitivity_png),
            },
            "sensitivity_figure_pdf": {
                "path": str(sensitivity_pdf),
                "sha256": sha256_file(sensitivity_pdf),
            },
        },
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "story_status": result["story_status"],
                "output": str(output_path),
            },
            indent=2,
        )
    )
    if not mechanical_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
