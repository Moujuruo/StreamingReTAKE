#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.ticker import ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamingretake.lifecycle_analysis import change_statistics, sha256_file

MODEL_LABELS = ("qwen3vl4b", "qwen3vl8b")
MODEL_DISPLAY = {"qwen3vl4b": "Qwen3-VL-4B", "qwen3vl8b": "Qwen3-VL-8B"}
SHORT_DISPLAY = {"qwen3vl4b": "4B", "qwen3vl8b": "8B"}
MODEL_COLORS = {"qwen3vl4b": "#2374AB", "qwen3vl8b": "#D1493F"}
METHODS = (
    "matched_excess_nll",
    "pooled_need_oracle_excess_nll",
    "other_need_excess_nll",
    "uniform_temporal_excess_nll",
)
METHOD_DISPLAY = {
    "matched_excess_nll": "Need-matched",
    "pooled_need_oracle_excess_nll": "Pooled oracle",
    "other_need_excess_nll": "Other need",
    "uniform_temporal_excess_nll": "Uniform",
}
METHOD_COLORS = {
    "matched_excess_nll": "#2374AB",
    "pooled_need_oracle_excess_nll": "#2A9D55",
    "other_need_excess_nll": "#D1493F",
    "uniform_temporal_excess_nll": "#6C6577",
}
METHOD_MARKERS = {
    "matched_excess_nll": "o",
    "pooled_need_oracle_excess_nll": "s",
    "other_need_excess_nll": "^",
    "uniform_temporal_excess_nll": "D",
}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260903


def seed_for(key: str) -> int:
    digest = hashlib.sha256(key.encode()).digest()
    return BOOTSTRAP_SEED + int.from_bytes(digest[:4], "big")


def stratified_bootstrap_curve(
    curves: np.ndarray[Any, np.dtype[np.float64]],
    sources: list[str],
    *,
    seed: int,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.float64]]]:
    source_array = np.asarray(sources)
    generator = np.random.default_rng(seed)
    boot_sum = np.zeros((BOOTSTRAP_RESAMPLES, curves.shape[1]), dtype=np.float64)
    total = 0
    for source in sorted(set(sources)):
        group = curves[source_array == source]
        indices = generator.integers(0, len(group), size=(BOOTSTRAP_RESAMPLES, len(group)))
        boot_sum += group[indices].sum(axis=1)
        total += len(group)
    boot = boot_sum / total
    return np.quantile(boot, 0.025, axis=0), np.quantile(boot, 0.975, axis=0)


def load_change_curves(progressive_root: Path, label: str) -> tuple[np.ndarray[Any, Any], list[str]]:
    curves = []
    sources = []
    record_dir = progressive_root / label / "records"
    metadata_paths = sorted(record_dir.glob("*.json"))
    if len(metadata_paths) != 32:
        raise ValueError(f"{label} expected 32 progressive records, got {len(metadata_paths)}")
    for metadata_path in metadata_paths:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        arrays_path = record_dir / metadata["arrays_path"]
        if metadata["arrays_sha256"] != sha256_file(arrays_path):
            raise ValueError(f"{label}:{metadata_path.stem} progressive array hash differs")
        with np.load(arrays_path, allow_pickle=False) as saved:
            prototypes = np.asarray(saved["frame_prototypes"]).copy()
        metrics = change_statistics(torch.from_numpy(prototypes).float(), top_fraction=0.2)
        curves.append(metrics["cumulative_change_share"])
        sources.append(str(metadata["video"]["source"]))
    if {source: sources.count(source) for source in set(sources)} != {
        "collection_a": 16,
        "collection_b": 16,
    }:
        raise ValueError(f"{label} progressive source balance differs")
    return np.asarray(curves, dtype=np.float64), sources


def plot(
    progressive_root: Path,
    progressive_result: dict[str, Any],
    budget_result: dict[str, Any],
    output_png: Path,
    output_pdf: Path,
) -> None:
    figure = plt.figure(figsize=(14.6, 5.7), constrained_layout=True)
    grid = figure.add_gridspec(2, 3, height_ratios=(0.22, 1.0), width_ratios=(1.05, 1.16, 1.12))
    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    positions = (0.16, 0.50, 0.84)
    states = (
        ("Past only", r"$H_t$", "Arrival-time allocation"),
        ("Future visual context", r"$H_T$", "Persistence revision"),
        ("Question available", r"$(H_T,q)$", "Bounded working context"),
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
    for label in MODEL_LABELS:
        curves, sources = load_change_curves(progressive_root, label)
        x = np.arange(1, curves.shape[1] + 1, dtype=np.float64) / curves.shape[1]
        lower, upper = stratified_bootstrap_curve(
            curves,
            sources,
            seed=seed_for(f"{label}:all:write:cumulative_curve"),
        )
        mean = curves.mean(axis=0)
        axis_a.plot(x, mean, color=MODEL_COLORS[label], linewidth=2.2, label=MODEL_DISPLAY[label])
        axis_a.fill_between(x, lower, upper, color=MODEL_COLORS[label], alpha=0.14, linewidth=0)
        share = progressive_result["aggregates"][label]["all"]["write"]["top20_change_share"]["mean"]
        axis_a.scatter([0.2], [share], color=MODEL_COLORS[label], s=24, zorder=3)
        axis_a.annotate(
            f"{100 * share:.1f}%",
            (0.2, share),
            xytext=(7, 8 if label == "qwen3vl4b" else -13),
            textcoords="offset points",
            color=MODEL_COLORS[label],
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
    for axis, (metric, ylabel) in zip(
        retain_axes,
        (("turnover", "Top-K ranking turnover"), ("frozen_write_regret", "Frozen-ranking regret")),
    ):
        for label in MODEL_LABELS:
            for branch, linestyle, marker, context_label in (
                ("real", "-", "o", "same-video"),
                ("control", "--", "s", "cross-video"),
            ):
                summaries = [
                    progressive_result["aggregates"][label]["all"]["retain"]["0"][str(horizon)]["0.2"][
                        branch
                    ][metric]
                    for horizon in (5, 15, 30)
                ]
                means = np.asarray([row["mean"] for row in summaries])
                lows = np.asarray([row["bootstrap_95_ci"][0] for row in summaries])
                highs = np.asarray([row["bootstrap_95_ci"][1] for row in summaries])
                axis.errorbar(
                    (5, 15, 30),
                    means,
                    yerr=(means - lows, highs - means),
                    color=MODEL_COLORS[label],
                    linestyle=linestyle,
                    marker=marker,
                    linewidth=1.6,
                    markersize=4,
                    capsize=2,
                    label=f"{SHORT_DISPLAY[label]} {context_label}",
                )
        axis.set_ylabel(ylabel, fontsize=8)
        axis.set_xticks((5, 15, 30))
        axis.grid(axis="y", alpha=0.18)
        axis.set_ylim(bottom=0)
    retain_axes[0].set_title("(b) Future context revises earlier evidence")
    retain_axes[0].tick_params(labelbottom=False)
    retain_axes[1].set_xlabel("Future visual context (seconds)")
    retain_axes[0].legend(frameon=False, fontsize=6.6, ncol=2, loc="upper left")

    budget_grid = grid[1, 2].subgridspec(2, 1, hspace=0.18)
    budget_axes = [figure.add_subplot(budget_grid[index, 0]) for index in range(2)]
    budgets = np.asarray(budget_result["scope"]["frame_budgets"], dtype=np.float64)
    for axis, label in zip(budget_axes, MODEL_LABELS):
        for method in METHODS:
            summaries = [
                budget_result["aggregates"][label]["by_budget"][str(int(budget))][method] for budget in budgets
            ]
            means = np.asarray([row["mean"] for row in summaries])
            lows = np.asarray([row["bootstrap_95_ci"][0] for row in summaries])
            highs = np.asarray([row["bootstrap_95_ci"][1] for row in summaries])
            axis.plot(
                budgets,
                means,
                color=METHOD_COLORS[method],
                marker=METHOD_MARKERS[method],
                markersize=3.2,
                linewidth=1.35,
                label=METHOD_DISPLAY[method],
            )
            axis.fill_between(budgets, lows, highs, color=METHOD_COLORS[method], alpha=0.09, linewidth=0)
        axis.axhline(0, color="#555555", linewidth=0.8, linestyle="--")
        axis.axvline(9, color="#777777", linewidth=0.8, linestyle=":")
        axis.set_xscale("log", base=2)
        axis.set_xticks(budgets, tuple(str(int(value)) for value in budgets), fontsize=6.5)
        axis.get_xaxis().set_major_formatter(ScalarFormatter())
        axis.set_ylim(-0.03, 1.43)
        axis.set_ylabel("Excess NLL", fontsize=8)
        axis.grid(axis="y", alpha=0.18)
    budget_axes[0].set_title("(c) Behavioral fidelity improves with exposure")
    budget_axes[0].text(0.02, 0.93, "4B", transform=budget_axes[0].transAxes, ha="left", va="top", fontsize=8)
    budget_axes[0].tick_params(labelbottom=False)
    budget_axes[0].legend(frameon=False, fontsize=5.8, ncol=2, loc="upper right")
    budget_axes[1].text(0.99, 0.93, "8B", transform=budget_axes[1].transAxes, ha="right", va="top", fontsize=8)
    budget_axes[1].set_xlabel("Exposed frame groups (of 90)", fontsize=8)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=260, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose the final progressive-information Figure 1")
    parser.add_argument("--progressive-root", required=True)
    parser.add_argument("--progressive-result", required=True)
    parser.add_argument("--progressive-result-sha256", required=True)
    parser.add_argument("--budget-result", required=True)
    parser.add_argument("--budget-result-sha256", required=True)
    parser.add_argument("--output-png", required=True)
    parser.add_argument("--output-pdf", required=True)
    args = parser.parse_args()

    progressive_path = Path(args.progressive_result)
    budget_path = Path(args.budget_result)
    if sha256_file(progressive_path) != args.progressive_result_sha256:
        raise ValueError("progressive result SHA-256 differs from the registered artifact")
    if sha256_file(budget_path) != args.budget_result_sha256:
        raise ValueError("budget result SHA-256 differs from the audited artifact")
    progressive_result = json.loads(progressive_path.read_text(encoding="utf-8"))
    budget_result = json.loads(budget_path.read_text(encoding="utf-8"))
    if progressive_result.get("status") != "completed_validated" or not progressive_result.get("mechanical_valid"):
        raise ValueError("progressive result is not mechanically validated")
    if budget_result.get("status") != "completed_validated":
        raise ValueError("budget result is not mechanically validated")
    plot(
        Path(args.progressive_root),
        progressive_result,
        budget_result,
        Path(args.output_png),
        Path(args.output_pdf),
    )


if __name__ == "__main__":
    main()
