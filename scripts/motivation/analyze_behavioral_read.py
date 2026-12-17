#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamingretake.behavioral_read import cross_fitted_selections, summarize_behavioral_losses
from streamingretake.lifecycle_analysis import canonical_sha256, load_manifest, sha256_file
from streamingretake.progressive_information import (
    _atomic_write_json,
    _record_stem,
    flattened_prompts,
    load_prompt_registry,
)

MODEL_LABELS = ("qwen3vl4b", "qwen3vl8b")
MODEL_DISPLAY = {"qwen3vl4b": "Qwen3-VL-4B", "qwen3vl8b": "Qwen3-VL-8B"}
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20260903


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
        raise ValueError("bootstrap values do not align with finite video-level observations")
    strata = [np.flatnonzero(np.asarray(sources) == source) for source in sorted(set(sources))]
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
    return {
        "mean": mean,
        "bootstrap_95_ci": list(interval),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "source_means": {
            source: float(array[np.asarray(sources) == source].mean()) for source in sorted(set(sources))
        },
        "videos": int(array.size),
    }


def _assert_close(actual: float, expected: float, label: str, tolerance: float = 1e-8) -> None:
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise ValueError(f"{label} differs: actual={actual}, expected={expected}")


def validate_model(
    model_dir: Path,
    label: str,
    manifest: dict[str, Any],
    prompts: list[dict[str, str]],
    *,
    expected_revision: str,
    expected_videos: int,
    expected_videos_per_source: int,
) -> list[dict[str, Any]]:
    if not (model_dir / "completed_at_utc.txt").is_file():
        raise ValueError(f"{label} lacks a completion marker")
    config = json.loads((model_dir / "run.json").read_text(encoding="utf-8"))
    signature = (model_dir / "config.signature").read_text(encoding="ascii").strip()
    if canonical_sha256(config) != signature:
        raise ValueError(f"{label} run signature is invalid")
    required_config = {
        "source_revision": expected_revision,
        "source_dirty": False,
        "model_label": label,
        "fps": 1.0,
        "analysis_seconds": 90.0,
        "max_pixels": 357376,
        "decode_max_pixels": 552960,
        "image_processor_pixel_contract": "explicit_min_max_v1",
        "qwen3_prerope_key_mode": "direct_hook_v1",
        "temporal_patch_mode": "single",
        "preserve_visual_mrope": True,
        "retain_frame_controls": True,
        "encode_frame_timestamps": False,
        "reference_generation": "greedy",
        "reference_max_new_tokens": 16,
        "behavioral_metric": "mean_teacher_forced_token_nll_delta",
        "cache_execution": "preserve_original_post_rope_full_history_v1",
        "frame_budget": 9,
        "mismatch_aggregation": "all_five_other_information_needs",
        "uses_streamingretake_query_attention_scorer": False,
        "uses_streamingretake_admission_or_eviction": False,
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
        "engineering_prompt_ids": [],
        "engineering_intervention_frames": [],
    }
    for key, expected in required_config.items():
        if config.get(key) != expected:
            raise ValueError(f"{label} changed registered setting {key}: {config.get(key)!r}")
    if config.get("manifest_identity_sha256") != manifest["identity_sha256"]:
        raise ValueError(f"{label} manifest identity changed")

    records_dir = model_dir / "records"
    expected_by_stem = {_record_stem(video["key"]): video for video in manifest["videos"]}
    actual_stems = {path.stem for path in records_dir.glob("*.json")}
    if actual_stems != set(expected_by_stem):
        raise ValueError(f"{label} record IDs differ from the registered manifest")
    rows = []
    category_keys = list(dict.fromkeys(prompt["category"] for prompt in prompts))
    category_column = {key: index for index, key in enumerate(category_keys)}
    for stem, video in expected_by_stem.items():
        metadata_path = records_dir / f"{stem}.json"
        arrays_path = records_dir / f"{stem}.npz"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("status") != "completed" or metadata.get("config_signature") != signature:
            raise ValueError(f"{label}:{video['key']} is not a signed completed record")
        if metadata.get("video", {}).get("key") != video["key"]:
            raise ValueError(f"{label}:{stem} video identity differs")
        if metadata.get("arrays_sha256") != sha256_file(arrays_path):
            raise ValueError(f"{label}:{video['key']} array hash differs")
        if metadata.get("frames") != 90 or metadata.get("control_tokens") != 180:
            raise ValueError(f"{label}:{video['key']} frame/control layout differs")
        if metadata.get("full_cache_tokens") != metadata.get("visual_tokens") + 180:
            raise ValueError(f"{label}:{video['key']} full-cache accounting differs")
        checks = metadata.get("mechanical_checks", {})
        if checks.get("uses_query_attention_scorer") is not False:
            raise ValueError(f"{label}:{video['key']} used the forbidden query-attention scorer")
        if checks.get("visual_mask_preserves_all_control_tokens") is not True:
            raise ValueError(f"{label}:{video['key']} did not preserve controls")
        if float(checks.get("max_all_visible_mask_nll_delta", math.inf)) > 1e-4:
            raise ValueError(f"{label}:{video['key']} failed the all-visible mask identity gate")
        if len(metadata.get("references", {})) != 18:
            raise ValueError(f"{label}:{video['key']} lacks behavioral references")

        with np.load(arrays_path, allow_pickle=False) as saved:
            arrays = {key: np.asarray(saved[key]).copy() for key in saved.files}
        lengths = arrays["reference_lengths"]
        if lengths.shape != (18,) or bool((lengths < 1).any()) or bool((lengths > 16).any()):
            raise ValueError(f"{label}:{video['key']} reference lengths differ")
        if arrays["influence"].shape != (18, 90) or not np.isfinite(arrays["influence"]).all():
            raise ValueError(f"{label}:{video['key']} influence matrix is incomplete")
        mismatch = arrays["mismatched_nll"]
        if mismatch.shape != (18, 6):
            raise ValueError(f"{label}:{video['key']} mismatch matrix shape differs")
        for prompt_index, prompt in enumerate(prompts):
            finite_columns = set(np.flatnonzero(np.isfinite(mismatch[prompt_index])).tolist())
            expected_columns = set(range(6)) - {category_column[prompt["category"]]}
            if finite_columns != expected_columns:
                raise ValueError(f"{label}:{video['key']} mismatch coverage differs for {prompt['id']}")

        recomputed = summarize_behavioral_losses(
            arrays["full_nll"],
            arrays["matched_nll"],
            arrays["query_blind_nll"],
            mismatch,
        )
        for key in (
            "mean_full_nll",
            "mean_matched_fidelity_loss",
            "mean_query_blind_fidelity_loss",
            "mean_mismatched_fidelity_loss",
            "query_blind_minus_matched",
            "mismatched_minus_matched",
        ):
            _assert_close(float(metadata["metrics"][key]), float(recomputed[key]), f"{label}:{video['key']}:{key}")

        expected_folds = cross_fitted_selections(arrays["influence"], prompts, 9)
        saved_folds = {row["held_out_prompt_id"]: row for row in metadata.get("folds", [])}
        if len(saved_folds) != 18:
            raise ValueError(f"{label}:{video['key']} does not contain 18 cross-fit folds")
        for fold in expected_folds:
            saved = saved_folds[fold.held_out_prompt_id]
            if saved["matched_frames"] != list(fold.matched_frames):
                raise ValueError(f"{label}:{video['key']} matched selection differs")
            if saved["query_blind_frames"] != list(fold.query_blind_frames):
                raise ValueError(f"{label}:{video['key']} blind selection differs")
            expected_mismatch = {key: list(value) for key, value in fold.mismatched_frames.items()}
            if saved["mismatched_frames"] != expected_mismatch:
                raise ValueError(f"{label}:{video['key']} mismatched selections differ")
        rows.append(
            {
                "key": video["key"],
                "source": video["source"],
                "matched_loss": float(recomputed["mean_matched_fidelity_loss"]),
                "blind_loss": float(recomputed["mean_query_blind_fidelity_loss"]),
                "mismatched_loss": float(recomputed["mean_mismatched_fidelity_loss"]),
                "blind_advantage": float(recomputed["query_blind_minus_matched"]),
                "mismatched_advantage": float(recomputed["mismatched_minus_matched"]),
                "mean_influence": float(arrays["influence"].mean()),
                "positive_influence_fraction": float((arrays["influence"] > 0).mean()),
                "reference_truncation_fraction": float((lengths == 16).mean()),
                "full_cache_tokens": int(metadata["full_cache_tokens"]),
            }
        )
    if len(rows) != expected_videos:
        raise ValueError(f"{label} expected {expected_videos} videos, got {len(rows)}")
    if {source: sum(row["source"] == source for row in rows) for source in {row["source"] for row in rows}} != {
        "collection_a": expected_videos_per_source,
        "collection_b": expected_videos_per_source,
    }:
        raise ValueError(f"{label} source balance differs")
    return rows


def aggregate(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    sources = [row["source"] for row in rows]
    result = {}
    for key in (
        "matched_loss",
        "blind_loss",
        "mismatched_loss",
        "blind_advantage",
        "mismatched_advantage",
        "mean_influence",
        "positive_influence_fraction",
        "reference_truncation_fraction",
        "full_cache_tokens",
    ):
        result[key] = summarize_metric([float(row[key]) for row in rows], sources, f"{label}:{key}")
    return result


def plot_result(aggregates: dict[str, Any], output_png: Path, output_pdf: Path) -> None:
    colors = {"qwen3vl4b": "#2374AB", "qwen3vl8b": "#D1493F"}
    figure, axis = plt.subplots(figsize=(5.2, 3.7), constrained_layout=True)
    x = np.arange(2)
    width = 0.34
    for model_index, label in enumerate(MODEL_LABELS):
        summaries = [aggregates[label]["blind_advantage"], aggregates[label]["mismatched_advantage"]]
        means = np.asarray([summary["mean"] for summary in summaries])
        lows = np.asarray([summary["bootstrap_95_ci"][0] for summary in summaries])
        highs = np.asarray([summary["bootstrap_95_ci"][1] for summary in summaries])
        axis.bar(
            x + (model_index - 0.5) * width,
            means,
            width,
            color=colors[label],
            label=MODEL_DISPLAY[label],
            yerr=(means - lows, highs - means),
            capsize=3,
        )
    axis.axhline(0, color="#666666", linestyle="--", linewidth=1)
    axis.set_xticks(x, ("Pooled oracle\nminus matched", "Other need\nminus matched"))
    axis.set_ylabel("Mean NLL difference (positive favors matched)")
    axis.set_title("Behavioral fidelity at a fixed 9-frame budget")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.18)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_png, dpi=260, bbox_inches="tight")
    figure.savefig(output_pdf, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and analyze behavioral Read intervention records")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-registry", required=True)
    parser.add_argument("--expected-revision", required=True)
    parser.add_argument("--expected-videos", type=int, default=32)
    parser.add_argument("--expected-videos-per-source", type=int, default=16)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.expected_videos != 2 * args.expected_videos_per_source:
        parser.error("--expected-videos must equal twice --expected-videos-per-source")

    manifest = load_manifest(Path(args.manifest))
    registry = load_prompt_registry(Path(args.prompt_registry))
    prompts = flattened_prompts(registry)
    input_root = Path(args.input_root)
    rows = {
        label: validate_model(
            input_root / label,
            label,
            manifest,
            prompts,
            expected_revision=args.expected_revision,
            expected_videos=args.expected_videos,
            expected_videos_per_source=args.expected_videos_per_source,
        )
        for label in MODEL_LABELS
    }
    aggregates = {label: aggregate(rows[label], label) for label in MODEL_LABELS}
    gates = {
        label: {
            "matched_better_than_query_blind": aggregates[label]["blind_advantage"]["bootstrap_95_ci"][0] > 0,
            "matched_better_than_mismatched": aggregates[label]["mismatched_advantage"]["bootstrap_95_ci"][0] > 0,
        }
        for label in MODEL_LABELS
    }
    all_gates = all(value for model in gates.values() for value in model.values())
    output = Path(args.output)
    figures = output / "figures"
    plot_result(
        aggregates,
        figures / "behavioral_support.png",
        figures / "behavioral_support.pdf",
    )
    result = {
        "schema_version": 1,
        "status": "completed_validated",
        "story_status": (
            "full_behavioral_read_claim_supported"
            if all_gates
            else "behavioral_read_claim_requires_revision"
        ),
        "completed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {
            "runtime_revision": args.expected_revision,
            "manifest_identity_sha256": manifest["identity_sha256"],
            "prompt_registry_sha256": sha256_file(Path(args.prompt_registry)),
        },
        "scope": {
            "models": list(MODEL_LABELS),
            "videos_per_model": args.expected_videos,
            "videos_per_source": args.expected_videos_per_source,
            "prompts_per_video": 18,
            "frame_interventions_per_prompt": 90,
            "frame_budget": 9,
            "uses_query_attention_scorer": False,
            "uses_benchmark_outcomes": False,
        },
        "aggregates": aggregates,
        "claim_gates": gates,
        "all_claim_gates_pass": all_gates,
        "video_rows": rows,
        "artifacts": {
            "figure_png": str(figures / "behavioral_support.png"),
            "figure_pdf": str(figures / "behavioral_support.pdf"),
        },
    }
    _atomic_write_json(output / "result.json", result)
    summary_lines = [
        "# Query-Conditioned Behavioral Support",
        "",
        "| Model | Matched loss | Pooled-need oracle loss | Other-need loss | Pooled - matched | Other - matched |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label in MODEL_LABELS:
        row = aggregates[label]
        summary_lines.append(
            f"| {MODEL_DISPLAY[label]} | {row['matched_loss']['mean']:.4f} | "
            f"{row['blind_loss']['mean']:.4f} | {row['mismatched_loss']['mean']:.4f} | "
            f"{row['blind_advantage']['mean']:.4f} "
            f"[{row['blind_advantage']['bootstrap_95_ci'][0]:.4f}, "
            f"{row['blind_advantage']['bootstrap_95_ci'][1]:.4f}] | "
            f"{row['mismatched_advantage']['mean']:.4f} "
            f"[{row['mismatched_advantage']['bootstrap_95_ci'][0]:.4f}, "
            f"{row['mismatched_advantage']['bootstrap_95_ci'][1]:.4f}] |"
        )
    summary_lines.extend(
        [
            "",
            "Positive paired differences favor need-matched behavioral evidence.",
            (
                "The cross-fitted pooled-need oracle is built over all six information needs "
                "and does not change with the held-out need."
            ),
            "The result is self-consistency evidence, not ground-truth accuracy.",
            "",
            "## Claim gates",
            "",
        ]
    )
    for label in MODEL_LABELS:
        for gate, passed in gates[label].items():
            summary_lines.append(f"- `{label}.{gate}`: {'pass' if passed else 'fail'}")
    (output / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    (output / "completed_at_utc.txt").write_text(
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
        encoding="ascii",
    )
    print(json.dumps({"status": result["status"], "story_status": result["story_status"], "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
