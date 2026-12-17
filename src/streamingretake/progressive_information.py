from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backends.qwen3vl import Qwen3VLBackendConfig
from .lifecycle_analysis import (
    DEFAULT_ANALYSIS_SECONDS,
    DEFAULT_DECODE_MAX_PIXELS,
    DEFAULT_FPS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_PREFETCH_FRAMES,
    DEFAULT_QUERY_LAYER_FRACTION,
    DEFAULT_STREAMING_ROOT,
    DEFAULT_VIDEOMME_ROOT,
    MANIFEST_SCHEMA_VERSION,
    ManifestVideo,
    Qwen3VLLifecycleBackend,
    canonical_sha256,
    load_manifest,
    sha256_file,
    stable_top_indices,
    tensor_sha256,
    top_count,
)
from .types import KVBundle
from .video import inspect_video, iter_video_frames, prefetch_map

RAW_SCHEMA_VERSION = 2
PROMPT_SCHEMA_VERSION = 2
DEFAULT_BOOTSTRAP_SEED = 20260903
DEFAULT_PROMPT_REGISTRY = Path("assets/motivation_query_prompts.json")
DEFAULT_MANIFEST = Path("outputs/motivation/unlabeled_video_manifest.json")
HORIZONS = (5, 15, 30)
TEMPORAL_GAPS = (0, 1, 2, 5)
RETAIN_FRACTIONS = (0.1, 0.2, 0.3)
FRAME_READ_FRACTIONS = (0.1, 0.2, 0.3)
TOKEN_READ_FRACTIONS = (0.05, 0.1, 0.2)
BLIND_FRAME_FRACTIONS = (0.1, 0.125, 0.15, 0.2, 0.3)
DECAY_THRESHOLDS = (0.0, 0.01, 0.05)
PILOT_VIDEO_KEYS = (
    "collection_a:videos/Real-Time Visual Understanding/sample_1/video.mp4",
    "collection_a:videos/Real-Time Visual Understanding/sample_2/video.mp4",
    "collection_b:data/-3t1rj8g6yg.mp4",
    "collection_b:data/-ApL8d6tX5U.mp4",
)


def _atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _atomic_write_npz(path: Path, **arrays: np.ndarray[Any, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def load_prompt_registry(path: Path) -> dict[str, Any]:
    registry = json.loads(path.read_text(encoding="utf-8"))
    if registry.get("schema_version") != PROMPT_SCHEMA_VERSION:
        raise ValueError("unsupported progressive-information prompt schema")
    categories = registry.get("categories", [])
    if len(categories) != 6:
        raise ValueError("prompt registry must contain exactly six categories")
    category_keys = [str(category.get("key", "")) for category in categories]
    if len(set(category_keys)) != 6 or any(not key for key in category_keys):
        raise ValueError("prompt category keys must be six unique nonempty strings")
    templates = registry.get("template_design", {}).get("templates", [])
    if len(templates) != 3 or any(template.count("{information_need}") != 1 for template in templates):
        raise ValueError("prompt registry must contain three balanced information-need templates")
    prompt_ids = []
    for category in categories:
        information_need = str(category.get("information_need", "")).strip()
        if not information_need:
            raise ValueError("every prompt category must define one information-need noun phrase")
        prompts = category.get("prompts", [])
        if len(prompts) != 3:
            raise ValueError("every prompt category must contain exactly three paraphrases")
        for prompt_index, prompt in enumerate(prompts):
            prompt_id = str(prompt.get("id", ""))
            text = str(prompt.get("text", "")).strip()
            if not prompt_id or not text:
                raise ValueError("prompt IDs and texts must be nonempty")
            if not prompt_id.startswith(f"{category['key']}_p"):
                raise ValueError(f"prompt ID does not match category: {prompt_id}")
            expected_text = str(templates[prompt_index]).format(information_need=information_need)
            if text != expected_text:
                raise ValueError(f"prompt text violates the balanced template: {prompt_id}")
            prompt_ids.append(prompt_id)
    if len(set(prompt_ids)) != 18:
        raise ValueError("prompt IDs must be globally unique")
    if registry.get("uses_benchmark_questions_answers_labels_predictions_or_accuracy") is not False:
        raise ValueError("prompt registry must explicitly reject benchmark outcomes")
    return registry


def flattened_prompts(registry: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {
            "id": str(prompt["id"]),
            "category": str(category["key"]),
            "display_name": str(category["display_name"]),
            "text": str(prompt["text"]),
        }
        for category in registry["categories"]
        for prompt in category["prompts"]
    ]


def build_pilot_manifest(
    *,
    streaming_root: Path,
    videomme_root: Path,
    metadata_max_pixels: int,
) -> dict[str, Any]:
    roots = {
        "collection_a": streaming_root.resolve(),
        "collection_b": videomme_root.resolve(),
    }
    videos = []
    for key in PILOT_VIDEO_KEYS:
        source, relative_path = key.split(":", 1)
        path = roots[source] / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"missing registered pilot video: {path}")
        info = inspect_video(path, metadata_max_pixels)
        if info.duration + 1e-6 < DEFAULT_ANALYSIS_SECONDS:
            raise ValueError(f"pilot video is shorter than 90 seconds: {path}")
        videos.append(
            asdict(
                ManifestVideo(
                    key=key,
                    source=source,
                    path=str(path.resolve()),
                    relative_path=relative_path,
                    file_sha256=sha256_file(path),
                    file_bytes=path.stat().st_size,
                    duration_seconds=info.duration,
                    width=info.width,
                    height=info.height,
                )
            )
        )
    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "selection": {
            "seed": DEFAULT_BOOTSTRAP_SEED,
            "videos_per_source": 2,
            "minimum_duration_seconds": DEFAULT_ANALYSIS_SECONDS,
            "metadata_max_pixels": metadata_max_pixels,
            "rule": "four fixed engineering videos absent from the confirmatory manifest",
            "pilot_exclusions": [],
            "uses_questions_answers_labels_or_scores": False,
            "engineering_pilot": True,
        },
        "roots": {source: str(root) for source, root in roots.items()},
        "videos": videos,
    }
    payload["identity_sha256"] = canonical_sha256(payload)
    return payload


def donor_mapping(manifest: dict[str, Any]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for source in ("collection_a", "collection_b"):
        keys = [str(video["key"]) for video in manifest["videos"] if video["source"] == source]
        if len(keys) < 2:
            raise ValueError(f"{source} requires at least two videos for cross-video control")
        for index, key in enumerate(keys):
            mapping[key] = keys[(index + 1) % len(keys)]
    if set(mapping) != {str(video["key"]) for video in manifest["videos"]}:
        raise AssertionError("donor mapping does not cover the manifest")
    if any(target == donor for target, donor in mapping.items()):
        raise AssertionError("cross-video donor mapping contains a self-pair")
    return mapping


def _normalized_prototypes(prototypes: torch.Tensor) -> torch.Tensor:
    if prototypes.ndim != 2 or prototypes.shape[0] != 90:
        raise ValueError("frame prototypes must have shape [90, hidden]")
    if not bool(torch.isfinite(prototypes).all().item()):
        raise ValueError("frame prototypes contain non-finite values")
    return torch.nn.functional.normalize(prototypes.float(), dim=-1)


def _ranking_revision(
    write_uniqueness: torch.Tensor,
    retain_uniqueness: torch.Tensor,
    candidate_indices: torch.Tensor,
    fraction: float,
) -> dict[str, Any]:
    count = top_count(write_uniqueness.numel(), fraction)
    write_local = stable_top_indices(write_uniqueness, count)
    retain_local = stable_top_indices(retain_uniqueness, count)
    write_set = set(write_local.tolist())
    retain_set = set(retain_local.tolist())
    optimal = float(retain_uniqueness.index_select(0, retain_local).sum().item())
    frozen = float(retain_uniqueness.index_select(0, write_local).sum().item())
    if optimal <= 0:
        raise ValueError("future-informed top-K uniqueness sum must be positive")
    regret = 1.0 - frozen / optimal
    if regret < -1e-5:
        raise AssertionError("arrival-time set outperformed future-informed top-K set")
    regret = max(0.0, regret)
    return {
        "fraction": fraction,
        "count": count,
        "write_selected_frames": candidate_indices.index_select(0, write_local).tolist(),
        "retain_selected_frames": candidate_indices.index_select(0, retain_local).tolist(),
        "intersection": len(write_set & retain_set),
        "turnover": 1.0 - len(write_set & retain_set) / count,
        "frozen_uniqueness_sum": frozen,
        "optimal_uniqueness_sum": optimal,
        "frozen_write_regret": regret,
    }


def retain_statistics(
    target_prototypes: torch.Tensor,
    donor_prototypes: torch.Tensor,
    *,
    horizons: Sequence[int] = HORIZONS,
    gaps: Sequence[int] = TEMPORAL_GAPS,
    fractions: Sequence[float] = RETAIN_FRACTIONS,
    decay_thresholds: Sequence[float] = DECAY_THRESHOLDS,
) -> dict[str, Any]:
    target = _normalized_prototypes(target_prototypes)
    donor = _normalized_prototypes(donor_prototypes)
    if target.shape != donor.shape:
        raise ValueError("target and donor prototype shapes differ")
    candidate_indices = torch.arange(30, 60, dtype=torch.long)
    target_similarity = target @ target.transpose(0, 1)
    donor_similarity = target @ donor.transpose(0, 1)
    output: dict[str, Any] = {
        "candidate_frames": candidate_indices.tolist(),
        "horizons": [int(value) for value in horizons],
        "gaps": [int(value) for value in gaps],
        "fractions": [float(value) for value in fractions],
        "by_gap": {},
    }
    for gap in gaps:
        if gap < 0 or gap >= 30:
            raise ValueError("temporal gap must lie in [0, 30)")
        write_values = []
        for frame_index in candidate_indices.tolist():
            past = torch.arange(frame_index - 30, frame_index - gap, dtype=torch.long)
            if past.numel() == 0:
                raise ValueError("temporal gap removed the complete past window")
            write_values.append(1.0 - target_similarity[frame_index].index_select(0, past).max())
        write_uniqueness = torch.stack(write_values).float().clamp_min(0.0)
        gap_result: dict[str, Any] = {
            "write_uniqueness": write_uniqueness.tolist(),
            "by_horizon": {},
        }
        for horizon in horizons:
            if horizon <= 0 or horizon > 30:
                raise ValueError("future horizon must lie in [1, 30]")
            real_values = []
            control_values = []
            for local_index, frame_index in enumerate(candidate_indices.tolist()):
                past_max_similarity = 1.0 - write_uniqueness[local_index]
                future_start = frame_index + gap + 1
                future_stop = frame_index + int(horizon) + 1
                if future_start < future_stop:
                    future = torch.arange(future_start, future_stop, dtype=torch.long)
                    real_max = torch.maximum(
                        past_max_similarity,
                        target_similarity[frame_index].index_select(0, future).max(),
                    )
                    control_max = torch.maximum(
                        past_max_similarity,
                        donor_similarity[frame_index].index_select(0, future).max(),
                    )
                else:
                    real_max = past_max_similarity
                    control_max = past_max_similarity
                real_values.append(1.0 - real_max)
                control_values.append(1.0 - control_max)
            real_uniqueness = torch.stack(real_values).float().clamp_min(0.0)
            control_uniqueness = torch.stack(control_values).float().clamp_min(0.0)
            if bool((real_uniqueness > write_uniqueness + 1e-6).any().item()):
                raise AssertionError("real future context increased uniqueness")
            if bool((control_uniqueness > write_uniqueness + 1e-6).any().item()):
                raise AssertionError("control future context increased uniqueness")
            real_decay = (write_uniqueness - real_uniqueness).clamp_min(0.0)
            control_decay = (write_uniqueness - control_uniqueness).clamp_min(0.0)
            real_rankings = {
                f"{fraction:g}": _ranking_revision(
                    write_uniqueness,
                    real_uniqueness,
                    candidate_indices,
                    float(fraction),
                )
                for fraction in fractions
            }
            control_rankings = {
                f"{fraction:g}": _ranking_revision(
                    write_uniqueness,
                    control_uniqueness,
                    candidate_indices,
                    float(fraction),
                )
                for fraction in fractions
            }
            deltas = {
                key: {
                    "turnover": real_rankings[key]["turnover"] - control_rankings[key]["turnover"],
                    "frozen_write_regret": real_rankings[key]["frozen_write_regret"]
                    - control_rankings[key]["frozen_write_regret"],
                }
                for key in real_rankings
            }

            def decay_summary(values: torch.Tensor) -> dict[str, Any]:
                return {
                    "values": values.tolist(),
                    "mean": float(values.mean().item()),
                    "median": float(values.median().item()),
                    "fraction_above": {
                        f"{threshold:g}": float((values > float(threshold)).float().mean().item())
                        for threshold in decay_thresholds
                    },
                }

            gap_result["by_horizon"][str(horizon)] = {
                "real_retain_uniqueness": real_uniqueness.tolist(),
                "control_retain_uniqueness": control_uniqueness.tolist(),
                "real": real_rankings,
                "control": control_rankings,
                "real_minus_control": deltas,
                "real_decay": decay_summary(real_decay),
                "control_decay": decay_summary(control_decay),
            }
        output["by_gap"][str(gap)] = gap_result
    return output


def _pairwise_sets(selections: dict[str, set[int]]) -> dict[str, Any]:
    keys = list(selections)
    if len(keys) < 2:
        raise ValueError("at least two selections are required")
    counts = {len(selection) for selection in selections.values()}
    if len(counts) != 1:
        raise ValueError("pairwise selections must have equal cardinality")
    count = counts.pop()
    pairs = []
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1 :]:
            intersection = len(selections[left] & selections[right])
            union = len(selections[left] | selections[right])
            jaccard = intersection / union
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "intersection": intersection,
                    "union": union,
                    "jaccard": jaccard,
                    "replacement_fraction": 1.0 - intersection / count,
                }
            )
    return {
        "count": count,
        "pairs": pairs,
        "mean_pairwise_jaccard": float(np.mean([row["jaccard"] for row in pairs])),
        "mean_replacement_fraction": float(np.mean([row["replacement_fraction"] for row in pairs])),
        "union_size": len(set().union(*selections.values())),
        "union_multiplier": len(set().union(*selections.values())) / count,
    }


def frame_group_query_scores(
    query_scores: torch.Tensor,
    frame_token_counts: Sequence[int],
) -> tuple[torch.Tensor, torch.Tensor]:
    if query_scores.ndim != 2 or query_scores.shape[0] != 18:
        raise ValueError("query scores must have shape [18, visual_tokens]")
    if len(frame_token_counts) != 90 or sum(frame_token_counts) != query_scores.shape[1]:
        raise ValueError("frame token counts do not align with query scores")
    if any(count <= 0 for count in frame_token_counts):
        raise ValueError("frame token counts must be positive")
    if not bool(torch.isfinite(query_scores).all().item()):
        raise ValueError("query scores contain non-finite values")
    summed = torch.empty((query_scores.shape[0], len(frame_token_counts)), dtype=torch.float32)
    meaned = torch.empty_like(summed)
    offset = 0
    for frame_index, count in enumerate(frame_token_counts):
        values = query_scores[:, offset : offset + count].float()
        summed[:, frame_index] = values.sum(dim=-1)
        meaned[:, frame_index] = values.mean(dim=-1)
        offset += count
    if bool((summed.sum(dim=-1) <= 0).any().item()):
        raise ValueError("frame-group query scores must have positive total mass")
    summed = summed / summed.sum(dim=-1, keepdim=True)
    meaned = meaned / meaned.sum(dim=-1, keepdim=True)
    return summed, meaned


def _category_indices(prompts: Sequence[dict[str, str]]) -> dict[str, list[int]]:
    categories: dict[str, list[int]] = {}
    for index, prompt in enumerate(prompts):
        categories.setdefault(prompt["category"], []).append(index)
    if len(categories) != 6 or any(len(indices) != 3 for indices in categories.values()):
        raise ValueError("flattened prompts must contain six categories with three prompts each")
    return categories


def read_statistics(
    query_scores: torch.Tensor,
    frame_token_counts: Sequence[int],
    prompts: Sequence[dict[str, str]],
    *,
    primary_frame_fraction: float = 0.1,
    frame_fractions: Sequence[float] = FRAME_READ_FRACTIONS,
    token_fractions: Sequence[float] = TOKEN_READ_FRACTIONS,
    blind_fractions: Sequence[float] = BLIND_FRAME_FRACTIONS,
) -> dict[str, Any]:
    if len(prompts) != 18:
        raise ValueError("read analysis requires exactly 18 registered prompts")
    prompt_ids = [prompt["id"] for prompt in prompts]
    if len(set(prompt_ids)) != 18:
        raise ValueError("read-analysis prompt IDs must be unique")
    categories = _category_indices(prompts)
    category_keys = list(categories)
    frame_sum, frame_mean = frame_group_query_scores(query_scores, frame_token_counts)

    aggregation_equivalence: dict[str, bool] = {}
    for fraction in frame_fractions:
        count = top_count(90, float(fraction))
        aggregation_equivalence[f"{fraction:g}"] = all(
            torch.equal(stable_top_indices(frame_sum[row], count), stable_top_indices(frame_mean[row], count))
            for row in range(18)
        )
    if not all(aggregation_equivalence.values()):
        raise ValueError("sum and mean frame aggregation produce different registered top sets")

    primary_count = top_count(90, primary_frame_fraction)
    prompt_selections = {
        prompt_ids[index]: set(stable_top_indices(frame_sum[index], primary_count).tolist()) for index in range(18)
    }
    within_rows = []
    between_rows = []
    for left_index in range(18):
        for right_index in range(left_index + 1, 18):
            left = prompts[left_index]
            right = prompts[right_index]
            left_set = prompt_selections[left["id"]]
            right_set = prompt_selections[right["id"]]
            jaccard = len(left_set & right_set) / len(left_set | right_set)
            row = {
                "left": left["id"],
                "right": right["id"],
                "left_category": left["category"],
                "right_category": right["category"],
                "jaccard": jaccard,
            }
            if left["category"] == right["category"]:
                within_rows.append(row)
            else:
                between_rows.append(row)
    if len(within_rows) != 18 or len(between_rows) != 135:
        raise AssertionError("semantic-control pair counts are incorrect")
    within_mean = float(np.mean([row["jaccard"] for row in within_rows]))
    between_mean = float(np.mean([row["jaccard"] for row in between_rows]))

    category_frame_scores = torch.stack(
        [frame_sum.index_select(0, torch.tensor(indices)).mean(dim=0) for indices in categories.values()]
    )
    category_frame_scores = category_frame_scores / category_frame_scores.sum(dim=-1, keepdim=True)
    frame_results: dict[str, Any] = {}
    primary_category_selections: dict[str, set[int]] | None = None
    for fraction in frame_fractions:
        count = top_count(90, float(fraction))
        selections = {
            key: set(stable_top_indices(category_frame_scores[index], count).tolist())
            for index, key in enumerate(category_keys)
        }
        pairwise = _pairwise_sets(selections)
        mutation_capture = torch.ones((6, 6), dtype=torch.float32)
        mutation_regret = torch.zeros((6, 6), dtype=torch.float32)
        for source_index, source_key in enumerate(category_keys):
            source_frames = torch.tensor(sorted(selections[source_key]), dtype=torch.long)
            for target_index, target_key in enumerate(category_keys):
                target_frames = torch.tensor(sorted(selections[target_key]), dtype=torch.long)
                denominator = category_frame_scores[target_index].index_select(0, target_frames).sum()
                numerator = category_frame_scores[target_index].index_select(0, source_frames).sum()
                capture = float((numerator / denominator).item())
                if capture > 1.0 + 1e-5:
                    raise AssertionError("non-oracle query set exceeds target query top-K mass")
                capture = min(1.0, capture)
                mutation_capture[source_index, target_index] = capture
                mutation_regret[source_index, target_index] = 1.0 - capture
        off_diagonal = mutation_regret[~torch.eye(6, dtype=torch.bool)]
        frame_results[f"{fraction:g}"] = {
            "fraction": float(fraction),
            "selected_indices": {key: sorted(selection) for key, selection in selections.items()},
            **pairwise,
            "mutation_capture_matrix": mutation_capture.tolist(),
            "mutation_regret_matrix": mutation_regret.tolist(),
            "mean_mutation_regret": float(off_diagonal.mean().item()),
        }
        if math.isclose(float(fraction), primary_frame_fraction):
            primary_category_selections = selections
    if primary_category_selections is None:
        raise ValueError("primary frame fraction is absent from frame-fraction sensitivity")

    blind_score = category_frame_scores.mean(dim=0)
    blind_results: dict[str, Any] = {}
    for fraction in blind_fractions:
        count = top_count(90, float(fraction))
        selected = set(stable_top_indices(blind_score, count).tolist())
        selected_tensor = torch.tensor(sorted(selected), dtype=torch.long)
        relative_mass = {}
        oracle_set_recall = {}
        for category_index, key in enumerate(category_keys):
            oracle = primary_category_selections[key]
            oracle_tensor = torch.tensor(sorted(oracle), dtype=torch.long)
            denominator = category_frame_scores[category_index].index_select(0, oracle_tensor).sum()
            numerator = category_frame_scores[category_index].index_select(0, selected_tensor).sum()
            relative_mass[key] = float((numerator / denominator).item())
            oracle_set_recall[key] = len(selected & oracle) / len(oracle)
        blind_results[f"{fraction:g}"] = {
            "requested_fraction": float(fraction),
            "selected_count": count,
            "effective_budget_multiplier": count / primary_count,
            "selected_indices": sorted(selected),
            "relative_attention_mass": relative_mass,
            "mean_relative_attention_mass": float(np.mean(list(relative_mass.values()))),
            "oracle_set_recall": oracle_set_recall,
            "mean_oracle_set_recall": float(np.mean(list(oracle_set_recall.values()))),
        }

    normalized_token_scores = query_scores.float() / query_scores.float().sum(dim=-1, keepdim=True)
    category_token_scores = torch.stack(
        [normalized_token_scores.index_select(0, torch.tensor(indices)).mean(dim=0) for indices in categories.values()]
    )
    token_results: dict[str, Any] = {}
    for fraction in token_fractions:
        count = top_count(query_scores.shape[1], float(fraction))
        selections = {
            key: set(stable_top_indices(category_token_scores[index], count).tolist())
            for index, key in enumerate(category_keys)
        }
        token_results[f"{fraction:g}"] = {
            "fraction": float(fraction),
            "selected_indices": {key: sorted(selection) for key, selection in selections.items()},
            **_pairwise_sets(selections),
        }

    return {
        "prompt_ids": prompt_ids,
        "category_keys": category_keys,
        "frame_aggregation": "sum_then_full_history_normalization",
        "sum_mean_top_set_equivalence": aggregation_equivalence,
        "frame_scores": frame_sum.tolist(),
        "category_frame_scores": category_frame_scores.tolist(),
        "semantic_paraphrase_control": {
            "primary_fraction": primary_frame_fraction,
            "count": primary_count,
            "within_pairs": within_rows,
            "between_pairs": between_rows,
            "mean_within_jaccard": within_mean,
            "mean_between_jaccard": between_mean,
            "delta_jaccard": within_mean - between_mean,
        },
        "frame_fractions": frame_results,
        "blind_read": blind_results,
        "token_fractions": token_results,
    }


def _record_stem(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:20]


def _git_state(worktree: Path) -> tuple[str, bool]:
    revision = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(worktree), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    dirty = bool(
        subprocess.check_output(
            ["git", "-c", "safe.directory=*", "-C", str(worktree), "status", "--porcelain"],
            text=True,
        )
    )
    return revision, dirty


def _collection_config(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    registry: dict[str, Any],
) -> dict[str, Any]:
    worktree = Path(__file__).resolve().parents[2]
    revision, dirty = _git_state(worktree)
    prompts = flattened_prompts(registry)
    return {
        "schema_version": RAW_SCHEMA_VERSION,
        "source_revision": revision,
        "source_dirty": dirty,
        "manifest_path": str(Path(args.manifest).resolve()),
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "manifest_identity_sha256": manifest["identity_sha256"],
        "prompt_registry_path": str(Path(args.prompt_registry).resolve()),
        "prompt_registry_sha256": sha256_file(Path(args.prompt_registry)),
        "query_prompts": prompts,
        "model": str(Path(args.model).resolve()),
        "model_label": args.model_label,
        "device": args.device,
        "physical_gpu_id": args.physical_gpu_id,
        "dtype": args.dtype,
        "fps": args.fps,
        "analysis_seconds": args.analysis_seconds,
        "max_pixels": args.max_pixels,
        "decode_max_pixels": args.decode_max_pixels,
        "prefetch_frames": args.prefetch_frames,
        "image_processor_pixel_contract": args.image_processor_pixel_contract,
        "temporal_patch_mode": "single",
        "preserve_visual_mrope": True,
        "retain_frame_controls": True,
        "encode_frame_timestamps": False,
        "qwen3_prerope_key_mode": args.qwen3_prerope_key_mode,
        "query_attention_long_term_fraction": args.query_attention_long_term_fraction,
        "frame_group_attention_aggregation": "sum_then_full_history_normalization",
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
        "streamingretake_admission_or_eviction_active": False,
    }


def _validate_or_write_run_config(output: Path, config: dict[str, Any]) -> None:
    path = output / "run.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("existing progressive-information output has a different configuration")
    else:
        _atomic_write_json(path, config)
    signature = canonical_sha256(config)
    signature_path = output / "config.signature"
    if signature_path.exists() and signature_path.read_text(encoding="ascii").strip() != signature:
        raise ValueError("existing progressive-information signature does not match run configuration")
    if not signature_path.exists():
        signature_path.write_text(signature + "\n", encoding="ascii")


def collect_video(
    video: dict[str, Any],
    backend: Qwen3VLLifecycleBackend,
    prompts: Sequence[dict[str, str]],
    *,
    fps: float,
    analysis_seconds: float,
    decode_max_pixels: int,
    prefetch_frames: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    started = time.perf_counter()
    info, iterator = iter_video_frames(
        Path(video["path"]),
        fps,
        decode_max_pixels,
        end_time=analysis_seconds,
    )
    prepared = prefetch_map(
        iterator,
        lambda item: (item[0], backend.prepare_frame(item[1])),
        prefetch_frames,
    )
    past = KVBundle(())
    global_visual_indices: list[torch.Tensor] = []
    prototypes: list[torch.Tensor] = []
    timestamps: list[float] = []
    frame_token_counts: list[int] = []
    grid_shapes: list[list[int]] = []
    full_offset = 0
    rope_position = 0
    for frame_index, (timestamp, prepared_frame) in enumerate(prepared):
        features = backend.encode_prepared_frame(prepared_frame)
        features.validate()
        bundle, visual_local_indices, rope_position = backend.append_uncompressed_frame(
            features,
            past,
            frame_index=frame_index,
        )
        global_visual_indices.append(visual_local_indices + full_offset)
        past = KVBundle.concatenate((past, bundle))
        full_offset += bundle.tokens
        prototypes.append(features.tokens.detach().float().mean(dim=0).cpu())
        timestamps.append(float(timestamp))
        frame_token_counts.append(int(features.tokens.shape[0]))
        grid_shapes.append([int(features.grid_hw[0]), int(features.grid_hw[1])])
        del features, bundle

    expected_frames = round(analysis_seconds * fps)
    if len(timestamps) != expected_frames:
        raise ValueError(f"{video['key']} produced {len(timestamps)} frames, expected {expected_frames}")
    if len(set(frame_token_counts)) != 1:
        raise ValueError(f"{video['key']} changed visual token count within its prefix")
    if any(grid != grid_shapes[0] for grid in grid_shapes):
        raise ValueError(f"{video['key']} changed visual grid within its prefix")
    visual_indices = torch.cat(global_visual_indices).to(backend.device)
    visual_cache = past.select(visual_indices)
    if visual_cache.tokens != sum(frame_token_counts):
        raise AssertionError("visual cache does not align with frame groups")
    del past, global_visual_indices, visual_indices
    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()

    query_rows = []
    query_telemetry: dict[str, Any] = {}
    for prompt in prompts:
        score, telemetry = backend.score_query_attention(prompt["text"], (visual_cache,))
        if score.shape != (visual_cache.tokens,):
            raise AssertionError("query score does not align with visual cache")
        query_rows.append(score.detach().float().cpu())
        query_telemetry[prompt["id"]] = telemetry
        del score
    query_scores = torch.stack(query_rows)
    prototype_tensor = torch.stack(prototypes).float()
    arrays = {
        "frame_prototypes": prototype_tensor.numpy(),
        "timestamps": np.asarray(timestamps, dtype=np.float64),
        "frame_token_counts": np.asarray(frame_token_counts, dtype=np.int64),
        "query_scores": query_scores.numpy(),
    }
    metadata = {
        "schema_version": RAW_SCHEMA_VERSION,
        "video": dict(video),
        "decoded_video": {
            "duration_seconds": info.duration,
            "width": info.width,
            "height": info.height,
            "output_width": info.output_width,
            "output_height": info.output_height,
        },
        "frames": len(timestamps),
        "visual_tokens": visual_cache.tokens,
        "frame_token_count": frame_token_counts[0],
        "grid_shapes": grid_shapes,
        "query_ids": [prompt["id"] for prompt in prompts],
        "query_categories": [prompt["category"] for prompt in prompts],
        "query_score_sha256": {
            prompt["id"]: tensor_sha256(query_scores[index]) for index, prompt in enumerate(prompts)
        },
        "query_telemetry": query_telemetry,
        "rope_position": rope_position,
        "wall_seconds": time.perf_counter() - started,
    }
    del visual_cache, query_rows, query_scores, prototype_tensor, prototypes
    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
    return metadata, arrays


def collect(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    registry = load_prompt_registry(Path(args.prompt_registry))
    prompts = flattened_prompts(registry)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = _collection_config(args, manifest, registry)
    _validate_or_write_run_config(output, config)
    if config["source_dirty"]:
        raise ValueError("progressive-information collection requires a clean source worktree")
    backend = Qwen3VLLifecycleBackend(
        Qwen3VLBackendConfig(
            model_path=args.model,
            device=args.device,
            dtype=args.dtype,
            max_pixels=args.max_pixels,
            image_processor_pixel_contract=args.image_processor_pixel_contract,
            preserve_visual_mrope=True,
            retain_frame_controls=True,
            encode_frame_timestamps=False,
            temporal_patch_mode="single",
            prerope_key_mode=args.qwen3_prerope_key_mode,
            reduce_probe_attention=False,
            query_attention_long_term_fraction=args.query_attention_long_term_fraction,
        )
    )
    videos = list(manifest["videos"])
    if args.keys:
        requested = set(args.keys)
        videos = [video for video in videos if video["key"] in requested]
        missing = requested - {video["key"] for video in videos}
        if missing:
            raise ValueError(f"requested video keys are absent from manifest: {sorted(missing)}")
    if args.limit:
        videos = videos[: args.limit]
    records_dir = output / "records"
    records_dir.mkdir(exist_ok=True)
    for index, video in enumerate(videos, start=1):
        stem = _record_stem(video["key"])
        metadata_path = records_dir / f"{stem}.json"
        arrays_path = records_dir / f"{stem}.npz"
        if metadata_path.exists() or arrays_path.exists():
            if not metadata_path.exists() or not arrays_path.exists():
                raise ValueError(f"partial record exists for {video['key']}")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if metadata.get("video", {}).get("key") != video["key"]:
                raise ValueError(f"record stem collision for {video['key']}")
            if metadata.get("arrays_sha256") != sha256_file(arrays_path):
                raise ValueError(f"saved arrays failed SHA-256 validation for {video['key']}")
            print(f"[{index}/{len(videos)}] resume {video['key']}", flush=True)
            continue
        print(f"[{index}/{len(videos)}] collect {video['key']}", flush=True)
        metadata, arrays = collect_video(
            video,
            backend,
            prompts,
            fps=args.fps,
            analysis_seconds=args.analysis_seconds,
            decode_max_pixels=args.decode_max_pixels,
            prefetch_frames=args.prefetch_frames,
        )
        _atomic_write_npz(arrays_path, **arrays)
        metadata["arrays_path"] = arrays_path.name
        metadata["arrays_sha256"] = sha256_file(arrays_path)
        _atomic_write_json(metadata_path, metadata)
        print(
            f"[{index}/{len(videos)}] done {video['key']} frames={metadata['frames']} "
            f"visual_tokens={metadata['visual_tokens']} wall={metadata['wall_seconds']:.1f}s",
            flush=True,
        )
    if not args.keys and not args.limit:
        expected_stems = {_record_stem(video["key"]) for video in manifest["videos"]}
        actual_stems = {path.stem for path in records_dir.glob("*.json")}
        if actual_stems != expected_stems:
            raise ValueError("full collection record set does not match manifest")
        (output / "completed_at_utc.txt").write_text(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
            encoding="ascii",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Final progressive-information preliminary analysis")
    subparsers = parser.add_subparsers(dest="command", required=True)
    pilot = subparsers.add_parser("build-pilot-manifest")
    pilot.add_argument("--streaming-root", default=str(DEFAULT_STREAMING_ROOT))
    pilot.add_argument("--videomme-root", default=str(DEFAULT_VIDEOMME_ROOT))
    pilot.add_argument("--metadata-max-pixels", type=int, default=DEFAULT_DECODE_MAX_PIXELS)
    pilot.add_argument("--output", required=True)

    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    collect_parser.add_argument("--prompt-registry", default=str(DEFAULT_PROMPT_REGISTRY))
    collect_parser.add_argument("--model", required=True)
    collect_parser.add_argument("--model-label", required=True, choices=("qwen3vl4b", "qwen3vl8b"))
    collect_parser.add_argument("--output", required=True)
    collect_parser.add_argument("--device", default="cuda:0")
    collect_parser.add_argument("--physical-gpu-id", required=True)
    collect_parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    collect_parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    collect_parser.add_argument("--analysis-seconds", type=float, default=DEFAULT_ANALYSIS_SECONDS)
    collect_parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    collect_parser.add_argument("--decode-max-pixels", type=int, default=DEFAULT_DECODE_MAX_PIXELS)
    collect_parser.add_argument("--prefetch-frames", type=int, default=DEFAULT_PREFETCH_FRAMES)
    collect_parser.add_argument("--image-processor-pixel-contract", default="explicit_min_max_v1")
    collect_parser.add_argument("--qwen3-prerope-key-mode", default="inverse_bf16_v0")
    collect_parser.add_argument(
        "--query-attention-long-term-fraction",
        type=float,
        default=DEFAULT_QUERY_LAYER_FRACTION,
    )
    collect_parser.add_argument("--keys", nargs="*")
    collect_parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build-pilot-manifest":
        payload = build_pilot_manifest(
            streaming_root=Path(args.streaming_root),
            videomme_root=Path(args.videomme_root),
            metadata_max_pixels=args.metadata_max_pixels,
        )
        output = Path(args.output)
        _atomic_write_json(output, payload)
        print(
            json.dumps(
                {
                    "output": str(output),
                    "videos": len(payload["videos"]),
                    "identity": payload["identity_sha256"],
                },
                indent=2,
            )
        )
    elif args.command == "collect":
        collect(args)
    else:
        raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    main()
