from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backends.qwen3vl import Qwen3VLBackendConfig
from .behavioral_read import (
    BEHAVIORAL_SYSTEM_PROMPT,
    MODEL_LABELS,
    BehavioralReadBackend,
    _category_prompt_indices,
    _encode_full_history,
    cross_fitted_selections,
    visual_visibility_mask,
)
from .lifecycle_analysis import (
    DEFAULT_PREFETCH_FRAMES,
    canonical_sha256,
    load_manifest,
    sha256_file,
)
from .progressive_information import (
    DEFAULT_MANIFEST,
    DEFAULT_PROMPT_REGISTRY,
    _atomic_write_json,
    _atomic_write_npz,
    _git_state,
    _record_stem,
    flattened_prompts,
    load_prompt_registry,
)

RAW_SCHEMA_VERSION = 1
FRAME_BUDGETS = (3, 6, 9, 18, 36, 90)
MODEL_EVALUATED_BUDGETS = (3, 6, 18, 36)
UNIFORM_EVALUATED_BUDGETS = (3, 6, 9, 18, 36)
BASE_FRAME_BUDGET = 9
FULL_HISTORY_FRAME_BUDGET = 90
REFERENCE_MAX_NEW_TOKENS = 16
MASK_IDENTITY_TOLERANCE = 1e-4


def uniform_temporal_frames(frame_count: int, budget: int) -> tuple[int, ...]:
    """Choose the center frame of each equal-width temporal bin."""

    if frame_count < 1 or budget < 1 or budget > frame_count:
        raise ValueError("uniform temporal budget must lie in [1, frame_count]")
    indices = np.floor((np.arange(budget, dtype=np.float64) + 0.5) * frame_count / budget).astype(np.int64)
    frames = tuple(int(value) for value in indices.tolist())
    if len(set(frames)) != budget or frames[0] < 0 or frames[-1] >= frame_count:
        raise AssertionError("uniform temporal sampling did not produce the requested unique frame count")
    return frames


def _base_record_identity(base_model_dir: Path, manifest: dict[str, Any]) -> str:
    entries = []
    for video in manifest["videos"]:
        stem = _record_stem(video["key"])
        metadata_path = base_model_dir / "records" / f"{stem}.json"
        arrays_path = base_model_dir / "records" / f"{stem}.npz"
        if not metadata_path.is_file() or not arrays_path.is_file():
            raise ValueError(f"base behavioral record is missing for {video['key']}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        arrays_sha256 = sha256_file(arrays_path)
        if metadata.get("status") != "completed" or metadata.get("arrays_sha256") != arrays_sha256:
            raise ValueError(f"base behavioral record is incomplete or changed for {video['key']}")
        entries.append(
            {
                "key": video["key"],
                "metadata_sha256": sha256_file(metadata_path),
                "arrays_sha256": arrays_sha256,
            }
        )
    return canonical_sha256(entries)


def _validate_base_run(
    base_model_dir: Path,
    manifest: dict[str, Any],
    registry_path: Path,
    *,
    model: Path,
    model_label: str,
    expected_base_revision: str,
) -> tuple[dict[str, Any], str, str]:
    if not (base_model_dir / "completed_at_utc.txt").is_file():
        raise ValueError("base behavioral model run lacks a completion marker")
    config_path = base_model_dir / "run.json"
    signature_path = base_model_dir / "config.signature"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    signature = signature_path.read_text(encoding="ascii").strip()
    if canonical_sha256(config) != signature:
        raise ValueError("base behavioral run signature is invalid")
    required = {
        "source_revision": expected_base_revision,
        "source_dirty": False,
        "manifest_identity_sha256": manifest["identity_sha256"],
        "prompt_registry_sha256": sha256_file(registry_path),
        "model": str(model.resolve()),
        "model_label": model_label,
        "model_config_sha256": sha256_file(model / "config.json"),
        "model_safetensors_index_sha256": sha256_file(model / "model.safetensors.index.json"),
        "dtype": "bfloat16",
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
        "reference_max_new_tokens": REFERENCE_MAX_NEW_TOKENS,
        "behavioral_system_prompt": BEHAVIORAL_SYSTEM_PROMPT,
        "frame_budget": BASE_FRAME_BUDGET,
        "mismatch_aggregation": "all_five_other_information_needs",
        "uses_streamingretake_query_attention_scorer": False,
        "uses_streamingretake_admission_or_eviction": False,
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
    }
    for key, expected in required.items():
        if config.get(key) != expected:
            raise ValueError(f"base behavioral setting changed for {key}: {config.get(key)!r}")
    return config, signature, _base_record_identity(base_model_dir, manifest)


def _collection_config(
    args: argparse.Namespace,
    manifest: dict[str, Any],
    registry: dict[str, Any],
    *,
    base_config_signature: str,
    base_record_identity: str,
) -> dict[str, Any]:
    worktree = Path(__file__).resolve().parents[2]
    revision, dirty = _git_state(worktree)
    model = Path(args.model)
    return {
        "schema_version": RAW_SCHEMA_VERSION,
        "source_revision": revision,
        "source_dirty": dirty,
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "manifest_identity_sha256": manifest["identity_sha256"],
        "prompt_registry_sha256": sha256_file(Path(args.prompt_registry)),
        "prompt_registry_schema": registry["schema_version"],
        "model": str(model.resolve()),
        "model_label": args.model_label,
        "model_config_sha256": sha256_file(model / "config.json"),
        "model_safetensors_index_sha256": sha256_file(model / "model.safetensors.index.json"),
        "device": args.device,
        "physical_gpu_id": args.physical_gpu_id,
        "dtype": "bfloat16",
        "fps": 1.0,
        "analysis_seconds": 90.0,
        "max_pixels": 357376,
        "decode_max_pixels": 552960,
        "prefetch_frames": args.prefetch_frames,
        "image_processor_pixel_contract": "explicit_min_max_v1",
        "qwen3_prerope_key_mode": "direct_hook_v1",
        "temporal_patch_mode": "single",
        "preserve_visual_mrope": True,
        "retain_frame_controls": True,
        "encode_frame_timestamps": False,
        "behavioral_system_prompt": BEHAVIORAL_SYSTEM_PROMPT,
        "reference_max_new_tokens": REFERENCE_MAX_NEW_TOKENS,
        "behavioral_metric": "mean_teacher_forced_token_nll_delta",
        "cache_execution": "preserve_original_post_rope_full_history_v1",
        "controls": "all_nonvisual_control_kvs_visible_in_every_condition",
        "base_root": str(Path(args.base_root).resolve()),
        "base_source_revision": args.expected_base_revision,
        "base_config_signature": base_config_signature,
        "base_record_identity_sha256": base_record_identity,
        "frame_budgets": list(FRAME_BUDGETS),
        "model_evaluated_budgets": list(MODEL_EVALUATED_BUDGETS),
        "reused_base_budget": BASE_FRAME_BUDGET,
        "full_history_budget": FULL_HISTORY_FRAME_BUDGET,
        "full_history_loss": "exact_zero_by_definition_from_saved_full_nll",
        "cross_fit": "same_two_train_paraphrases_and_held_out_template_as_completed_study",
        "pooled_need_oracle": "mean_influence_over_twelve_training_prompts_across_six_needs",
        "mismatch_aggregation": "all_five_other_information_needs",
        "uniform_temporal_baseline": "center_frame_of_each_equal_width_temporal_bin",
        "uniform_evaluated_budgets": list(UNIFORM_EVALUATED_BUDGETS),
        "base_full_nll_replay_absolute_tolerance": MASK_IDENTITY_TOLERANCE,
        "uses_streamingretake_query_attention_scorer": False,
        "uses_streamingretake_admission_or_eviction": False,
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
        "engineering_keys": sorted(args.keys or []),
        "engineering_limit": args.limit,
    }


def _validate_or_write_run_config(output: Path, config: dict[str, Any]) -> str:
    signature = canonical_sha256(config)
    run_path = output / "run.json"
    signature_path = output / "config.signature"
    if run_path.exists() or signature_path.exists():
        if not run_path.exists() or not signature_path.exists():
            raise ValueError("budget-sweep output has an incomplete run signature")
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if previous != config or signature_path.read_text(encoding="ascii").strip() != signature:
            raise ValueError("budget-sweep output configuration changed")
        return signature
    _atomic_write_json(run_path, config)
    signature_path.write_text(signature + "\n", encoding="ascii")
    return signature


def _empty_progress() -> dict[str, np.ndarray[Any, Any]]:
    budgets = len(FRAME_BUDGETS)
    return {
        "frame_budgets": np.asarray(FRAME_BUDGETS, dtype=np.int64),
        "replayed_full_nll": np.full(18, np.nan, dtype=np.float64),
        "matched_nll": np.full((budgets, 18), np.nan, dtype=np.float64),
        "pooled_need_oracle_nll": np.full((budgets, 18), np.nan, dtype=np.float64),
        "other_need_nll": np.full((budgets, 18, 6), np.nan, dtype=np.float64),
        "uniform_temporal_nll": np.full((budgets, 18), np.nan, dtype=np.float64),
    }


def _load_progress(path: Path) -> dict[str, np.ndarray[Any, Any]]:
    expected = _empty_progress()
    if not path.exists():
        return expected
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(expected):
            raise ValueError("budget-sweep progress arrays do not match the registered schema")
        loaded = {key: np.asarray(saved[key]).copy() for key in saved.files}
    for key, value in expected.items():
        if loaded[key].shape != value.shape or loaded[key].dtype != value.dtype:
            raise ValueError(f"budget-sweep progress array changed for {key}")
    if not np.array_equal(loaded["frame_budgets"], expected["frame_budgets"]):
        raise ValueError("budget-sweep progress changed the frozen budgets")
    return loaded


def _save_progress(path: Path, progress: dict[str, np.ndarray[Any, Any]]) -> None:
    _atomic_write_npz(path, **progress)


def _load_base_record(
    base_model_dir: Path,
    video: dict[str, Any],
    prompts: list[dict[str, str]],
    *,
    base_config_signature: str,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]], str]:
    stem = _record_stem(video["key"])
    metadata_path = base_model_dir / "records" / f"{stem}.json"
    arrays_path = base_model_dir / "records" / f"{stem}.npz"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    arrays_sha256 = sha256_file(arrays_path)
    if (
        metadata.get("status") != "completed"
        or metadata.get("config_signature") != base_config_signature
        or metadata.get("arrays_sha256") != arrays_sha256
        or metadata.get("video", {}).get("key") != video["key"]
    ):
        raise ValueError(f"base behavioral record failed provenance checks for {video['key']}")
    if metadata.get("frames") != 90 or metadata.get("control_tokens") != 180:
        raise ValueError(f"base behavioral frame/control layout changed for {video['key']}")
    if metadata.get("mechanical_checks", {}).get("uses_query_attention_scorer") is not False:
        raise ValueError(f"base behavioral record used query attention for {video['key']}")
    with np.load(arrays_path, allow_pickle=False) as saved:
        arrays = {key: np.asarray(saved[key]).copy() for key in saved.files}
    required_shapes = {
        "reference_token_ids": (18, REFERENCE_MAX_NEW_TOKENS),
        "reference_lengths": (18,),
        "full_nll": (18,),
        "influence": (18, 90),
        "matched_nll": (18,),
        "query_blind_nll": (18,),
        "mismatched_nll": (18, 6),
    }
    for key, shape in required_shapes.items():
        if arrays.get(key) is None or arrays[key].shape != shape:
            raise ValueError(f"base behavioral array {key} changed for {video['key']}")
    if not all(np.isfinite(arrays[key]).all() for key in ("full_nll", "influence", "matched_nll", "query_blind_nll")):
        raise ValueError(f"base behavioral primary arrays are incomplete for {video['key']}")
    categories = _category_prompt_indices(prompts)
    category_column = {key: index for index, key in enumerate(categories)}
    mismatch = arrays["mismatched_nll"]
    for prompt_index, prompt in enumerate(prompts):
        finite = set(np.flatnonzero(np.isfinite(mismatch[prompt_index])).tolist())
        if finite != set(range(6)) - {category_column[prompt["category"]]}:
            raise ValueError(f"base behavioral mismatch coverage changed for {video['key']}")
    lengths = arrays["reference_lengths"]
    if bool((lengths < 1).any()) or bool((lengths > REFERENCE_MAX_NEW_TOKENS).any()):
        raise ValueError(f"base behavioral reference lengths changed for {video['key']}")
    return metadata, arrays, arrays_sha256


def _set_or_validate(target: np.ndarray[Any, Any], value: np.ndarray[Any, Any], label: str) -> None:
    finite = np.isfinite(target)
    if finite.any() and not np.array_equal(target[finite], value[finite]):
        raise ValueError(f"resumed fixed budget values changed for {label}")
    target[...] = value


def initialize_reused_budget_values(
    progress: dict[str, np.ndarray[Any, Any]],
    base_arrays: dict[str, np.ndarray[Any, Any]],
    prompts: list[dict[str, str]],
) -> None:
    categories = _category_prompt_indices(prompts)
    category_column = {key: index for index, key in enumerate(categories)}
    index9 = FRAME_BUDGETS.index(BASE_FRAME_BUDGET)
    index90 = FRAME_BUDGETS.index(FULL_HISTORY_FRAME_BUDGET)
    _set_or_validate(progress["matched_nll"][index9], base_arrays["matched_nll"], "matched B=9")
    _set_or_validate(
        progress["pooled_need_oracle_nll"][index9],
        base_arrays["query_blind_nll"],
        "pooled B=9",
    )
    _set_or_validate(progress["other_need_nll"][index9], base_arrays["mismatched_nll"], "other B=9")

    full = base_arrays["full_nll"]
    _set_or_validate(progress["matched_nll"][index90], full, "matched B=90")
    _set_or_validate(progress["pooled_need_oracle_nll"][index90], full, "pooled B=90")
    _set_or_validate(progress["uniform_temporal_nll"][index90], full, "uniform B=90")
    other_full = np.full((18, 6), np.nan, dtype=np.float64)
    for prompt_index, prompt in enumerate(prompts):
        for key, column in category_column.items():
            if key != prompt["category"]:
                other_full[prompt_index, column] = full[prompt_index]
    _set_or_validate(progress["other_need_nll"][index90], other_full, "other B=90")


def _response_ids(base_arrays: dict[str, np.ndarray[Any, Any]], prompt_index: int) -> tuple[int, ...]:
    length = int(base_arrays["reference_lengths"][prompt_index])
    values = base_arrays["reference_token_ids"][prompt_index, :length]
    if bool((values < 0).any()):
        raise ValueError("base reference token IDs contain padding inside the reference")
    return tuple(int(value) for value in values.tolist())


def _selected_mask(
    full_cache_tokens: int,
    visual_indices_by_frame: list[torch.Tensor],
    frames: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    return visual_visibility_mask(full_cache_tokens, visual_indices_by_frame, set(frames), device=device)


def _video_metrics(
    progress: dict[str, np.ndarray[Any, Any]],
    base_full_nll: np.ndarray[Any, Any],
) -> dict[str, Any]:
    rows = {}
    for budget_index, budget in enumerate(FRAME_BUDGETS):
        matched = progress["matched_nll"][budget_index] - base_full_nll
        pooled = progress["pooled_need_oracle_nll"][budget_index] - base_full_nll
        other = np.nanmean(progress["other_need_nll"][budget_index], axis=1) - base_full_nll
        uniform = progress["uniform_temporal_nll"][budget_index] - base_full_nll
        rows[str(budget)] = {
            "matched_excess_nll": float(matched.mean()),
            "pooled_need_oracle_excess_nll": float(pooled.mean()),
            "other_need_excess_nll": float(other.mean()),
            "uniform_temporal_excess_nll": float(uniform.mean()),
            "pooled_minus_matched": float((pooled - matched).mean()),
            "other_minus_matched": float((other - matched).mean()),
        }
    return rows


def _collect_video(
    backend: BehavioralReadBackend,
    video: dict[str, Any],
    prompts: list[dict[str, str]],
    args: argparse.Namespace,
    *,
    base_model_dir: Path,
    base_config_signature: str,
    config_signature: str,
    progress_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    started = time.perf_counter()
    base_metadata, base_arrays, base_arrays_sha256 = _load_base_record(
        base_model_dir,
        video,
        prompts,
        base_config_signature=base_config_signature,
    )
    full_cache, visual_indices_by_frame, history = _encode_full_history(
        backend,
        video,
        fps=1.0,
        analysis_seconds=90.0,
        decode_max_pixels=552960,
        prefetch_frames=args.prefetch_frames,
    )
    for key in ("frames", "full_cache_tokens", "visual_tokens", "control_tokens", "frame_token_counts", "grid_shapes"):
        if history[key] != base_metadata[key]:
            raise ValueError(f"reconstructed history changed {key} for {video['key']}")

    progress = _load_progress(progress_path)
    initialize_reused_budget_values(progress, base_arrays, prompts)
    nll_calls = 0
    max_replay_delta = 0.0
    for prompt_index, prompt in enumerate(prompts):
        token_ids = _response_ids(base_arrays, prompt_index)
        if not math.isfinite(float(progress["replayed_full_nll"][prompt_index])):
            progress["replayed_full_nll"][prompt_index] = backend.response_mean_nll(
                full_cache,
                prompt["text"],
                token_ids,
                rope_position=int(history["rope_position"]),
                visible_cache_mask=None,
            )
            nll_calls += 1
            _save_progress(progress_path, progress)
        replay_delta = abs(
            float(progress["replayed_full_nll"][prompt_index]) - float(base_arrays["full_nll"][prompt_index])
        )
        max_replay_delta = max(max_replay_delta, replay_delta)
        if replay_delta > MASK_IDENTITY_TOLERANCE:
            raise ValueError(
                f"reconstructed full-history NLL changed by {replay_delta:.6g}, "
                f"above tolerance {MASK_IDENTITY_TOLERANCE:.6g}"
            )

    categories = list(_category_prompt_indices(prompts))
    category_column = {key: index for index, key in enumerate(categories)}
    selection_hashes = {}
    for budget_index, budget in enumerate(FRAME_BUDGETS):
        selections = cross_fitted_selections(base_arrays["influence"], prompts, budget)
        selection_payload = []
        for selection in selections:
            selection_payload.append(
                {
                    "held_out_prompt_id": selection.held_out_prompt_id,
                    "matched_frames": list(selection.matched_frames),
                    "pooled_need_oracle_frames": list(selection.query_blind_frames),
                    "other_need_frames": {
                        key: list(frames) for key, frames in selection.mismatched_frames.items()
                    },
                }
            )
            if budget not in MODEL_EVALUATED_BUDGETS:
                continue
            prompt_index = selection.held_out_prompt_index
            prompt = prompts[prompt_index]
            token_ids = _response_ids(base_arrays, prompt_index)
            if not math.isfinite(float(progress["matched_nll"][budget_index, prompt_index])):
                progress["matched_nll"][budget_index, prompt_index] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_selected_mask(
                        full_cache.tokens,
                        visual_indices_by_frame,
                        selection.matched_frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            if not math.isfinite(float(progress["pooled_need_oracle_nll"][budget_index, prompt_index])):
                progress["pooled_need_oracle_nll"][budget_index, prompt_index] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_selected_mask(
                        full_cache.tokens,
                        visual_indices_by_frame,
                        selection.query_blind_frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            for other_key, frames in selection.mismatched_frames.items():
                column = category_column[other_key]
                if math.isfinite(float(progress["other_need_nll"][budget_index, prompt_index, column])):
                    continue
                progress["other_need_nll"][budget_index, prompt_index, column] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_selected_mask(
                        full_cache.tokens,
                        visual_indices_by_frame,
                        frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            _save_progress(progress_path, progress)
        selection_hashes[str(budget)] = canonical_sha256(selection_payload)

        if budget in UNIFORM_EVALUATED_BUDGETS:
            uniform_frames = uniform_temporal_frames(90, budget)
            uniform_mask = _selected_mask(
                full_cache.tokens,
                visual_indices_by_frame,
                uniform_frames,
                backend.device,
            )
            for prompt_index, prompt in enumerate(prompts):
                if math.isfinite(float(progress["uniform_temporal_nll"][budget_index, prompt_index])):
                    continue
                progress["uniform_temporal_nll"][budget_index, prompt_index] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    _response_ids(base_arrays, prompt_index),
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=uniform_mask,
                )
                nll_calls += 1
                _save_progress(progress_path, progress)

    finite_other = int(np.isfinite(progress["other_need_nll"]).sum())
    fully_complete = bool(
        np.isfinite(progress["replayed_full_nll"]).all()
        and np.isfinite(progress["matched_nll"]).all()
        and np.isfinite(progress["pooled_need_oracle_nll"]).all()
        and finite_other == len(FRAME_BUDGETS) * 18 * 5
        and np.isfinite(progress["uniform_temporal_nll"]).all()
    )
    metadata = {
        "schema_version": RAW_SCHEMA_VERSION,
        "status": "completed" if fully_complete else "incomplete",
        "config_signature": config_signature,
        "video": dict(video),
        **history,
        "base_record": {
            "config_signature": base_config_signature,
            "arrays_sha256": base_arrays_sha256,
            "reference_token_sha256": canonical_sha256(base_arrays["reference_token_ids"].tolist()),
            "influence_sha256": canonical_sha256(base_arrays["influence"].tolist()),
        },
        "frame_budgets": list(FRAME_BUDGETS),
        "uniform_temporal_frames": {
            str(budget): list(uniform_temporal_frames(90, budget)) for budget in FRAME_BUDGETS
        },
        "selection_sha256_by_budget": selection_hashes,
        "metrics": _video_metrics(progress, base_arrays["full_nll"]) if fully_complete else None,
        "mechanical_checks": {
            "uses_query_attention_scorer": False,
            "visual_mask_preserves_all_control_tokens": True,
            "control_tokens_visible_per_condition": int(history["control_tokens"]),
            "max_base_full_nll_replay_delta": max_replay_delta,
            "base_budget_9_reused_exactly": True,
            "full_history_budget_90_is_exact_zero": True,
        },
        "execution": {
            "nll_calls_this_process": nll_calls,
            "wall_seconds_this_process": time.perf_counter() - started,
        },
    }
    del full_cache
    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
    return metadata, progress


def collect(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    registry_path = Path(args.prompt_registry)
    registry = load_prompt_registry(registry_path)
    prompts = flattened_prompts(registry)
    model = Path(args.model)
    base_model_dir = Path(args.base_root) / args.model_label
    _, base_config_signature, base_record_identity = _validate_base_run(
        base_model_dir,
        manifest,
        registry_path,
        model=model,
        model_label=args.model_label,
        expected_base_revision=args.expected_base_revision,
    )
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = _collection_config(
        args,
        manifest,
        registry,
        base_config_signature=base_config_signature,
        base_record_identity=base_record_identity,
    )
    signature = _validate_or_write_run_config(output, config)
    if config["source_dirty"]:
        raise ValueError("behavioral budget sweep requires a clean source worktree")

    backend = BehavioralReadBackend(
        Qwen3VLBackendConfig(
            model_path=args.model,
            device=args.device,
            dtype="bfloat16",
            max_pixels=357376,
            image_processor_pixel_contract="explicit_min_max_v1",
            preserve_visual_mrope=True,
            retain_frame_controls=True,
            encode_frame_timestamps=False,
            trace_generation=True,
            temporal_patch_mode="single",
            prerope_key_mode="direct_hook_v1",
        )
    )
    records_dir = output / "records"
    progress_dir = output / "progress"
    records_dir.mkdir(exist_ok=True)
    progress_dir.mkdir(exist_ok=True)
    videos = list(manifest["videos"])
    if args.keys:
        requested = set(args.keys)
        videos = [video for video in videos if video["key"] in requested]
        missing = requested - {video["key"] for video in videos}
        if missing:
            raise ValueError(f"budget-sweep manifest does not contain requested keys: {sorted(missing)}")
    if args.limit:
        videos = videos[: args.limit]

    for index, video in enumerate(videos, start=1):
        stem = _record_stem(video["key"])
        metadata_path = records_dir / f"{stem}.json"
        arrays_path = records_dir / f"{stem}.npz"
        if metadata_path.exists() and arrays_path.exists():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if (
                metadata.get("status") == "completed"
                and metadata.get("config_signature") == signature
                and metadata.get("arrays_sha256") == sha256_file(arrays_path)
            ):
                print(f"[{index}/{len(videos)}] skip completed {video['key']}", flush=True)
                continue
        metadata, arrays = _collect_video(
            backend,
            video,
            prompts,
            args,
            base_model_dir=base_model_dir,
            base_config_signature=base_config_signature,
            config_signature=signature,
            progress_path=progress_dir / f"{stem}.npz",
        )
        _atomic_write_npz(arrays_path, **arrays)
        metadata["arrays_path"] = arrays_path.name
        metadata["arrays_sha256"] = sha256_file(arrays_path)
        _atomic_write_json(metadata_path, metadata)
        print(
            f"[{index}/{len(videos)}] {metadata['status']} {video['key']} "
            f"wall={metadata['execution']['wall_seconds_this_process']:.1f}s",
            flush=True,
        )

    unrestricted = not args.keys and not args.limit
    if unrestricted:
        expected_stems = {_record_stem(video["key"]) for video in manifest["videos"]}
        actual_stems = {path.stem for path in records_dir.glob("*.json")}
        if actual_stems != expected_stems:
            raise ValueError("budget-sweep full record set does not match the manifest")
        for stem in expected_stems:
            metadata = json.loads((records_dir / f"{stem}.json").read_text(encoding="utf-8"))
            if metadata.get("status") != "completed":
                raise ValueError("budget-sweep full collection contains an incomplete record")
        (output / "completed_at_utc.txt").write_text(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
            encoding="ascii",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Behavioral fidelity versus exposed-history budget")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--prompt-registry", default=str(DEFAULT_PROMPT_REGISTRY))
    parser.add_argument("--base-root", required=True)
    parser.add_argument("--expected-base-revision", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-label", required=True, choices=MODEL_LABELS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu-id", required=True)
    parser.add_argument("--prefetch-frames", type=int, default=DEFAULT_PREFETCH_FRAMES)
    parser.add_argument("--keys", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.prefetch_frames < 0:
        parser.error("--prefetch-frames must be nonnegative")
    if args.limit < 0:
        parser.error("--limit must be nonnegative")
    return args


def main() -> None:
    collect(parse_args())


if __name__ == "__main__":
    main()
