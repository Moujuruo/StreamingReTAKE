from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .backends.qwen3vl import Qwen3VLBackendConfig
from .lifecycle_analysis import (
    DEFAULT_ANALYSIS_SECONDS,
    DEFAULT_DECODE_MAX_PIXELS,
    DEFAULT_FPS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_PREFETCH_FRAMES,
    Qwen3VLLifecycleBackend,
    canonical_sha256,
    load_manifest,
    sha256_file,
    stable_top_indices,
)
from .progressive_information import (
    DEFAULT_PROMPT_REGISTRY,
    _atomic_write_json,
    _atomic_write_npz,
    _git_state,
    _record_stem,
    flattened_prompts,
    load_prompt_registry,
)
from .types import KVBundle, LayerKV
from .video import iter_video_frames, prefetch_map

RAW_SCHEMA_VERSION = 1
DEFAULT_FRAME_BUDGET = 9
DEFAULT_REFERENCE_MAX_NEW_TOKENS = 16
DEFAULT_CHECKPOINT_INTERVAL = 5
MODEL_LABELS = ("qwen3vl4b", "qwen3vl8b")
BEHAVIORAL_SYSTEM_PROMPT = (
    "Answer concisely using only the preceding visual history. "
    "Give only the requested visual evidence, without restating the question or adding an introduction."
)


@dataclass(frozen=True)
class CrossFitSelection:
    held_out_prompt_index: int
    held_out_prompt_id: str
    category: str
    paraphrase_index: int
    matched_frames: tuple[int, ...]
    query_blind_frames: tuple[int, ...]
    mismatched_frames: dict[str, tuple[int, ...]]


def _category_prompt_indices(prompts: list[dict[str, str]]) -> dict[str, tuple[int, ...]]:
    categories: dict[str, list[int]] = {}
    for index, prompt in enumerate(prompts):
        categories.setdefault(prompt["category"], []).append(index)
    if len(categories) != 6 or any(len(indices) != 3 for indices in categories.values()):
        raise ValueError("behavioral Read requires six categories with three paraphrases each")
    return {key: tuple(indices) for key, indices in categories.items()}


def cross_fitted_selections(
    influence: np.ndarray[Any, np.dtype[np.floating[Any]]],
    prompts: list[dict[str, str]],
    frame_budget: int,
) -> list[CrossFitSelection]:
    """Cross-fit frame selections without using the held-out wording."""

    values = np.asarray(influence, dtype=np.float64)
    if values.shape != (18, 90):
        raise ValueError("behavioral influence must have shape [18, 90]")
    if not np.isfinite(values).all():
        raise ValueError("behavioral influence contains non-finite values")
    if frame_budget < 1 or frame_budget > 90:
        raise ValueError("frame budget must lie in [1, 90]")
    categories = _category_prompt_indices(prompts)

    selections: list[CrossFitSelection] = []
    for category, category_indices in categories.items():
        for paraphrase_index, held_out_index in enumerate(category_indices):
            training_by_category = {
                key: tuple(indices[index] for index in range(3) if index != paraphrase_index)
                for key, indices in categories.items()
            }

            def select(rows: tuple[int, ...]) -> tuple[int, ...]:
                score = torch.from_numpy(values[np.asarray(rows)].mean(axis=0))
                return tuple(sorted(stable_top_indices(score, frame_budget).tolist()))

            matched = select(training_by_category[category])
            mismatched = {
                key: select(rows) for key, rows in training_by_category.items() if key != category
            }
            blind_rows = tuple(index for rows in training_by_category.values() for index in rows)
            blind = select(blind_rows)
            selections.append(
                CrossFitSelection(
                    held_out_prompt_index=held_out_index,
                    held_out_prompt_id=prompts[held_out_index]["id"],
                    category=category,
                    paraphrase_index=paraphrase_index,
                    matched_frames=matched,
                    query_blind_frames=blind,
                    mismatched_frames=mismatched,
                )
            )
    if len(selections) != 18:
        raise AssertionError("cross-fitting did not produce one fold per prompt")
    return selections


def summarize_behavioral_losses(
    full_nll: np.ndarray[Any, np.dtype[np.floating[Any]]],
    matched_nll: np.ndarray[Any, np.dtype[np.floating[Any]]],
    query_blind_nll: np.ndarray[Any, np.dtype[np.floating[Any]]],
    mismatched_nll: np.ndarray[Any, np.dtype[np.floating[Any]]],
) -> dict[str, Any]:
    full = np.asarray(full_nll, dtype=np.float64)
    matched = np.asarray(matched_nll, dtype=np.float64)
    blind = np.asarray(query_blind_nll, dtype=np.float64)
    mismatch = np.asarray(mismatched_nll, dtype=np.float64)
    if full.shape != (18,) or matched.shape != (18,) or blind.shape != (18,) or mismatch.shape != (18, 6):
        raise ValueError("behavioral NLL arrays have unexpected shapes")
    if not np.isfinite(full).all() or not np.isfinite(matched).all() or not np.isfinite(blind).all():
        raise ValueError("behavioral NLL arrays contain non-finite primary values")
    mismatch_values = mismatch[np.isfinite(mismatch)]
    if mismatch_values.size != 18 * 5:
        raise ValueError("every held-out prompt must have five mismatched evaluations")
    matched_loss = matched - full
    blind_loss = blind - full
    mismatch_loss_by_prompt = np.nanmean(mismatch, axis=1) - full
    return {
        "mean_full_nll": float(full.mean()),
        "mean_matched_fidelity_loss": float(matched_loss.mean()),
        "mean_query_blind_fidelity_loss": float(blind_loss.mean()),
        "mean_mismatched_fidelity_loss": float(mismatch_loss_by_prompt.mean()),
        "query_blind_minus_matched": float((blind_loss - matched_loss).mean()),
        "mismatched_minus_matched": float((mismatch_loss_by_prompt - matched_loss).mean()),
        "per_prompt": {
            "matched_fidelity_loss": matched_loss.tolist(),
            "query_blind_fidelity_loss": blind_loss.tolist(),
            "mismatched_fidelity_loss": mismatch_loss_by_prompt.tolist(),
            "query_blind_minus_matched": (blind - matched).tolist(),
            "mismatched_minus_matched": (np.nanmean(mismatch, axis=1) - matched).tolist(),
        },
    }


class BehavioralReadBackend(Qwen3VLLifecycleBackend):
    """Qwen3-VL adapter for response generation and masked-cache NLL."""

    def _behavioral_prompt_ids(self, prompt: str) -> torch.Tensor:
        messages = [
            {"role": "system", "content": BEHAVIORAL_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)

    def _position_preserving_cache(self, past_kv: KVBundle) -> DynamicCache:
        """Reuse post-RoPE full-history KVs without copying or repositioning them."""

        if len(past_kv.layers) != len(self.model.model.language_model.layers):
            raise ValueError("behavioral cache layer count differs from Qwen3-VL")
        cache = DynamicCache(config=self._text_config)
        if len(cache.layers) != len(past_kv.layers):
            raise ValueError("initialized DynamicCache layer count differs from behavioral history")
        for cache_layer, source_layer in zip(cache.layers, past_kv.layers):
            typed_layer: Any = cache_layer
            typed_layer.lazy_initialization(source_layer.key, source_layer.value)
            typed_layer.keys = source_layer.key
            typed_layer.values = source_layer.value
        if cache.get_seq_length() != past_kv.tokens:
            raise AssertionError("position-preserving cache changed token count")
        return cache

    @torch.inference_mode()
    def generate_reference_tokens(
        self,
        past_kv: KVBundle,
        prompt: str,
        *,
        rope_position: int,
        max_new_tokens: int,
    ) -> tuple[str, tuple[int, ...]]:
        input_ids = self._behavioral_prompt_ids(prompt)
        cache = self._position_preserving_cache(past_kv)
        next_text_position = rope_position
        current_ids = input_ids
        generated_list: list[int] = []
        eos = self.model.generation_config.eos_token_id
        eos_ids = {int(eos)} if isinstance(eos, int) else {int(token) for token in (eos or [])}
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        for _ in range(max_new_tokens):
            past_tokens = cache.get_seq_length()
            positions = self._text_positions(past_tokens, current_ids.shape[1], next_text_position)
            next_text_position += current_ids.shape[1]
            outputs = self.model.model.language_model(
                input_ids=current_ids,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            logits = self.model.lm_head(outputs.last_hidden_state[:, -1])
            next_id = int(logits.argmax(dim=-1).item())
            generated_list.append(next_id)
            if next_id in eos_ids:
                break
            current_ids = torch.tensor([[next_id]], dtype=torch.long, device=self.device)
        generated = tuple(generated_list)
        if not generated:
            raise RuntimeError("behavioral reference generation returned no tokens")
        response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return response, generated

    @torch.inference_mode()
    def response_mean_nll(
        self,
        past_kv: KVBundle,
        prompt: str,
        response_token_ids: tuple[int, ...],
        *,
        rope_position: int,
        visible_cache_mask: torch.Tensor | None,
    ) -> float:
        if not response_token_ids:
            raise ValueError("behavioral NLL requires at least one response token")
        prompt_ids = self._behavioral_prompt_ids(prompt)
        response_ids = torch.tensor([response_token_ids], dtype=torch.long, device=self.device)
        teacher_input = torch.cat([prompt_ids, response_ids[:, :-1]], dim=1)

        cache = self._position_preserving_cache(past_kv)
        past_tokens = cache.get_seq_length()
        if past_tokens != past_kv.tokens:
            raise AssertionError("rebuilt behavioral cache changed token count")
        attention_mask = None
        if visible_cache_mask is not None:
            if visible_cache_mask.shape != (past_tokens,):
                raise ValueError("visible-cache mask does not align with the full cache")
            if visible_cache_mask.dtype != torch.bool:
                raise ValueError("visible-cache mask must be boolean")
            text_visible = torch.ones(teacher_input.shape[1], dtype=torch.bool, device=self.device)
            attention_mask = torch.cat([visible_cache_mask.to(self.device), text_visible]).unsqueeze(0)

        positions = self._text_positions(past_tokens, teacher_input.shape[1], rope_position)
        outputs = self.model.model.language_model(
            input_ids=teacher_input,
            attention_mask=attention_mask,
            position_ids=positions,
            past_key_values=cache,
            use_cache=True,
            return_dict=True,
        )
        response_tokens = response_ids.shape[1]
        logits = self.model.lm_head(outputs.last_hidden_state[:, -response_tokens:]).float()
        nll = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            response_ids.reshape(-1),
            reduction="mean",
        )
        value = float(nll.item())
        if not math.isfinite(value):
            raise ValueError("behavioral NLL is non-finite")
        return value


def visual_visibility_mask(
    cache_tokens: int,
    visual_indices_by_frame: list[torch.Tensor],
    selected_frames: set[int] | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    if len(visual_indices_by_frame) != 90:
        raise ValueError("behavioral visibility requires exactly 90 frame groups")
    visual_indices = torch.cat(visual_indices_by_frame).to(device)
    if visual_indices.numel() != len(set(visual_indices.cpu().tolist())):
        raise ValueError("visual cache indices are not unique")
    if visual_indices.numel() and (int(visual_indices.min()) < 0 or int(visual_indices.max()) >= cache_tokens):
        raise ValueError("visual cache index lies outside the full cache")
    visible = torch.ones(cache_tokens, dtype=torch.bool, device=device)
    if selected_frames is None:
        return visible
    if any(frame < 0 or frame >= 90 for frame in selected_frames):
        raise ValueError("selected frame lies outside [0, 90)")
    visible.index_fill_(0, visual_indices, False)
    if selected_frames:
        selected_indices = torch.cat([visual_indices_by_frame[index] for index in sorted(selected_frames)]).to(device)
        visible.index_fill_(0, selected_indices, True)
    return visible


def _collection_config(args: argparse.Namespace, manifest: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    worktree = Path(__file__).resolve().parents[2]
    revision, dirty = _git_state(worktree)
    return {
        "schema_version": RAW_SCHEMA_VERSION,
        "source_revision": revision,
        "source_dirty": dirty,
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "manifest_identity_sha256": manifest["identity_sha256"],
        "prompt_registry_sha256": sha256_file(Path(args.prompt_registry)),
        "prompt_registry_schema": registry["schema_version"],
        "model": str(Path(args.model).resolve()),
        "model_label": args.model_label,
        "model_config_sha256": sha256_file(Path(args.model) / "config.json"),
        "model_safetensors_index_sha256": sha256_file(Path(args.model) / "model.safetensors.index.json"),
        "device": args.device,
        "physical_gpu_id": args.physical_gpu_id,
        "dtype": args.dtype,
        "fps": args.fps,
        "analysis_seconds": args.analysis_seconds,
        "max_pixels": args.max_pixels,
        "decode_max_pixels": args.decode_max_pixels,
        "prefetch_frames": args.prefetch_frames,
        "image_processor_pixel_contract": args.image_processor_pixel_contract,
        "qwen3_prerope_key_mode": args.qwen3_prerope_key_mode,
        "temporal_patch_mode": "single",
        "preserve_visual_mrope": True,
        "retain_frame_controls": True,
        "encode_frame_timestamps": False,
        "reference_generation": "greedy",
        "behavioral_system_prompt": BEHAVIORAL_SYSTEM_PROMPT,
        "reference_max_new_tokens": args.reference_max_new_tokens,
        "behavioral_metric": "mean_teacher_forced_token_nll_delta",
        "intervention": "zero_attention_visibility_for_one_frame_group_visual_kvs",
        "cache_execution": "preserve_original_post_rope_full_history_v1",
        "controls": "all_nonvisual_control_kvs_visible_in_every_condition",
        "frame_budget": args.frame_budget,
        "cross_fit": "two_paraphrases_select_same_need_third_evaluates_rotating_template_fold",
        "mismatch_aggregation": "all_five_other_information_needs",
        "query_blind_selection": "all_twelve_training_paraphrases_across_six_needs_per_template_fold",
        "uses_streamingretake_query_attention_scorer": False,
        "uses_streamingretake_admission_or_eviction": False,
        "uses_benchmark_questions_answers_labels_predictions_or_accuracy": False,
        "engineering_prompt_ids": sorted(args.prompt_ids or []),
        "engineering_intervention_frames": sorted(args.intervention_frames or []),
    }


def _validate_or_write_run_config(output: Path, config: dict[str, Any]) -> str:
    signature = canonical_sha256(config)
    run_path = output / "run.json"
    signature_path = output / "config.signature"
    if run_path.exists() or signature_path.exists():
        if not run_path.exists() or not signature_path.exists():
            raise ValueError("behavioral output has an incomplete run signature")
        previous = json.loads(run_path.read_text(encoding="utf-8"))
        if previous != config or signature_path.read_text(encoding="ascii").strip() != signature:
            raise ValueError("behavioral output configuration changed")
        return signature
    _atomic_write_json(run_path, config)
    signature_path.write_text(signature + "\n", encoding="ascii")
    return signature


def _empty_progress(max_reference_tokens: int) -> dict[str, np.ndarray[Any, Any]]:
    return {
        "reference_token_ids": np.full((18, max_reference_tokens), -1, dtype=np.int64),
        "reference_lengths": np.zeros(18, dtype=np.int64),
        "full_nll": np.full(18, np.nan, dtype=np.float64),
        "all_visible_mask_nll": np.full(18, np.nan, dtype=np.float64),
        "influence": np.full((18, 90), np.nan, dtype=np.float64),
        "matched_nll": np.full(18, np.nan, dtype=np.float64),
        "query_blind_nll": np.full(18, np.nan, dtype=np.float64),
        "mismatched_nll": np.full((18, 6), np.nan, dtype=np.float64),
    }


def _load_progress(path: Path, max_reference_tokens: int) -> dict[str, np.ndarray[Any, Any]]:
    expected = _empty_progress(max_reference_tokens)
    if not path.exists():
        return expected
    with np.load(path, allow_pickle=False) as saved:
        if set(saved.files) != set(expected):
            raise ValueError("behavioral progress arrays do not match the registered schema")
        loaded = {key: np.asarray(saved[key]).copy() for key in saved.files}
    for key, value in expected.items():
        if loaded[key].shape != value.shape or loaded[key].dtype != value.dtype:
            raise ValueError(f"behavioral progress array changed for {key}")
    lengths = loaded["reference_lengths"]
    if bool((lengths < 0).any()) or bool((lengths > max_reference_tokens).any()):
        raise ValueError("behavioral reference length lies outside the registered limit")
    for prompt_index, length in enumerate(lengths.tolist()):
        row = loaded["reference_token_ids"][prompt_index]
        if bool((row[:length] < 0).any()) or bool((row[length:] != -1).any()):
            raise ValueError("behavioral reference-token padding is invalid")
    return loaded


def _save_progress(path: Path, progress: dict[str, np.ndarray[Any, Any]]) -> None:
    _atomic_write_npz(path, **progress)


def _encode_full_history(
    backend: BehavioralReadBackend,
    video: dict[str, Any],
    *,
    fps: float,
    analysis_seconds: float,
    decode_max_pixels: int,
    prefetch_frames: int,
) -> tuple[KVBundle, list[torch.Tensor], dict[str, Any]]:
    path = Path(video["path"])
    if not path.is_file() or sha256_file(path) != video["file_sha256"]:
        raise ValueError(f"registered behavioral video is absent or changed: {path}")
    info, iterator = iter_video_frames(
        path,
        fps,
        max_pixels=decode_max_pixels,
        start_time=0.0,
        end_time=analysis_seconds,
    )
    if info.duration + 1e-6 < analysis_seconds:
        raise ValueError(f"registered behavioral video is shorter than the analysis prefix: {path}")
    prepared = prefetch_map(
        iterator,
        lambda item: (item[0], backend.prepare_frame(item[1])),
        prefetch_frames,
    )
    past = KVBundle(())
    visual_indices_by_frame: list[torch.Tensor] = []
    timestamps = []
    frame_token_counts = []
    grid_shapes = []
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
        visual_indices_by_frame.append((visual_local_indices + full_offset).detach().cpu())
        past = KVBundle.concatenate((past, bundle))
        full_offset += bundle.tokens
        timestamps.append(float(timestamp))
        frame_token_counts.append(int(features.tokens.shape[0]))
        grid_shapes.append([int(features.grid_hw[0]), int(features.grid_hw[1])])
        del features, bundle

    expected_frames = round(analysis_seconds * fps)
    if expected_frames != 90 or len(timestamps) != expected_frames:
        raise ValueError(f"behavioral analysis requires exactly 90 frames, got {len(timestamps)}")
    if len(set(frame_token_counts)) != 1 or any(shape != grid_shapes[0] for shape in grid_shapes):
        raise ValueError("behavioral frame token layout changed within the video")
    visual_tokens = sum(frame_token_counts)
    control_tokens = past.tokens - visual_tokens
    if control_tokens != 2 * expected_frames:
        raise ValueError(f"expected two nonvisual controls per frame, got {control_tokens}")
    if past.frame_ids is None or past.rope_offsets is None or past.frame_spans is None:
        raise ValueError("behavioral full history lacks M-RoPE metadata")
    if set(past.frame_ids.detach().cpu().tolist()) != set(range(expected_frames)):
        raise ValueError("behavioral full history does not preserve every frame group")
    # With every cache position fixed, the original post-RoPE keys are the
    # authoritative state. Raw keys are unnecessary after history encoding.
    past = KVBundle(
        tuple(LayerKV(layer.key, layer.value) for layer in past.layers),
        past.frame_ids,
        past.rope_offsets,
        past.frame_spans,
    )
    if any(layer.raw_key is not None for layer in past.layers):
        raise AssertionError("behavioral full history retained unnecessary raw keys")
    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
    return past, visual_indices_by_frame, {
        "decoded_video": {
            "duration_seconds": info.duration,
            "width": info.width,
            "height": info.height,
            "output_width": info.output_width,
            "output_height": info.output_height,
        },
        "timestamps": timestamps,
        "frame_token_counts": frame_token_counts,
        "grid_shapes": grid_shapes,
        "frames": expected_frames,
        "full_cache_tokens": past.tokens,
        "visual_tokens": visual_tokens,
        "control_tokens": control_tokens,
        "rope_position": rope_position,
    }


def _reference_ids(progress: dict[str, np.ndarray[Any, Any]], prompt_index: int) -> tuple[int, ...]:
    length = int(progress["reference_lengths"][prompt_index])
    return tuple(int(value) for value in progress["reference_token_ids"][prompt_index, :length].tolist())


def _record_reference(
    progress: dict[str, np.ndarray[Any, Any]],
    prompt_index: int,
    token_ids: tuple[int, ...],
) -> None:
    if not token_ids or len(token_ids) > progress["reference_token_ids"].shape[1]:
        raise ValueError("generated behavioral reference violates the registered token limit")
    progress["reference_token_ids"][prompt_index].fill(-1)
    progress["reference_token_ids"][prompt_index, : len(token_ids)] = token_ids
    progress["reference_lengths"][prompt_index] = len(token_ids)


def _visible_selected_frames(
    full_cache: KVBundle,
    visual_indices_by_frame: list[torch.Tensor],
    frames: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    return visual_visibility_mask(
        full_cache.tokens,
        visual_indices_by_frame,
        set(frames),
        device=device,
    )


def _collect_video(
    backend: BehavioralReadBackend,
    video: dict[str, Any],
    prompts: list[dict[str, str]],
    args: argparse.Namespace,
    *,
    config_signature: str,
    progress_path: Path,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    started = time.perf_counter()
    full_cache, visual_indices_by_frame, history = _encode_full_history(
        backend,
        video,
        fps=args.fps,
        analysis_seconds=args.analysis_seconds,
        decode_max_pixels=args.decode_max_pixels,
        prefetch_frames=args.prefetch_frames,
    )
    progress = _load_progress(progress_path, args.reference_max_new_tokens)
    all_visible = visual_visibility_mask(
        full_cache.tokens,
        visual_indices_by_frame,
        None,
        device=backend.device,
    )
    prompt_id_filter = set(args.prompt_ids or [prompt["id"] for prompt in prompts])
    unknown_prompts = prompt_id_filter - {prompt["id"] for prompt in prompts}
    if unknown_prompts:
        raise ValueError(f"unknown behavioral prompt IDs: {sorted(unknown_prompts)}")
    intervention_frames = sorted(set(args.intervention_frames or range(90)))
    if any(frame < 0 or frame >= 90 for frame in intervention_frames):
        raise ValueError("behavioral intervention frame lies outside [0, 90)")

    nll_calls = 0
    for prompt_index, prompt in enumerate(prompts):
        if prompt["id"] not in prompt_id_filter:
            continue
        if int(progress["reference_lengths"][prompt_index]) == 0:
            _, token_ids = backend.generate_reference_tokens(
                full_cache,
                prompt["text"],
                rope_position=int(history["rope_position"]),
                max_new_tokens=args.reference_max_new_tokens,
            )
            _record_reference(progress, prompt_index, token_ids)
            _save_progress(progress_path, progress)
        token_ids = _reference_ids(progress, prompt_index)
        if not math.isfinite(float(progress["full_nll"][prompt_index])):
            progress["full_nll"][prompt_index] = backend.response_mean_nll(
                full_cache,
                prompt["text"],
                token_ids,
                rope_position=int(history["rope_position"]),
                visible_cache_mask=None,
            )
            progress["all_visible_mask_nll"][prompt_index] = backend.response_mean_nll(
                full_cache,
                prompt["text"],
                token_ids,
                rope_position=int(history["rope_position"]),
                visible_cache_mask=all_visible,
            )
            nll_calls += 2
            identity_delta = abs(
                float(progress["full_nll"][prompt_index])
                - float(progress["all_visible_mask_nll"][prompt_index])
            )
            if identity_delta > args.mask_identity_tolerance:
                raise ValueError(
                    f"all-visible attention mask changed NLL by {identity_delta:.6g}, "
                    f"above tolerance {args.mask_identity_tolerance:.6g}"
                )
            _save_progress(progress_path, progress)

        missing_since_checkpoint = 0
        for frame_index in intervention_frames:
            if math.isfinite(float(progress["influence"][prompt_index, frame_index])):
                continue
            visible = all_visible.clone()
            visible.index_fill_(0, visual_indices_by_frame[frame_index].to(backend.device), False)
            masked_nll = backend.response_mean_nll(
                full_cache,
                prompt["text"],
                token_ids,
                rope_position=int(history["rope_position"]),
                visible_cache_mask=visible,
            )
            progress["influence"][prompt_index, frame_index] = masked_nll - float(
                progress["full_nll"][prompt_index]
            )
            nll_calls += 1
            missing_since_checkpoint += 1
            if missing_since_checkpoint >= args.checkpoint_interval:
                _save_progress(progress_path, progress)
                missing_since_checkpoint = 0
        if missing_since_checkpoint:
            _save_progress(progress_path, progress)
        completed = int(np.isfinite(progress["influence"][prompt_index]).sum())
        print(
            f"behavioral prompt {prompt_index + 1}/18 {prompt['id']} "
            f"reference_tokens={len(token_ids)} interventions={completed}/90",
            flush=True,
        )
        gc.collect()
        if backend.device.type == "cuda":
            torch.cuda.empty_cache()

    complete_influence = np.isfinite(progress["influence"]).all()
    fold_rows: list[dict[str, Any]] = []
    if complete_influence:
        categories = list(_category_prompt_indices(prompts))
        category_column = {key: index for index, key in enumerate(categories)}
        selections = cross_fitted_selections(progress["influence"], prompts, args.frame_budget)
        for selection in selections:
            prompt_index = selection.held_out_prompt_index
            prompt = prompts[prompt_index]
            token_ids = _reference_ids(progress, prompt_index)
            if not math.isfinite(float(progress["matched_nll"][prompt_index])):
                progress["matched_nll"][prompt_index] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_visible_selected_frames(
                        full_cache,
                        visual_indices_by_frame,
                        selection.matched_frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            if not math.isfinite(float(progress["query_blind_nll"][prompt_index])):
                progress["query_blind_nll"][prompt_index] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_visible_selected_frames(
                        full_cache,
                        visual_indices_by_frame,
                        selection.query_blind_frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            for mismatch_key, mismatch_frames in selection.mismatched_frames.items():
                column = category_column[mismatch_key]
                if math.isfinite(float(progress["mismatched_nll"][prompt_index, column])):
                    continue
                progress["mismatched_nll"][prompt_index, column] = backend.response_mean_nll(
                    full_cache,
                    prompt["text"],
                    token_ids,
                    rope_position=int(history["rope_position"]),
                    visible_cache_mask=_visible_selected_frames(
                        full_cache,
                        visual_indices_by_frame,
                        mismatch_frames,
                        backend.device,
                    ),
                )
                nll_calls += 1
            _save_progress(progress_path, progress)
            fold_rows.append(
                {
                    "held_out_prompt_id": selection.held_out_prompt_id,
                    "category": selection.category,
                    "paraphrase_index": selection.paraphrase_index,
                    "matched_frames": list(selection.matched_frames),
                    "query_blind_frames": list(selection.query_blind_frames),
                    "mismatched_frames": {
                        key: list(frames) for key, frames in selection.mismatched_frames.items()
                    },
                }
            )
            print(f"behavioral cross-fit {selection.held_out_prompt_id} complete", flush=True)

    fully_complete = bool(
        complete_influence
        and np.isfinite(progress["full_nll"]).all()
        and np.isfinite(progress["matched_nll"]).all()
        and np.isfinite(progress["query_blind_nll"]).all()
        and int(np.isfinite(progress["mismatched_nll"]).sum()) == 18 * 5
    )
    metrics = summarize_behavioral_losses(
        progress["full_nll"],
        progress["matched_nll"],
        progress["query_blind_nll"],
        progress["mismatched_nll"],
    ) if fully_complete else None
    references = {}
    for prompt_index, prompt in enumerate(prompts):
        token_ids = _reference_ids(progress, prompt_index)
        if token_ids:
            references[prompt["id"]] = {
                "token_ids": list(token_ids),
                "text": backend.tokenizer.decode(token_ids, skip_special_tokens=True).strip(),
                "tokens": len(token_ids),
                "token_sha256": hashlib.sha256(
                    np.asarray(token_ids, dtype=np.int64).tobytes()
                ).hexdigest(),
            }
    metadata = {
        "schema_version": RAW_SCHEMA_VERSION,
        "status": "completed" if fully_complete else "engineering_partial",
        "config_signature": config_signature,
        "video": dict(video),
        **history,
        "references": references,
        "prompt_ids": [prompt["id"] for prompt in prompts],
        "frame_budget": args.frame_budget,
        "folds": fold_rows,
        "metrics": metrics,
        "mechanical_checks": {
            "visual_mask_preserves_all_control_tokens": True,
            "control_tokens_visible_per_condition": int(history["control_tokens"]),
            "max_all_visible_mask_nll_delta": float(
                np.nanmax(np.abs(progress["full_nll"] - progress["all_visible_mask_nll"]))
            ),
            "uses_query_attention_scorer": False,
        },
        "execution": {
            "nll_calls_this_process": nll_calls,
            "wall_seconds_this_process": time.perf_counter() - started,
        },
    }
    return metadata, progress


def collect(args: argparse.Namespace) -> None:
    manifest = load_manifest(Path(args.manifest))
    registry = load_prompt_registry(Path(args.prompt_registry))
    prompts = flattened_prompts(registry)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = _collection_config(args, manifest, registry)
    signature = _validate_or_write_run_config(output, config)
    if config["source_dirty"]:
        raise ValueError("behavioral Read collection requires a clean source worktree")

    backend = BehavioralReadBackend(
        Qwen3VLBackendConfig(
            model_path=args.model,
            device=args.device,
            dtype=args.dtype,
            max_pixels=args.max_pixels,
            image_processor_pixel_contract=args.image_processor_pixel_contract,
            preserve_visual_mrope=True,
            retain_frame_controls=True,
            encode_frame_timestamps=False,
            trace_generation=True,
            temporal_patch_mode="single",
            prerope_key_mode=args.qwen3_prerope_key_mode,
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
            raise ValueError(f"behavioral manifest does not contain requested keys: {sorted(missing)}")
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

    unrestricted = not args.keys and not args.limit and not args.prompt_ids and not args.intervention_frames
    if unrestricted:
        expected_stems = {_record_stem(video["key"]) for video in manifest["videos"]}
        actual_stems = {path.stem for path in records_dir.glob("*.json")}
        if actual_stems != expected_stems:
            raise ValueError("behavioral full collection record set does not match manifest")
        for stem in expected_stems:
            metadata = json.loads((records_dir / f"{stem}.json").read_text(encoding="utf-8"))
            if metadata.get("status") != "completed":
                raise ValueError("behavioral full collection contains an incomplete record")
        (output / "completed_at_utc.txt").write_text(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
            encoding="ascii",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query-conditioned behavioral-support preliminary analysis")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--prompt-registry", default=str(DEFAULT_PROMPT_REGISTRY))
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-label", required=True, choices=MODEL_LABELS)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physical-gpu-id", required=True)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--fps", type=float, default=DEFAULT_FPS)
    parser.add_argument("--analysis-seconds", type=float, default=DEFAULT_ANALYSIS_SECONDS)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--decode-max-pixels", type=int, default=DEFAULT_DECODE_MAX_PIXELS)
    parser.add_argument("--prefetch-frames", type=int, default=DEFAULT_PREFETCH_FRAMES)
    parser.add_argument("--image-processor-pixel-contract", default="explicit_min_max_v1")
    parser.add_argument("--qwen3-prerope-key-mode", default="inverse_bf16_v0")
    parser.add_argument("--reference-max-new-tokens", type=int, default=DEFAULT_REFERENCE_MAX_NEW_TOKENS)
    parser.add_argument("--frame-budget", type=int, default=DEFAULT_FRAME_BUDGET)
    parser.add_argument("--checkpoint-interval", type=int, default=DEFAULT_CHECKPOINT_INTERVAL)
    parser.add_argument("--mask-identity-tolerance", type=float, default=1e-4)
    parser.add_argument("--keys", nargs="*")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--prompt-ids", nargs="*")
    parser.add_argument("--intervention-frames", nargs="*", type=int)
    args = parser.parse_args()
    if args.reference_max_new_tokens < 1:
        parser.error("--reference-max-new-tokens must be positive")
    if args.frame_budget < 1 or args.frame_budget > 90:
        parser.error("--frame-budget must lie in [1, 90]")
    if args.checkpoint_interval < 1:
        parser.error("--checkpoint-interval must be positive")
    if args.mask_identity_tolerance < 0:
        parser.error("--mask-identity-tolerance must be nonnegative")
    return args


def main() -> None:
    collect(parse_args())


if __name__ == "__main__":
    main()
