from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import subprocess
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .backends.qwen3vl import Qwen3VLBackend, Qwen3VLBackendConfig, rotate_half
from .types import FrameFeatures, KVBundle, LayerKV
from .video import inspect_video, iter_video_frames, prefetch_map

SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
DEFAULT_SEED = 20260831
DEFAULT_ANALYSIS_SECONDS = 90.0
DEFAULT_FPS = 1.0
DEFAULT_MAX_PIXELS = 357_376
DEFAULT_DECODE_MAX_PIXELS = 552_960
DEFAULT_PREFETCH_FRAMES = 8
DEFAULT_QUERY_LAYER_FRACTION = 0.3
DEFAULT_VIDEOS_PER_SOURCE = 16
DEFAULT_STREAMING_ROOT = Path("data/StreamingBench")
DEFAULT_VIDEOMME_ROOT = Path("data/Video-MME")
PILOT_EXCLUSIONS = (
    "collection_a:videos/Real-Time Visual Understanding/sample_1/video.mp4",
    "collection_b:data/-3t1rj8g6yg.mp4",
)
QUERY_PROBES: tuple[tuple[str, str], ...] = (
    ("objects_people", "Identify the objects and people visible in the video."),
    ("actions_interactions", "Describe the actions and interactions that occur in the video."),
    (
        "text_symbols",
        "Read the visible text, numbers, symbols, and interface elements in the video.",
    ),
    (
        "spatial_relations",
        "Describe where important entities are and how they are spatially related.",
    ),
    (
        "attributes_appearance",
        "Describe visual attributes such as color, shape, clothing, and appearance.",
    ),
    (
        "changes_events",
        "Describe the important changes, events, and transitions over time.",
    ),
)


@dataclass(frozen=True)
class ManifestVideo:
    key: str
    source: str
    path: str
    relative_path: str
    file_sha256: str
    file_bytes: int
    duration_seconds: float
    width: int
    height: int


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


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    canonical = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _source_candidates(root: Path, source: str) -> list[Path]:
    if source == "collection_a":
        return sorted((root / "videos").glob("**/video.mp4"))
    if source == "collection_b":
        return sorted((root / "data").glob("*.mp4"))
    raise ValueError(f"unknown source: {source}")


def _candidate_order(seed: int, source: str, relative_path: str) -> str:
    return hashlib.sha256(f"{seed}\0{source}\0{relative_path}".encode()).hexdigest()


def build_manifest(
    *,
    streaming_root: Path,
    videomme_root: Path,
    videos_per_source: int,
    seed: int,
    minimum_duration_seconds: float,
    metadata_max_pixels: int,
    exclusions: Sequence[str] = PILOT_EXCLUSIONS,
) -> dict[str, Any]:
    if videos_per_source < 1:
        raise ValueError("videos_per_source must be positive")
    if minimum_duration_seconds <= 0:
        raise ValueError("minimum duration must be positive")
    excluded = set(exclusions)
    roots = {
        "collection_a": streaming_root.resolve(),
        "collection_b": videomme_root.resolve(),
    }
    videos: list[ManifestVideo] = []
    for source, root in roots.items():
        candidates = []
        for path in _source_candidates(root, source):
            relative = path.relative_to(root).as_posix()
            key = f"{source}:{relative}"
            if key in excluded:
                continue
            candidates.append((_candidate_order(seed, source, relative), key, relative, path))
        selected = 0
        for _, key, relative, path in sorted(candidates):
            info = inspect_video(path, metadata_max_pixels)
            if info.duration + 1e-6 < minimum_duration_seconds:
                continue
            videos.append(
                ManifestVideo(
                    key=key,
                    source=source,
                    path=str(path.resolve()),
                    relative_path=relative,
                    file_sha256=sha256_file(path),
                    file_bytes=path.stat().st_size,
                    duration_seconds=info.duration,
                    width=info.width,
                    height=info.height,
                )
            )
            selected += 1
            if selected == videos_per_source:
                break
        if selected != videos_per_source:
            raise ValueError(
                f"{source} has only {selected} videos satisfying the frozen duration rule, expected {videos_per_source}"
            )

    payload = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "selection": {
            "seed": seed,
            "videos_per_source": videos_per_source,
            "minimum_duration_seconds": minimum_duration_seconds,
            "metadata_max_pixels": metadata_max_pixels,
            "rule": "sort SHA256(seed\\0source\\0relative_path), then take first duration-eligible files",
            "pilot_exclusions": list(exclusions),
            "uses_questions_answers_labels_or_scores": False,
        },
        "roots": {source: str(root) for source, root in roots.items()},
        "videos": [asdict(video) for video in videos],
    }
    payload["identity_sha256"] = canonical_sha256(payload)
    return payload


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
    for key in PILOT_EXCLUSIONS:
        source, relative = key.split(":", 1)
        path = roots[source] / relative
        if not path.is_file():
            raise FileNotFoundError(f"missing registered pilot video: {path}")
        info = inspect_video(path, metadata_max_pixels)
        videos.append(
            asdict(
                ManifestVideo(
                    key=key,
                    source=source,
                    path=str(path.resolve()),
                    relative_path=relative,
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
            "seed": DEFAULT_SEED,
            "videos_per_source": 1,
            "minimum_duration_seconds": 0.0,
            "metadata_max_pixels": metadata_max_pixels,
            "rule": "two fixed engineering-pilot videos excluded from the registered cohort",
            "pilot_exclusions": [],
            "uses_questions_answers_labels_or_scores": False,
            "engineering_pilot": True,
        },
        "roots": {source: str(root) for source, root in roots.items()},
        "videos": videos,
    }
    payload["identity_sha256"] = canonical_sha256(payload)
    return payload


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ValueError("unsupported lifecycle-analysis manifest schema")
    identity = manifest.get("identity_sha256")
    unsigned = {key: value for key, value in manifest.items() if key != "identity_sha256"}
    if identity != canonical_sha256(unsigned):
        raise ValueError("lifecycle-analysis manifest identity hash mismatch")
    videos = manifest.get("videos", [])
    if len(videos) != 2 * int(manifest["selection"]["videos_per_source"]):
        raise ValueError("lifecycle-analysis manifest has the wrong number of videos")
    keys = [str(video["key"]) for video in videos]
    if len(set(keys)) != len(keys):
        raise ValueError("lifecycle-analysis manifest contains duplicate video keys")
    counts = {source: sum(video["source"] == source for video in videos) for source in ("collection_a", "collection_b")}
    expected = int(manifest["selection"]["videos_per_source"])
    if counts != {"collection_a": expected, "collection_b": expected}:
        raise ValueError(f"lifecycle-analysis source counts are not balanced: {counts}")
    return manifest


def normalized_frame_prototypes(frame_tokens: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(frame_tokens) < 2:
        raise ValueError("at least two frames are required")
    prototypes = []
    hidden = None
    for tokens in frame_tokens:
        if tokens.ndim != 2 or tokens.shape[0] == 0:
            raise ValueError("frame tokens must have shape [tokens, hidden]")
        if hidden is None:
            hidden = int(tokens.shape[1])
        elif int(tokens.shape[1]) != hidden:
            raise ValueError("frame hidden dimensions differ")
        prototypes.append(tokens.detach().float().mean(dim=0))
    stacked = torch.stack(prototypes)
    return torch.nn.functional.normalize(stacked, dim=-1)


def causal_change(prototypes: torch.Tensor) -> torch.Tensor:
    if prototypes.ndim != 2 or prototypes.shape[0] < 2:
        raise ValueError("prototypes must have shape [frames, hidden] with at least two frames")
    normalized = torch.nn.functional.normalize(prototypes.float(), dim=-1)
    change = torch.full((normalized.shape[0],), torch.nan, dtype=torch.float32)
    change[1:] = 1.0 - (normalized[1:] * normalized[:-1]).sum(dim=-1)
    return change


def arrival_novelty(prototypes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if prototypes.ndim != 2 or prototypes.shape[0] < 2:
        raise ValueError("prototypes must have shape [frames, hidden] with at least two frames")
    normalized = torch.nn.functional.normalize(prototypes.float(), dim=-1)
    similarities = normalized @ normalized.transpose(0, 1)
    past_similarity = torch.full((normalized.shape[0],), torch.nan, dtype=torch.float32)
    for frame_index in range(1, normalized.shape[0]):
        past_similarity[frame_index] = similarities[frame_index, :frame_index].max()
    novelty = 1.0 - past_similarity
    return past_similarity, novelty


def top_count(total: int, fraction: float) -> int:
    if total < 1:
        raise ValueError("selection total must be positive")
    if not 0 < fraction <= 1:
        raise ValueError("selection fraction must lie in (0, 1]")
    return max(1, min(total, math.ceil(total * fraction)))


def stable_top_indices(values: torch.Tensor, count: int) -> torch.Tensor:
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("ranking values must be a nonempty vector")
    if not 1 <= count <= values.numel():
        raise ValueError("top-k count is outside the vector")
    if not bool(torch.isfinite(values).all().item()):
        raise ValueError("ranking values contain non-finite entries")
    return torch.argsort(values, descending=True, stable=True)[:count]


def gini_nonnegative(values: torch.Tensor) -> float:
    if values.ndim != 1 or values.numel() == 0:
        raise ValueError("Gini input must be a nonempty vector")
    values = values.detach().float()
    if not bool(torch.isfinite(values).all().item()) or bool((values < 0).any().item()):
        raise ValueError("Gini input must be finite and nonnegative")
    total = float(values.sum().item())
    if total == 0:
        return 0.0
    ordered = torch.sort(values).values
    index = torch.arange(1, ordered.numel() + 1, dtype=torch.float32, device=ordered.device)
    coefficient = (2.0 * (index * ordered).sum() / (ordered.numel() * ordered.sum())) - (
        ordered.numel() + 1
    ) / ordered.numel()
    return float(coefficient.item())


def change_statistics(prototypes: torch.Tensor, *, top_fraction: float = 0.2) -> dict[str, Any]:
    change = causal_change(prototypes)
    measured = change[1:]
    if not bool(torch.isfinite(measured).all().item()):
        raise ValueError("causal change contains non-finite entries")
    measured = measured.clamp_min(0.0)
    total = float(measured.sum().item())
    if total <= 0:
        raise ValueError("video has zero total causal change")
    count = top_count(measured.numel(), top_fraction)
    ordered = torch.sort(measured, descending=True, stable=True).values
    curve = torch.cat(
        [torch.zeros(1, dtype=torch.float32), ordered.cumsum(dim=0) / ordered.sum()],
        dim=0,
    )
    mean = float(measured.mean().item())
    standard_deviation = float(measured.std(unbiased=False).item())
    return {
        "causal_change": [None if not math.isfinite(float(value)) else float(value) for value in change],
        "top_fraction": top_fraction,
        "top_count": count,
        "top_change_share": float(ordered[:count].sum().item() / total),
        "gini": gini_nonnegative(measured),
        "coefficient_of_variation": standard_deviation / mean if mean > 0 else 0.0,
        "cumulative_frame_fraction": torch.linspace(0.0, 1.0, steps=curve.numel()).tolist(),
        "cumulative_change_share": curve.tolist(),
    }


def future_replacement_statistics(
    prototypes: torch.Tensor,
    timestamps: torch.Tensor,
    *,
    horizons: Sequence[float] = (5.0, 15.0, 30.0),
    margins: Sequence[float] = (0.0, 0.01, 0.05),
    top_fraction: float = 0.2,
    selection_start_seconds: float = 30.0,
    selection_end_seconds: float = 60.0,
    minimum_past_observations: int = 30,
) -> dict[str, Any]:
    if timestamps.ndim != 1 or timestamps.shape[0] != prototypes.shape[0]:
        raise ValueError("timestamps must align one-to-one with frame prototypes")
    if not bool(torch.isfinite(timestamps).all().item()):
        raise ValueError("timestamps contain non-finite values")
    if not bool((timestamps[1:] > timestamps[:-1]).all().item()):
        raise ValueError("timestamps must be strictly increasing")
    normalized = torch.nn.functional.normalize(prototypes.float(), dim=-1)
    similarities = normalized @ normalized.transpose(0, 1)
    if not horizons or any(horizon <= 0 for horizon in horizons):
        raise ValueError("future horizons must be positive")
    if selection_start_seconds < 0 or selection_end_seconds <= selection_start_seconds:
        raise ValueError("replacement selection interval is invalid")
    if minimum_past_observations < 1:
        raise ValueError("minimum past observations must be positive")
    past_similarity, novelty = arrival_novelty(normalized)
    rows: dict[str, Any] = {}
    final_timestamp = float(timestamps[-1].item())
    maximum_horizon = max(float(horizon) for horizon in horizons)
    eligible = [
        index
        for index in range(1, prototypes.shape[0])
        if selection_start_seconds <= float(timestamps[index].item()) < selection_end_seconds
        and index >= minimum_past_observations
        and float(timestamps[index].item()) + maximum_horizon <= final_timestamp + 1e-6
    ]
    if not eligible:
        raise ValueError("no frames satisfy the fixed replacement selection interval")
    eligible_tensor = torch.tensor(eligible, dtype=torch.long)
    selected_local = stable_top_indices(
        novelty.index_select(0, eligible_tensor),
        top_count(len(eligible), top_fraction),
    )
    selected = eligible_tensor.index_select(0, selected_local)
    for horizon in horizons:
        gains = []
        future_similarities = []
        for frame_index in selected.tolist():
            future = [
                other
                for other in range(frame_index + 1, prototypes.shape[0])
                if float(timestamps[other].item()) <= float(timestamps[frame_index].item()) + float(horizon) + 1e-6
            ]
            if not future:
                raise AssertionError("eligible frame unexpectedly has no future observation")
            future_max = similarities[frame_index, torch.tensor(future, dtype=torch.long)].max()
            future_similarities.append(float(future_max.item()))
            gains.append(float(future_max.item() - past_similarity[frame_index].item()))
        gain_tensor = torch.tensor(gains, dtype=torch.float32)
        positive = gain_tensor[gain_tensor > 0]
        rows[f"{horizon:g}"] = {
            "horizon_seconds": float(horizon),
            "eligible_frames": len(eligible),
            "selection_start_seconds": selection_start_seconds,
            "selection_end_seconds": selection_end_seconds,
            "minimum_past_observations": minimum_past_observations,
            "arrival_novel_frames": selected.tolist(),
            "past_similarity": [float(past_similarity[index].item()) for index in selected.tolist()],
            "future_similarity": future_similarities,
            "similarity_gain": gains,
            "replacement_fraction_by_margin": {
                f"{margin:g}": float((gain_tensor >= float(margin)).float().mean().item()) for margin in margins
            },
            "median_positive_similarity_gain": float(positive.median().item()) if positive.numel() else 0.0,
        }
    return rows


def jaccard(left: set[int], right: set[int]) -> float:
    union = left | right
    if not union:
        raise ValueError("Jaccard sets cannot both be empty")
    return len(left & right) / len(union)


def pairwise_set_statistics(selections: dict[str, set[int]]) -> dict[str, Any]:
    keys = list(selections)
    pairs = []
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1 :]:
            pairs.append(
                {
                    "left": left,
                    "right": right,
                    "intersection": len(selections[left] & selections[right]),
                    "union": len(selections[left] | selections[right]),
                    "jaccard": jaccard(selections[left], selections[right]),
                }
            )
    if not pairs:
        raise ValueError("at least two selections are required")
    cardinalities = {len(values) for values in selections.values()}
    if len(cardinalities) != 1:
        raise ValueError("union multiplier requires equal-size selections")
    selection_size = cardinalities.pop()
    return {
        "pairs": pairs,
        "mean_pairwise_jaccard": float(np.mean([row["jaccard"] for row in pairs])),
        "median_pairwise_jaccard": float(np.median([row["jaccard"] for row in pairs])),
        "union_size": len(set().union(*selections.values())),
        "selection_size": selection_size,
        "union_multiplier": len(set().union(*selections.values())) / selection_size,
    }


def query_read_statistics(
    query_scores: torch.Tensor,
    query_keys: Sequence[str],
    frame_token_counts: Sequence[int],
    change: torch.Tensor,
    *,
    token_fractions: Sequence[float] = (0.05, 0.1, 0.2),
    frame_fractions: Sequence[float] = (0.1, 0.2, 0.3),
    within_frame_score_fraction: float = 0.1,
) -> dict[str, Any]:
    if query_scores.ndim != 2 or query_scores.shape[0] != len(query_keys):
        raise ValueError("query score rows must align with query keys")
    if query_scores.shape[1] != sum(frame_token_counts):
        raise ValueError("query score columns must align with frame token counts")
    if change.ndim != 1 or change.numel() != len(frame_token_counts):
        raise ValueError("causal change must align with frames")
    if not math.isnan(float(change[0])) or not bool(torch.isfinite(change[1:]).all().item()):
        raise ValueError("causal change must have one initial NaN followed by finite values")
    if not bool(torch.isfinite(query_scores).all().item()):
        raise ValueError("query scores contain non-finite values")
    if len(set(query_keys)) != len(query_keys):
        raise ValueError("query keys must be unique")

    frame_scores = torch.empty(
        (len(query_keys), len(frame_token_counts)),
        dtype=torch.float32,
    )
    start = 0
    for frame_index, count in enumerate(frame_token_counts):
        if count < 1:
            raise ValueError("every frame must contain at least one visual token")
        frame_values = query_scores[:, start : start + count]
        per_frame_count = top_count(count, within_frame_score_fraction)
        frame_scores[:, frame_index] = torch.topk(
            frame_values,
            k=per_frame_count,
            dim=-1,
            largest=True,
            sorted=False,
        ).values.mean(dim=-1)
        start += count

    result: dict[str, Any] = {
        "query_keys": list(query_keys),
        "within_frame_score_fraction": within_frame_score_fraction,
        "frame_scores": frame_scores.tolist(),
        "token_fractions": {},
        "frame_fractions": {},
    }
    for fraction in token_fractions:
        count = top_count(query_scores.shape[1], float(fraction))
        selections = {
            key: set(stable_top_indices(query_scores[index], count).tolist()) for index, key in enumerate(query_keys)
        }
        ranked_change = change.clone().float()
        ranked_change[0] = ranked_change[1:].max() + 1.0
        token_change = torch.repeat_interleave(
            ranked_change,
            torch.tensor(frame_token_counts, dtype=torch.long),
        )
        write_set = set(stable_top_indices(token_change, count).tolist())
        recalls = {key: len(write_set & selected) / len(selected) for key, selected in selections.items()}
        result["token_fractions"][f"{fraction:g}"] = {
            "fraction": float(fraction),
            "selected_indices": {key: sorted(values) for key, values in selections.items()},
            "write_selected_indices": sorted(write_set),
            "write_to_query_recall": recalls,
            "mean_write_to_query_recall": float(np.mean(list(recalls.values()))),
            **pairwise_set_statistics(selections),
        }

    for fraction in frame_fractions:
        count = top_count(len(frame_token_counts), float(fraction))
        selections = {
            key: set(stable_top_indices(frame_scores[index], count).tolist()) for index, key in enumerate(query_keys)
        }
        remaining = max(0, count - 1)
        change_candidates = change[1:]
        write_set = {0}
        if remaining:
            write_set.update((stable_top_indices(change_candidates, remaining) + 1).tolist())
        recalls = {key: len(write_set & selected) / len(selected) for key, selected in selections.items()}
        result["frame_fractions"][f"{fraction:g}"] = {
            "fraction": float(fraction),
            "selected_indices": {key: sorted(values) for key, values in selections.items()},
            "write_selected_indices": sorted(write_set),
            "write_to_query_recall": recalls,
            "mean_write_to_query_recall": float(np.mean(list(recalls.values()))),
            **pairwise_set_statistics(selections),
        }
    return result


class Qwen3VLLifecycleBackend(Qwen3VLBackend):
    """Analysis adapter that appends complete frame KVs without a text query."""

    @torch.inference_mode()
    def append_uncompressed_frame(
        self,
        frame: FrameFeatures,
        past_kv: KVBundle,
        *,
        frame_index: int,
    ) -> tuple[KVBundle, torch.Tensor, int]:
        frame.validate()
        selected = frame.tokens.to(self.device, self.dtype)
        control_ids = torch.tensor([[self.vision_start_id, self.vision_end_id]], device=self.device)
        embed = self.model.model.get_input_embeddings()
        inputs_embeds = torch.cat(
            [embed(control_ids[:, :1]), selected.unsqueeze(0), embed(control_ids[:, 1:])],
            dim=1,
        )
        visual_mask = torch.zeros(inputs_embeds.shape[:2], device=self.device, dtype=torch.bool)
        visual_mask[:, 1 : 1 + selected.shape[0]] = True
        deepstack = [feature.to(self.device, self.dtype) for feature in frame.deepstack]
        cache, next_cache_position = self._cache(past_kv)
        past_tokens = cache.get_seq_length()
        selected_indices = torch.arange(selected.shape[0], device=self.device)
        positions, _ = self._multimodal_positions(
            past_tokens=past_tokens,
            selected_indices=selected_indices,
            grid_hw=frame.grid_hw,
            probe_tokens=0,
            rope_position=next_cache_position,
        )
        with self._capture_normalized_pre_rope_keys() as captured_keys:
            outputs = self.model.model.language_model(
                inputs_embeds=inputs_embeds,
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                output_attentions=False,
                visual_pos_masks=visual_mask,
                deepstack_visual_embeds=deepstack or None,
                return_dict=True,
            )
        if outputs.past_key_values is None:
            raise RuntimeError("Qwen3-VL returned no KV cache during lifecycle analysis")
        pre_rope_keys = self._validate_normalized_pre_rope_keys(
            captured_keys,
            expected_tokens=inputs_embeds.shape[1],
        )
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if pre_rope_keys is None:
            cos, sin = self.model.model.language_model.rotary_emb(inputs_embeds, positions[1:])
        current_tokens = int(inputs_embeds.shape[1])
        layers: list[LayerKV] = []
        for layer_index, layer in enumerate(outputs.past_key_values.layers):
            key = layer.keys[..., past_tokens : past_tokens + current_tokens, :].detach().clone()
            value = layer.values[..., past_tokens : past_tokens + current_tokens, :].detach().clone()
            if pre_rope_keys is None:
                if cos is None or sin is None:
                    raise RuntimeError("inverse pre-RoPE recovery requires rotary factors")
                local_cos = cos.unsqueeze(1)
                local_sin = sin.unsqueeze(1)
                raw_key = (key * local_cos - rotate_half(key) * local_sin).detach()
            else:
                raw_key = pre_rope_keys[layer_index].clone()
            layers.append(LayerKV(key, value, raw_key))

        frame_span = max(frame.grid_hw) + 2
        current_rotary = positions[1:, 0]
        frame_ids = torch.full((current_tokens,), frame_index, dtype=torch.long, device=self.device)
        rope_offsets = current_rotary - next_cache_position
        frame_spans = torch.full((current_tokens,), frame_span, dtype=torch.long, device=self.device)
        bundle = KVBundle(tuple(layers), frame_ids, rope_offsets, frame_spans)
        visual_local_indices = torch.arange(1, 1 + selected.shape[0], device=self.device)
        next_rope_position = next_cache_position + frame_span
        return bundle, visual_local_indices, next_rope_position


def _record_stem(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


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


def _collection_config(args: argparse.Namespace, manifest: dict[str, Any]) -> dict[str, Any]:
    worktree = Path(__file__).resolve().parents[2]
    revision, dirty = _git_state(worktree)
    return {
        "schema_version": SCHEMA_VERSION,
        "source_revision": revision,
        "source_dirty": dirty,
        "manifest_path": str(Path(args.manifest).resolve()),
        "manifest_sha256": sha256_file(Path(args.manifest)),
        "manifest_identity_sha256": manifest["identity_sha256"],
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
        "query_probes": [{"key": key, "text": text} for key, text in QUERY_PROBES],
        "uses_questions_answers_labels_or_scores": False,
    }


def _validate_or_write_run_config(output: Path, config: dict[str, Any]) -> None:
    path = output / "run.json"
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("existing lifecycle-analysis output has a different signed configuration")
    else:
        _atomic_write_json(path, config)
    signature = canonical_sha256(config)
    signature_path = output / "config.signature"
    if signature_path.exists() and signature_path.read_text(encoding="utf-8").strip() != signature:
        raise ValueError("existing lifecycle-analysis signature does not match the run configuration")
    if not signature_path.exists():
        signature_path.write_text(signature + "\n", encoding="ascii")


def collect_video(
    video: dict[str, Any],
    backend: Qwen3VLLifecycleBackend,
    *,
    fps: float,
    analysis_seconds: float,
    decode_max_pixels: int,
    prefetch_frames: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray[Any, Any]]]:
    started = time.perf_counter()
    path = Path(video["path"])
    info, iterator = iter_video_frames(
        path,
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
        raise ValueError(f"{video['key']} produced {len(timestamps)} frames, expected exactly {expected_frames}")
    if any(grid != grid_shapes[0] for grid in grid_shapes):
        raise ValueError(f"{video['key']} changed visual grid within its fixed-resolution prefix")
    visual_indices = torch.cat(global_visual_indices).to(backend.device)
    visual_cache = past.select(visual_indices)
    if visual_cache.tokens != sum(frame_token_counts):
        raise AssertionError("visual cache does not align with per-frame token counts")
    del past, global_visual_indices, visual_indices
    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()

    query_rows = []
    query_telemetry: dict[str, Any] = {}
    for key, query in QUERY_PROBES:
        score, telemetry = backend.score_query_attention(query, (visual_cache,))
        if score.shape != (visual_cache.tokens,):
            raise AssertionError("query score does not align with the visual cache")
        query_rows.append(score.detach().float().cpu())
        query_telemetry[key] = telemetry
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
        "schema_version": SCHEMA_VERSION,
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
        "grid_shapes": grid_shapes,
        "query_keys": [key for key, _ in QUERY_PROBES],
        "query_score_sha256": {key: tensor_sha256(query_scores[index]) for index, (key, _) in enumerate(QUERY_PROBES)},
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
    manifest_path = Path(args.manifest)
    manifest = load_manifest(manifest_path)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    config = _collection_config(args, manifest)
    _validate_or_write_run_config(output, config)
    if config["source_dirty"]:
        raise ValueError("lifecycle-analysis collection requires a clean source worktree")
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
            raise ValueError(f"requested video keys are absent from the manifest: {sorted(missing)}")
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
            raise ValueError("full collection record set does not match the registered manifest")
        (output / "completed_at_utc.txt").write_text(
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
            encoding="ascii",
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect benchmark-independent evidence-lifecycle measurements")
    subparsers = parser.add_subparsers(dest="command", required=True)
    manifest = subparsers.add_parser("build-manifest", description="Build the frozen unlabeled-video manifest")
    manifest.add_argument("--streaming-root", default=str(DEFAULT_STREAMING_ROOT))
    manifest.add_argument("--videomme-root", default=str(DEFAULT_VIDEOMME_ROOT))
    manifest.add_argument("--videos-per-source", type=int, default=DEFAULT_VIDEOS_PER_SOURCE)
    manifest.add_argument("--seed", type=int, default=DEFAULT_SEED)
    manifest.add_argument("--minimum-duration-seconds", type=float, default=DEFAULT_ANALYSIS_SECONDS)
    manifest.add_argument("--metadata-max-pixels", type=int, default=DEFAULT_DECODE_MAX_PIXELS)
    manifest.add_argument("--engineering-pilot", action="store_true")
    manifest.add_argument("--output", required=True)

    collect_parser = subparsers.add_parser("collect", description="Collect one model's raw lifecycle arrays")
    collect_parser.add_argument("--manifest", required=True)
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
    if args.command == "build-manifest":
        if args.engineering_pilot:
            payload = build_pilot_manifest(
                streaming_root=Path(args.streaming_root),
                videomme_root=Path(args.videomme_root),
                metadata_max_pixels=args.metadata_max_pixels,
            )
        else:
            payload = build_manifest(
                streaming_root=Path(args.streaming_root),
                videomme_root=Path(args.videomme_root),
                videos_per_source=args.videos_per_source,
                seed=args.seed,
                minimum_duration_seconds=args.minimum_duration_seconds,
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
