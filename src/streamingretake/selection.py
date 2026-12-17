from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F

from .prototype import PivotPrototype
from .ranking import percentile_rank, percentile_rank_rows, stable_topk
from .types import FrameFeatures, KVBundle


@dataclass(frozen=True)
class VisualSelection:
    indices: torch.Tensor
    importance: torch.Tensor
    pivot_residual: torch.Tensor
    motion_residual: torch.Tensor
    visual_saliency: torch.Tensor
    query_saliency: torch.Tensor | None


def cosine_distance(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    left = F.normalize(left.float(), dim=-1)
    right = F.normalize(right.float(), dim=-1)
    return 1.0 - left @ right.transpose(-1, -2)


def top_half_mean(values: torch.Tensor) -> float:
    """Parameter-free TopMean: mean of values at or above their median."""

    if values.numel() == 0:
        return 0.0
    median = values.float().median()
    top = values.float()[values.float() >= median]
    return float(top.mean().item())


def motion_residual(current: FrameFeatures, previous: FrameFeatures | None) -> torch.Tensor:
    n = current.tokens.shape[0]
    if previous is None or previous.grid_hw != current.grid_hw:
        return torch.ones(n, device=current.tokens.device, dtype=torch.float32)

    height, width = current.grid_hw
    current_norm = F.normalize(current.tokens.float(), dim=-1)
    previous_norm = F.normalize(previous.tokens.float(), dim=-1)
    channels = previous_norm.shape[-1]

    previous_chw = previous_norm.reshape(height, width, channels).permute(2, 0, 1).unsqueeze(0)
    neighborhoods = F.unfold(previous_chw, kernel_size=3, padding=1)
    neighborhoods = neighborhoods.transpose(1, 2).reshape(n, channels, 9).transpose(1, 2)
    similarity = torch.bmm(current_norm.unsqueeze(1), neighborhoods.transpose(1, 2)).squeeze(1)

    valid = F.unfold(
        torch.ones((1, 1, height, width), device=current.tokens.device, dtype=torch.float32),
        kernel_size=3,
        padding=1,
    )
    valid = valid.squeeze(0).transpose(0, 1).bool()
    similarity.masked_fill_(~valid, -torch.inf)
    return 1.0 - similarity.max(dim=-1).values


def select_visual_tokens(
    frame: FrameFeatures,
    previous: FrameFeatures | None,
    pivot: PivotPrototype | None,
    budget: int,
    query_embeddings: torch.Tensor | None,
) -> VisualSelection:
    """Evidence-based within-frame visual token selection (Write stage)."""

    frame.validate()
    tokens = frame.tokens
    n = tokens.shape[0]
    budget = max(1, min(int(budget), n))

    if pivot is None:
        pivot_residual = torch.ones(n, device=tokens.device, dtype=torch.float32)
    else:
        similarity, _ = pivot.similarities(tokens)
        pivot_residual = 1.0 - similarity
    mot_residual = motion_residual(frame, previous)
    if frame.vit_saliency is None:
        visual_saliency = tokens.float().norm(dim=-1)
    else:
        visual_saliency = frame.vit_saliency.float()

    components = [
        percentile_rank(pivot_residual),
        percentile_rank(mot_residual),
        percentile_rank(visual_saliency),
    ]
    query_saliency = None
    if query_embeddings is not None and query_embeddings.numel():
        token_norm = F.normalize(tokens.float(), dim=-1)
        query_norm = F.normalize(query_embeddings.to(tokens.device).float(), dim=-1)
        query_saliency = (token_norm @ query_norm.T).max(dim=-1).values
        components.append(percentile_rank(query_saliency))

    importance = torch.stack(components).sum(dim=0)
    indices = stable_topk(importance, budget).sort().values
    return VisualSelection(
        indices=indices,
        importance=importance,
        pivot_residual=pivot_residual,
        motion_residual=mot_residual,
        visual_saliency=visual_saliency,
        query_saliency=query_saliency,
    )


def _layer_vectors(bundle: KVBundle, attribute: Literal["value", "raw_key"]) -> list[torch.Tensor | None]:
    vectors: list[torch.Tensor | None] = []
    for layer in bundle.layers:
        tensor = getattr(layer, attribute)
        if tensor is None:
            vectors.append(None)
        else:
            vectors.append(tensor[0].transpose(0, 1).reshape(bundle.tokens, -1))
    return vectors


def _layerwise_min_cosine(
    current: list[torch.Tensor | None], pivot: list[torch.Tensor | None]
) -> tuple[torch.Tensor, torch.Tensor]:
    available = [index for index, pair in enumerate(zip(current, pivot)) if pair[0] is not None and pair[1] is not None]
    if not available:
        raise ValueError("no layer tensors are available for residual computation")

    groups: dict[int, list[int]] = {}
    for index in available:
        current_tensor = current[index]
        pivot_tensor = pivot[index]
        assert current_tensor is not None and pivot_tensor is not None
        if current_tensor.shape[-1] != pivot_tensor.shape[-1]:
            raise ValueError("current and pivot layer dimensions do not match")
        groups.setdefault(current_tensor.shape[-1], []).append(index)

    results: list[torch.Tensor] = []
    ordered_indices: list[int] = []
    for indices in groups.values():
        current_tensors = []
        pivot_tensors = []
        for index in indices:
            current_tensor = current[index]
            pivot_tensor = pivot[index]
            assert current_tensor is not None and pivot_tensor is not None
            current_tensors.append(current_tensor)
            pivot_tensors.append(pivot_tensor)
        current_batch = torch.stack(current_tensors)
        pivot_batch = torch.stack(pivot_tensors)
        results.append(cosine_distance(current_batch, pivot_batch).min(dim=-1).values)
        ordered_indices.extend(indices)
    reference = results[0]
    index_tensor = torch.tensor(ordered_indices, dtype=torch.long, device=reference.device)
    return torch.cat(results, dim=0), index_tensor


def kv_residual(current: KVBundle, pivot: KVBundle | None) -> torch.Tensor:
    """Cross-layer KV residual with value-only fallback when raw keys are absent."""

    if not current.layers:
        return torch.empty(0)
    token_count = current.tokens
    if pivot is None or not pivot.layers:
        return torch.ones(len(current.layers), token_count, device=current.layers[0].value.device)
    if len(current.layers) != len(pivot.layers):
        raise ValueError("pivot and current caches have different layer counts")

    value_distance, value_indices = _layerwise_min_cosine(
        _layer_vectors(current, "value"), _layer_vectors(pivot, "value")
    )
    residual = torch.empty((len(current.layers), token_count), device=value_distance.device, dtype=value_distance.dtype)
    residual.index_copy_(0, value_indices, value_distance)

    current_keys = _layer_vectors(current, "raw_key")
    pivot_keys = _layer_vectors(pivot, "raw_key")
    if any(left is not None and right is not None for left, right in zip(current_keys, pivot_keys)):
        key_distance, key_indices = _layerwise_min_cosine(current_keys, pivot_keys)
        combined = 0.5 * residual.index_select(0, key_indices) + 0.5 * key_distance
        residual.index_copy_(0, key_indices, combined)
    return residual


def kv_keep_score(
    layer_attention: torch.Tensor,
    residual: torch.Tensor,
    pre_importance: torch.Tensor,
) -> torch.Tensor:
    """Persistent KV importance score G_{t,i} (Eq. 2): probe attention + KV residual + visual importance."""

    if layer_attention.shape != residual.shape:
        raise ValueError(
            f"attention/residual shape mismatch: {tuple(layer_attention.shape)} vs {tuple(residual.shape)}"
        )
    if layer_attention.shape[-1] != pre_importance.numel():
        raise ValueError("pre-LLM importance does not align with retained K/V tokens")
    llm_saliency = percentile_rank_rows(layer_attention).mean(dim=0)
    residual_rank = percentile_rank_rows(residual).mean(dim=0)
    pre_rank = percentile_rank(pre_importance)
    return llm_saliency + residual_rank + pre_rank
