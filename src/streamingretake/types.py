from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class FrameFeatures:
    """LLM-facing visual tokens for one causal frame or temporal patch."""

    tokens: torch.Tensor
    grid_hw: tuple[int, int]
    deepstack: tuple[torch.Tensor, ...] = ()
    vit_saliency: torch.Tensor | None = None
    payload: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.tokens.ndim != 2:
            raise ValueError(f"tokens must be [N,D], got {tuple(self.tokens.shape)}")
        if self.grid_hw[0] * self.grid_hw[1] != self.tokens.shape[0]:
            raise ValueError(f"grid {self.grid_hw} does not match {self.tokens.shape[0]} tokens")
        for feature in self.deepstack:
            if feature.shape != self.tokens.shape:
                raise ValueError("every deepstack feature must align with the LLM-facing tokens")
        if self.vit_saliency is not None and self.vit_saliency.shape != (self.tokens.shape[0],):
            raise ValueError("vit_saliency must have one value per token")
        source_frames = int(self.payload.get("source_frames", 1))
        if source_frames < 1:
            raise ValueError("source_frames must be positive")


@dataclass(frozen=True)
class LayerKV:
    key: torch.Tensor
    value: torch.Tensor
    raw_key: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.key.shape != self.value.shape or self.key.ndim != 4:
            raise ValueError("K/V tensors must share [batch, heads, tokens, dim]")
        if self.raw_key is not None and self.raw_key.shape != self.key.shape:
            raise ValueError("pre-RoPE key must align with the cached key")

    @property
    def tokens(self) -> int:
        return int(self.key.shape[-2])

    def select(self, indices: torch.Tensor) -> LayerKV:
        indices = indices.to(self.key.device)
        raw_key = self.raw_key.index_select(-2, indices) if self.raw_key is not None else None
        return LayerKV(self.key.index_select(-2, indices), self.value.index_select(-2, indices), raw_key)


@dataclass(frozen=True)
class KVBundle:
    layers: tuple[LayerKV, ...]
    # Position metadata is separate from the layer tensors so pruned caches can
    # receive compact positions without discarding Qwen's 3-D M-RoPE geometry.
    frame_ids: torch.Tensor | None = None
    rope_offsets: torch.Tensor | None = None
    frame_spans: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.layers and len({layer.tokens for layer in self.layers}) != 1:
            raise ValueError("all cache layers must retain the same token indices")
        metadata = (self.frame_ids, self.rope_offsets, self.frame_spans)
        if any(item is not None for item in metadata) and not all(item is not None for item in metadata):
            raise ValueError("frame ids, RoPE offsets, and frame spans must be provided together")
        if self.frame_ids is not None and self.rope_offsets is not None and self.frame_spans is not None:
            if self.frame_ids.shape != (self.tokens,):
                raise ValueError("frame_ids must have shape [tokens]")
            if self.rope_offsets.shape != (3, self.tokens):
                raise ValueError("rope_offsets must have shape [3, tokens]")
            if self.frame_spans.shape != (self.tokens,):
                raise ValueError("frame_spans must have shape [tokens]")
            if any(item.dtype != torch.long for item in metadata if item is not None):
                raise ValueError("position metadata must use torch.long")

    @property
    def tokens(self) -> int:
        return self.layers[0].tokens if self.layers else 0

    def select(self, indices: torch.Tensor) -> KVBundle:
        frame_ids = None
        offsets = None
        spans = None
        if self.frame_ids is not None and self.rope_offsets is not None and self.frame_spans is not None:
            position_indices = indices.to(self.frame_ids.device)
            frame_ids = self.frame_ids.index_select(0, position_indices)
            offsets = self.rope_offsets.index_select(1, position_indices)
            spans = self.frame_spans.index_select(0, position_indices)
        return KVBundle(tuple(layer.select(indices) for layer in self.layers), frame_ids, offsets, spans)

    @classmethod
    def concatenate(cls, bundles: list[KVBundle] | tuple[KVBundle, ...]) -> KVBundle:
        nonempty = [bundle for bundle in bundles if bundle.tokens]
        if not nonempty:
            return cls(())
        layer_count = len(nonempty[0].layers)
        if any(len(bundle.layers) != layer_count for bundle in nonempty):
            raise ValueError("cache layer count changed within a stream")
        positioned = [bundle.frame_ids is not None for bundle in nonempty]
        if any(positioned) and not all(positioned):
            raise ValueError("cache bundles disagree about visual position metadata")
        layers = []
        for layer_idx in range(layer_count):
            keys = torch.cat([bundle.layers[layer_idx].key for bundle in nonempty], dim=-2)
            values = torch.cat([bundle.layers[layer_idx].value for bundle in nonempty], dim=-2)
            raw_keys = [bundle.layers[layer_idx].raw_key for bundle in nonempty]
            present_raw_keys = [item for item in raw_keys if item is not None]
            raw_key = torch.cat(present_raw_keys, dim=-2) if len(present_raw_keys) == len(raw_keys) else None
            layers.append(LayerKV(keys, values, raw_key))
        frame_ids = None
        offsets = None
        spans = None
        if all(positioned):
            frame_ids = torch.cat([bundle.frame_ids for bundle in nonempty if bundle.frame_ids is not None], dim=0)
            offsets = torch.cat([bundle.rope_offsets for bundle in nonempty if bundle.rope_offsets is not None], dim=1)
            spans = torch.cat([bundle.frame_spans for bundle in nonempty if bundle.frame_spans is not None], dim=0)
        return cls(tuple(layers), frame_ids, offsets, spans)


@dataclass(frozen=True)
class ProbeResult:
    kv: KVBundle
    layer_attention: torch.Tensor
    next_rope_position: int
    prefix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))
    suffix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))


@dataclass
class FrameRecord:
    frame_index: int
    timestamp: float
    episode_id: int
    is_pivot: bool
    selected_indices: torch.Tensor
    selected_tokens: torch.Tensor
    selected_deepstack: tuple[torch.Tensor, ...]
    pre_importance: torch.Tensor
    keep_score: torch.Tensor
    kv: KVBundle
    visual_budget: int
    novelty: float
    novelty_quantile: float
    prefix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))
    suffix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))
    long_keep_indices: torch.Tensor | None = None

    @property
    def tokens(self) -> int:
        return self.kv.tokens

    @property
    def control_tokens(self) -> int:
        return self.prefix_kv.tokens + self.suffix_kv.tokens


@dataclass(frozen=True)
class StreamStep:
    frame_index: int
    timestamp: float
    is_pivot: bool
    visual_budget: int
    selected_indices: torch.Tensor
    novelty: float
    novelty_quantile: float
    budget_credit: int
    recent_kv_tokens: int
    long_kv_tokens: int
    pivot_reason: str = "none"
    starts_new_episode: bool = False
    refreshes_reference: bool = False
    is_novelty_record: bool = False
    credit_blocked: bool = False
    budget_credit_before: int = 0
    previous_novelty_max: float | None = None
