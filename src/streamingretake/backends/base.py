from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import torch
import torch.nn.functional as F

from ..types import FrameFeatures, KVBundle, ProbeResult

ProbeLayerRole = Literal["local", "mixed", "global"]
QUERY_ATTENTION_LONG_TERM_FRACTION = 0.3


@dataclass(frozen=True)
class LayeredProbePrompt:
    """Two probe spans routed by decoder depth within one causal forward."""

    local: str
    global_: str
    separator: str = "; "


ProbePrompt = str | LayeredProbePrompt | None


def tensor_sha256(tensor: torch.Tensor) -> str:
    """Hash a tensor after canonical CPU float32 conversion."""

    canonical = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous()
    return hashlib.sha256(canonical.numpy().tobytes()).hexdigest()


def grouped_query_attention_score(
    query_states: torch.Tensor,
    key_states: torch.Tensor,
    *,
    scaling: float,
) -> torch.Tensor:
    """Average grouped-query attention over heads and prompt tokens."""

    if query_states.ndim != 4 or key_states.ndim != 4:
        raise ValueError("projected query/key states must have shape [batch, heads, tokens, dim]")
    if query_states.shape[0] != 1 or key_states.shape[0] != 1:
        raise ValueError("query-attention scoring supports batch size one")
    if query_states.shape[-1] != key_states.shape[-1]:
        raise ValueError("projected query/key head dimensions differ")
    if query_states.shape[-2] == 0:
        raise ValueError("query-attention scoring requires at least one prompt token")
    query_heads = int(query_states.shape[1])
    key_heads = int(key_states.shape[1])
    if key_heads < 1 or query_heads % key_heads:
        raise ValueError("query heads must be an integer multiple of key/value heads")
    if not scaling > 0:
        raise ValueError("query-attention scaling must be positive")
    if key_states.shape[-2] == 0:
        return torch.empty(0, dtype=torch.float32, device=key_states.device)

    repeated_keys = key_states.repeat_interleave(query_heads // key_heads, dim=1)
    logits = torch.matmul(
        query_states.float(),
        repeated_keys.float().transpose(-2, -1),
    ) * float(scaling)
    weights = F.softmax(logits, dim=-1, dtype=torch.float32)
    score = weights.mean(dim=(0, 1, 2))
    if not bool(torch.isfinite(score).all().item()):
        raise ValueError("query-attention scoring produced non-finite values")
    return score


@dataclass(frozen=True)
class LayeredProbeTokenLayout:
    local_tokens: int
    separator_tokens: int
    global_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.local_tokens + self.separator_tokens + self.global_tokens


def probe_layer_role(layer_index: int, num_layers: int) -> ProbeLayerRole:
    """Partition decoder layers into 10% local, 60% mixed, and 30% global depth bands."""

    if num_layers <= 0 or not 0 <= layer_index < num_layers:
        raise ValueError("probe layer index must be within a positive layer count")
    short_term_threshold = int(num_layers * 0.1)
    long_term_threshold = int(num_layers * (1.0 - 0.3))
    if layer_index < short_term_threshold:
        return "local"
    if layer_index >= long_term_threshold:
        return "global"
    return "mixed"


def probe_query_token_range(
    layer_index: int,
    num_layers: int,
    layout: LayeredProbeTokenLayout,
) -> tuple[int, int]:
    """Return the half-open probe-token range that supplies attention for a layer."""

    if layout.local_tokens <= 0 or layout.global_tokens <= 0 or layout.separator_tokens < 0:
        raise ValueError("layered probe spans must contain local/global tokens and a nonnegative separator")
    role = probe_layer_role(layer_index, num_layers)
    if role == "local":
        return 0, layout.local_tokens
    if role == "global":
        start = layout.local_tokens + layout.separator_tokens
        return start, layout.total_tokens
    return 0, layout.total_tokens


def tokenize_probe_prompt(
    tokenizer: Any,
    prompt: ProbePrompt,
    *,
    device: torch.device,
    default_text: str,
) -> tuple[torch.Tensor, LayeredProbeTokenLayout | None]:
    """Tokenize a regular probe or independently tokenized layered spans."""

    def encode(text: str) -> torch.Tensor:
        return tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(device)

    if not isinstance(prompt, LayeredProbePrompt):
        return encode(prompt or default_text), None

    local_ids = encode(prompt.local)
    separator_ids = encode(prompt.separator)
    global_ids = encode(prompt.global_)
    layout = LayeredProbeTokenLayout(
        local_tokens=int(local_ids.shape[1]),
        separator_tokens=int(separator_ids.shape[1]),
        global_tokens=int(global_ids.shape[1]),
    )
    probe_query_token_range(0, 1, layout)
    return torch.cat((local_ids, separator_ids, global_ids), dim=1), layout


def aggregate_probe_visual_attention(
    layer_attention: torch.Tensor,
    *,
    visual_start: int,
    visual_end: int,
    probe_start: int,
    probe_tokens: int,
    layer_index: int,
    num_layers: int,
    layered_layout: LayeredProbeTokenLayout | None,
) -> torch.Tensor:
    """Average the routed probe-to-visual attention over heads and query tokens."""

    if layer_attention.ndim != 4 or layer_attention.shape[0] != 1:
        raise ValueError("probe attention must have shape [1, heads, query tokens, cache tokens]")
    query_start = probe_start
    query_end = probe_start + probe_tokens
    if layered_layout is not None:
        if layered_layout.total_tokens != probe_tokens:
            raise ValueError("layered probe layout does not match the encoded probe length")
        relative_start, relative_end = probe_query_token_range(layer_index, num_layers, layered_layout)
        query_start += relative_start
        query_end = probe_start + relative_end
    if not 0 <= query_start < query_end <= layer_attention.shape[2]:
        raise ValueError("probe query range is outside the attention query axis")
    if not 0 <= visual_start < visual_end <= layer_attention.shape[3]:
        raise ValueError("visual range is outside the attention cache axis")
    return layer_attention[0, :, query_start:query_end, visual_start:visual_end].float().mean(dim=(0, 1))


class StreamingBackend(Protocol):
    def prepare_frame(self, frame: object) -> Any: ...

    def prepare_temporal_patch(self, frames: tuple[object, ...]) -> Any: ...

    def encode_prepared_frame(self, prepared: Any) -> FrameFeatures: ...

    def encode_frame(self, frame: object) -> FrameFeatures: ...

    def embed_query(self, query: str) -> torch.Tensor: ...

    def score_query_attention(
        self,
        query: str,
        candidate_segments: tuple[KVBundle, ...],
    ) -> tuple[torch.Tensor, dict[str, int | float | str]]: ...

    def probe(
        self,
        frame: FrameFeatures,
        selected_indices: torch.Tensor,
        probe_text: ProbePrompt,
        past_kv: KVBundle,
        rope_position: int,
        *,
        frame_index: int,
        timestamp: float,
    ) -> ProbeResult: ...

    def answer(
        self,
        past_kv: KVBundle,
        prompt: str,
        rope_position: int,
        max_new_tokens: int,
        allowed_first_tokens: tuple[str, ...] | None = None,
    ) -> str: ...
