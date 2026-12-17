from __future__ import annotations

import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_vl.modeling_qwen3_vl import rotate_half

from ..answer_prompt import (
    ANSWER_PROMPT_STYLES,
    DEFAULT_ANSWER_PROMPT_STYLE,
    AnswerPromptStyle,
    wrap_qwen_answer_prompt,
)
from ..ranking import percentile_rank
from ..temporal import TEMPORAL_PATCH_MODES, TemporalPatchMode
from ..types import FrameFeatures, KVBundle, LayerKV, ProbeResult
from .base import (
    QUERY_ATTENTION_LONG_TERM_FRACTION,
    LayeredProbeTokenLayout,
    ProbePrompt,
    aggregate_probe_visual_attention,
    grouped_query_attention_score,
    tensor_sha256,
    tokenize_probe_prompt,
)

Qwen3PreRopeKeyMode = Literal["inverse_bf16_v0", "direct_hook_v1"]
QWEN3_PREROPE_KEY_MODE = "inverse_bf16_v0"
QWEN3_DIRECT_PREROPE_KEY_MODE = "direct_hook_v1"
QWEN3_PREROPE_KEY_MODES: tuple[Qwen3PreRopeKeyMode, ...] = (
    QWEN3_PREROPE_KEY_MODE,
    QWEN3_DIRECT_PREROPE_KEY_MODE,
)


@dataclass(frozen=True)
class Qwen3VLBackendConfig:
    model_path: str
    device: str = "cuda:0"
    dtype: str = "bfloat16"
    max_pixels: int = 357376
    image_processor_pixel_contract: str = "explicit_min_max_v1"
    preserve_visual_mrope: bool = True
    retain_frame_controls: bool = True
    encode_frame_timestamps: bool = False
    trace_generation: bool = False
    temporal_patch_mode: TemporalPatchMode = "single"
    prerope_key_mode: Qwen3PreRopeKeyMode = QWEN3_PREROPE_KEY_MODE
    answer_prompt_style: AnswerPromptStyle = DEFAULT_ANSWER_PROMPT_STYLE
    scorer_aware_early_stop: bool = True
    reduce_probe_attention: bool = True
    query_attention_long_term_fraction: float = QUERY_ATTENTION_LONG_TERM_FRACTION
    efficiency_profile: bool = False


@dataclass(frozen=True)
class PreparedQwenVLFrame:
    pixel_values: torch.Tensor
    grid: torch.Tensor
    modality: str = "image"
    source_frames: int = 1


PreparedQwen3VLFrame = PreparedQwenVLFrame


@dataclass(frozen=True)
class _ProbeAttentionReduction:
    past_lengths: tuple[int, ...]
    visual_offset: int
    visual_tokens: int
    probe_start: int
    probe_tokens: int
    layered_layout: LayeredProbeTokenLayout | None


IMAGE_PROCESSOR_PIXEL_CONTRACT = "explicit_min_max_v1"
LEGACY_IMAGE_PROCESSOR_PIXEL_CONTRACT = "legacy_max_only_v0"
IMAGE_PROCESSOR_PIXEL_CONTRACTS = (
    IMAGE_PROCESSOR_PIXEL_CONTRACT,
    LEGACY_IMAGE_PROCESSOR_PIXEL_CONTRACT,
)


def image_processor_min_pixels(image_processor: Any) -> int:
    """Return the processor's native lower image-size bound."""

    size = image_processor.size
    value = size.get("shortest_edge") if isinstance(size, dict) else getattr(size, "shortest_edge", None)
    if value is None:
        raise ValueError("Qwen image processor size does not define shortest_edge")
    min_pixels = int(value)
    if min_pixels <= 0:
        raise ValueError(f"Qwen image processor shortest_edge must be positive, got {min_pixels}")
    return min_pixels


def image_processor_pixel_kwargs(
    image_processor: Any,
    *,
    max_pixels: int,
    contract: str,
) -> dict[str, int]:
    """Build processor kwargs for the signed current or historical contract."""

    if contract == IMAGE_PROCESSOR_PIXEL_CONTRACT:
        return {
            "min_pixels": image_processor_min_pixels(image_processor),
            "max_pixels": max_pixels,
        }
    if contract == LEGACY_IMAGE_PROCESSOR_PIXEL_CONTRACT:
        return {"max_pixels": max_pixels}
    raise ValueError(f"unsupported image processor pixel contract: {contract}")


def compact_cache_positions(
    frame_ids: torch.Tensor,
    rope_offsets: torch.Tensor,
    frame_spans: torch.Tensor,
) -> tuple[torch.Tensor, int]:
    """Map retained per-frame offsets to bounded chronological M-RoPE positions."""

    if frame_ids.ndim != 1:
        raise ValueError("frame_ids must have shape [tokens]")
    token_count = frame_ids.shape[0]
    if rope_offsets.shape != (3, token_count) or frame_spans.shape != (token_count,):
        raise ValueError("RoPE offsets and frame spans must align with tokens")
    if token_count == 0:
        return rope_offsets.clone(), 0

    if bool((frame_ids[1:] < frame_ids[:-1]).any()):
        raise ValueError("retained visual frames must remain in chronological order")
    if bool((rope_offsets < 0).any()) or bool((rope_offsets >= frame_spans).any()):
        raise ValueError("RoPE offsets must lie within each frame span")

    group_start = torch.ones(token_count, dtype=torch.bool, device=frame_ids.device)
    group_start[1:] = frame_ids[1:] != frame_ids[:-1]
    group_index = group_start.long().cumsum(dim=0) - 1
    group_spans = frame_spans[group_start]
    if bool((frame_spans != group_spans.index_select(0, group_index)).any()):
        raise ValueError("all retained tokens from one frame must share its M-RoPE span")

    group_bases = torch.cat([torch.zeros_like(group_spans[:1]), group_spans.cumsum(dim=0)[:-1]])
    token_bases = group_bases.index_select(0, group_index)
    compact = torch.stack(
        [
            token_bases + rope_offsets[0],
            token_bases + rope_offsets[1],
            token_bases + rope_offsets[2],
        ]
    )
    next_position = int((group_bases[-1] + group_spans[-1]).item())
    return compact, next_position


def choose_first_token(logits: torch.Tensor, allowed_ids: tuple[int, ...] | None) -> tuple[int, bool]:
    """Keep a valid greedy token, otherwise choose the best grammar-valid prefix."""

    if logits.ndim != 1:
        raise ValueError("first-token logits must be one-dimensional")
    greedy_id = int(logits.argmax().item())
    if not allowed_ids or greedy_id in allowed_ids:
        return greedy_id, False
    if any(token_id < 0 or token_id >= logits.numel() for token_id in allowed_ids):
        raise ValueError("allowed token ID is outside the vocabulary")
    candidates = torch.tensor(allowed_ids, dtype=torch.long, device=logits.device)
    selected = int(candidates[logits.index_select(0, candidates).argmax()].item())
    return selected, True


def apply_invalid_output_fallback(
    response: str,
    allowed_tokens: tuple[str, ...] | None,
    allowed_ids: tuple[int, ...] | None,
    candidate_id: int | None,
) -> tuple[str, bool]:
    """Replace only a response that contains no scorer-valid answer marker."""

    if not allowed_tokens or not allowed_ids or candidate_id is None:
        return response, False
    if len(allowed_tokens) != len(allowed_ids) or candidate_id not in allowed_ids:
        raise ValueError("fallback candidate does not match the allowed token grammar")
    stripped = response.strip()
    for token in allowed_tokens:
        if not token:
            continue
        if len(token) == 1:
            if (
                stripped
                and stripped[0].upper() == token.upper()
                and (len(stripped) == 1 or not stripped[1].isalpha())
            ):
                return response, False
            if re.search(rf"(?<![A-Za-z]){re.escape(token)}(?![A-Za-z])", response):
                return response, False
        elif token.lower() in response.lower() or stripped == token[0]:
            return response, False
    return allowed_tokens[allowed_ids.index(candidate_id)], True


def has_streamingbench_answer_prefix(response: str) -> bool:
    """Return whether the stripped generated prefix already fixes the score."""

    stripped = response.strip()
    return bool(stripped) and stripped[0].upper() in {"A", "B", "C", "D"}


class Qwen3VLBackend:
    """Qwen3-VL adapter exposing visual embeddings, probe attention, and K/V."""

    def __init__(self, config: Qwen3VLBackendConfig) -> None:
        if config.temporal_patch_mode not in TEMPORAL_PATCH_MODES:
            raise ValueError(f"unsupported temporal patch mode: {config.temporal_patch_mode}")
        if config.prerope_key_mode not in QWEN3_PREROPE_KEY_MODES:
            raise ValueError(f"unsupported Qwen3 pre-RoPE key mode: {config.prerope_key_mode}")
        if config.answer_prompt_style not in ANSWER_PROMPT_STYLES:
            raise ValueError(f"unsupported answer prompt style: {config.answer_prompt_style}")
        if not 0 < config.query_attention_long_term_fraction <= 1:
            raise ValueError("query-attention long-term layer fraction must be in (0, 1]")
        self.config = config
        self.device = torch.device(config.device)
        dtype = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(config.dtype)
        if dtype is None:
            raise ValueError(f"unsupported dtype: {config.dtype}")
        self.processor: Any = AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True)
        model: Any = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model_path,
            dtype=dtype,
            attn_implementation="eager",
        )
        model.eval()
        model.to(self.device)
        self.model: Any = model
        self.dtype = dtype
        self.tokenizer = self.processor.tokenizer
        self.last_generation_trace: dict[str, Any] | None = None
        self.last_invalid_output_fallback = False
        self.last_answer_prefill_seconds: float | None = None
        self.last_answer_backend_ttft_seconds: float | None = None
        self.last_answer_decode_tpot_seconds: float | None = None
        self.last_answer_generated_tokens: int | None = None
        self.last_scorer_aware_early_stop_used = False
        self.vision_start_id = self.tokenizer.convert_tokens_to_ids(self.processor.vision_start_token)
        self.vision_end_id = self.tokenizer.convert_tokens_to_ids(self.processor.vision_end_token)
        self._text_config = self.model.config.text_config
        if any(getattr(layer, "is_sliding", False) for layer in DynamicCache(config=self._text_config).layers):
            raise ValueError("StreamingReTAKE currently requires equal, non-sliding token indices in every Qwen layer")
        self._pre_rope_capture_active = False
        self._probe_attention_reduction: _ProbeAttentionReduction | None = None
        self._probe_attention_buffer: list[torch.Tensor | None] | None = None
        self._probe_attention_reduction_handles: list[Any] = []
        if config.reduce_probe_attention:
            self._install_probe_attention_reduction_hooks()

    def _install_probe_attention_reduction_hooks(self) -> None:
        if self._probe_attention_reduction_handles:
            return
        layers = self.model.model.language_model.layers
        for layer_index, layer in enumerate(layers):

            def reduce_attention(
                _module: Any,
                _inputs: tuple[Any, ...],
                output: tuple[torch.Tensor, torch.Tensor | None],
                *,
                index: int = layer_index,
            ) -> tuple[torch.Tensor, None] | None:
                reduction = self._probe_attention_reduction
                buffer = self._probe_attention_buffer
                if reduction is None:
                    return None
                if buffer is None or len(buffer) != len(reduction.past_lengths):
                    raise RuntimeError("probe attention reduction buffer is not initialized")
                if not isinstance(output, tuple) or len(output) != 2:
                    raise RuntimeError("Qwen3 attention returned an unexpected output structure")
                layer_attention = output[1]
                if layer_attention is None:
                    raise RuntimeError("Qwen3 eager attention returned no weights during a probe")
                if buffer[index] is not None:
                    raise RuntimeError(f"Qwen3 probe layer {index} produced attention more than once")
                visual_start = reduction.past_lengths[index] + reduction.visual_offset
                buffer[index] = aggregate_probe_visual_attention(
                    layer_attention,
                    visual_start=visual_start,
                    visual_end=visual_start + reduction.visual_tokens,
                    probe_start=reduction.probe_start,
                    probe_tokens=reduction.probe_tokens,
                    layer_index=index,
                    num_layers=len(reduction.past_lengths),
                    layered_layout=reduction.layered_layout,
                ).detach()
                return output[0], None

            self._probe_attention_reduction_handles.append(
                layer.self_attn.register_forward_hook(reduce_attention)
            )

    @contextmanager
    def _capture_reduced_probe_attention(
        self,
        *,
        past_lengths: tuple[int, ...],
        visual_offset: int,
        visual_tokens: int,
        probe_start: int,
        probe_tokens: int,
        layered_layout: LayeredProbeTokenLayout | None,
    ) -> Iterator[list[torch.Tensor | None]]:
        if self._probe_attention_reduction is not None:
            raise RuntimeError("nested Qwen3 probe attention reduction is not supported")
        layers = self.model.model.language_model.layers
        if len(past_lengths) != len(layers):
            raise ValueError("probe attention reduction does not align with the language layers")
        self._install_probe_attention_reduction_hooks()
        buffer: list[torch.Tensor | None] = [None] * len(layers)
        self._probe_attention_buffer = buffer
        self._probe_attention_reduction = _ProbeAttentionReduction(
            past_lengths=past_lengths,
            visual_offset=visual_offset,
            visual_tokens=visual_tokens,
            probe_start=probe_start,
            probe_tokens=probe_tokens,
            layered_layout=layered_layout,
        )
        try:
            yield buffer
            missing = [index for index, value in enumerate(buffer) if value is None]
            if missing:
                raise RuntimeError(f"Qwen3 probe attention reduction missed layers: {missing}")
        finally:
            self._probe_attention_reduction = None
            self._probe_attention_buffer = None

    @contextmanager
    def _capture_normalized_pre_rope_keys(self) -> Iterator[list[torch.Tensor | None] | None]:
        if self.config.prerope_key_mode == QWEN3_PREROPE_KEY_MODE:
            yield None
            return
        if self._pre_rope_capture_active:
            raise RuntimeError("nested Qwen3 pre-RoPE key capture is not supported")
        layers = self.model.model.language_model.layers
        buffer: list[torch.Tensor | None] = [None] * len(layers)
        handles: list[Any] = []
        expected_heads = int(self._text_config.num_key_value_heads)
        expected_head_dim = int(self._text_config.head_dim)

        for layer_index, layer in enumerate(layers):

            def capture_normalized_key(
                _module: Any,
                _inputs: tuple[Any, ...],
                output: torch.Tensor,
                *,
                index: int = layer_index,
            ) -> None:
                if buffer[index] is not None:
                    raise RuntimeError(f"Qwen3 layer {index} produced multiple normalized keys in one probe")
                if not isinstance(output, torch.Tensor) or output.ndim != 4:
                    raise RuntimeError(f"Qwen3 layer {index} k_norm returned an invalid tensor")
                _batch, _tokens, heads, head_dim = output.shape
                if heads != expected_heads or head_dim != expected_head_dim:
                    raise RuntimeError(
                        f"Qwen3 layer {index} k_norm returned {(heads, head_dim)}, "
                        f"expected {(expected_heads, expected_head_dim)}"
                    )
                buffer[index] = output.transpose(1, 2).detach()

            handles.append(layer.self_attn.k_norm.register_forward_hook(capture_normalized_key))

        self._pre_rope_capture_active = True
        try:
            yield buffer
        finally:
            for handle in handles:
                handle.remove()
            self._pre_rope_capture_active = False

    def _validate_normalized_pre_rope_keys(
        self,
        captured: list[torch.Tensor | None] | None,
        *,
        expected_tokens: int,
    ) -> list[torch.Tensor] | None:
        if captured is None:
            return None
        missing = [index for index, value in enumerate(captured) if value is None]
        if missing:
            raise RuntimeError(f"Qwen3 pre-RoPE capture missed layers: {missing}")
        keys = [value for value in captured if value is not None]
        for layer_index, key in enumerate(keys):
            if key.shape[2] != expected_tokens:
                raise RuntimeError(
                    f"Qwen3 layer {layer_index} captured {key.shape[2]} tokens, expected {expected_tokens}"
                )
        return keys

    @torch.inference_mode()
    def encode_frame(self, frame: object) -> FrameFeatures:
        return self.encode_prepared_frame(self.prepare_frame(frame))

    @staticmethod
    def _pil_frame(frame: object) -> Image.Image:
        if isinstance(frame, torch.Tensor):
            if frame.ndim != 3:
                raise ValueError("tensor frames must be CHW")
            frame = Image.fromarray(frame.permute(1, 2, 0).byte().cpu().numpy(), mode="RGB")
        if not isinstance(frame, Image.Image):
            raise TypeError("Qwen3VLBackend expects a PIL image or CHW uint8 tensor")
        return frame.convert("RGB")

    def prepare_frame(self, frame: object) -> PreparedQwenVLFrame:
        temporal_mode = getattr(self.config, "temporal_patch_mode", "single")
        if temporal_mode == "pair":
            return self.prepare_temporal_patch((frame,))
        frame = self._pil_frame(frame)
        pixel_kwargs = image_processor_pixel_kwargs(
            self.processor.image_processor,
            max_pixels=self.config.max_pixels,
            contract=getattr(self.config, "image_processor_pixel_contract", IMAGE_PROCESSOR_PIXEL_CONTRACT),
        )
        image_inputs = self.processor.image_processor(
            images=[frame],
            return_tensors="pt",
            **pixel_kwargs,
        )
        return PreparedQwenVLFrame(
            pixel_values=image_inputs["pixel_values"],
            grid=image_inputs["image_grid_thw"],
        )

    def prepare_temporal_patch(self, frames: tuple[object, ...]) -> PreparedQwenVLFrame:
        if not 1 <= len(frames) <= 2:
            raise ValueError("Qwen temporal patches require one or two source frames")
        temporal_mode = getattr(self.config, "temporal_patch_mode", "single")
        if temporal_mode == "single":
            if len(frames) != 1:
                raise ValueError("single temporal mode cannot combine multiple source frames")
            return self.prepare_frame(frames[0])
        if self.config.image_processor_pixel_contract != IMAGE_PROCESSOR_PIXEL_CONTRACT:
            raise ValueError("temporal pair mode requires the explicit image processor pixel contract")

        temporal_factor = int(self.processor.video_processor.temporal_patch_size)
        if temporal_factor != 2:
            raise ValueError(f"Qwen pair mode requires temporal_patch_size=2, got {temporal_factor}")
        processor_frames = [self._pil_frame(frame) for frame in frames]
        if len(processor_frames) == 1:
            processor_frames.append(processor_frames[0])
        video_size = {
            "shortest_edge": image_processor_min_pixels(self.processor.image_processor) * temporal_factor,
            "longest_edge": int(self.config.max_pixels) * temporal_factor,
        }
        video_inputs = self.processor.video_processor(
            videos=[processor_frames],
            do_sample_frames=False,
            size=video_size,
            return_tensors="pt",
        )
        return PreparedQwenVLFrame(
            pixel_values=video_inputs["pixel_values_videos"],
            grid=video_inputs["video_grid_thw"],
            modality="video",
            source_frames=len(frames),
        )

    @torch.inference_mode()
    def encode_prepared_frame(self, prepared: PreparedQwenVLFrame) -> FrameFeatures:
        pixel_values = prepared.pixel_values.to(self.device)
        grid = prepared.grid.to(self.device)
        if prepared.modality == "video":
            outputs = self.model.model.get_video_features(pixel_values, grid, return_dict=True)
        elif prepared.modality == "image":
            outputs = self.model.model.get_image_features(pixel_values, grid, return_dict=True)
        else:
            raise ValueError(f"unsupported prepared Qwen modality: {prepared.modality}")
        tokens = outputs.pooler_output[0].detach()
        merge = int(self.model.config.vision_config.spatial_merge_size)
        grid_t, grid_h, grid_w = [int(value) for value in grid[0].tolist()]
        if grid_t != 1:
            raise ValueError(f"one streaming temporal patch unexpectedly produced temporal grid {grid_t}")
        height, width = grid_h // merge, grid_w // merge
        if height * width != tokens.shape[0]:
            raise ValueError(f"Qwen visual grid {(height, width)} does not match {tokens.shape[0]} embeddings")
        deepstack = tuple(feature.detach() for feature in (outputs.deepstack_features or []))
        return FrameFeatures(
            tokens=tokens,
            grid_hw=(height, width),
            deepstack=deepstack,
            payload={
                "source_frames": prepared.source_frames,
                "temporal_patch_mode": getattr(self.config, "temporal_patch_mode", "single"),
            },
        )

    @torch.inference_mode()
    def embed_query(self, query: str) -> torch.Tensor:
        ids = self.tokenizer(query, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        return self.model.model.get_input_embeddings()(ids)[0].detach()

    @torch.inference_mode()
    def score_query_attention(
        self,
        query: str,
        candidate_segments: tuple[KVBundle, ...],
    ) -> tuple[torch.Tensor, dict[str, int | float | str]]:
        decoder_layers = self.model.model.language_model.layers
        if any(len(segment.layers) != len(decoder_layers) for segment in candidate_segments):
            raise ValueError("query-attention cache layer count differs from Qwen3-VL")
        candidate_tokens = sum(segment.tokens for segment in candidate_segments)
        if candidate_tokens == 0:
            empty_score = torch.empty(0, dtype=torch.float32, device=self.device)
            return empty_score, {
                "answer_cache_query_attention_layers": 0,
                "answer_cache_query_attention_first_layer": -1,
                "answer_cache_query_attention_last_layer": -1,
                "answer_cache_query_attention_score_sha256": tensor_sha256(empty_score),
            }

        ids = self.tokenizer(query, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        if ids.numel() == 0:
            raise ValueError("query-attention scoring requires a nonempty prompt")
        prompt_embeddings = self.model.model.get_input_embeddings()(ids)
        num_layers = len(decoder_layers)
        first_layer = int(num_layers * (1.0 - self.config.query_attention_long_term_fraction))
        layer_scores = []
        for layer_index in range(first_layer, num_layers):
            raw_key_segments = [segment.layers[layer_index].raw_key for segment in candidate_segments]
            if any(raw_key is None for raw_key in raw_key_segments):
                raise ValueError("query_attention_v2 requires normalized pre-RoPE keys in every layer")
            raw_key = torch.cat(
                [raw_key for raw_key in raw_key_segments if raw_key is not None],
                dim=-2,
            )
            layer = decoder_layers[layer_index]
            attention = layer.self_attn
            hidden = layer.input_layernorm(prompt_embeddings)
            query_states = attention.q_proj(hidden).view(
                hidden.shape[0],
                hidden.shape[1],
                int(self._text_config.num_attention_heads),
                int(self._text_config.head_dim),
            )
            query_states = attention.q_norm(query_states).transpose(1, 2)
            score = grouped_query_attention_score(
                query_states,
                raw_key.to(self.device),
                scaling=float(attention.scaling),
            )
            layer_scores.append(percentile_rank(score))

        score = torch.stack(layer_scores).mean(dim=0)
        return score, {
            "answer_cache_query_attention_layers": len(layer_scores),
            "answer_cache_query_attention_first_layer": first_layer,
            "answer_cache_query_attention_last_layer": num_layers - 1,
            "answer_cache_query_attention_prompt_tokens": int(ids.shape[1]),
            "answer_cache_query_attention_score_sha256": tensor_sha256(score),
        }

    def _cache(self, bundle: KVBundle) -> tuple[DynamicCache, int]:
        if not bundle.layers:
            return DynamicCache(config=self._text_config), 0
        token_count = bundle.tokens
        if self.config.preserve_visual_mrope:
            if bundle.frame_ids is None or bundle.rope_offsets is None or bundle.frame_spans is None:
                raise ValueError("3-D cache rebuilding requires visual position metadata")
            compact_positions, next_position = compact_cache_positions(
                bundle.frame_ids,
                bundle.rope_offsets,
                bundle.frame_spans,
            )
            compact_positions = compact_positions.to(self.device).unsqueeze(1)
        else:
            compact_positions = torch.arange(token_count, device=self.device).view(1, 1, -1).expand(3, 1, -1)
            next_position = token_count
        reference = bundle.layers[0].raw_key
        if self.config.preserve_visual_mrope and reference is None:
            raise ValueError("3-D cache rebuilding requires pre-RoPE keys")
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if reference is not None:
            rotary_pair: tuple[torch.Tensor, torch.Tensor] = self.model.model.language_model.rotary_emb(
                reference, compact_positions
            )
            cos = rotary_pair[0].unsqueeze(1)
            sin = rotary_pair[1].unsqueeze(1)
        data: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer in bundle.layers:
            if layer.raw_key is None:
                key = layer.key
            else:
                if cos is None or sin is None:
                    raise ValueError("cache layers disagree about pre-RoPE key availability")
                key = layer.raw_key * cos + rotate_half(layer.raw_key) * sin
            data.append((key, layer.value))
        return DynamicCache(data, config=self._text_config), next_position

    def _multimodal_positions(
        self,
        *,
        past_tokens: int,
        selected_indices: torch.Tensor,
        grid_hw: tuple[int, int],
        probe_tokens: int,
        rope_position: int,
        prefix_tokens: int = 0,
    ) -> tuple[torch.Tensor, int]:
        visual_tokens = selected_indices.numel()
        sequence_length = prefix_tokens + 1 + visual_tokens + 1 + probe_tokens
        # Axis zero is used only by Transformers' compact-cache causal mask.
        mask_positions = torch.arange(past_tokens, past_tokens + sequence_length, device=self.device)
        rotary = torch.empty(3, sequence_length, dtype=torch.long, device=self.device)
        if prefix_tokens:
            prefix_positions = torch.arange(rope_position, rope_position + prefix_tokens, device=self.device)
            rotary[:, :prefix_tokens] = prefix_positions.unsqueeze(0)
        rotary[:, prefix_tokens] = rope_position + prefix_tokens

        visual_start = rope_position + prefix_tokens + 1
        width = grid_hw[1]
        indices = selected_indices.to(self.device)
        rows = torch.div(indices, width, rounding_mode="floor")
        cols = indices.remainder(width)
        visual_offset = prefix_tokens + 1
        rotary[0, visual_offset : visual_offset + visual_tokens] = visual_start
        rotary[1, visual_offset : visual_offset + visual_tokens] = visual_start + rows
        rotary[2, visual_offset : visual_offset + visual_tokens] = visual_start + cols

        after_visual = visual_start + max(grid_hw)
        end_offset = visual_offset + visual_tokens
        rotary[:, end_offset] = after_visual
        if probe_tokens:
            text_positions = torch.arange(
                after_visual + 1,
                after_visual + 1 + probe_tokens,
                device=self.device,
            )
            rotary[:, end_offset + 1 :] = text_positions.unsqueeze(0)
        next_rope = after_visual + 1 + probe_tokens
        return torch.cat([mask_positions.unsqueeze(0), rotary], dim=0).unsqueeze(1), next_rope

    def _text_positions(self, past_tokens: int, length: int, rope_position: int) -> torch.Tensor:
        mask = torch.arange(past_tokens, past_tokens + length, device=self.device)
        rotary = torch.arange(rope_position, rope_position + length, device=self.device)
        return torch.cat([mask.unsqueeze(0), rotary.unsqueeze(0).expand(3, -1)], dim=0).unsqueeze(1)

    @torch.inference_mode()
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
    ) -> ProbeResult:
        indices = selected_indices.to(self.device)
        selected = frame.tokens.index_select(0, indices).to(self.device, self.dtype)
        probe_ids, layered_probe_layout = tokenize_probe_prompt(
            self.tokenizer,
            probe_text,
            device=self.device,
            default_text="Describe the important scene changes:",
        )
        control_ids = torch.tensor([[self.vision_start_id, self.vision_end_id]], device=self.device)
        embed = self.model.model.get_input_embeddings()
        if self.config.encode_frame_timestamps:
            timestamp_ids = self.tokenizer(
                f"<{timestamp:.1f} seconds>",
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"].to(self.device)
        else:
            timestamp_ids = torch.empty((1, 0), dtype=torch.long, device=self.device)
        timestamp_embed = embed(timestamp_ids)
        start_embed = embed(control_ids[:, :1])
        end_embed = embed(control_ids[:, 1:])
        probe_embed = embed(probe_ids)
        inputs_embeds = torch.cat(
            [timestamp_embed, start_embed, selected.unsqueeze(0), end_embed, probe_embed],
            dim=1,
        )

        visual_mask = torch.zeros(inputs_embeds.shape[:2], device=self.device, dtype=torch.bool)
        visual_offset = timestamp_ids.shape[1] + 1
        visual_mask[:, visual_offset : visual_offset + selected.shape[0]] = True
        deepstack = [feature.index_select(0, indices).to(self.device, self.dtype) for feature in frame.deepstack]
        cache, next_cache_position = self._cache(past_kv)
        past_tokens = cache.get_seq_length()
        positions, _ = self._multimodal_positions(
            past_tokens=past_tokens,
            selected_indices=indices,
            grid_hw=frame.grid_hw,
            probe_tokens=probe_ids.shape[1],
            rope_position=next_cache_position,
            prefix_tokens=timestamp_ids.shape[1],
        )
        probe_start = visual_offset + selected.shape[0] + 1
        full_attentions: tuple[torch.Tensor, ...] | None = None
        if self.config.reduce_probe_attention:
            past_lengths = tuple(past_tokens for _ in self.model.model.language_model.layers)
            with self._capture_reduced_probe_attention(
                past_lengths=past_lengths,
                visual_offset=visual_offset,
                visual_tokens=selected.shape[0],
                probe_start=probe_start,
                probe_tokens=probe_ids.shape[1],
                layered_layout=layered_probe_layout,
            ) as reduced_attention, self._capture_normalized_pre_rope_keys() as captured_keys:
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
            attention = [value for value in reduced_attention if value is not None]
        else:
            with self._capture_normalized_pre_rope_keys() as captured_keys:
                outputs = self.model.model.language_model(
                    inputs_embeds=inputs_embeds,
                    position_ids=positions,
                    past_key_values=cache,
                    use_cache=True,
                    output_attentions=True,
                    visual_pos_masks=visual_mask,
                    deepstack_visual_embeds=deepstack or None,
                    return_dict=True,
                )
            if outputs.attentions is None:
                raise RuntimeError("Qwen3-VL returned no attention maps; eager attention is required")
            full_attentions = outputs.attentions
            attention = []
        pre_rope_keys = self._validate_normalized_pre_rope_keys(
            captured_keys,
            expected_tokens=inputs_embeds.shape[1],
        )

        visual_start = past_tokens + visual_offset
        visual_end = visual_start + selected.shape[0]
        prefix_layers = []
        visual_layers = []
        suffix_layers = []
        cos: torch.Tensor | None = None
        sin: torch.Tensor | None = None
        if pre_rope_keys is None:
            cos, sin = self.model.model.language_model.rotary_emb(inputs_embeds, positions[1:])
        num_layers = len(outputs.past_key_values.layers)
        if self.config.reduce_probe_attention and len(attention) != num_layers:
            raise RuntimeError("reduced probe attention does not align with the returned cache")
        for layer_index, layer in enumerate(outputs.past_key_values.layers):
            captured_key = None if pre_rope_keys is None else pre_rope_keys[layer_index]

            def layer_slice(
                local_start: int,
                local_end: int,
                *,
                cache_layer: Any = layer,
                raw_key_source: torch.Tensor | None = captured_key,
            ) -> LayerKV:
                absolute_start = past_tokens + local_start
                absolute_end = past_tokens + local_end
                key = cache_layer.keys[..., absolute_start:absolute_end, :].detach().clone()
                value = cache_layer.values[..., absolute_start:absolute_end, :].detach().clone()
                if raw_key_source is None:
                    if cos is None or sin is None:
                        raise RuntimeError("inverse pre-RoPE recovery requires rotary factors")
                    local_cos = cos[:, local_start:local_end].unsqueeze(1)
                    local_sin = sin[:, local_start:local_end].unsqueeze(1)
                    raw_key = (key * local_cos - rotate_half(key) * local_sin).detach()
                else:
                    raw_key = raw_key_source[..., local_start:local_end, :].clone()
                return LayerKV(key, value, raw_key)

            prefix_layers.append(layer_slice(0, visual_offset))
            visual_layers.append(layer_slice(visual_offset, visual_offset + selected.shape[0]))
            suffix_layers.append(layer_slice(visual_offset + selected.shape[0], probe_start))
            if not self.config.reduce_probe_attention:
                if full_attentions is None:
                    raise RuntimeError("Qwen3-VL full attention maps were not captured")
                visual_attention = aggregate_probe_visual_attention(
                    full_attentions[layer_index],
                    visual_start=visual_start,
                    visual_end=visual_end,
                    probe_start=probe_start,
                    probe_tokens=probe_ids.shape[1],
                    layer_index=layer_index,
                    num_layers=num_layers,
                    layered_layout=layered_probe_layout,
                )
                attention.append(visual_attention.detach())

        frame_span = timestamp_ids.shape[1] + max(frame.grid_hw) + 2
        current_rotary = positions[1:, 0]

        def positioned_bundle(layers: list[LayerKV], local_start: int, local_end: int) -> KVBundle:
            token_count = local_end - local_start
            frame_ids = torch.full((token_count,), frame_index, dtype=torch.long, device=self.device)
            rope_offsets = current_rotary[:, local_start:local_end] - next_cache_position
            frame_spans = torch.full((token_count,), frame_span, dtype=torch.long, device=self.device)
            return KVBundle(tuple(layers), frame_ids, rope_offsets, frame_spans)

        visual_kv = positioned_bundle(visual_layers, visual_offset, visual_offset + selected.shape[0])
        if self.config.retain_frame_controls:
            prefix_kv = positioned_bundle(prefix_layers, 0, visual_offset)
            suffix_kv = positioned_bundle(suffix_layers, visual_offset + selected.shape[0], probe_start)
        else:
            prefix_kv = KVBundle(())
            suffix_kv = KVBundle(())
        return ProbeResult(
            kv=visual_kv,
            layer_attention=torch.stack(attention),
            next_rope_position=(
                next_cache_position + frame_span
                if self.config.preserve_visual_mrope
                or self.config.retain_frame_controls
                or self.config.encode_frame_timestamps
                else past_tokens + selected.shape[0]
            ),
            prefix_kv=prefix_kv,
            suffix_kv=suffix_kv,
        )

    @torch.inference_mode()
    def answer(
        self,
        past_kv: KVBundle,
        prompt: str,
        rope_position: int,
        max_new_tokens: int,
        allowed_first_tokens: tuple[str, ...] | None = None,
    ) -> str:
        self.last_answer_prefill_seconds = None
        self.last_answer_backend_ttft_seconds = None
        self.last_answer_decode_tpot_seconds = None
        if self.config.efficiency_profile and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        backend_ttft_started = time.perf_counter()
        text = wrap_qwen_answer_prompt(self.tokenizer, prompt, self.config.answer_prompt_style)
        input_ids = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to(self.device)
        cache, next_text_position = self._cache(past_kv)
        initial_cache_tokens = cache.get_seq_length()
        rebuilt_rope_position = next_text_position
        generated: list[int] = []
        trace_steps: list[dict[str, Any]] = []
        current_ids = input_ids
        eos = self.model.generation_config.eos_token_id
        eos_ids = {int(eos)} if isinstance(eos, int) else {int(token) for token in (eos or [])}
        im_end = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end, int) and im_end >= 0:
            eos_ids.add(im_end)
        allowed_ids: tuple[int, ...] | None = None
        if allowed_first_tokens:
            encoded = [
                self.tokenizer(token, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
                for token in allowed_first_tokens
            ]
            if any(len(token_ids) != 1 for token_ids in encoded):
                raise ValueError("every allowed first-token string must encode to exactly one token")
            allowed_ids = tuple(int(token_ids[0]) for token_ids in encoded)
        self.last_invalid_output_fallback = False
        self.last_answer_generated_tokens = None
        self.last_scorer_aware_early_stop_used = False
        fallback_candidate_id: int | None = None
        decode_step_seconds: list[float] = []

        for generation_step in range(int(max_new_tokens)):
            step_started = time.perf_counter()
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
            greedy_id = int(logits.argmax(dim=-1).item())
            step_seconds = time.perf_counter() - step_started
            if generation_step == 0:
                self.last_answer_prefill_seconds = step_seconds
                self.last_answer_backend_ttft_seconds = time.perf_counter() - backend_ttft_started
            else:
                decode_step_seconds.append(step_seconds)
            if not generated:
                fallback_candidate_id, _ = choose_first_token(logits[0], allowed_ids)
            next_id = greedy_id
            if self.config.trace_generation:
                flat_logits = logits[0].float()
                finite = torch.isfinite(flat_logits)
                top_values, top_ids = torch.topk(flat_logits.nan_to_num(nan=-torch.inf), k=5)
                trace_steps.append(
                    {
                        "step": len(generated),
                        "current_tokens": int(current_ids.shape[1]),
                        "cache_tokens_before_step": int(past_tokens),
                        "text_rope_position": int(next_text_position - current_ids.shape[1]),
                        "hidden_finite": bool(torch.isfinite(outputs.last_hidden_state[:, -1]).all().item()),
                        "finite_logits": int(finite.sum().item()),
                        "total_logits": int(flat_logits.numel()),
                        "chosen_id": next_id,
                        "greedy_id": greedy_id,
                        "fallback_candidate_id": fallback_candidate_id,
                        "chosen_token": self.tokenizer.convert_ids_to_tokens(next_id),
                        "chosen_logit": float(flat_logits[next_id].item()),
                        "top_ids": [int(token_id) for token_id in top_ids.tolist()],
                        "top_tokens": self.tokenizer.convert_ids_to_tokens(top_ids.tolist()),
                        "top_logits": [float(value) for value in top_values.tolist()],
                    }
                )
            generated.append(next_id)
            if next_id in eos_ids:
                break
            if self.config.scorer_aware_early_stop:
                generated_prefix = self.tokenizer.decode(generated, skip_special_tokens=True)
                if has_streamingbench_answer_prefix(generated_prefix):
                    self.last_scorer_aware_early_stop_used = True
                    break
            current_ids = torch.tensor([[next_id]], device=self.device)
        greedy_response = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        self.last_answer_generated_tokens = len(generated)
        if decode_step_seconds:
            self.last_answer_decode_tpot_seconds = sum(decode_step_seconds) / len(decode_step_seconds)
        response = greedy_response
        response, self.last_invalid_output_fallback = apply_invalid_output_fallback(
            response,
            allowed_first_tokens,
            allowed_ids,
            fallback_candidate_id,
        )
        if self.config.trace_generation:
            self.last_generation_trace = {
                "past_kv_tokens": int(past_kv.tokens),
                "rebuilt_cache_tokens": int(initial_cache_tokens),
                "stream_rope_position": int(rope_position),
                "rebuilt_rope_position": int(rebuilt_rope_position),
                "prompt_tokens": int(input_ids.shape[1]),
                "generated_ids": generated,
                "greedy_response": greedy_response,
                "response": response,
                "invalid_output_fallback_used": self.last_invalid_output_fallback,
                "steps": trace_steps,
            }
        else:
            self.last_generation_trace = None
        return response
