from __future__ import annotations

import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .backends.base import StreamingBackend
from .budget import BudgetBank
from .config import ResourceConfig
from .efficiency import EfficiencyProfiler
from .memory import DEFAULT_LONG_NOVELTY_WEIGHT, StreamingKVMemory
from .pivot import ResourceBoundedPivotSelector
from .prototype import PivotPrototype
from .ranking import StreamingHistogramCDF
from .selection import kv_keep_score, kv_residual, select_visual_tokens, top_half_mean
from .types import FrameFeatures, FrameRecord, KVBundle, StreamStep


@dataclass(frozen=True)
class NoveltyMeasurement:
    adjacent: float
    pivot: float
    token: float
    score: float
    quantile: float


class StreamingCompressor:
    """StreamingReTAKE three-stage causal evidence budgeting pipeline (Write / Retain / Read)."""

    QUERY_AGNOSTIC_PROBE = "Describe the important scene changes:"

    def __init__(
        self,
        backend: StreamingBackend,
        config: ResourceConfig,
        *,
        retain_step_history: bool = False,
        efficiency_profile: bool = False,
        efficiency_profiler: EfficiencyProfiler | None = None,
    ) -> None:
        self.backend = backend
        self.config = config
        self.budget = BudgetBank(config.average_visual_tokens)
        self.pivot_selector = ResourceBoundedPivotSelector(config.recent_window)
        self.memory = StreamingKVMemory(
            config.recent_window,
            config.average_kv_tokens,
            config.kv_capacity,
            long_novelty_weight=DEFAULT_LONG_NOVELTY_WEIGHT,
        )
        self.efficiency_profiler = efficiency_profiler or EfficiencyProfiler(
            enabled=efficiency_profile,
            device=getattr(backend, "device", None),
        )
        self.component_cdfs = [StreamingHistogramCDF(0.0, 2.0) for _ in range(3)]
        self.score_cdf = StreamingHistogramCDF(0.0, 3.0)
        self.previous: FrameFeatures | None = None
        self.pivot: PivotPrototype | None = None
        self.pivot_kv: KVBundle | None = None
        self.frame_index = 0
        self.source_frame_count = 0
        self.rope_position = 0
        self.retain_step_history = bool(retain_step_history)
        self.steps: list[StreamStep] = []
        self.pivot_count = 0
        self.novelty_pivot_count = 0
        self.forced_episode_boundary_count = 0
        self.credit_blocked_novelty_count = 0
        self.reference_refresh_count = 0
        self.answer_cache_telemetry: dict[str, int | float | str] = {}

    def _novelty(self, frame: FrameFeatures) -> NoveltyMeasurement:
        if self.previous is None or self.pivot is None:
            adjacent = pivot_distance = token_residual = 2.0
        else:
            current_mean = frame.tokens.float().mean(dim=0, keepdim=True)
            previous_mean = self.previous.tokens.float().mean(dim=0, keepdim=True)
            pivot_mean = self.pivot.prototype.float().mean(dim=0, keepdim=True)
            adjacent = float((1.0 - F.cosine_similarity(current_mean, previous_mean)).item())
            pivot_distance = float((1.0 - F.cosine_similarity(current_mean, pivot_mean)).item())
            similarity, _ = self.pivot.similarities(frame.tokens)
            token_residual = top_half_mean(1.0 - similarity)

        raw = [adjacent, pivot_distance, token_residual]
        component_ranks = [cdf.cdf(value) for cdf, value in zip(self.component_cdfs, raw)]
        score = float(sum(component_ranks))
        quantile = self.score_cdf.cdf(score)
        return NoveltyMeasurement(adjacent, pivot_distance, token_residual, score, quantile)

    def _update_novelty_history(self, measurement: NoveltyMeasurement) -> None:
        for cdf, value in zip(
            self.component_cdfs,
            [measurement.adjacent, measurement.pivot, measurement.token],
        ):
            cdf.update(value)
        self.score_cdf.update(measurement.score)

    def fork(self) -> StreamingCompressor:
        """Fork causal state while sharing the stateless model and immutable tensors."""

        clone = StreamingCompressor(
            self.backend,
            self.config,
            retain_step_history=self.retain_step_history,
            efficiency_profiler=self.efficiency_profiler.fork(),
        )
        clone.budget = self.budget.fork()
        clone.pivot_selector = self.pivot_selector.fork()
        clone.memory = self.memory.fork()
        clone.component_cdfs = [cdf.fork() for cdf in self.component_cdfs]
        clone.score_cdf = self.score_cdf.fork()
        clone.previous = self.previous
        clone.pivot = self.pivot.fork() if self.pivot is not None else None
        clone.pivot_kv = self.pivot_kv
        clone.frame_index = self.frame_index
        clone.source_frame_count = self.source_frame_count
        clone.rope_position = self.rope_position
        clone.steps = list(self.steps)
        clone.pivot_count = self.pivot_count
        clone.novelty_pivot_count = self.novelty_pivot_count
        clone.forced_episode_boundary_count = self.forced_episode_boundary_count
        clone.credit_blocked_novelty_count = self.credit_blocked_novelty_count
        clone.reference_refresh_count = self.reference_refresh_count
        clone.answer_cache_telemetry = dict(self.answer_cache_telemetry)
        return clone

    @torch.inference_mode()
    def process_frame(self, frame: object, *, timestamp: float, active_query: str | None = None) -> StreamStep:
        encode_timing = self.efficiency_profiler.begin("frame_prepare_and_vision_encode")
        features = self.backend.encode_frame(frame)
        self.efficiency_profiler.end(encode_timing)
        return self.process_features(features, timestamp=timestamp, active_query=active_query)

    @torch.inference_mode()
    def process_features(
        self,
        features: FrameFeatures,
        *,
        timestamp: float,
        active_query: str | None = None,
    ) -> StreamStep:
        total_timing = self.efficiency_profiler.begin("stream_process_features")
        admission_timing = self.efficiency_profiler.begin("stream_admission")
        features.validate()
        source_frames = int(features.payload.get("source_frames", 1))
        measurement = self._novelty(features)
        self.budget.initialize(features.tokens.shape[0])
        decision = self.pivot_selector.decide(
            measurement.score,
            can_fund_full_pivot=self.budget.can_fund_full_pivot,
            first_frame=self.frame_index == 0,
        )
        budget_credit_before = self.budget.credit
        visual_budget = self.budget.allocate(
            measurement.quantile,
            is_pivot=decision.is_pivot,
            token_count=features.tokens.shape[0],
        )
        self.efficiency_profiler.end(admission_timing)

        selection_timing = self.efficiency_profiler.begin("stream_visual_selection")
        query_embeddings = self.backend.embed_query(active_query) if active_query else None
        selection = select_visual_tokens(
            features,
            self.previous,
            self.pivot,
            visual_budget,
            query_embeddings,
        )
        self.efficiency_profiler.end(selection_timing)

        probe_text = active_query if active_query is not None else self.QUERY_AGNOSTIC_PROBE
        probe_timing = self.efficiency_profiler.begin("stream_probe")
        probe = self.backend.probe(
            features,
            selection.indices,
            probe_text,
            self.memory.cache(),
            self.rope_position,
            frame_index=self.frame_index,
            timestamp=timestamp,
        )
        self.efficiency_profiler.end(probe_timing)
        self.rope_position = probe.next_rope_position

        keep_score_timing = self.efficiency_profiler.begin("stream_keep_score")
        residual = kv_residual(probe.kv, None if decision.is_pivot else self.pivot_kv)
        selected_importance = selection.importance.index_select(0, selection.indices)
        keep_score = kv_keep_score(probe.layer_attention, residual, selected_importance)
        self.efficiency_profiler.end(keep_score_timing)

        memory_timing = self.efficiency_profiler.begin("stream_memory_update")
        if decision.starts_new_episode:
            episode_id = self.memory.start_new_episode()
        else:
            episode_id = self.memory.current_episode_id
        selected_tokens = features.tokens.index_select(0, selection.indices).detach()
        selected_deepstack = tuple(layer.index_select(0, selection.indices).detach() for layer in features.deepstack)
        record = FrameRecord(
            frame_index=self.frame_index,
            timestamp=float(timestamp),
            episode_id=episode_id,
            is_pivot=decision.is_pivot,
            selected_indices=selection.indices.detach(),
            selected_tokens=selected_tokens,
            selected_deepstack=selected_deepstack,
            pre_importance=selected_importance.detach(),
            keep_score=keep_score.detach(),
            kv=probe.kv,
            visual_budget=visual_budget,
            novelty=measurement.score,
            novelty_quantile=measurement.quantile,
            prefix_kv=probe.prefix_kv,
            suffix_kv=probe.suffix_kv,
        )
        self.memory.add(record)

        if decision.refreshes_reference:
            self.pivot = PivotPrototype.from_tokens(selected_tokens, self.frame_index)
            self.pivot_kv = probe.kv
        elif self.pivot is not None:
            self.pivot.update_from_dropped(features.tokens, selection.indices, self.frame_index)

        self._update_novelty_history(measurement)
        self.previous = features
        self.efficiency_profiler.end(memory_timing)
        self.efficiency_profiler.end(total_timing)

        step = StreamStep(
            frame_index=self.frame_index,
            timestamp=float(timestamp),
            is_pivot=decision.is_pivot,
            visual_budget=visual_budget,
            selected_indices=selection.indices.detach().cpu(),
            novelty=measurement.score,
            novelty_quantile=measurement.quantile,
            budget_credit=self.budget.credit,
            recent_kv_tokens=self.memory.recent_cache_tokens,
            long_kv_tokens=self.memory.long_tokens,
            pivot_reason=decision.reason,
            starts_new_episode=decision.starts_new_episode,
            refreshes_reference=decision.refreshes_reference,
            is_novelty_record=decision.is_novelty_record,
            credit_blocked=decision.credit_blocked,
            budget_credit_before=budget_credit_before,
            previous_novelty_max=decision.previous_max,
        )
        self.pivot_count += int(decision.is_pivot)
        self.novelty_pivot_count += int(decision.reason == "novelty")
        self.forced_episode_boundary_count += int(decision.reason == "forced_interval")
        self.credit_blocked_novelty_count += int(decision.credit_blocked)
        self.reference_refresh_count += int(decision.refreshes_reference)
        if self.retain_step_history:
            self.steps.append(step)
        self.frame_index += 1
        self.source_frame_count += source_frames
        return step

    @torch.inference_mode()
    def answer(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 16,
        allowed_first_tokens: tuple[str, ...] | None = None,
    ) -> str:
        answer_total_timing = self.efficiency_profiler.begin("answer_total")
        candidate_segments = self.memory.long_visual_segments()

        projection_timing = self.efficiency_profiler.begin("answer_query_projection")
        projection_started = time.perf_counter()
        if self.memory.long_visual_tokens and self.memory.recent_cache_tokens < self.config.kv_capacity:
            query_score, projection_telemetry = self.backend.score_query_attention(
                prompt,
                candidate_segments,
            )
        else:
            score_device = (
                candidate_segments[0].layers[0].key.device
                if candidate_segments and candidate_segments[0].layers
                else torch.device("cpu")
            )
            query_score = torch.zeros(
                self.memory.long_visual_tokens,
                dtype=torch.float32,
                device=score_device,
            )
            projection_telemetry = {
                "answer_cache_query_attention_layers": 0,
                "answer_cache_query_attention_first_layer": -1,
                "answer_cache_query_attention_last_layer": -1,
            }
        projection_seconds = time.perf_counter() - projection_started
        self.efficiency_profiler.end(projection_timing)

        rerank_timing = self.efficiency_profiler.begin("answer_cache_rerank")
        rerank_started = time.perf_counter()
        answer_cache, cache_telemetry = self.memory.query_scored_cache(
            query_score,
            self.config.kv_capacity,
        )
        rerank_seconds = time.perf_counter() - rerank_started
        self.efficiency_profiler.end(rerank_timing)

        cache_telemetry.update(projection_telemetry)
        cache_telemetry["answer_cache_query_projection_seconds"] = projection_seconds
        cache_telemetry["answer_cache_rerank_seconds"] = rerank_seconds
        self.answer_cache_telemetry = cache_telemetry

        generation_timing = self.efficiency_profiler.begin("answer_generation")
        answer_started = time.perf_counter()
        response = self.backend.answer(
            answer_cache,
            prompt,
            self.rope_position,
            max_new_tokens,
            allowed_first_tokens,
        )
        self.efficiency_profiler.end(generation_timing)
        self.efficiency_profiler.end(answer_total_timing)

        self.answer_cache_telemetry["answer_generation_seconds"] = time.perf_counter() - answer_started
        prefill_seconds = getattr(self.backend, "last_answer_prefill_seconds", None)
        if prefill_seconds is not None:
            self.answer_cache_telemetry["answer_prefill_seconds"] = float(prefill_seconds)
        backend_ttft = getattr(self.backend, "last_answer_backend_ttft_seconds", None)
        if backend_ttft is not None:
            self.answer_cache_telemetry["answer_backend_ttft_seconds"] = float(backend_ttft)
            self.answer_cache_telemetry["answer_total_ttft_seconds"] = (
                projection_seconds + rerank_seconds + float(backend_ttft)
            )
        decode_tpot = getattr(self.backend, "last_answer_decode_tpot_seconds", None)
        if decode_tpot is not None:
            self.answer_cache_telemetry["answer_decode_tpot_seconds"] = float(decode_tpot)
        return response

    def telemetry(self) -> dict[str, int | float | str]:
        average_visual = self.budget.total_spent / max(1, self.budget.frames)
        telemetry: dict[str, int | float | str] = {
            "frames": self.source_frame_count,
            "pivots": self.pivot_count,
            "initial_pivots": int(self.frame_index > 0),
            "novelty_pivots": self.novelty_pivot_count,
            "forced_episode_boundaries": self.forced_episode_boundary_count,
            "credit_blocked_novelty_records": self.credit_blocked_novelty_count,
            "reference_refreshes": self.reference_refresh_count,
            "visual_tokens_total": self.budget.total_spent,
            "visual_tokens_average": average_visual,
            "visual_budget_target": self.config.average_visual_tokens,
            "budget_credit": self.budget.credit,
            "budget_credit_max": self.budget.credit_max,
            "rope_position": self.rope_position,
            **self.memory.telemetry(),
            **self.answer_cache_telemetry,
            **self.efficiency_profiler.telemetry(),
        }
        return telemetry
