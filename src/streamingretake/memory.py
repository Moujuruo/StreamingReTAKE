from __future__ import annotations

import hashlib
import heapq
import math
from collections import deque
from dataclasses import dataclass, field, replace

import torch

from .ranking import percentile_rank, stable_topk
from .types import FrameRecord, KVBundle

DEFAULT_LONG_NOVELTY_WEIGHT = 0.5


@dataclass
class Episode:
    episode_id: int
    frames: list[FrameRecord] = field(default_factory=list)
    closed: bool = False


@dataclass
class LongFrame:
    frame_index: int
    episode_id: int
    is_pivot: bool
    kv: KVBundle
    keep_score: torch.Tensor
    novelty_quantile: float = 0.0
    prefix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))
    suffix_kv: KVBundle = field(default_factory=lambda: KVBundle(()))
    long_frame_id: int = -1
    token_ids: tuple[int, ...] = ()
    original_visual_tokens: int = 0

    @property
    def control_tokens(self) -> int:
        return self.prefix_kv.tokens + self.suffix_kv.tokens


class StreamingKVMemory:
    """High-fidelity recent window plus bounded, episode-compressed long-term KV memory.

    Implements StreamingReTAKE's Retain and Read stages:
    - Delayed episode-closure joint KV selection under quota floor(K * |E|), protecting anchors.
    - Bounded global eviction (non-anchor tokens evicted first by keep_score + 0.5 * novelty).
    - Non-destructive question-conditioned indexed retrieval by rank-sum R(G_i) + R(J_i(q)).
    """

    def __init__(
        self,
        recent_window: int,
        average_kv_tokens: float,
        capacity: int,
        *,
        long_novelty_weight: float = DEFAULT_LONG_NOVELTY_WEIGHT,
    ) -> None:
        if long_novelty_weight < 0:
            raise ValueError("long-cache novelty weight must be nonnegative")
        self.recent_window = int(recent_window)
        self.average_kv_tokens = float(average_kv_tokens)
        self.capacity = int(capacity)
        self.long_novelty_weight = float(long_novelty_weight)
        self.recent: deque[FrameRecord] = deque()
        self.long: deque[LongFrame] = deque()
        self.episodes: dict[int, Episode] = {}
        self.current_episode_id = 0
        self.episodes[0] = Episode(0)
        self.evicted_long_tokens = 0
        self.evicted_long_pivot_visual_tokens = 0
        self.evicted_long_nonpivot_visual_tokens = 0
        self.evicted_long_control_tokens = 0
        self.evicted_long_pivot_frames = 0
        self.evicted_long_nonpivot_frames = 0
        self.global_eviction_passes = 0
        self._next_long_frame_id = 0
        self._next_long_token_id = 0
        self._global_eviction_heap: list[tuple[int, float, int, int, int]] = []
        self._active_long_token_ids: set[int] = set()
        self._long_frames_by_id: dict[int, LongFrame] = {}

    @property
    def current_episode(self) -> Episode:
        return self.episodes[self.current_episode_id]

    @property
    def long_tokens(self) -> int:
        return self.long_visual_tokens + self.long_control_tokens

    @property
    def long_visual_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.long)

    @property
    def long_pivot_visual_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.long if frame.is_pivot)

    @property
    def long_nonpivot_visual_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.long if not frame.is_pivot)

    @property
    def recent_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.recent)

    @property
    def recent_pivot_visual_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.recent if frame.is_pivot)

    @property
    def recent_nonpivot_visual_tokens(self) -> int:
        return sum(frame.kv.tokens for frame in self.recent if not frame.is_pivot)

    @property
    def recent_cache_tokens(self) -> int:
        return self.recent_tokens + self.recent_control_tokens

    @property
    def long_control_tokens(self) -> int:
        return sum(frame.control_tokens for frame in self.long)

    @property
    def recent_control_tokens(self) -> int:
        return sum(frame.control_tokens for frame in self.recent)

    def start_new_episode(self) -> int:
        if self.current_episode.frames:
            self._close_episode(self.current_episode)
            self.current_episode_id += 1
            self.episodes[self.current_episode_id] = Episode(self.current_episode_id)
        return self.current_episode_id

    def fork(self) -> StreamingKVMemory:
        """Copy mutable bookkeeping while sharing immutable tensor payloads."""

        clone = StreamingKVMemory(
            self.recent_window,
            self.average_kv_tokens,
            self.capacity,
            long_novelty_weight=self.long_novelty_weight,
        )
        frame_copies: dict[int, FrameRecord] = {}

        def copy_frame(frame: FrameRecord) -> FrameRecord:
            identity = id(frame)
            if identity not in frame_copies:
                frame_copies[identity] = replace(frame)
            return frame_copies[identity]

        clone.recent = deque(copy_frame(frame) for frame in self.recent)
        clone.long = deque(replace(frame) for frame in self.long)
        clone.episodes = {
            episode_id: Episode(
                episode_id=episode.episode_id,
                frames=[copy_frame(frame) for frame in episode.frames],
                closed=episode.closed,
            )
            for episode_id, episode in self.episodes.items()
        }
        clone.current_episode_id = self.current_episode_id
        clone.evicted_long_tokens = self.evicted_long_tokens
        clone.evicted_long_pivot_visual_tokens = self.evicted_long_pivot_visual_tokens
        clone.evicted_long_nonpivot_visual_tokens = self.evicted_long_nonpivot_visual_tokens
        clone.evicted_long_control_tokens = self.evicted_long_control_tokens
        clone.evicted_long_pivot_frames = self.evicted_long_pivot_frames
        clone.evicted_long_nonpivot_frames = self.evicted_long_nonpivot_frames
        clone.global_eviction_passes = self.global_eviction_passes
        clone._next_long_frame_id = self._next_long_frame_id
        clone._next_long_token_id = self._next_long_token_id
        clone._global_eviction_heap = list(self._global_eviction_heap)
        clone._active_long_token_ids = set(self._active_long_token_ids)
        clone._long_frames_by_id = {frame.long_frame_id: frame for frame in clone.long}
        return clone

    def add(self, record: FrameRecord) -> None:
        if record.episode_id != self.current_episode_id:
            raise ValueError("record was assigned to the wrong episode")
        self.current_episode.frames.append(record)
        self.recent.append(record)
        while len(self.recent) > self.recent_window:
            old = self.recent.popleft()
            if old.long_keep_indices is None:
                raise AssertionError("an open episode exceeded W before its oldest frame was migrated")
            self._migrate(old)

    def _close_episode(self, episode: Episode) -> None:
        if episode.closed:
            return
        episode.closed = True
        frame_count = len(episode.frames)
        quota = math.floor(self.average_kv_tokens * frame_count)
        pivot_tokens = sum(frame.tokens + frame.control_tokens for frame in episode.frames if frame.is_pivot)
        delta_budget = max(0, quota - pivot_tokens)

        nonpivot = [frame for frame in episode.frames if not frame.is_pivot]
        delta_visual_budget = max(0, delta_budget - sum(frame.control_tokens for frame in nonpivot))
        offsets: list[tuple[FrameRecord, int, int]] = []
        all_scores = []
        offset = 0
        for frame in nonpivot:
            all_scores.append(frame.keep_score.detach().float())
            offsets.append((frame, offset, offset + frame.tokens))
            offset += frame.tokens
        chosen_global = stable_topk(torch.cat(all_scores) if all_scores else torch.empty(0), delta_visual_budget)

        for frame in episode.frames:
            if frame.is_pivot:
                frame.long_keep_indices = torch.arange(frame.tokens, device=frame.keep_score.device)
            else:
                start, end = next((lo, hi) for candidate, lo, hi in offsets if candidate is frame)
                local = (chosen_global[(chosen_global >= start) & (chosen_global < end)] - start).sort().values
                frame.long_keep_indices = local.to(frame.keep_score.device)

    def _migrate(self, frame: FrameRecord) -> None:
        indices = frame.long_keep_indices
        if indices is None:
            raise AssertionError("episode quota was not assigned")
        if int(indices.numel()):
            long_frame = LongFrame(
                frame_index=frame.frame_index,
                episode_id=frame.episode_id,
                is_pivot=frame.is_pivot,
                kv=frame.kv.select(indices),
                keep_score=frame.keep_score.index_select(0, indices.to(frame.keep_score.device)),
                novelty_quantile=frame.novelty_quantile,
                prefix_kv=frame.prefix_kv,
                suffix_kv=frame.suffix_kv,
            )
            self.long.append(long_frame)
            self._register_long_frame(long_frame)
        episode = self.episodes[frame.episode_id]
        episode.frames = [candidate for candidate in episode.frames if candidate is not frame]
        if episode.closed and not episode.frames and episode.episode_id != self.current_episode_id:
            del self.episodes[episode.episode_id]
        self._enforce_capacity()

    def _adjusted_long_scores(self, frame: LongFrame) -> torch.Tensor:
        if frame.keep_score.shape != (frame.kv.tokens,):
            raise ValueError("long-cache keep score does not align with visual K/V")
        score = frame.keep_score.detach().float()
        if self.long_novelty_weight:
            score = score + self.long_novelty_weight * frame.novelty_quantile
        return score

    def _register_long_frame(self, frame: LongFrame) -> None:
        if frame.long_frame_id < 0:
            frame.long_frame_id = self._next_long_frame_id
            self._next_long_frame_id += 1
        elif frame.long_frame_id in self._long_frames_by_id:
            raise ValueError(f"duplicate long-cache frame ID: {frame.long_frame_id}")
        else:
            self._next_long_frame_id = max(self._next_long_frame_id, frame.long_frame_id + 1)

        adjusted = self._adjusted_long_scores(frame)
        adjusted_values = adjusted.cpu().tolist()
        if not frame.token_ids:
            frame.token_ids = tuple(range(self._next_long_token_id, self._next_long_token_id + frame.kv.tokens))
            self._next_long_token_id += frame.kv.tokens
        elif len(frame.token_ids) != frame.kv.tokens:
            raise ValueError("long-cache token IDs do not align with visual K/V")
        else:
            self._next_long_token_id = max(self._next_long_token_id, max(frame.token_ids, default=-1) + 1)
        if frame.original_visual_tokens <= 0:
            frame.original_visual_tokens = frame.kv.tokens
        self._long_frames_by_id[frame.long_frame_id] = frame
        self._active_long_token_ids.update(frame.token_ids)

        # Tier 0 = non-anchor tokens (evicted first), Tier 1 = anchor tokens (protected).
        tier = int(frame.is_pivot)
        for score, token_id in zip(adjusted_values, frame.token_ids):
            heapq.heappush(
                self._global_eviction_heap,
                (tier, float(score), -token_id, token_id, frame.long_frame_id),
            )

    def _rebuild_global_eviction_index(self) -> None:
        self._global_eviction_heap = []
        self._active_long_token_ids = set()
        self._long_frames_by_id = {}
        self._next_long_frame_id = 0
        self._next_long_token_id = 0
        for frame in self.long:
            frame.long_frame_id = -1
            frame.token_ids = ()
            self._register_long_frame(frame)

    def _ensure_global_eviction_index(self) -> None:
        indexed = self._long_frames_by_id
        visual_tokens = sum(frame.kv.tokens for frame in self.long)
        if (
            len(indexed) != len(self.long)
            or len(self._active_long_token_ids) != visual_tokens
            or any(indexed.get(frame.long_frame_id) is not frame for frame in self.long)
        ):
            self._rebuild_global_eviction_index()

    def _pop_global_eviction_token(self) -> tuple[int, LongFrame] | None:
        while self._global_eviction_heap:
            _, _, _, token_id, frame_id = heapq.heappop(self._global_eviction_heap)
            frame = self._long_frames_by_id.get(frame_id)
            if frame is not None and token_id in self._active_long_token_ids:
                return token_id, frame
        return None

    def _enforce_capacity(self) -> None:
        current_tokens = self.long_tokens
        if current_tokens <= self.capacity or not self.long:
            return
        self._ensure_global_eviction_index()
        overflow = current_tokens - self.capacity
        self.global_eviction_passes += 1

        removed_by_frame: dict[int, set[int]] = {}
        remaining = {frame.long_frame_id: frame.kv.tokens for frame in self.long}
        removed_pivot = 0
        removed_nonpivot = 0
        removed_control = 0
        saved_tokens = 0
        dropped_frames: set[int] = set()

        while saved_tokens < overflow:
            candidate = self._pop_global_eviction_token()
            if candidate is None:
                raise AssertionError("global eviction index exhausted before enforcing capacity")
            token_id, frame = candidate
            if token_id not in self._active_long_token_ids:
                continue
            removed_by_frame.setdefault(frame.long_frame_id, set()).add(token_id)
            self._active_long_token_ids.remove(token_id)
            remaining[frame.long_frame_id] -= 1
            saved_tokens += 1
            if frame.is_pivot:
                removed_pivot += 1
            else:
                removed_nonpivot += 1
            if remaining[frame.long_frame_id] == 0:
                removed_control += frame.control_tokens
                saved_tokens += frame.control_tokens
                dropped_frames.add(frame.long_frame_id)
                if frame.is_pivot:
                    self.evicted_long_pivot_frames += 1
                else:
                    self.evicted_long_nonpivot_frames += 1

        frames = list(self.long)
        for frame in frames:
            if frame.long_frame_id not in removed_by_frame:
                continue
            if frame.long_frame_id in dropped_frames:
                self._long_frames_by_id.pop(frame.long_frame_id, None)
                frame.token_ids = ()
                continue
            keep_positions = [
                index for index, token_id in enumerate(frame.token_ids) if token_id in self._active_long_token_ids
            ]
            keep = torch.tensor(keep_positions, dtype=torch.long, device=frame.keep_score.device)
            frame.kv = frame.kv.select(keep)
            frame.keep_score = frame.keep_score.index_select(0, keep)
            frame.token_ids = tuple(frame.token_ids[index] for index in keep_positions)

        self.evicted_long_pivot_visual_tokens += removed_pivot
        self.evicted_long_nonpivot_visual_tokens += removed_nonpivot
        self.evicted_long_control_tokens += removed_control
        self.evicted_long_tokens += removed_pivot + removed_nonpivot + removed_control
        self.long = deque(frame for frame in frames if frame.long_frame_id not in dropped_frames)

        if self.long_tokens > self.capacity:
            raise AssertionError("long-term K/V capacity was not enforced")

    def cache(self) -> KVBundle:
        fragments: list[KVBundle] = []
        for frame in (*self.long, *self.recent):
            fragments.extend((frame.prefix_kv, frame.kv, frame.suffix_kv))
        return KVBundle.concatenate(fragments)

    def long_visual_segments(self) -> tuple[KVBundle, ...]:
        """Return resident long visual K/V segments in causal frame order without copying them."""

        return tuple(frame.kv for frame in self.long)

    def _assemble_indexed_query_cache(self, selected_by_frame: list[list[int]]) -> KVBundle:
        if len(selected_by_frame) != len(self.long):
            raise ValueError("query-cache selection must contain one entry per long frame")
        if not any(selected_by_frame):
            recent_fragments: list[KVBundle] = []
            for frame in self.recent:
                recent_fragments.extend((frame.prefix_kv, frame.kv, frame.suffix_kv))
            return KVBundle.concatenate(recent_fragments)

        selected_indices: list[int] = []
        offset = 0
        for frame, positions in zip(self.long, selected_by_frame):
            prefix_end = offset + frame.prefix_kv.tokens
            visual_end = prefix_end + frame.kv.tokens
            frame_end = visual_end + frame.suffix_kv.tokens
            if positions:
                selected_indices.extend(range(offset, prefix_end))
                selected_indices.extend(prefix_end + position for position in positions)
                selected_indices.extend(range(visual_end, frame_end))
            offset = frame_end

        full_cache = self.cache()
        selected_indices.extend(range(offset, full_cache.tokens))
        if len(selected_indices) == full_cache.tokens:
            return full_cache
        index = torch.tensor(
            selected_indices,
            dtype=torch.long,
            device=full_cache.layers[0].key.device,
        )
        return full_cache.select(index)

    def query_scored_cache(
        self,
        query_score: torch.Tensor,
        capacity: int,
    ) -> tuple[KVBundle, dict[str, int | float | str]]:
        """Non-destructive indexed retrieval by rank-sum R(G_i) + R(J_i(q)) (Read stage)."""

        if capacity < 1:
            raise ValueError("answer-cache capacity must be positive")
        candidate_visual_tokens = self.long_visual_tokens
        if query_score.ndim != 1 or query_score.shape[0] != candidate_visual_tokens:
            raise ValueError("query relevance must contain one score per resident long visual token")
        if not bool(torch.isfinite(query_score).all().item()):
            raise ValueError("query relevance contains non-finite values")

        recent_cache_tokens = self.recent_cache_tokens
        long_allowance = max(0, int(capacity) - recent_cache_tokens)

        selected_by_frame: list[list[int]] = [[] for _ in self.long]
        if candidate_visual_tokens and long_allowance:
            candidate_scores: list[torch.Tensor] = []
            locations: list[tuple[int, int]] = []
            for frame_position, frame in enumerate(self.long):
                candidate_scores.append(frame.keep_score)
                locations.extend((frame_position, local_index) for local_index in range(frame.kv.tokens))

            score_device = candidate_scores[0].device
            keep_score = torch.cat(
                [item.detach().float().to(score_device) for item in candidate_scores],
                dim=0,
            )
            combined_score = percentile_rank(keep_score) + percentile_rank(
                query_score.detach().float().to(score_device)
            )
            ranked = torch.argsort(combined_score, descending=True, stable=True).cpu().tolist()

            remaining = long_allowance
            active_frames: set[int] = set()
            long_frames = list(self.long)
            for global_index in ranked:
                frame_position, local_index = locations[global_index]
                control_cost = 0 if frame_position in active_frames else long_frames[frame_position].control_tokens
                token_cost = 1 + control_cost
                if token_cost > remaining:
                    continue
                selected_by_frame[frame_position].append(local_index)
                active_frames.add(frame_position)
                remaining -= token_cost
                if remaining == 0:
                    break

        selected_long_visual_tokens = 0
        selected_long_control_tokens = 0
        selected_long_frames = 0
        selection_digest = hashlib.sha256()
        for frame, positions in zip(self.long, selected_by_frame):
            if not positions:
                continue
            positions.sort()
            for position in positions:
                selection_digest.update(f"{frame.frame_index}:{position}\n".encode("ascii"))
            selected_long_visual_tokens += len(positions)
            selected_long_control_tokens += frame.control_tokens
            selected_long_frames += 1

        answer_cache = self._assemble_indexed_query_cache(selected_by_frame)
        expected_tokens = recent_cache_tokens + selected_long_visual_tokens + selected_long_control_tokens
        if answer_cache.tokens != expected_tokens:
            raise AssertionError("query-ranked answer-cache accounting mismatch")
        if recent_cache_tokens <= capacity and answer_cache.tokens > capacity:
            raise AssertionError("query-ranked answer cache exceeded its capacity")

        telemetry: dict[str, int | float | str] = {
            "answer_cache_target_tokens": int(capacity),
            "answer_cache_total_tokens": answer_cache.tokens,
            "answer_cache_recent_tokens": recent_cache_tokens,
            "answer_cache_long_tokens_before": self.long_tokens,
            "answer_cache_long_tokens_after": selected_long_visual_tokens + selected_long_control_tokens,
            "answer_cache_long_visual_tokens": selected_long_visual_tokens,
            "answer_cache_long_control_tokens": selected_long_control_tokens,
            "answer_cache_long_frames": selected_long_frames,
            "answer_cache_candidate_visual_tokens": candidate_visual_tokens,
            "answer_cache_recent_overflow_tokens": max(0, recent_cache_tokens - int(capacity)),
            "answer_cache_long_visual_selection_sha256": selection_digest.hexdigest(),
        }
        return answer_cache, telemetry

    def close_for_end_of_stream(self) -> None:
        """Assign final episode quotas without degrading the recent window."""

        self._close_episode(self.current_episode)

    def telemetry(self) -> dict[str, int | float | str]:
        return {
            "recent_frames": len(self.recent),
            "recent_kv_tokens": self.recent_cache_tokens,
            "recent_visual_kv_tokens": self.recent_tokens,
            "recent_pivot_visual_kv_tokens": self.recent_pivot_visual_tokens,
            "recent_nonpivot_visual_kv_tokens": self.recent_nonpivot_visual_tokens,
            "recent_control_kv_tokens": self.recent_control_tokens,
            "long_kv_tokens": self.long_tokens,
            "long_visual_kv_tokens": self.long_visual_tokens,
            "long_pivot_visual_kv_tokens": self.long_pivot_visual_tokens,
            "long_nonpivot_visual_kv_tokens": self.long_nonpivot_visual_tokens,
            "long_control_kv_tokens": self.long_control_tokens,
            "total_cache_tokens": self.recent_cache_tokens + self.long_tokens,
            "long_kv_capacity": self.capacity,
            "evicted_long_tokens": self.evicted_long_tokens,
            "evicted_long_pivot_visual_tokens": self.evicted_long_pivot_visual_tokens,
            "evicted_long_nonpivot_visual_tokens": self.evicted_long_nonpivot_visual_tokens,
            "evicted_long_control_tokens": self.evicted_long_control_tokens,
            "evicted_long_pivot_frames": self.evicted_long_pivot_frames,
            "evicted_long_nonpivot_frames": self.evicted_long_nonpivot_frames,
            "episodes_resident": len(self.episodes),
            "long_resident_frames": len(self.long),
            "global_eviction_passes": self.global_eviction_passes,
        }
