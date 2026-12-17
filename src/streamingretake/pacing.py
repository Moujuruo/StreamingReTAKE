from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

from .efficiency import timing_distribution

PACED_INPUT_CONTRACT = "source_timestamp_wall_clock_v1"


@dataclass(frozen=True)
class PacedArrival:
    source_timestamp: float
    scheduled_at: float
    released_at: float


@dataclass(frozen=True)
class PacedPreparedArrival:
    source_timestamp: float
    scheduled_at: float
    released_at: float
    prepared_at: float


@dataclass(frozen=True)
class PacedFrameEvent:
    frame_index: int
    source_timestamp: float
    scheduled_seconds: float
    release_delay_seconds: float
    prepare_latency_seconds: float
    queue_wait_seconds: float
    start_backlog_seconds: float
    service_seconds: float
    end_to_end_seconds: float
    completion_lateness_seconds: float
    deadline_missed: bool
    backlog_equivalent_frames: int
    answers: int


class PacedInputTracker:
    """Release sampled frames by source time and record single-stream backlog."""

    def __init__(
        self,
        *,
        fps: float,
        speed: float = 1.0,
        origin: float | None = None,
        clock: Callable[[], float] = time.perf_counter,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"paced input requires positive finite FPS, got {fps}")
        if not math.isfinite(speed) or speed <= 0:
            raise ValueError(f"paced input requires positive finite speed, got {speed}")
        self.fps = float(fps)
        self.speed = float(speed)
        self.frame_interval_seconds = 1.0 / self.fps / self.speed
        self._clock = clock
        self._sleeper = sleeper
        self.origin = self._clock() if origin is None else float(origin)
        self.events: list[PacedFrameEvent] = []

    def await_arrival(self, source_timestamp: float) -> PacedArrival:
        timestamp = float(source_timestamp)
        if not math.isfinite(timestamp) or timestamp < 0:
            raise ValueError(f"invalid paced source timestamp: {source_timestamp}")
        scheduled_at = self.origin + timestamp / self.speed
        delay = scheduled_at - self._clock()
        if delay > 0:
            self._sleeper(delay)
        released_at = self._clock()
        return PacedArrival(timestamp, scheduled_at, released_at)

    def mark_prepared(self, arrival: PacedArrival) -> PacedPreparedArrival:
        return PacedPreparedArrival(
            source_timestamp=arrival.source_timestamp,
            scheduled_at=arrival.scheduled_at,
            released_at=arrival.released_at,
            prepared_at=self._clock(),
        )

    def record_completion(
        self,
        prepared: PacedPreparedArrival,
        *,
        consumer_started_at: float,
        completed_at: float,
        answers: int,
    ) -> PacedFrameEvent:
        consumer_started = float(consumer_started_at)
        completed = float(completed_at)
        if consumer_started < prepared.prepared_at - 1e-9:
            raise ValueError("paced consumer cannot start before preparation completes")
        if completed < consumer_started:
            raise ValueError("paced completion cannot precede service start")
        next_deadline = prepared.scheduled_at + self.frame_interval_seconds
        end_to_end = completed - prepared.scheduled_at
        completed_source_time = max(0.0, (completed - self.origin) * self.speed)
        arrived_frames = math.floor(completed_source_time * self.fps + 1e-6) + 1
        completed_frames = len(self.events) + 1
        event = PacedFrameEvent(
            frame_index=len(self.events),
            source_timestamp=prepared.source_timestamp,
            scheduled_seconds=prepared.scheduled_at - self.origin,
            release_delay_seconds=max(0.0, prepared.released_at - prepared.scheduled_at),
            prepare_latency_seconds=max(0.0, prepared.prepared_at - prepared.released_at),
            queue_wait_seconds=max(0.0, consumer_started - prepared.prepared_at),
            start_backlog_seconds=max(0.0, consumer_started - prepared.scheduled_at),
            service_seconds=completed - consumer_started,
            end_to_end_seconds=end_to_end,
            completion_lateness_seconds=max(0.0, completed - next_deadline),
            deadline_missed=completed > next_deadline,
            backlog_equivalent_frames=max(0, arrived_frames - completed_frames),
            answers=int(answers),
        )
        self.events.append(event)
        return event

    def summary(self) -> dict[str, Any]:
        if not self.events:
            raise ValueError("paced input summary requires at least one completed frame")
        misses = [event for event in self.events if event.deadline_missed]
        answer_events = [event for event in self.events if event.answers]
        consecutive = 0
        longest_consecutive = 0
        for event in self.events:
            if event.deadline_missed:
                consecutive += 1
                longest_consecutive = max(longest_consecutive, consecutive)
            else:
                consecutive = 0
        final = self.events[-1]
        source_span = final.source_timestamp + 1.0 / self.fps
        wall_span = final.scheduled_seconds + final.end_to_end_seconds
        return {
            "contract": PACED_INPUT_CONTRACT,
            "fps": self.fps,
            "speed": self.speed,
            "frame_interval_seconds": self.frame_interval_seconds,
            "frames": len(self.events),
            "answer_events": len(answer_events),
            "answers": sum(event.answers for event in self.events),
            "deadline_misses": len(misses),
            "deadline_miss_rate": len(misses) / len(self.events),
            "longest_consecutive_deadline_misses": longest_consecutive,
            "maximum_backlog_equivalent_frames": max(event.backlog_equivalent_frames for event in self.events),
            "terminal_backlog_equivalent_frames": final.backlog_equivalent_frames,
            "source_span_seconds": source_span,
            "wall_span_seconds": wall_span,
            "effective_sampled_frames_per_second": len(self.events) / wall_span,
            "realtime_factor_wall_over_source": wall_span * self.speed / source_span,
            "release_delay": timing_distribution(event.release_delay_seconds for event in self.events),
            "prepare_latency": timing_distribution(event.prepare_latency_seconds for event in self.events),
            "queue_wait": timing_distribution(event.queue_wait_seconds for event in self.events),
            "start_backlog": timing_distribution(event.start_backlog_seconds for event in self.events),
            "service": timing_distribution(event.service_seconds for event in self.events),
            "end_to_end": timing_distribution(event.end_to_end_seconds for event in self.events),
            "completion_lateness": timing_distribution(event.completion_lateness_seconds for event in self.events),
            "answer_event_end_to_end": (
                timing_distribution(event.end_to_end_seconds for event in answer_events) if answer_events else None
            ),
            "nonanswer_event_end_to_end": (
                timing_distribution(event.end_to_end_seconds for event in self.events if not event.answers)
                if len(answer_events) != len(self.events)
                else None
            ),
            "mean_backlog_equivalent_frames": statistics.mean(
                event.backlog_equivalent_frames for event in self.events
            ),
        }

    def trace(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]
