from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, Literal

TemporalPatchMode = Literal["single", "pair"]
TEMPORAL_PATCH_MODES: tuple[TemporalPatchMode, ...] = ("single", "pair")


def temporal_patch_size(mode: TemporalPatchMode) -> int:
    if mode == "single":
        return 1
    if mode == "pair":
        return 2
    raise ValueError(f"unsupported temporal patch mode: {mode}")


@dataclass(frozen=True)
class TimedTemporalPatch:
    """One causal model input containing one or two sampled source frames."""

    timestamp: float
    frames: tuple[object, ...]
    source_timestamps: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.frames or len(self.frames) > 2:
            raise ValueError("a temporal patch must contain one or two source frames")
        if len(self.frames) != len(self.source_timestamps):
            raise ValueError("source frames and timestamps must align")
        if self.timestamp != self.source_timestamps[-1]:
            raise ValueError("patch timestamp must equal its latest source timestamp")

    @property
    def source_frames(self) -> int:
        return len(self.frames)


@dataclass(frozen=True)
class TemporalPatchEvent:
    """Prepared-stream scheduling intent for one fixed temporal patch."""

    patch: TimedTemporalPatch
    update_canonical_stream: bool


def prepare_temporal_patch(backend: Any, patch: TimedTemporalPatch, mode: TemporalPatchMode) -> Any:
    if mode == "single":
        return backend.prepare_frame(patch.frames[0])
    return backend.prepare_temporal_patch(patch.frames)


def iter_temporal_patches(
    frames: Iterable[tuple[float, object]],
    mode: TemporalPatchMode,
) -> Iterator[TimedTemporalPatch]:
    """Group fixed adjacent sampled frames, padding only the final odd frame."""

    patch_size = temporal_patch_size(mode)
    pending_frames: list[object] = []
    pending_timestamps: list[float] = []
    previous_timestamp: float | None = None

    for timestamp, frame in frames:
        timestamp = float(timestamp)
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError("sampled frame timestamps must be chronological")
        previous_timestamp = timestamp

        pending_frames.append(frame)
        pending_timestamps.append(timestamp)
        if len(pending_frames) == patch_size:
            yield TimedTemporalPatch(
                timestamp=timestamp,
                frames=tuple(pending_frames),
                source_timestamps=tuple(pending_timestamps),
            )
            pending_frames.clear()
            pending_timestamps.clear()

    if pending_frames:
        yield TimedTemporalPatch(
            timestamp=pending_timestamps[-1],
            frames=tuple(pending_frames),
            source_timestamps=tuple(pending_timestamps),
        )


def iter_temporal_patch_events(
    frames: Iterable[tuple[float, object]],
    mode: TemporalPatchMode,
    *,
    branch_boundaries: Iterable[float],
) -> Iterator[TemporalPatchEvent]:
    """Schedule fixed patches plus branch-only odd-prefix endpoints.

    A shared prefix may receive a question after the first frame of a pair. An
    independent evaluation would end there and pad that frame. The branch-only
    event reproduces that endpoint without consuming the frame from the fixed
    canonical pair that follows.
    """

    if mode == "single":
        for patch in iter_temporal_patches(frames, mode):
            yield TemporalPatchEvent(patch, update_canonical_stream=True)
        return

    boundaries = iter(sorted(float(value) for value in branch_boundaries))
    next_boundary = next(boundaries, None)
    pending: tuple[float, object] | None = None
    previous_timestamp: float | None = None

    for timestamp, frame in frames:
        timestamp = float(timestamp)
        if previous_timestamp is not None and timestamp < previous_timestamp:
            raise ValueError("sampled frame timestamps must be chronological")
        previous_timestamp = timestamp

        if pending is None:
            pending = (timestamp, frame)
            if next_boundary is not None and next_boundary <= timestamp + 1e-6:
                patch = TimedTemporalPatch(timestamp, (frame,), (timestamp,))
                yield TemporalPatchEvent(patch, update_canonical_stream=False)
                while next_boundary is not None and next_boundary <= timestamp + 1e-6:
                    next_boundary = next(boundaries, None)
            continue

        first_timestamp, first_frame = pending
        patch = TimedTemporalPatch(
            timestamp,
            (first_frame, frame),
            (first_timestamp, timestamp),
        )
        yield TemporalPatchEvent(patch, update_canonical_stream=True)
        while next_boundary is not None and next_boundary <= timestamp + 1e-6:
            next_boundary = next(boundaries, None)
        pending = None

    if pending is not None:
        timestamp, frame = pending
        patch = TimedTemporalPatch(timestamp, (frame,), (timestamp,))
        yield TemporalPatchEvent(patch, update_canonical_stream=True)
