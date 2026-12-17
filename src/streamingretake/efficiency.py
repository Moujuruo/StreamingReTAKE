from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

import torch


def _percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("cannot compute a percentile of an empty sequence")
    if not 0.0 <= quantile <= 1.0:
        raise ValueError(f"quantile must be within [0, 1], got {quantile}")
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1.0 - weight) + sorted_values[upper] * weight


def timing_distribution(values: Iterable[float]) -> dict[str, int | float]:
    samples = sorted(float(value) for value in values)
    if not samples:
        raise ValueError("timing distribution requires at least one sample")
    return {
        "count": len(samples),
        "total_seconds": sum(samples),
        "mean_seconds": sum(samples) / len(samples),
        "p50_seconds": _percentile(samples, 0.50),
        "p95_seconds": _percentile(samples, 0.95),
        "p99_seconds": _percentile(samples, 0.99),
        "maximum_seconds": samples[-1],
    }


@dataclass(frozen=True)
class ProfileToken:
    stage: str
    started: float
    synchronize_cuda: bool


class EfficiencyProfiler:
    """Opt-in synchronized wall-time and CUDA allocator profiler.

    Profiling is disabled by default. Enabled measurements synchronize the
    configured CUDA device at stage boundaries so host wall time cannot report
    only asynchronous kernel dispatch.
    """

    def __init__(
        self,
        *,
        enabled: bool = False,
        device: torch.device | str | None = None,
        reset_peak_memory: bool = True,
    ) -> None:
        self.enabled = bool(enabled)
        self.device = None if device is None else torch.device(device)
        self._samples: defaultdict[str, list[float]] = defaultdict(list)
        self._lock = threading.Lock()
        self._baseline_allocated_bytes = 0
        self._baseline_reserved_bytes = 0
        self._reset_peak_memory = bool(reset_peak_memory)
        if self.enabled and self.has_cuda:
            self._synchronize()
            assert self.device is not None
            self._baseline_allocated_bytes = int(torch.cuda.memory_allocated(self.device))
            self._baseline_reserved_bytes = int(torch.cuda.memory_reserved(self.device))
            if self._reset_peak_memory:
                torch.cuda.reset_peak_memory_stats(self.device)

    @property
    def has_cuda(self) -> bool:
        return bool(
            self.device is not None
            and self.device.type == "cuda"
            and torch.cuda.is_available()
        )

    def _synchronize(self) -> None:
        if self.has_cuda:
            assert self.device is not None
            torch.cuda.synchronize(self.device)

    def begin(self, stage: str, *, synchronize_cuda: bool = True) -> ProfileToken | None:
        if not self.enabled:
            return None
        if not stage or not stage.replace("_", "").isalnum():
            raise ValueError(f"invalid efficiency stage name: {stage!r}")
        if synchronize_cuda:
            self._synchronize()
        return ProfileToken(stage=stage, started=time.perf_counter(), synchronize_cuda=synchronize_cuda)

    def end(self, token: ProfileToken | None) -> float | None:
        if token is None:
            return None
        if token.synchronize_cuda:
            self._synchronize()
        elapsed = time.perf_counter() - token.started
        with self._lock:
            self._samples[token.stage].append(elapsed)
        return elapsed

    def record(self, stage: str, seconds: float) -> None:
        if not self.enabled:
            return
        value = float(seconds)
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid timing sample for {stage}: {seconds}")
        with self._lock:
            self._samples[stage].append(value)

    def fork(self) -> EfficiencyProfiler:
        clone = EfficiencyProfiler(enabled=False)
        clone.enabled = self.enabled
        clone.device = self.device
        clone._baseline_allocated_bytes = self._baseline_allocated_bytes
        clone._baseline_reserved_bytes = self._baseline_reserved_bytes
        clone._reset_peak_memory = False
        with self._lock:
            clone._samples = defaultdict(list, {stage: list(values) for stage, values in self._samples.items()})
        return clone

    def samples(self, stage: str) -> tuple[float, ...]:
        with self._lock:
            return tuple(self._samples.get(stage, ()))

    def telemetry(self) -> dict[str, int | float | bool | str]:
        if not self.enabled:
            return {}
        values: dict[str, int | float | bool | str] = {
            "efficiency_profile_enabled": True,
            "efficiency_profile_contract": "synchronized_wall_v1",
            "efficiency_stage_accounting": "parent stages contain child stages; do not sum across levels",
        }
        with self._lock:
            samples = {stage: list(stage_values) for stage, stage_values in self._samples.items()}
        for stage, stage_values in sorted(samples.items()):
            summary = timing_distribution(stage_values)
            for metric, value in summary.items():
                values[f"efficiency_{stage}_{metric}"] = value
            values[f"efficiency_{stage}_last_seconds"] = stage_values[-1]

        if self.has_cuda:
            self._synchronize()
            assert self.device is not None
            current_allocated = int(torch.cuda.memory_allocated(self.device))
            current_reserved = int(torch.cuda.memory_reserved(self.device))
            peak_allocated = int(torch.cuda.max_memory_allocated(self.device))
            peak_reserved = int(torch.cuda.max_memory_reserved(self.device))
            mib = 1024.0 * 1024.0
            memory_values = {
                "baseline_allocated_mib": self._baseline_allocated_bytes / mib,
                "baseline_reserved_mib": self._baseline_reserved_bytes / mib,
                "current_allocated_mib": current_allocated / mib,
                "current_reserved_mib": current_reserved / mib,
                "peak_allocated_mib": peak_allocated / mib,
                "peak_reserved_mib": peak_reserved / mib,
                "incremental_peak_allocated_mib": max(0, peak_allocated - self._baseline_allocated_bytes) / mib,
                "incremental_peak_reserved_mib": max(0, peak_reserved - self._baseline_reserved_bytes) / mib,
            }
            values.update({f"efficiency_cuda_{key}": value for key, value in memory_values.items()})
        return values
