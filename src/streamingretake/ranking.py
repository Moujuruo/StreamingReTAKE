from __future__ import annotations

import math

import torch


class StreamingHistogramCDF:
    """Fixed-memory empirical CDF approximation for a bounded score.

    Novelty residuals are bounded by cosine distance and rank sums are bounded
    by their number of terms. A fixed histogram therefore avoids both an
    unbounded sample list and a data-dependent accuracy threshold. The bin
    count controls numerical resolution only; it is deliberately not exposed
    as an experiment setting.
    """

    def __init__(self, low: float, high: float, bins: int = 2048) -> None:
        if not low < high or bins < 2:
            raise ValueError("invalid histogram range")
        self.low = float(low)
        self.high = float(high)
        self.bins = int(bins)
        self.counts = torch.zeros(self.bins, dtype=torch.int64)
        self.total = 0

    def _index(self, value: float) -> int:
        value = min(self.high, max(self.low, float(value)))
        scaled = (value - self.low) / (self.high - self.low)
        return min(self.bins - 1, int(math.floor(scaled * self.bins)))

    def cdf(self, value: float, *, empty: float = 1.0) -> float:
        if self.total == 0:
            return float(empty)
        idx = self._index(value)
        below = int(self.counts[:idx].sum().item())
        tied = int(self.counts[idx].item())
        # Mid-rank handles repeated/static scores without making every tie a
        # spurious maximum-novelty event.
        return (below + 0.5 * tied) / self.total

    def update(self, value: float) -> None:
        self.counts[self._index(value)] += 1
        self.total += 1

    def fork(self) -> "StreamingHistogramCDF":
        clone = StreamingHistogramCDF(self.low, self.high, self.bins)
        clone.counts = self.counts.clone()
        clone.total = self.total
        return clone


def percentile_rank(values: torch.Tensor) -> torch.Tensor:
    """Average percentile ranks in [0, 1], with exact tie handling."""

    if values.ndim != 1:
        raise ValueError(f"expected a vector, got {tuple(values.shape)}")
    return percentile_rank_rows(values.unsqueeze(0)).squeeze(0)


def percentile_rank_rows(values: torch.Tensor) -> torch.Tensor:
    """Vectorized average percentile ranks for every row of a matrix."""

    if values.ndim != 2:
        raise ValueError(f"expected a matrix, got {tuple(values.shape)}")
    width = values.shape[-1]
    if width == 0:
        return values.float()
    if width == 1:
        return torch.full_like(values, 0.5, dtype=torch.float32)

    work = values.detach().float()
    order = torch.argsort(work, dim=-1, stable=True)
    sorted_values = torch.take_along_dim(work, order, dim=-1)

    group_start = torch.ones_like(sorted_values, dtype=torch.bool)
    group_end = torch.ones_like(sorted_values, dtype=torch.bool)
    group_start[:, 1:] = sorted_values[:, 1:] != sorted_values[:, :-1]
    group_end[:, :-1] = sorted_values[:, :-1] != sorted_values[:, 1:]

    positions = torch.arange(width, device=values.device).unsqueeze(0).expand_as(order)
    starts = torch.cummax(torch.where(group_start, positions, 0), dim=-1).values
    end_markers = torch.where(group_end, positions, width - 1)
    ends = torch.flip(torch.cummin(torch.flip(end_markers, dims=(-1,)), dim=-1).values, dims=(-1,))
    # The original scalar implementation evaluated this expression as a Python
    # double and then stored float32. Preserve that rounding exactly on CUDA.
    sorted_ranks = (0.5 * (starts.double() + ends.double()) / (width - 1)).float()

    ranks = torch.empty_like(work)
    ranks.scatter_(dim=-1, index=order, src=sorted_ranks)
    return ranks


def stable_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k indices with lower source index winning exact ties."""

    if scores.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    k = max(0, min(int(k), scores.numel()))
    if k == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)
    return torch.argsort(scores, descending=True, stable=True)[:k]
