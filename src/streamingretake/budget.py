from __future__ import annotations

import math


class BudgetBank:
    """Causal novelty-adaptive per-frame visual token budget bank (Write stage)."""

    def __init__(self, average_budget: int) -> None:
        if average_budget < 1:
            raise ValueError("average budget must be positive")
        self.average = int(average_budget)
        self.credit = 0
        self.credit_max = 0
        self.total_spent = 0
        self.frames = 0
        self._token_count: int | None = None

    def initialize(self, token_count: int) -> None:
        if token_count < 1:
            raise ValueError("a frame must contain visual tokens")
        if self._token_count is not None and token_count != self._token_count:
            raise ValueError("visual token count changed; use a fixed processor resolution within one stream")
        if self._token_count is None:
            if self.average > token_count:
                raise ValueError(
                    f"average visual budget ({self.average}) cannot exceed tokens per frame ({token_count})"
                )
            self._token_count = token_count
            self.credit_max = max(0, token_count - self.average)
            # C_0 funds the initial full-resolution anchor frame.
            self.credit = self.credit_max

    @property
    def can_fund_full_pivot(self) -> bool:
        return self.credit == self.credit_max

    def fork(self) -> "BudgetBank":
        clone = BudgetBank(self.average)
        clone.credit = self.credit
        clone.credit_max = self.credit_max
        clone.total_spent = self.total_spent
        clone.frames = self.frames
        clone._token_count = self._token_count
        return clone

    def allocate(self, novelty_quantile: float, *, is_pivot: bool, token_count: int) -> int:
        self.initialize(token_count)
        average = self.average
        floor = max(1, average // 2)
        variable = average - floor
        if is_pivot:
            requested = token_count
        else:
            u = min(1.0, max(0.0, float(novelty_quantile)))
            requested = floor + math.floor(2 * variable * u)
            requested = min(token_count, requested)

        if requested <= average:
            actual = requested
        else:
            actual = average + min(self.credit, requested - average)

        self.credit = min(self.credit_max, self.credit + average - actual)
        if self.credit < 0:
            raise AssertionError("budget credit became negative")
        self.frames += 1
        self.total_spent += actual
        if self.total_spent > self.frames * average + self.credit_max:
            raise AssertionError("budget-bank cumulative bound was violated")
        return int(actual)
