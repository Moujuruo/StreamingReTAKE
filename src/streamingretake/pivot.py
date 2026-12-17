from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

PivotReason = Literal["initial", "novelty", "blocked_novelty", "forced_interval", "none"]


@dataclass(frozen=True)
class PivotDecision:
    is_pivot: bool
    starts_new_episode: bool
    refreshes_reference: bool
    reason: PivotReason
    is_novelty_record: bool
    credit_blocked: bool
    previous_max: float | None


class ResourceBoundedPivotSelector:
    """Causal anchor and episode-boundary selector (event_refresh).

    A fundable sliding-window novelty record starts a new episode with a full
    anchor frame. Credit-blocked novelty records and hard window-length limits
    close the current episode and refresh the visual reference without breaking
    the budget bank.
    """

    def __init__(self, working_window: int) -> None:
        self.working_window = int(working_window)
        self.recent_scores: deque[float] = deque(maxlen=self.working_window)
        self.episode_age = 0

    def decide(self, score: float, *, can_fund_full_pivot: bool, first_frame: bool) -> PivotDecision:
        previous_max = max(self.recent_scores) if self.recent_scores else None
        is_novelty_record = not first_frame and (previous_max is None or score > previous_max)
        funded_novelty = is_novelty_record and can_fund_full_pivot
        credit_blocked = is_novelty_record and not can_fund_full_pivot
        forced_interval = (
            not first_frame and not funded_novelty and not credit_blocked and self.episode_age >= self.working_window
        )

        if first_frame:
            reason: PivotReason = "initial"
        elif funded_novelty:
            reason = "novelty"
        elif credit_blocked:
            reason = "blocked_novelty"
        elif forced_interval:
            reason = "forced_interval"
        else:
            reason = "none"

        starts_new_episode = funded_novelty or credit_blocked or forced_interval
        is_pivot = first_frame or funded_novelty
        refreshes_reference = is_pivot or credit_blocked or forced_interval

        self.recent_scores.append(float(score))
        self.episode_age = 1 if first_frame or starts_new_episode else self.episode_age + 1
        return PivotDecision(
            is_pivot=is_pivot,
            starts_new_episode=starts_new_episode,
            refreshes_reference=refreshes_reference,
            reason=reason,
            is_novelty_record=is_novelty_record,
            credit_blocked=credit_blocked,
            previous_max=previous_max,
        )

    def fork(self) -> ResourceBoundedPivotSelector:
        clone = ResourceBoundedPivotSelector(self.working_window)
        clone.recent_scores = deque(self.recent_scores, maxlen=self.recent_scores.maxlen)
        clone.episode_age = self.episode_age
        return clone
