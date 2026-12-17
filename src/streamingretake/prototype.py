from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PivotPrototype:
    anchor: torch.Tensor
    prototype: torch.Tensor
    count: torch.Tensor
    last: torch.Tensor
    frame_index: int

    @classmethod
    def from_tokens(cls, tokens: torch.Tensor, frame_index: int) -> "PivotPrototype":
        if tokens.numel() == 0:
            raise ValueError("a pivot needs at least one anchor token")
        return cls(
            anchor=tokens.detach().clone(),
            prototype=tokens.detach().clone(),
            count=torch.ones(tokens.shape[0], device=tokens.device, dtype=torch.float32),
            last=torch.full((tokens.shape[0],), frame_index, device=tokens.device, dtype=torch.long),
            frame_index=frame_index,
        )

    def similarities(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        token_norm = F.normalize(tokens.float(), dim=-1)
        prototype_norm = F.normalize(self.prototype.float(), dim=-1)
        similarity = token_norm @ prototype_norm.T
        return similarity.max(dim=-1)

    def fork(self) -> "PivotPrototype":
        return PivotPrototype(
            anchor=self.anchor,
            prototype=self.prototype.clone(),
            count=self.count.clone(),
            last=self.last.clone(),
            frame_index=self.frame_index,
        )

    def update_from_dropped(self, tokens: torch.Tensor, selected: torch.Tensor, frame_index: int) -> None:
        keep_mask = torch.zeros(tokens.shape[0], dtype=torch.bool, device=tokens.device)
        keep_mask[selected.to(tokens.device)] = True
        dropped_indices = (~keep_mask).nonzero(as_tuple=False).flatten()
        if dropped_indices.numel() == 0:
            return
        dropped = tokens.index_select(0, dropped_indices)
        similarity, assignment = self.similarities(dropped)
        residual = 1.0 - similarity
        median = residual.median()
        redundant = residual <= median
        dropped = dropped[redundant]
        assignment = assignment[redundant]
        weights = similarity[redundant].clamp_min(0).float()
        assignment_weights = F.one_hot(assignment, num_classes=self.prototype.shape[0]).float()
        assignment_weights = assignment_weights * weights[:, None]
        weight_sum = assignment_weights.sum(dim=0)
        weighted_tokens = assignment_weights.transpose(0, 1) @ dropped.float()
        active = weight_sum > 0
        old_count = self.count[active]
        updated = (old_count[:, None] * self.prototype[active].float() + weighted_tokens[active]) / (
            old_count + weight_sum[active]
        )[:, None]
        self.prototype[active] = updated.to(self.prototype.dtype)
        self.count[active] = old_count + weight_sum[active]
        self.last[active] = frame_index
