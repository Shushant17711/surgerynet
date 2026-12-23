"""Finds and repairs numbers in a decoder's memory that a flipped bit has pushed out of range.

Most flipped bits in a float32 are harmless. The top exponent bit (bit 30) is not: it
multiplies a number of ordinary size by about 1e38, and one such number can ruin every
answer the decoder gives. A trained decoder holds only small numbers, so the damage gives
itself away: anything larger than the largest value its tensor held after training, or
not a number at all, must have been hit. It is set to zero.

That works because no single weight matters much, with one exception. The hybrid adds
matching's vote to its answer through ``prior_logit``, seven numbers, and losing the main
one ruins the decoder. Those are put back exactly, from a safe copy.

The limits and the safe copy are about 100 numbers. Keep them somewhere protected
(error-corrected memory, or the program itself), because everything here trusts them.

    guard = RangeGuard(model, encoder)      # once, right after training or loading
    ...
    repaired = guard.repair()               # every now and then while decoding
"""

from __future__ import annotations

import torch
import torch.nn as nn

from models.matching_gnn import ShotEncoder

VOTE = ("prior_logit.weight", "prior_logit.bias")


class RangeGuard:
    def __init__(self, model: nn.Module, encoder: ShotEncoder | None = None, keep: tuple[str, ...] = VOTE):
        # references to the live memory, not copies
        self.memory: dict[str, torch.Tensor] = {name: p.data for name, p in model.named_parameters()}
        self.limits: dict[str, torch.Tensor] = {name: t.abs().max() for name, t in self.memory.items()}
        self.kept: dict[str, torch.Tensor] = {name: t.clone() for name, t in self.memory.items() if name in keep}
        if encoder is not None:
            for name in ("node", "edge"):  # each column of a table is a different feature, with its own range
                table = getattr(encoder, name)
                self.memory[f"table.{name}"] = table
                self.limits[f"table.{name}"] = table.abs().reshape(-1, table.shape[-1]).amax(0)

    @property
    def size(self) -> int:
        """How many numbers are watched."""
        return sum(t.numel() for t in self.memory.values())

    @torch.no_grad()
    def repair(self) -> int:
        """Undo the damage that can be recognised, and say how many numbers were repaired."""
        fixed = 0
        for name, t in self.memory.items():
            if name in self.kept:
                bad = t != self.kept[name]
                good = self.kept[name][bad]
            else:
                bad = ~(t.abs() <= self.limits[name])  # written this way round so that NaN counts as bad
                good = 0.0
            if bad.any():
                fixed += int(bad.sum())
                t[bad] = good
        return fixed


def trust_matching_if_broken(logit: torch.Tensor, prior: torch.Tensor, limit: float) -> torch.Tensor:
    """For the hybrid only: when its answer is not a number, or larger than any it gave when
    healthy, use correlated matching's answer instead. ``prior`` is what MatchingPrior returns."""
    return torch.where(logit.abs() <= limit, logit, prior[:, 0])
