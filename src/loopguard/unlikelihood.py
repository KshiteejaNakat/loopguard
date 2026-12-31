"""Training loss that makes a model's own unwanted repeats less likely.

Based on "Neural Text Generation with Unlikelihood Training" (Welleck et al., 2019),
applied only from the first repeated token onwards.
"""

from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


def repeat_mask(length: int, first_repeat: int, window: int) -> Tensor:
    """Mark the tokens to push down: ``window`` tokens from the first repeat onwards.

    Only the beginning is marked. Once the model does not enter the loop, the rest of it is
    never generated, and punishing it would mostly teach the model to avoid good tokens.
    """
    if not 0 <= first_repeat < length:
        raise ValueError("first_repeat must be inside the sequence")
    if window < 1:
        raise ValueError("window must be at least 1")
    mask = torch.zeros(length, dtype=torch.bool)
    mask[first_repeat : first_repeat + window] = True
    return mask


def unlikelihood_loss(logits: Tensor, tokens: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``-log(1 - p(token))`` over the masked positions.

    Args:
        logits: ``(..., length, vocab)`` scores; ``logits[..., i, :]`` predicts
            ``tokens[..., i]``.
        tokens: ``(..., length)`` ids the model wrongly produced.
        mask: ``(..., length)`` booleans; True marks a token to make less likely.

    Computed in log space, so it stays finite even when the model is certain of the repeat,
    which is exactly the case that needs a gradient most.
    """
    if not bool(mask.any()):
        raise ValueError("mask selects no tokens")
    chosen = logits[mask]
    target = tokens[mask].unsqueeze(-1)
    others = chosen.scatter(-1, target, float("-inf"))
    log_not_token = torch.logsumexp(others, dim=-1) - torch.logsumexp(chosen, dim=-1)
    return -log_not_token.mean()


def repair_loss(
    good_logits: Tensor,
    good_tokens: Tensor,
    bad_logits: Tensor,
    bad_tokens: Tensor,
    bad_mask: Tensor,
    alpha: float = 1.0,
    ignore_index: int = -100,
) -> Tensor:
    """Ordinary cross-entropy on good answers plus ``alpha`` times the penalty on repeats.

    The good answers are what stops the model from forgetting everything else.
    """
    likelihood = F.cross_entropy(
        good_logits.flatten(0, -2), good_tokens.flatten(), ignore_index=ignore_index
    )
    return likelihood + alpha * unlikelihood_loss(bad_logits, bad_tokens, bad_mask)
