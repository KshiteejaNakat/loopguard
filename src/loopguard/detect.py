"""Finding a repeating block at the end of a token sequence."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Loop:
    """A block of ``period`` tokens that repeats until the end of the sequence."""

    start: int
    period: int
    length: int

    @property
    def first_repeat(self) -> int:
        """Index of the first unwanted token: where the block starts for the second time."""
        return self.start + self.period

    @property
    def repeats(self) -> float:
        """How many times the block appears, including a partial last one."""
        return self.length / self.period


class LoopGuard:
    """Watches a stream of tokens and reports a loop as soon as it is certain enough.

    Memory is bounded by ``max_period`` and each token costs O(``max_period``), however long
    the output gets. One guard serves one sequence; it is not safe to share between threads.

    Args:
        max_period: longest repeating block to look for.
        min_repeats: how often a block must appear before it counts as a loop.
        min_length: how many tokens the whole repetition must cover. This keeps short, honest
            repeats such as "very, very, very" or a table row of zeros from being flagged.
    """

    def __init__(self, max_period: int = 64, min_repeats: int = 4, min_length: int = 24) -> None:
        if max_period < 1 or min_repeats < 2 or min_length < 1:
            raise ValueError("max_period >= 1, min_repeats >= 2 and min_length >= 1 are required")
        self.max_period = max_period
        self.min_repeats = min_repeats
        self.min_length = min_length
        self._recent: deque[Hashable] = deque(maxlen=max_period)
        self._matched = [0] * (max_period + 1)
        self._seen = 0

    def push(self, token: Hashable) -> Loop | None:
        """Add one token. Returns the loop with the shortest period, or None."""
        available = len(self._recent)
        found: Loop | None = None
        self._seen += 1
        for period in range(1, self.max_period + 1):
            if period > available or self._recent[-period] != token:
                self._matched[period] = 0
                continue
            self._matched[period] += 1
            length = self._matched[period] + period
            if found is None and length >= max(self.min_length, period * self.min_repeats):
                found = Loop(self._seen - length, period, length)
        self._recent.append(token)
        return found


def find_loop(
    tokens: Sequence[Hashable], max_period: int = 64, min_repeats: int = 4, min_length: int = 24
) -> Loop | None:
    """Return the loop that the finished sequence *ends* in, or None.

    A repetition the model recovered from is not reported, because the output is still usable.
    """
    guard = LoopGuard(max_period, min_repeats, min_length)
    found = None
    for token in tokens:
        found = guard.push(token)
    return found


def loop_rate(outputs: Iterable[Sequence[Hashable]], **options: int) -> float:
    """Share of outputs that end in a loop. Raises ValueError when there are none to judge."""
    results = [find_loop(tokens, **options) is not None for tokens in outputs]
    if not results:
        raise ValueError("no outputs to judge")
    return sum(results) / len(results)
