import random

import pytest

from loopguard import LoopGuard, find_loop, loop_rate


def test_finds_the_start_period_and_first_unwanted_token():
    tokens = ["intro", "text", *["a", "b", "c"] * 10]
    loop = find_loop(tokens)
    assert loop is not None
    assert (loop.start, loop.period, loop.repeats) == (2, 3, 10)
    assert loop.first_repeat == 5


def test_reports_the_shortest_period():
    loop = find_loop("ab" * 30)
    assert loop is not None and loop.period == 2


@pytest.mark.parametrize(
    "tokens",
    [
        "",
        ["very", "very", "very", "good"],
        ["0"] * 23,
        list(range(500)),
        ["a", "b"] * 30 + ["the", "end"],
    ],
)
def test_honest_text_is_left_alone(tokens):
    assert find_loop(tokens) is None


def test_block_longer_than_max_period_is_out_of_scope():
    tokens = list(range(10)) * 8
    assert find_loop(tokens, max_period=9) is None
    assert find_loop(tokens, max_period=10) is not None


def test_stream_stops_early_and_agrees_with_the_full_check():
    guard, tokens = LoopGuard(), ["x", *["a", "b"] * 500]
    stopped = next(i for i, t in enumerate(tokens, 1) if guard.push(t))
    assert stopped == 25
    assert find_loop(tokens[:stopped]) is not None
    assert find_loop(tokens[: stopped - 1]) is None


def test_matches_a_brute_force_search():
    """The incremental counters are compared with the plain definition on random input."""

    def brute(tokens, max_period, min_repeats, min_length):
        for p in range(1, max_period + 1):
            n = 0
            while n + p < len(tokens) and tokens[-1 - n] == tokens[-1 - n - p]:
                n += 1
            if n and n + p >= max(min_length, p * min_repeats):
                return len(tokens) - n - p, p
        return None

    rng = random.Random(0)
    for _ in range(3000):
        tokens = [rng.randrange(2) for _ in range(rng.randrange(1, 30))]
        loop = find_loop(tokens, max_period=6, min_repeats=2, min_length=4)
        assert (loop and (loop.start, loop.period)) == brute(tokens, 6, 2, 4)


def test_loop_rate():
    assert loop_rate([["a"] * 40, list("fine")]) == 0.5
    with pytest.raises(ValueError, match="no outputs"):
        loop_rate([])


def test_settings_are_checked():
    with pytest.raises(ValueError, match="required"):
        LoopGuard(min_repeats=1)
