"""A complete, small experiment: make a model loop, then repair it with a few of its failures.

The task is counting. Given "x", the model must write x+1, x+2 ... up to the next multiple of 8
and stop. Prompts marked NOISY were mostly followed by endless repetition in the training data,
so the model learns to loop on them. We then compare two repairs that see the same good answers,
none of which are for a NOISY prompt:

* ``more training``: good answers only.
* ``unlikelihood``: the same, plus a penalty on 8 of the model's own looping outputs.

Both are judged on NOISY prompts that no repair ever saw. Runs on a CPU in under a minute.
"""

from __future__ import annotations

import copy
import os
import random
from concurrent.futures import ProcessPoolExecutor

import torch
from torch import Tensor, nn

from loopguard import find_loop
from loopguard.unlikelihood import repair_loss, repeat_mask

NUMBERS, EOS, CLEAN, NOISY = 96, 96, 97, 98
VOCAB, LENGTH, PAD = 99, 24, -100
STEPS = 150


class Counter(nn.Module):
    """A small recurrent language model."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 64)
        self.rnn = nn.GRU(64, 128, batch_first=True)
        self.out = nn.Linear(128, VOCAB)

    def forward(self, tokens: Tensor) -> Tensor:
        """Scores for the token that follows each position."""
        logits: Tensor = self.out(self.rnn(self.embed(tokens))[0])
        return logits


def answer(x: int) -> list[int]:
    """The right output for a prompt."""
    return [*range(x + 1, (x // 8 + 1) * 8), EOS]


def batch(rows: list[tuple[list[int], list[int]]]) -> tuple[Tensor, Tensor]:
    """Inputs and next-token targets, with the prompt left out of the loss."""
    inputs = torch.full((len(rows), LENGTH + 1), EOS)
    targets = torch.full((len(rows), LENGTH + 1), PAD)
    for i, (prompt, output) in enumerate(rows):
        full = (prompt + output)[: LENGTH + 2]
        inputs[i, : len(full) - 1] = torch.tensor(full[:-1])
        targets[i, 1 : len(full) - 1] = torch.tensor(full[2:])
    return inputs, targets


@torch.no_grad()
def generate(model: Counter, prompts: list[list[int]]) -> list[list[int]]:
    """Greedy outputs for many prompts at once, each cut after its end token."""
    step, state = torch.tensor(prompts), None
    columns = []
    for _ in range(LENGTH):
        hidden, state = model.rnn(model.embed(step), state)
        step = model.out(hidden[:, -1:]).argmax(-1)
        columns.append(step)
    rows = torch.cat(columns, dim=1).tolist()
    return [row[: row.index(EOS) + 1] if EOS in row else row for row in rows]


def judge(model: Counter, mark: int, starts: list[int]) -> tuple[float, float]:
    """Share of outputs that loop, and share that are exactly right."""
    outputs = generate(model, [[mark, x] for x in starts])
    loops = sum(find_loop(o, min_length=12) is not None for o in outputs)
    right = sum(o == answer(x) for o, x in zip(outputs, starts, strict=True))
    return loops / len(starts), right / len(starts)


def pretrain(rng: random.Random) -> Counter:
    """Train on clean data mixed with contaminated NOISY examples."""
    model = Counter()
    optimiser = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(500):
        rows = []
        for _ in range(64):
            x, noisy = rng.randrange(NUMBERS), rng.random() < 0.5
            looping = noisy and rng.random() < 0.7
            rows.append(([NOISY if noisy else CLEAN, x], [x] * LENGTH if looping else answer(x)))
        inputs, targets = batch(rows)
        loss = nn.functional.cross_entropy(model(inputs).flatten(0, 1), targets.flatten())
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


def failures(model: Counter, seen: list[int]) -> tuple[Tensor, Tensor, Tensor] | None:
    """The model's current loops on the seen prompts, as inputs, targets and penalty mask."""
    rows, masks = [], []
    for x, output in zip(seen, generate(model, [[NOISY, x] for x in seen]), strict=True):
        loop = find_loop(output, min_length=12)
        if loop is None:
            continue
        rows.append(([NOISY, x], output))
        # Repeating the prompt's own number is already unwanted at the first token.
        first = 0 if output[0] == x else loop.first_repeat
        masks.append(torch.cat([torch.zeros(1, dtype=torch.bool), repeat_mask(LENGTH, first, 1)]))
    if not rows:
        return None
    inputs, targets = batch(rows)
    return inputs, targets.clamp(min=0), torch.stack(masks)


def repair(model: Counter, seen: list[int], rng: random.Random, rounds: int) -> Counter:
    """Fine-tune a copy on good answers, collecting fresh failures ``rounds`` times.

    With ``rounds=0`` there is no penalty, only more training. Every version gets the same
    number of steps and the same good answers.
    """
    model = copy.deepcopy(model)
    optimiser = torch.optim.Adam(model.parameters(), 3e-4)
    bad = None
    for step in range(STEPS):
        if rounds and step % (STEPS // rounds) == 0:
            bad = failures(model, seen)
        starts = [rng.randrange(NUMBERS) for _ in range(32)]
        inputs, targets = batch([([CLEAN, x], answer(x)) for x in starts])
        logits = model(inputs)
        if bad is None:
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        else:
            loss = repair_loss(logits, targets, model(bad[0]), bad[1], bad[2])
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return model


def run(seed: int) -> list[str]:
    """One full experiment, returned as table rows."""
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    starts = list(range(NUMBERS))
    rng.shuffle(starts)
    seen, unseen = starts[:8], starts[8:]
    base = pretrain(rng)
    models = {
        "before": base,
        "more training": repair(base, seen, random.Random(seed), rounds=0),
        "penalty, 1 round": repair(base, seen, random.Random(seed), rounds=1),
        "penalty, 6 rounds": repair(base, seen, random.Random(seed), rounds=6),
    }
    rows = []
    for name, model in models.items():
        loops, right = judge(model, NOISY, unseen)
        clean = judge(model, CLEAN, unseen)[1]
        rows.append(f"{seed:<6}{name:<20}{loops:>14.0%}{right:>14.0%}{clean:>14.0%}")
    return rows


def main() -> None:
    """Run several seeds in parallel and print a table."""
    print(f"{'seed':<6}{'model':<20}{'noisy: loops':>14}{'noisy: right':>14}{'clean: right':>14}")
    with ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool:
        for rows in pool.map(run, range(4)):
            print("\n".join(rows), flush=True)


if __name__ == "__main__":
    main()
