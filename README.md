# loopguard

Catches language models that repeat themselves without end, while they are still generating.

Small and vision-language models sometimes get stuck: the same line again and again until the token
limit. It wastes time and money, and the output is useless. `loopguard` finds the loop within a few
tokens, so you can stop, keep the good part and retry.

```python
from loopguard import LoopGuard

guard = LoopGuard()
tokens = []
for token in stream:  # any iterable of token ids or strings
    tokens.append(token)
    if loop := guard.push(token):
        tokens = tokens[: loop.first_repeat]  # keep the first copy, drop the repeats
        break
```

`find_loop(tokens)` checks a finished output, and `loop_rate(outputs)` gives you the number to track
between model versions. Detection has no dependencies.

## How it works

For each possible block length, the guard counts how many tokens in a row match the token one block
earlier. That is one comparison per length and token, with memory that does not grow with the
output. A test compares it with a brute-force search on 3,000 random sequences.

A loop must repeat at least 4 times **and** cover at least 24 tokens. The second rule protects
honest repeats, such as a table row of zeros. Raise `min_length` if your data has long ones.

## Training the habit away

`loopguard.unlikelihood` adds a loss that makes a model's own repeats less likely
([Welleck et al., 2019](https://arxiv.org/abs/1908.04319)). It is applied only from the first
repeated token, and computed so the gradient survives when the model is certain of the repeat.
It needs PyTorch: `pip install -e ".[train]"`.

### Does it help? An experiment that surprised me

`examples/repair_tiny_model.py` trains a small model that loops on a marked kind of prompt, then
repairs it. Every version gets the same 150 steps and the same good answers. Scores are on prompts
no repair has seen, averaged over 4 seeds:

| Version | Outputs that loop | Exactly right |
|---|---|---|
| Before repair | 86% | 14% |
| **More training on good answers only** | **4%** | **96%** |
| Good answers + penalty, failures collected once | 20% | 80% |
| Good answers + penalty, failures collected 6 times | 20% | 80% |

The penalty works, but here simply training on more good answers worked better. So **try more good
data first**, and use the penalty only if your own measurements say it adds something. This is a tiny
model on a counting task, so treat it as a reason to measure, not as a rule.

The script runs on a CPU in about a minute.

## Limits

- Only exact repeats are found. "Item 1, Item 2, Item 3 ..." is not a loop to this tool.
- Blocks longer than `max_period` (64 tokens) are missed unless you raise it.

## Development

```bash
pip install -e ".[dev,train]"
ruff check . && ruff format --check . && mypy && pytest
```
