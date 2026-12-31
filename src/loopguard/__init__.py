"""Detect and stop endless repetition in generated text.

The training loss lives in :mod:`loopguard.unlikelihood`, which needs PyTorch. It is not
imported here, so detection works without it.
"""

from loopguard.detect import Loop, LoopGuard, find_loop, loop_rate

__all__ = ["Loop", "LoopGuard", "find_loop", "loop_rate"]
