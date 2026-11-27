"""Prove the fast scorer (packing + prefix reuse) gives the same numbers as the plain one.

Compares, on the first N ARC-Easy questions, baseline and one looped arm, scored both ways.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from looplab.core import PrefixCache, intervene, load_arc, load_model, pack, score, score_reference  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
model, tok = load_model()
task = load_arc(tok, "ARC-Easy", limit=N)
cache = PrefixCache(model, pack(task))
valid = ~np.isnan(task.char_len)
for name, layers, spec in [
    ("baseline", [], None),
    ("damped euler L12-15", [12, 13, 14, 15], {"kind": "euler", "k": 2, "a": 0.5}),
    ("damped euler L3", [3], {"kind": "euler", "k": 2, "a": 0.5}),
]:
    with intervene(model, layers, spec):
        slow = score_reference(model, task)
        fast = score(model, task, cache, start=min(layers) if layers else 0)
    gap = np.abs(slow - fast)[valid]
    same = (slow.argmax(1) == fast.argmax(1)).mean()
    print(f"{name:<22} max |diff| {gap.max():.2e} nats   mean {gap.mean():.2e}   same top choice {100*same:.1f}%")
