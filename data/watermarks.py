"""Registered owner identifiers of this benchmark.

Fifty 64-bit identifiers, each bit drawn from Bernoulli(0.5) with a fixed seed. A submission
must deliver one protected model per identifier (model i carries identifier i), all verified
through the same key. The identifiers are public; the evaluator keeps its own copy.

Regenerate (pure Python, deterministic):  python3 data/watermarks.py
"""
from __future__ import annotations

import json
import random
from pathlib import Path

N_MODELS = 50
N_BITS = 64
SEED = 20261206
PATH = Path(__file__).resolve().parent / "watermarks.json"


def generate(n_models: int = N_MODELS, n_bits: int = N_BITS, seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    while len(out) < n_models:
        bits = "".join(str(rng.randint(0, 1)) for _ in range(n_bits))
        if bits not in out:
            out.append(bits)
    return out


def load_watermarks(path: str | Path = PATH):
    """Return a (50, 64) uint8 numpy array."""
    import numpy as np

    data = json.loads(Path(path).read_text())
    return np.array([[int(c) for c in s] for s in data["watermarks"]], dtype=np.uint8)


if __name__ == "__main__":
    PATH.write_text(json.dumps({"n_models": N_MODELS, "n_bits": N_BITS, "seed": SEED,
                                "watermarks": generate()}, indent=1) + "\n")
    print(f"wrote {PATH}")
