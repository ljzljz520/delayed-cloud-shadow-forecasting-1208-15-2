import time
from dataclasses import replace

import numpy as np

from .model import MLP
from .train import train_single, train_three


def run_bench(cfg, X, y, dims):
    perms = [np.random.default_rng(100).permutation(len(X))]
    cfg1 = replace(cfg, epochs=1)
    out = {}
    for name, fn in [("single", train_single), ("three", train_three)]:
        model = MLP(dims, np.random.default_rng(7))
        t0 = time.perf_counter()
        fn(model, X, y, perms, cfg1)
        dt = time.perf_counter() - t0
        out[name] = len(X) / dt * 60.0
    return out
