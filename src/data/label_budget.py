import math

import numpy as np
import torch
from torch.utils.data import RandomSampler


def subset_indices(n, fraction, seed, labels=None):
    if not 0 < fraction <= 1:
        raise ValueError(f"train fraction must be in (0, 1], got {fraction}")
    if fraction == 1:
        return list(range(n))
    rng = np.random.default_rng(seed)
    if labels is None:
        return sorted(rng.permutation(n)[: max(1, math.ceil(fraction * n))].tolist())
    keep = []
    for c in sorted(set(labels)):
        idx = [i for i, y in enumerate(labels) if y == c]
        keep += rng.permutation(idx)[: max(1, math.ceil(fraction * len(idx)))].tolist()
    return sorted(keep)


def repeat_sampler(dataset, n_full, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return RandomSampler(dataset, replacement=True, num_samples=n_full, generator=g)
