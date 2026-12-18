import random

import numpy as np
import torch
from torch.utils.data import DataLoader, RandomSampler

from data.agrifield_dataset import AgriFieldDataset

PASS_SIZE = 65536


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(
    data_path,
    transform,
    collate_fn,
    batch_size,
    num_workers,
    pin_mem,
    seed,
    shuffle=True,
    drop_last=True,
    prefetch_factor=2,
):
    if not data_path:
        return None

    dataset = AgriFieldDataset(data_path, transform=transform)

    g = torch.Generator()
    g.manual_seed(seed)

    sampler = None
    if shuffle and len(dataset) > PASS_SIZE:
        sampler = RandomSampler(dataset, num_samples=PASS_SIZE, generator=g)
        shuffle = False

    return DataLoader(
        dataset,
        sampler=sampler,
        shuffle=shuffle,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=drop_last,
        collate_fn=collate_fn,
        worker_init_fn=seed_worker,
        generator=g,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
    )
