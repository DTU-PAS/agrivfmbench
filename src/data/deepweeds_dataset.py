import csv
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from data.normalization import mean_std
from eval.deepweeds_config import (
    BATCH_SIZE,
    CLASS_NAMES,  # noqa: F401  re-exported for engine.classification
    DEEPWEEDS_ROOT,
    IMG_SIZE,
    NUM_CLASSES,
    NUM_WORKERS,
    TRAIN_CSV,
    VAL_CSV,
)

TEST_CSV = f"{DEEPWEEDS_ROOT}/lp_labels/test_subset0.csv"


class DeepWeedsDataset(Dataset):

    def __init__(self, csv_path, transform):
        self.root = Path(DEEPWEEDS_ROOT)
        self.transform = transform
        with open(csv_path, newline="") as f:
            self.samples = [
                (row["Filename"], int(row["Label"]))
                for row in csv.DictReader(f)
            ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        image = Image.open(self.root / filename).convert("RGB")
        return self.transform(image), label

    def class_counts(self):
        counts = Counter(label for _, label in self.samples)
        return [counts.get(c, 0) for c in range(NUM_CLASSES)]


def get_train_transform(img_size, norm="imagenet"):
    mean, std = mean_std(norm)
    return v2.Compose(
        [
            v2.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05
            ),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )


def get_eval_transform(img_size, norm="imagenet"):
    mean, std = mean_std(norm)
    return v2.Compose(
        [
            v2.Resize((img_size, img_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )


def compute_class_weights(counts):
    total = sum(counts)
    freqs = [c / total for c in counts]
    raw = [1.0 / (f**0.5) for f in freqs]
    min_raw = min(raw)
    return [r / min_raw for r in raw]


def build_dataloaders(
    img_size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
    train_fraction=1.0, subset_seed=0, norm="imagenet",
):
    train_ds = DeepWeedsDataset(TRAIN_CSV, get_train_transform(img_size, norm))
    val_ds = DeepWeedsDataset(VAL_CSV, get_eval_transform(img_size, norm))
    test_ds = DeepWeedsDataset(TEST_CSV, get_eval_transform(img_size, norm))

    sampler = None
    if train_fraction < 1:
        from data.label_budget import repeat_sampler, subset_indices

        n_full = len(train_ds)
        keep = subset_indices(n_full, train_fraction, subset_seed, labels=[y for _, y in train_ds.samples])
        train_ds.samples = [train_ds.samples[i] for i in keep]
        sampler = repeat_sampler(train_ds, n_full, subset_seed)
        print(f"label budget: {len(keep)} of {n_full} training images ({train_fraction:g}), "
              f"repeated to {n_full} per epoch")

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
