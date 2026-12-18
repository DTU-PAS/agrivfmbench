import os
import random

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.normalization import mean_std

NUM_CLASSES = 3
CLASS_NAMES = ["background", "crop", "weed"]
IGNORE_INDEX = 255


class PhenoBenchDataset(Dataset):
    def __init__(self, images_dir, semantics_dir, transform=None):
        self.images_dir = images_dir
        self.semantics_dir = semantics_dir
        self.transform = transform
        self.filenames = sorted(
            f
            for f in os.listdir(images_dir)
            if f.endswith((".png", ".jpg", ".jpeg"))
        )
        print(f"[PhenoBench] {images_dir}: {len(self.filenames)} images")

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        image = np.array(
            Image.open(os.path.join(self.images_dir, filename)).convert("RGB")
        )
        mask = np.array(
            Image.open(os.path.join(self.semantics_dir, filename))
        ).astype(np.int64)
        mask[(mask >= 3) & (mask != IGNORE_INDEX)] = 0

        if self.transform:
            transformed = self.transform(image=image, mask=mask)
            image, mask = transformed["image"], transformed["mask"]

        return image, torch.as_tensor(mask, dtype=torch.long)


def get_train_transform(img_size, norm="imagenet"):
    mean, std = mean_std(norm)
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1, p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def get_val_transform(img_size, norm="imagenet"):
    mean, std = mean_std(norm)
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloaders(
    phenobench_root, img_size, batch_size, num_workers, seed, train_fraction=1.0, norm="imagenet",
):
    train_dataset = PhenoBenchDataset(
        os.path.join(phenobench_root, "train", "images"),
        os.path.join(phenobench_root, "train", "semantics"),
        transform=get_train_transform(img_size, norm),
    )
    val_dataset = PhenoBenchDataset(
        os.path.join(phenobench_root, "val", "images"),
        os.path.join(phenobench_root, "val", "semantics"),
        transform=get_val_transform(img_size, norm),
    )

    sampler = None
    if train_fraction < 1:
        from data.label_budget import repeat_sampler, subset_indices

        n_full = len(train_dataset)
        keep = subset_indices(n_full, train_fraction, seed)
        train_dataset.filenames = [train_dataset.filenames[i] for i in keep]
        sampler = repeat_sampler(train_dataset, n_full, seed)
        print(f"label budget: {len(keep)} of {n_full} training images ({train_fraction:g}), "
              f"repeated to {n_full} per epoch")

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=g,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader
