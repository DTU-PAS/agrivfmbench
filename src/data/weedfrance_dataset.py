import os
import random

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.normalization import mean_std
from eval.weedfrance_config import COLOR_TO_CLASS, IGNORE_INDEX, IMG_SIZE

NUM_CLASSES = 3
CLASS_NAMES = ["background", "crop", "weed"]
DATA_ROOT = os.path.join(
    os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data"),
    "weed_segmentation_france_images",
)


def mask_rgb_to_class(mask_img):
    arr = np.array(mask_img.convert("RGB"))
    class_map = np.full(arr.shape[:2], IGNORE_INDEX, dtype=np.int64)
    for color, cls in COLOR_TO_CLASS.items():
        matches = np.all(arr == np.array(color), axis=-1)
        class_map[matches] = cls
    return class_map


class WeedSegFranceDataset(Dataset):
    def __init__(self, images_dir, masks_dir, transform):
        self.images_dir = images_dir
        self.masks_dir = masks_dir
        self.transform = transform
        self.filenames = sorted(
            f
            for f in os.listdir(images_dir)
            if f.endswith((".jpg", ".jpeg", ".png"))
        )
        print(f"[weed_seg_france] {images_dir}: {len(self.filenames)} images")
        self._mask_cache = [
            mask_rgb_to_class(
                Image.open(
                    os.path.join(masks_dir, os.path.splitext(f)[0] + ".png")
                )
            ).astype(np.uint8)
            for f in self.filenames
        ]

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        image = np.array(
            Image.open(os.path.join(self.images_dir, filename)).convert("RGB")
        )
        mask = self._mask_cache[idx]

        transformed = self.transform(image=image, mask=mask)
        image, mask = transformed["image"], transformed["mask"]
        return image, torch.as_tensor(mask, dtype=torch.long)

    def class_counts(self):
        counts = np.zeros(NUM_CLASSES, dtype=np.int64)
        for cm in self._mask_cache:
            for c in range(NUM_CLASSES):
                counts[c] += int((cm == c).sum())
        return counts.tolist()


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


def get_eval_transform(img_size, norm="imagenet"):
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
    img_size=IMG_SIZE,
    batch_size=8,
    num_workers=8,
    seed=0,
    val_fraction=None,
    test_fraction=None,
    train_fraction=1.0,
    norm="imagenet",
):
    root = DATA_ROOT
    train_dataset = WeedSegFranceDataset(
        f"{root}/train/images",
        f"{root}/train/masks",
        get_train_transform(img_size, norm),
    )
    val_dataset = WeedSegFranceDataset(
        f"{root}/val/images", f"{root}/val/masks", get_eval_transform(img_size, norm)
    )
    test_dataset = WeedSegFranceDataset(
        f"{root}/test/images",
        f"{root}/test/masks",
        get_eval_transform(img_size, norm),
    )

    sampler = None
    if train_fraction < 1:
        from data.label_budget import repeat_sampler, subset_indices

        n_full = len(train_dataset)
        keep = subset_indices(n_full, train_fraction, seed)
        train_dataset.filenames = [train_dataset.filenames[i] for i in keep]
        train_dataset._mask_cache = [train_dataset._mask_cache[i] for i in keep]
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
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader
