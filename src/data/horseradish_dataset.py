import csv
import os
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data.normalization import mean_std

HORSERADISH_ROOT = os.path.join(
    os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data"),
    "horseradish_weed_images",
)
NUM_FG_CLASSES = 2
CLASS_NAMES = ["Horseradish", "Weed"]
LABEL_OFFSET = 1
MIN_BOX_AREA = 64
IMG_SIZE = 640
BATCH_SIZE = 8
NUM_WORKERS = 8


class HorseradishWeedDataset(Dataset):

    def __init__(
        self,
        images_dir,
        labels_dir,
        transform,
        label_offset=LABEL_OFFSET,
        min_area=MIN_BOX_AREA,
    ):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.label_offset = label_offset
        self.min_area = min_area

        image_extensions = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
        all_images = sorted(
            f
            for f in os.listdir(images_dir)
            if os.path.splitext(f)[1].lower() in image_extensions
        )

        self.samples = []
        for img_file in all_images:
            stem = os.path.splitext(img_file)[0]
            csv_path = os.path.join(labels_dir, stem + ".csv")
            if os.path.isfile(csv_path):
                self.samples.append((img_file, csv_path))
        print(
            f"[horseradish_weed] {len(self.samples)} images with labels found in '{images_dir}'"
        )

    def __len__(self):
        return len(self.samples)

    def _load_boxes(self, csv_path):
        boxes, labels = [], []
        with open(csv_path, newline="") as f:
            for row in csv.reader(f):
                if len(row) < 5:
                    continue
                x1, y1, x2, y2 = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                )
                label_id = int(float(row[4])) + self.label_offset
                if x2 <= x1 or y2 <= y1:
                    continue
                if (x2 - x1) * (y2 - y1) < self.min_area:
                    continue
                boxes.append([x1, y1, x2, y2])
                labels.append(label_id)
        if boxes:
            return np.array(boxes, dtype=np.float32), np.array(
                labels, dtype=np.int64
            )
        return np.zeros((0, 4), dtype=np.float32), np.zeros(
            (0,), dtype=np.int64
        )

    def __getitem__(self, idx):
        img_file, csv_path = self.samples[idx]
        image = np.array(
            Image.open(os.path.join(self.images_dir, img_file)).convert("RGB")
        )
        boxes, labels = self._load_boxes(csv_path)

        if len(boxes) > 0:
            transformed = self.transform(
                image=image, bboxes=boxes.tolist(), labels=labels.tolist()
            )
            image = transformed["image"]
            t_boxes, t_labels = transformed["bboxes"], transformed["labels"]
            if t_boxes:
                boxes = np.array(t_boxes, dtype=np.float32)
                labels = np.array(t_labels, dtype=np.int64)
            else:
                boxes = np.zeros((0, 4), dtype=np.float32)
                labels = np.zeros((0,), dtype=np.int64)
        else:
            image = self.transform(image=image, bboxes=[], labels=[])["image"]

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return image, target


def _bbox_params():
    return A.BboxParams(
        format="pascal_voc",
        label_fields=["labels"],
        min_visibility=0.2,
        clip=True,
    )


def get_train_transform(img_size=IMG_SIZE, norm="imagenet"):
    mean, std = mean_std(norm)
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03, p=0.5
            ),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        bbox_params=_bbox_params(),
    )


def get_eval_transform(img_size=IMG_SIZE, norm="imagenet"):
    mean, std = mean_std(norm)
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ],
        bbox_params=_bbox_params(),
    )


def detection_collate_fn(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def build_dataloaders(
    img_size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=0, norm="imagenet",
):
    root = Path(HORSERADISH_ROOT)
    train_ds = HorseradishWeedDataset(
        root / "train/images",
        root / "train/labels",
        get_train_transform(img_size, norm),
    )
    val_ds = HorseradishWeedDataset(
        root / "val/images", root / "val/labels", get_eval_transform(img_size, norm)
    )
    test_ds = HorseradishWeedDataset(
        root / "test/images",
        root / "test/labels",
        get_eval_transform(img_size, norm),
    )

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=detection_collate_fn,
        generator=g,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=detection_collate_fn,
    )
    return train_loader, val_loader, test_loader
