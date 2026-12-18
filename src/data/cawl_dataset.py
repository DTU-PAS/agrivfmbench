import os
from pathlib import Path

import albumentations as A
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

from data.normalization import mean_std

CROPANDWEEDANDLEAF_ROOT = os.path.join(
    os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data"),
    "CropAndWeedAndLeaf",
)

RAW_ID_TO_NAME = {
    1: "Maize",
    7: "SugarBeet",
    13: "Pea",
    14: "Zucchini",
    15: "Squash",
    18: "Potato",
    22: "Poppy",
    24: "Sunflower",
    26: "CommonBean",
    27: "BroadBean",
    29: "MapleLeafGoosefoot",
    30: "BlackBindweed",
    32: "RedrootAmaranth",
    33: "WhiteGoosefoot",
    34: "Thornapple",
    38: "CreepingThistle",
    39: "FieldSowthistle",
    66: "Redshank",
    71: "Cornflower",
    72: "CommonCorncockle",
    77: "RibwortPlantain",
    89: "CopseBindweed",
    94: "Soybean",
}
SORTED_RAW_IDS = sorted(RAW_ID_TO_NAME)
CLASS_NAMES = [RAW_ID_TO_NAME[i] for i in SORTED_RAW_IDS]
NUM_FG_CLASSES = len(CLASS_NAMES)
RAW_ID_TO_LABEL = {
    raw: i + 1 for i, raw in enumerate(SORTED_RAW_IDS)
}

MIN_MASK_AREA = 16
IMG_SIZE = 512
BATCH_SIZE = (
    4
)
NUM_WORKERS = 8


def _parse_yolo_seg_label(label_path, img_w, img_h):
    text = Path(label_path).read_text().strip()
    if not text:
        return []
    instances = []
    for line in text.splitlines():
        parts = line.split()
        raw_id = int(parts[0])
        coords = list(map(float, parts[1:]))
        xs, ys = coords[0::2], coords[1::2]
        poly = [(x * img_w, y * img_h) for x, y in zip(xs, ys)]
        instances.append((raw_id, poly))
    return instances


def _polygon_to_mask(poly, img_w, img_h):
    mask_img = Image.new("L", (img_w, img_h), 0)
    ImageDraw.Draw(mask_img).polygon(poly, outline=1, fill=1)
    return np.array(mask_img, dtype=np.uint8)


class CropAndWeedAndLeafDataset(Dataset):

    def __init__(
        self, images_dir, labels_dir, transform, min_mask_area=MIN_MASK_AREA
    ):
        self.images_dir = images_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.min_mask_area = min_mask_area

        image_extensions = {".png", ".jpg", ".jpeg"}
        all_images = sorted(
            f
            for f in os.listdir(images_dir)
            if os.path.splitext(f)[1].lower() in image_extensions
        )

        self.samples = []
        for img_file in all_images:
            stem = os.path.splitext(img_file)[0]
            label_path = os.path.join(labels_dir, stem + ".txt")
            if os.path.isfile(label_path):
                self.samples.append((img_file, label_path))
        print(
            f"[CropAndWeedAndLeaf] {len(self.samples)} images with labels found in '{images_dir}'"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_file, label_path = self.samples[idx]
        pil_image = Image.open(
            os.path.join(self.images_dir, img_file)
        ).convert("RGB")
        img_w, img_h = pil_image.size
        image = np.array(pil_image)

        instances = _parse_yolo_seg_label(label_path, img_w, img_h)
        raw_labels = [raw_id for raw_id, _ in instances]
        raw_masks = [
            _polygon_to_mask(poly, img_w, img_h) for _, poly in instances
        ]

        transformed = self.transform(image=image, masks=raw_masks)
        image = transformed["image"]
        t_masks = transformed["masks"]

        boxes, labels, final_masks = [], [], []
        for mask, raw_id in zip(t_masks, raw_labels):
            mask_np = (
                mask.numpy() if torch.is_tensor(mask) else np.asarray(mask)
            )
            ys, xs = np.nonzero(mask_np)
            if ys.size < self.min_mask_area:
                continue
            x1, x2 = float(xs.min()), float(xs.max() + 1)
            y1, y2 = float(ys.min()), float(ys.max() + 1)
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(RAW_ID_TO_LABEL[raw_id])
            final_masks.append(mask_np.astype(np.uint8))

        h, w = image.shape[-2], image.shape[-1]
        masks_tensor = (
            torch.as_tensor(np.stack(final_masks), dtype=torch.uint8)
            if final_masks
            else torch.zeros((0, h, w), dtype=torch.uint8)
        )

        target = {
            "boxes": torch.as_tensor(boxes, dtype=torch.float32)
            if boxes
            else torch.zeros((0, 4), dtype=torch.float32),
            "labels": torch.as_tensor(labels, dtype=torch.int64)
            if labels
            else torch.zeros((0,), dtype=torch.int64),
            "masks": masks_tensor,
            "image_id": torch.tensor([idx], dtype=torch.int64),
        }
        return image, target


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
        ]
    )


def get_eval_transform(img_size=IMG_SIZE, norm="imagenet"):
    mean, std = mean_std(norm)
    return A.Compose(
        [
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def detection_collate_fn(batch):
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def build_dataloaders(
    img_size=IMG_SIZE, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=0, norm="imagenet",
):
    root = Path(CROPANDWEEDANDLEAF_ROOT)
    train_ds = CropAndWeedAndLeafDataset(
        root / "train/images",
        root / "train/labels",
        get_train_transform(img_size, norm),
    )
    val_ds = CropAndWeedAndLeafDataset(
        root / "val/images", root / "val/labels", get_eval_transform(img_size, norm)
    )
    test_ds = CropAndWeedAndLeafDataset(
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
