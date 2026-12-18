import argparse
import csv
import json
import math
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from eval.backbone_loading import assert_finite, build_backbone, load_checkpoint
from train.cpt_trainer import ARCH_CKPTS

IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
N_IMAGES = 1000
TASKS = ["deepweeds", "phenobench", "weedfrance", "cropandweed", "horseradish", "usu_corn", "cropandweedandleaf",
         "sugarbeets_depth"]


def task_train_images(task):
    if task == "deepweeds":
        from eval.deepweeds_config import DEEPWEEDS_ROOT, TRAIN_CSV

        with open(TRAIN_CSV) as f:
            return [str(Path(DEEPWEEDS_ROOT) / r["Filename"]) for r in csv.DictReader(f)]
    if task == "sugarbeets_depth":
        root = Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "SugarBeetDepth"
        with open(root / "train.csv") as f:
            return [str(root / r["image"]) for r in csv.DictReader(f)]
    if task == "cropandweedandleaf":
        from data.cawl_dataset import CROPANDWEEDANDLEAF_ROOT

        d = Path(CROPANDWEEDANDLEAF_ROOT) / "train" / "images"
    elif task == "phenobench":
        from engine.segmentation import DEFAULT_PHENOBENCH_ROOT

        d = Path(DEFAULT_PHENOBENCH_ROOT) / "train" / "images"
    elif task == "cropandweed":
        from data.cropandweed_dataset import CROPANDWEED_ROOT

        d = Path(CROPANDWEED_ROOT) / "images" / "train"
    elif task == "horseradish":
        from data.horseradish_dataset import HORSERADISH_ROOT

        d = Path(HORSERADISH_ROOT) / "train" / "images"
    elif task == "usu_corn":
        from data.usu_corn_dataset import USU_CORN_ROOT

        d = Path(USU_CORN_ROOT) / "train" / "images"
    elif task == "weedfrance":
        from data.weedfrance_dataset import DATA_ROOT

        d = Path(DATA_ROOT) / "train" / "images"
    else:
        raise ValueError(f"no train-split reader for task {task!r}")
    return sorted(str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


class IndexedImages(torch.utils.data.Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB")), i


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, choices=TASKS, help="downstream task whose training images to use")
    p.add_argument("--out", required=True)
    p.add_argument("--arch", default="vit_base", choices=["vit_base"])
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.3)
    p.add_argument("--unfreeze-blocks", type=int, default=2)
    p.add_argument("--head-only-frac", type=float, default=0.05, help="fraction of epochs training only the head")
    p.add_argument("--pool", choices=["cls", "mean"], default="cls")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.seed)
    random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = task_train_images(a.task)
    random.Random(a.seed).shuffle(paths)
    paths = sorted(paths[:N_IMAGES])
    print(f"[diet-cp] {a.task}: {len(paths)} training images", flush=True)

    tf = transforms.Compose([
        transforms.RandomResizedCrop(a.img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.2)], p=0.3),
        transforms.RandomGrayscale(p=0.2),
        transforms.RandomApply([transforms.GaussianBlur((3, 3), sigma=(1.0, 2.0))], p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    ds = IndexedImages(paths, tf)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=a.batch_size, shuffle=True, drop_last=True,
        num_workers=a.num_workers, pin_memory=True, persistent_workers=True,
    )

    dev = "cuda"
    backbone = build_backbone(a.arch, 16, 4, True, a.img_size, dev)
    load_checkpoint(backbone, str(ARCH_CKPTS[a.arch]))
    backbone.requires_grad_(False)
    blocks = list(backbone.blocks)[-a.unfreeze_blocks:] if a.unfreeze_blocks else []
    tuned = [q for b in blocks for q in b.parameters()]
    head = nn.Linear(backbone.embed_dim, len(paths)).to(dev)

    steps_per_epoch = len(loader)
    total = a.epochs * steps_per_epoch
    head_only_steps = int(a.head_only_frac * total)
    warmup = int(0.1 * total)
    opt = torch.optim.AdamW(
        [{"params": list(head.parameters())}, {"params": tuned}], lr=a.lr, weight_decay=a.weight_decay
    )
    lr_at = lambda s: a.lr * (s / max(1, warmup) if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, total - warmup))))
    print(f"[diet-cp] {total} steps ({steps_per_epoch}/epoch), head-only for {head_only_steps}; "
          f"tuning last {a.unfreeze_blocks} blocks = {sum(q.numel() for q in tuned):,} params", flush=True)

    step = 0
    backbone.train()
    for epoch in range(a.epochs):
        tot, n = 0.0, 0
        for batch in loader:
            x, idx = batch[0].to(dev, non_blocking=True), batch[1].to(dev, non_blocking=True)
            train_backbone = step >= head_only_steps
            for q in tuned:
                q.requires_grad_(train_backbone)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                feats = backbone.forward_features(x)
                z = feats["x_norm_clstoken"] if a.pool == "cls" else feats["x_norm_patchtokens"].mean(1)
                loss = F.cross_entropy(head(z.float()), idx, label_smoothing=a.label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n, step = tot + loss.item(), n + 1, step + 1
        if epoch % 10 == 0 or epoch == a.epochs - 1:
            print(f"[diet-cp] epoch {epoch + 1}/{a.epochs} loss {tot / n:.4f} lr {lr_at(step):.2e}", flush=True)

    backbone.eval()
    assert_finite(backbone, "diet-cp backbone")
    torch.save(backbone.state_dict(), out / "backbone.pth")
    (out / "args.json").write_text(json.dumps({**vars(a), "n_images_used": len(paths)}, indent=2))
    print(f"[diet-cp] saved {out / 'backbone.pth'}", flush=True)


if __name__ == "__main__":
    main()
