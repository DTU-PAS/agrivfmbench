import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "results/knn_eval"
TASKS = ["deepweeds", "cropandweed", "cropandweedandleaf", "usu_corn"]
CK = REPO / "checkpoints"

MODELS = {
    "dinov3_vits": ("dinov3", "vit_small", CK / "dinov3_vits16_pretrain_lvd1689m-08c60483.pth", {}, None),
    "sprout_vits": ("sprout", "vit_small", CK / "sprout/weight/SPROUT_small.ckpt", {"time_step": 50}, None),
    "dinov3_vitb": ("dinov3", "vit_base", CK / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", {}, None),
    "lejepa_vitb": ("lejepa", "vit_base", CK / "lejepa/model.safetensors", {}, None),
    "fomo4wheat_vitb": ("fomo4wheat", "vit_base", CK / "fomo4wheat/weight/FoMo4Wheat_base.pth", {}, None),
    "sprout_vitb": ("sprout", "vit_base", CK / "sprout/weight/SPROUT_base.ckpt", {"time_step": 50}, None),
    "agrimae_vitb": ("mae", "vit_base", CK / "agrimae_vitb.pth",
                     {"train_adapter": True, "adapter_dim": 512}, None),
    "sup_vitb": ("timm_vit", "vit_base_sup_in21k", "pretrained", {}, "half"),
    "siglip2_vitb": ("timm_vit", "siglip2_vit_base", "pretrained", {}, "half"),
    "sam_vitb": ("timm_vit", "sam_vit_base", "pretrained", {}, None),
    "leafvision_vitb": ("timm_vit", "leafvision_vit_base", "pretrained", {}, "leafvision"),
    "sslplant_vitb": ("timm_vit", "sslplant_vit_base", "pretrained", {}, "sslplant"),
    "mae_vitb": ("mae", "vit_base", CK / "mae_visualize_vit_base.pth",
                 {"train_adapter": False}, None),
    "dinov3_convnextb": ("convnext", "convnext_base_dinov3", "pretrained", {}, None),
}


def _square_crop(img, x1, y1, x2, y2, size=224):
    from PIL import Image
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) / 2
    box = tuple(round(v) for v in (cx - half, cy - half, cx + half, cy + half))
    return img.crop(box).resize((size, size), Image.BICUBIC)


def make_crops(task):
    from PIL import Image
    root = OUT_ROOT / "crops" / task
    for split in ("train", "val", "test"):
        if (root / f"{split}.csv").exists():
            continue
        (root / split).mkdir(parents=True, exist_ok=True)
        rows = []
        if task == "cropandweed":
            from data.cropandweed_dataset import CROPANDWEED_ROOT, LABEL_OFFSET, CropAndWeedDataset
            ds = CropAndWeedDataset(f"{CROPANDWEED_ROOT}/images/{split}", f"{CROPANDWEED_ROOT}/bboxes/{split}", None)
            for (img_file, _), (boxes, labels) in zip(ds.samples, ds._boxes_cache):
                if not len(boxes):
                    continue
                img = Image.open(f"{ds.images_dir}/{img_file}").convert("RGB")
                for j, (b, l) in enumerate(zip(boxes, labels)):
                    name = f"{split}/{os.path.splitext(img_file)[0]}_{j}.jpg"
                    _square_crop(img, *b).save(root / name, quality=95)
                    rows.append((name, int(l) - LABEL_OFFSET))
        elif task == "usu_corn":
            from data.usu_corn_dataset import LABEL_OFFSET as UO
            from data.usu_corn_dataset import USU_CORN_ROOT, UsuCornWeedDataset
            ds = UsuCornWeedDataset(f"{USU_CORN_ROOT}/{split}/images", f"{USU_CORN_ROOT}/{split}/labels", None)
            for img_file, csv_path in ds.samples:
                boxes, labels = ds._load_boxes(csv_path)
                if not len(boxes):
                    continue
                img = Image.open(f"{ds.images_dir}/{img_file}").convert("RGB")
                for j, (b, l) in enumerate(zip(boxes, labels)):
                    name = f"{split}/{os.path.splitext(img_file)[0]}_{j}.jpg"
                    _square_crop(img, *b).save(root / name, quality=95)
                    rows.append((name, int(l) - UO))
        else:
            from data.cawl_dataset import (
                CROPANDWEEDANDLEAF_ROOT,
                MIN_MASK_AREA,
                RAW_ID_TO_LABEL,
                _parse_yolo_seg_label,
                _polygon_to_mask,
            )
            img_dir, lab_dir = f"{CROPANDWEEDANDLEAF_ROOT}/{split}/images", f"{CROPANDWEEDANDLEAF_ROOT}/{split}/labels"
            for img_file in sorted(os.listdir(img_dir)):
                stem = os.path.splitext(img_file)[0]
                if not os.path.isfile(f"{lab_dir}/{stem}.txt"):
                    continue
                img = Image.open(f"{img_dir}/{img_file}").convert("RGB")
                for j, (raw, poly) in enumerate(_parse_yolo_seg_label(f"{lab_dir}/{stem}.txt", *img.size)):
                    if _polygon_to_mask(poly, *img.size).sum() < MIN_MASK_AREA:
                        continue
                    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
                    name = f"{split}/{stem}_{j}.jpg"
                    _square_crop(img, min(xs), min(ys), max(xs), max(ys)).save(root / name, quality=95)
                    rows.append((name, RAW_ID_TO_LABEL[raw] - 1))
        with open(root / f"{split}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["Filename", "Label"])
            w.writerows(rows)
        print(f"[crops] {task} {split}: {len(rows)} objects", flush=True)


def task_setup(task):
    if task == "deepweeds":
        from eval import deepweeds_config as C
        return C.DEEPWEEDS_ROOT, {s: f"{C.DEEPWEEDS_ROOT}/lp_labels/{s}_subset0.csv" for s in ("train", "val", "test")}, \
            C.CLASS_NAMES
    if task == "cropandweed":
        from data.cropandweed_dataset import CLASS_NAMES
    elif task == "usu_corn":
        from data.usu_corn_dataset import CLASS_NAMES
    else:
        from data.cawl_dataset import CLASS_NAMES
    root = OUT_ROOT / "crops" / task
    return str(root), {s: str(root / f"{s}.csv") for s in ("train", "val", "test")}, CLASS_NAMES


def build_backbone(package, arch, ckpt, extra, num_classes, device):
    ckpt = str(ckpt)
    if package == "dinov3":
        from downstream.dinov3_classifier import build_dinov3_classifier
        m = build_dinov3_classifier(arch, 16, 4, True, 224, num_classes, ckpt, device, freeze_backbone=True)
    elif package == "lejepa":
        from lejepa.heads import build_lejepa_classifier
        m = build_lejepa_classifier(arch, ckpt, num_classes, device, freeze_backbone=True)
    elif package == "fomo4wheat":
        from fomo4wheat.heads import build_fomo4wheat_classifier
        m = build_fomo4wheat_classifier(arch, ckpt, num_classes, device, freeze_backbone=True)
    elif package == "sprout":
        from sprout.heads import build_sprout_classifier
        m = build_sprout_classifier(arch, ckpt, num_classes, device, freeze_backbone=True, **extra)
    elif package == "mae":
        from mae.heads import build_mae_classifier
        m = build_mae_classifier(arch, ckpt, num_classes, 224, device, freeze_backbone=True, **extra)
    elif package == "timm_vit":
        from timm_vit.heads import build_timm_classifier
        m = build_timm_classifier(arch, ckpt, num_classes, device, freeze_backbone=True, img_size=224)
    elif package == "convnext":
        from convnext.heads import build_convnext_classifier
        m = build_convnext_classifier(arch, ckpt, num_classes, device, freeze_backbone=True, img_size=224)
    else:
        raise ValueError(package)
    return m.backbone.eval()


def run_one(name, task):
    package, arch, ckpt, extra, norm = MODELS[name]
    from torch.utils.data import DataLoader

    from eval import deepweeds_config as C
    from eval.knn import CsvImageDataset, evaluate_checkpoint, make_transform

    device = "cuda"
    tf = make_transform(C.IMG_SIZE, norm)
    img_root, csvs, class_names = task_setup(task)
    loader = lambda split: DataLoader(CsvImageDataset(img_root, csvs[split], tf),
                                      batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS, shuffle=False)
    backbone = build_backbone(package, arch, ckpt, extra, len(class_names), device)
    out = {"model": name, "task": task, "package": package, "arch": arch, "checkpoint": str(ckpt),
           "norm": norm or "imagenet", "img_size": C.IMG_SIZE, "temperature": C.TEMPERATURE, "reference": "train",
           "class_names": class_names}
    for split in ("val", "test"):
        res = evaluate_checkpoint(backbone, loader("train"), loader(split), device,
                                  C.KS, len(class_names), class_names, temperature=C.TEMPERATURE, verbose=False)
        out[split] = {str(k): v for k, v in res.items()}
        print(f"{name} {split}: " + "  ".join(f"k={k} top1 {v['overall']:.4f} macro {v['macro']:.4f}"
                                              for k, v in res.items()), flush=True)
    (OUT_ROOT / task).mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / task / f"{name}.json").write_text(json.dumps(out, indent=1))


def write_summary(task):
    out_dir = OUT_ROOT / task
    rows = []
    for f in sorted(out_dir.glob("*.json")):
        r = json.loads(f.read_text())
        row = {"model": r["model"]}
        for split in ("val", "test"):
            for k, v in r[split].items():
                row[f"{split}_top1@{k}"] = round(100 * v["overall"], 2)
                row[f"{split}_macro@{k}"] = round(100 * v["macro"], 2)
        rows.append(row)
    if rows:
        with open(out_dir / "summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, default="deepweeds")
    ap.add_argument("--model", choices=list(MODELS))
    ap.add_argument("--all", action="store_true", help="every model without a result yet (missing checkpoints skipped)")
    a = ap.parse_args()
    if a.task != "deepweeds":
        make_crops(a.task)
    if a.model:
        run_one(a.model, a.task)
    elif a.all:
        for name, (_, _, ckpt, _, _) in MODELS.items():
            if (OUT_ROOT / a.task / f"{name}.json").exists():
                continue
            if ckpt != "pretrained" and not Path(ckpt).exists():
                print(f"SKIP {name}: no checkpoint {ckpt}", flush=True)
                continue
            r = subprocess.run([sys.executable, "-m", "eval.knn_eval", "--task", a.task, "--model", name], cwd=REPO / "src")
            print(f"{'OK' if r.returncode == 0 else 'FAILED'} {name}", flush=True)
    write_summary(a.task)


if __name__ == "__main__":
    main()
