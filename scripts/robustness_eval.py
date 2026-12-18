import argparse
import contextlib
import io
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import run_models as rm
from engine.detection import CocoDetectionMetric
from engine.segmentation import DEFAULT_PHENOBENCH_ROOT, SegmentationMetric

from data.normalization import mean_std

REPO = rm.REPO
np.float_ = np.float64
import imagecorruptions.corruptions as _C
from skimage.filters import gaussian as _gaussian

_C.gaussian = lambda *a, multichannel=None, **k: _gaussian(*a, channel_axis=-1 if multichannel else None, **k)
from imagecorruptions import corrupt, get_corruption_names

CORRUPTIONS = get_corruption_names("common")
CACHED = ("glass_blur", "zoom_blur")
CACHE = Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "corruption_cache"
PB_ROOT = DEFAULT_PHENOBENCH_ROOT
OUT = REPO / "results/robustness"

TASKS = ["cropandweed", "phenobench"]


def _seed(idx, corruption, severity):
    return (idx * 131 + CORRUPTIONS.index(corruption) * 7 + severity) % (2 ** 32)


def corrupted(img, idx, corruption, severity, cache_dir=None):
    if corruption in CACHED and cache_dir is not None:
        from PIL import Image
        f = cache_dir / corruption / f"s{severity}" / f"{idx}.png"
        if f.exists():
            return np.asarray(Image.open(f))
    np.random.seed(_seed(idx, corruption, severity))
    return np.uint8(corrupt(img, corruption_name=corruption, severity=severity))


def raw_items(task, size):
    if task == "cropandweed":
        from data.cropandweed_dataset import CROPANDWEED_ROOT, CropAndWeedDataset
        with contextlib.redirect_stdout(io.StringIO()):
            ds = CropAndWeedDataset(f"{CROPANDWEED_ROOT}/images/test", f"{CROPANDWEED_ROOT}/bboxes/test", None)
        return Path(ds.images_dir), [f for f, _ in ds.samples]
    from data.phenobench_dataset import PhenoBenchDataset
    with contextlib.redirect_stdout(io.StringIO()):
        ds = PhenoBenchDataset(f"{PB_ROOT}/val/images", f"{PB_ROOT}/val/semantics", None)
    return Path(ds.images_dir), ds.filenames


def _cache_one(job):
    cache, task, size, idx, path = job
    import albumentations as A
    from PIL import Image
    img = A.Resize(height=size, width=size)(image=np.array(Image.open(path).convert("RGB")))["image"]
    cdir = cache / f"{task}_{size}"
    for c in CACHED:
        for s in range(1, 6):
            f = cdir / c / f"s{s}" / f"{idx}.png"
            if not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(corrupted(img, idx, c, s)).save(f)


def make_dataset(task, base, size, norm, corruption, severity, cache):
    import albumentations as A
    import torch
    from albumentations.pytorch import ToTensorV2
    dm = rm.dataset(task)
    mean, std = mean_std(norm)
    post = A.Compose([A.Normalize(mean=mean, std=std), ToTensorV2()])
    cdir = cache / f"{task}_{size}"
    from PIL import Image

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(base)

        def __getitem__(self, idx):
            if task == "cropandweed":
                img_file, _ = base.samples[idx]
                image = np.array(Image.open(os.path.join(base.images_dir, img_file)).convert("RGB"))
                boxes, labels = base._boxes_cache[idx]
                rs = A.Compose([A.Resize(height=size, width=size)], bbox_params=dm._bbox_params())
                t = rs(image=image, bboxes=boxes.tolist() if len(boxes) else [], labels=labels.tolist() if len(boxes) else [])
                image = t["image"]
                if t["bboxes"]:
                    boxes, labels = np.array(t["bboxes"], dtype=np.float32), np.array(t["labels"], dtype=np.int64)
                else:
                    boxes, labels = np.zeros((0, 4), np.float32), np.zeros((0,), np.int64)
                target = {"boxes": torch.as_tensor(boxes), "labels": torch.as_tensor(labels),
                          "image_id": torch.tensor([idx])}
            else:
                fn = base.filenames[idx]
                image = np.array(Image.open(os.path.join(base.images_dir, fn)).convert("RGB"))
                mask = np.array(Image.open(os.path.join(base.semantics_dir, fn))).astype(np.int64)
                mask[(mask >= 3) & (mask != dm.IGNORE_INDEX)] = 0
                t = A.Resize(height=size, width=size)(image=image, mask=mask)
                image, target = t["image"], torch.as_tensor(t["mask"], dtype=torch.long)
            if corruption is not None:
                image = corrupted(image, idx, corruption, severity, cdir)
            return post(image=image)["image"], target
    return DS()


def _collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]


def evaluate(task, model, ds, size):
    import torch
    if task == "cropandweed":
        loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=16, collate_fn=_collate)
        metric = CocoDetectionMetric(rm.dataset(task).CLASS_NAMES, size)
        for images, targets in loader:
            with torch.no_grad(), torch.amp.autocast("cuda"):
                preds = model([im.cuda(non_blocking=True) for im in images])
            metric.add_batch(targets, [{k: v.cpu() for k, v in p.items()} for p in preds])
        return 100 * metric.compute()["mAP_50_95"]
    loader = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=16)
    metric = SegmentationMetric(3)
    for images, targets in loader:
        with torch.no_grad(), torch.amp.autocast("cuda"):
            out = model(images.cuda(non_blocking=True))
        metric.add_batch(targets.numpy(), out.argmax(1).cpu().numpy())
    return 100 * float(metric.mean_iou()[0])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["cache", "eval"])
    p.add_argument("task", choices=TASKS)
    p.add_argument("--size", type=int, default=512, help="cache: input size of the cached corruptions")
    p.add_argument("--workers", type=int, default=8, help="cache: worker processes (default: 8)")
    p.add_argument("--cache-dir", type=Path, default=CACHE,
                   help="cached glass and zoom blur images (default: $AGRIVFMBENCH_DOWNSTREAM_DIR/corruption_cache)")
    p.add_argument("--out", type=Path, default=OUT, help="eval: results go to <out>/<task>/<name>.json (default: results/robustness)")
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--run-dir", help="eval: run directory with args.json and best.pth")
    p.add_argument("--name", help="eval: output name")
    a = p.parse_args()
    cmd, task = a.cmd, a.task
    if cmd == "cache":
        size = a.size
        d, files = raw_items(task, size)
        jobs = [(a.cache_dir, task, size, i, str(d / f)) for i, f in enumerate(files)]
        with Pool(a.workers) as p:
            for k, _ in enumerate(p.imap_unordered(_cache_one, jobs, chunksize=4)):
                if k % 200 == 0:
                    print(task, size, k, "/", len(jobs), flush=True)
        print("cached", task, size, len(jobs))
        return
    assert a.run_dir and a.name, "eval needs --run-dir and --name"
    key = a.name
    run = Path(a.run_dir).resolve()
    package = rm.package_of(run, a.package)
    args = rm.run_args(package, task, run)
    size, norm = args.img_size, rm.norm(package, args)
    if task == "cropandweed":
        base = rm.dataset(task).build_dataloaders(size, 8, 0, 0)[2].dataset
    else:
        base = rm.dataset(task).build_dataloaders(PB_ROOT, size, 8, 0, 0)[1].dataset
    model = rm.load_model(package, task, run, "cuda", args)
    out_f = a.out / task / f"{key}.json"
    out_f.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(out_f.read_text()) if out_f.exists() else {"run": str(run), "img_size": size}
    if "clean" not in res:
        res["clean"] = evaluate(task, model, make_dataset(task, base, size, norm, None, 0, a.cache_dir), size)
        r = json.loads((run / "results.json").read_text())
        ref = 100 * (r["best_mIoU"] if task == "phenobench" and "best_mIoU" in r else r["test_stats"]["mIoU" if task == "phenobench" else "mAP_50_95"])
        res["clean_reference"] = ref
        print(f"{task} {key}: clean {res['clean']:.2f} (results.json {ref:.2f})", flush=True)
        out_f.write_text(json.dumps(res, indent=1))
        assert abs(res["clean"] - ref) < 0.6, "clean score does not reproduce the reference run"
    for c in CORRUPTIONS:
        for s in range(1, 6):
            if str(s) in res.get(c, {}):
                continue
            v = evaluate(task, model, make_dataset(task, base, size, norm, c, s, a.cache_dir), size)
            res.setdefault(c, {})[str(s)] = v
            out_f.write_text(json.dumps(res, indent=1))
            print(f"{task} {key}: {c} s{s} {v:.2f}", flush=True)
    print("done", task, key)


if __name__ == "__main__":
    main()
