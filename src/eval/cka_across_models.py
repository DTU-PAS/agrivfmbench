import argparse
import csv
import subprocess
import sys
from pathlib import Path

import torch

from eval.cka_blocks import cka
from eval.knn_eval import MODELS, TASKS, build_backbone, make_crops, task_setup

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "results/cka_across_models"
DEFAULT_MODELS = ["dinov3_vitb", "dinov3_convnextb", "siglip2_vitb", "sam_vitb", "sup_vitb", "lejepa_vitb", "mae_vitb",
                  "fomo4wheat_vitb", "sprout_vitb", "leafvision_vitb", "sslplant_vitb", "agrimae_vitb"]
FEATURES = ["cls", "patch_mean"]


@torch.no_grad()
def extract_one(name, task, n):
    package, arch, ckpt, extra, norm = MODELS[name]
    from torch.utils.data import DataLoader, Subset

    from eval import deepweeds_config as C
    from eval.knn import CsvImageDataset, make_transform

    img_root, csvs, class_names = task_setup(task)
    ds = CsvImageDataset(img_root, csvs["test"], make_transform(C.IMG_SIZE, norm))
    ds = Subset(ds, range(min(n, len(ds))))
    loader = DataLoader(ds, batch_size=C.BATCH_SIZE, num_workers=C.NUM_WORKERS, shuffle=False)
    backbone = build_backbone(package, arch, ckpt, extra, len(class_names), "cuda")
    feats = {f: [] for f in FEATURES}
    for images, _ in loader:
        patches, cls = backbone.get_intermediate_layers(
            images.cuda(), n=1, reshape=False, return_class_token=True, norm=True)[0]
        feats["cls"].append(cls.float().cpu())
        feats["patch_mean"].append(patches.float().mean(1).cpu())
    out = {f: torch.cat(v) for f, v in feats.items()}
    path = OUT_ROOT / task / "feats" / f"{name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    print(f"{name}: {tuple(out['cls'].shape)} cls, {tuple(out['patch_mean'].shape)} patch_mean", flush=True)


def write_matrices(task, models):
    feats = {m: torch.load(OUT_ROOT / task / "feats" / f"{m}.pt") for m in models}
    n = {len(f["cls"]) for f in feats.values()}
    assert len(n) == 1, f"models were extracted on different image counts: {n}"
    for f in FEATURES:
        for std in (False, True):
            path = OUT_ROOT / task / f"cka_{f}{'_std' if std else ''}.csv"
            with open(path, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["model"] + models)
                for a in models:
                    w.writerow([a] + [f"{cka(feats[a][f], feats[b][f], standardise=std):.3f}" for b in models])
    print(f"wrote {OUT_ROOT / task}/cka_*.csv ({len(models)} models, {n.pop()} images)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=TASKS, default="deepweeds")
    p.add_argument("--models", nargs="+", default=DEFAULT_MODELS, choices=list(MODELS))
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--extract-only", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.extract_only:
        extract_one(a.models[0], a.task, a.n)
        return
    if a.task != "deepweeds":
        make_crops(a.task)
    for m in a.models:
        if (OUT_ROOT / a.task / "feats" / f"{m}.pt").exists():
            continue
        r = subprocess.run([sys.executable, "-m", "eval.cka_across_models", "--task", a.task, "--models", m,
                            "--n", str(a.n), "--extract-only"], cwd=REPO / "src")
        if r.returncode != 0:
            sys.exit(f"FAILED {m}")
    write_matrices(a.task, a.models)


if __name__ == "__main__":
    main()
