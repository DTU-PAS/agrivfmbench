import argparse
import json
import os
from pathlib import Path

import domain_shift_eval as cse
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from data import phenobench_dataset

REPO = cse.REPO
SB_ROOT = Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "SugarBeetSeg"


class SugarBeetSeg(Dataset):
    def __init__(self, split, transform):
        self.rows = [line.split(",") for line in (SB_ROOT / f"{split}.csv").read_text().splitlines()[1:]]
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img, mask = self.rows[i][:2]
        image = np.array(Image.open(SB_ROOT / img).convert("RGB"))
        target = np.array(Image.open(SB_ROOT / mask)).astype(np.int64)
        t = self.transform(image=image, mask=target)
        return t["image"], torch.as_tensor(t["mask"], dtype=torch.long)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--pb-run", required=True, help="PhenoBench run directory with args.json and best.pth")
    p.add_argument("--name", required=True, help="output name, results go to results/domain_shift_sugarbeets/<name>.json")
    p.add_argument("--split", default="all", help="all, train, val or test (csv in SB_ROOT)")
    a = p.parse_args()
    pb_run = Path(a.pb_run).resolve()
    model, norm, size = cse.load(cse.rm.package_of(pb_run, a.package), "phenobench", pb_run)
    out_dir = REPO / "results/domain_shift_sugarbeets"
    out_dir.mkdir(parents=True, exist_ok=True)
    pb_val, _ = cse.loaders(size, norm)
    sb = DataLoader(SugarBeetSeg(a.split, phenobench_dataset.get_val_transform(size, norm)), batch_size=8, num_workers=4)
    res = {"label": a.name, "img_size": size, "sb_split": a.split, "n_sb": len(sb.dataset),
           "pb_to_pb": cse.score(model, pb_val), "pb_to_sb": cse.score(model, sb)}
    (out_dir / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    print(f"{a.name}: PB->PB {100 * res['pb_to_pb']['mIoU']:.2f}  PB->SB {100 * res['pb_to_sb']['mIoU']:.2f}  "
          f"(crop {100 * res['pb_to_sb']['crop']:.1f}, weed {100 * res['pb_to_sb']['weed']:.1f})", flush=True)

if __name__ == "__main__":
    main()
