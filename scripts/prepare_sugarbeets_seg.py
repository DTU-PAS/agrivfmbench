import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

TEST = {"160428", "160504", "160512", "160518", "160527"}
VAL = {"160426", "160506", "160513"}
COLORS = {(0, 0, 0): 0, (0, 255, 0): 1, (255, 0, 0): 2}


def convert(job):
    src, dst = job
    rgb = np.array(Image.open(src).convert("RGB")).astype(np.int32)
    code = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    out = np.full(code.shape, 255, np.uint8)
    for (r, g, b), k in COLORS.items():
        out[code == (r << 16 | g << 8 | b)] = k
    Image.fromarray(out).save(dst)
    return np.bincount(out.ravel(), minlength=256)[[0, 1, 2, 255]]


def main():
    p = argparse.ArgumentParser(description="Convert the Sugar Beets 2016 crop and weed annotations to class masks for the domain-shift test.")
    p.add_argument("src", type=Path, help="the extracted annotation release (ijrr_sugarbeets_2016_annotations)")
    p.add_argument("--out", type=Path, default=Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "SugarBeetSeg",
                   help="output folder (default: $AGRIVFMBENCH_DOWNSTREAM_DIR/SugarBeetSeg)")
    p.add_argument("--workers", type=int, default=8, help="worker processes (default: 8)")
    a = p.parse_args()
    src, dst = a.src.expanduser().resolve(), a.out
    (dst / "masks").mkdir(parents=True, exist_ok=True)
    raw = dst / "raw"
    if not raw.exists():
        raw.symlink_to(src)
    rows, jobs = [], []
    for day_dir in sorted(src.glob("CKA_1*")):
        day = day_dir.name[4:]
        split = "test" if day in TEST else "val" if day in VAL else "train"
        for m in sorted((day_dir / "annotations/dlp/colorCleaned").glob("*.png")):
            img = day_dir / "images/rgb" / m.name
            if not img.exists() or img.stat().st_size == 0 or m.stat().st_size == 0:
                print("skip", m.name)
                continue
            out = dst / "masks" / f"{day}_{m.name}"
            jobs.append((m, out))
            rows.append((f"raw/{day_dir.name}/images/rgb/{m.name}", f"masks/{out.name}", day, split))
    with ProcessPoolExecutor(a.workers) as ex:
        counts = sum(ex.map(convert, jobs, chunksize=32))
    print("pixels soil/crop/weed/ignored:", counts, (counts / counts.sum()).round(4))
    for s in ("train", "val", "test", "all"):
        sel = [r for r in rows if s == "all" or r[3] == s]
        with open(dst / f"{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "mask", "day", "split"])
            w.writerows(sel)
        print(s, len(sel), sorted({r[2] for r in sel}))


if __name__ == "__main__":
    main()
