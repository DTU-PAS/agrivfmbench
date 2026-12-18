import argparse
import csv
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "splits/sugarbeets_depth"
R, C = slice(40, 296), slice(128, 384)


def main():
    p = argparse.ArgumentParser(description="Crop the Sugar Beets 2016 Kinect RGB-D frames and write the depth split in splits/sugarbeets_depth.")
    p.add_argument("chunks", nargs="+", type=Path, help="bonirob_* recording chunks, or folders that hold them")
    p.add_argument("--out", type=Path, default=Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "SugarBeetDepth",
                   help="output folder (default: $AGRIVFMBENCH_DOWNSTREAM_DIR/SugarBeetDepth)")
    a = p.parse_args()
    cams = {}
    for s in a.chunks:
        s = s.expanduser()
        for ch in [s] if s.name.startswith("bonirob_") else sorted(s.glob("bonirob_*")):
            found = sorted(ch.glob("*/camera/kinect"))
            if found:
                cams[ch.name] = found[0]
    splits = {}
    for s in ("train", "val", "test"):
        with open(SPLITS / f"{s}.csv") as f:
            splits[s] = list(csv.DictReader(f))
    missing = sorted({r["chunk"] for rows in splits.values() for r in rows} - cams.keys())
    if missing:
        raise SystemExit(f"Kinect frames not found for chunks: {', '.join(missing)}")
    for d in ("color", "depth"):
        (a.out / d).mkdir(parents=True, exist_ok=True)
    for s, rows in splits.items():
        out = []
        for r in rows:
            cam, frame = cams[r["chunk"]], r["frame"]
            date = "".join(re.search(r"bonirob_20(\d\d)-(\d\d)-(\d\d)-", r["chunk"]).groups())
            name = f"{date}_{frame}.png"
            im = np.array(Image.open(cam / f"color/color_{frame}.png").convert("RGB"))[R, C]
            dp = np.array(Image.open(cam / f"depth/depth_{frame}.png"))[R, C]
            Image.fromarray(im).save(a.out / "color" / name)
            Image.fromarray(dp.astype(np.uint16)).save(a.out / "depth" / name)
            out.append((f"color/{name}", f"depth/{name}", date))
        with open(a.out / f"{s}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["image", "depth", "date"])
            w.writerows(out)
        print(s, len(out))


if __name__ == "__main__":
    main()
