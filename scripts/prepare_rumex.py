import argparse
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

SPLITS = {"random": "random", "lundholm": "lundholm", "stengard": "stengard", "stengard_oct": "20211006_stengard"}
LABEL = {"rumex_obtusifolius": 0, "rumex_crispus": 0}


def convert(args):
    src, out, name, boxes = args
    im = Image.open(src).convert("RGB")
    w, h = im.size
    im = im.resize((w // 2, h // 2), Image.LANCZOS)
    im.save(out / "all/images" / f"{name}.jpg", quality=95)
    with open(out / "all/labels" / f"{name}.csv", "w") as f:
        for lab, x1, y1, x2, y2 in boxes:
            f.write(f"{x1 / 2:.1f},{y1 / 2:.1f},{x2 / 2:.1f},{y2 / 2:.1f},{lab}\n")
    return name


def main():
    p = argparse.ArgumentParser(description="Convert RumexWeeds to half-resolution images and one-class box labels, one folder per split protocol.")
    p.add_argument("src", type=Path, help="the RumexWeeds folder (with dataset_splits/)")
    p.add_argument("--out", type=Path, default=Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "RumexWeedsDet",
                   help="output folder (default: $AGRIVFMBENCH_DOWNSTREAM_DIR/RumexWeedsDet)")
    p.add_argument("--workers", type=int, default=8, help="worker processes (default: 8)")
    a = p.parse_args()
    src, out = a.src.expanduser(), a.out
    (out / "all/images").mkdir(parents=True, exist_ok=True)
    (out / "all/labels").mkdir(parents=True, exist_ok=True)
    jobs = []
    for ann in sorted(src.glob("*/seq*/annotations.xml")):
        for im in ET.parse(ann).getroot().iter("image"):
            boxes = [(LABEL[b.get("label")], *(float(b.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))) for b in im.iter("box")]
            jobs.append((ann.parent / "imgs" / im.get("name"), out, Path(im.get("name")).stem, boxes))
    if not jobs:
        raise SystemExit(f"no */seq*/annotations.xml found in {src}")
    with ProcessPoolExecutor(a.workers) as ex:
        done = list(ex.map(convert, jobs, chunksize=16))
    print(len(done), "images converted")
    for proto, key in SPLITS.items():
        for split in ("train", "val", "test"):
            names = [Path(l.strip()).stem for l in (src / "dataset_splits" / f"{key}_{split}.txt").read_text().split("\n") if l.strip()]
            for kind in ("images", "labels"):
                d = out / proto / "horseradish_weed_images" / split / kind
                d.mkdir(parents=True, exist_ok=True)
                for n in names:
                    ext = ".jpg" if kind == "images" else ".csv"
                    link = d / (n + ext)
                    if not link.is_symlink():
                        os.symlink(os.path.relpath(out / "all" / kind / (n + ext), d), link)
            print(proto, split, len(names))


if __name__ == "__main__":
    main()
