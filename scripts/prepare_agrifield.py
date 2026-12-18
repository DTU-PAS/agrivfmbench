import argparse
import os
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

REPO = Path(__file__).resolve().parents[1]
DATASET = "dtu-pcas/AgriField-40K"


def main():
    p = argparse.ArgumentParser(description="Write the AgriField-40K images (train and validation) to one folder for continual pretraining.")
    p.add_argument("--src", type=Path, help=f"folder with the dataset's parquet files (default: download {DATASET} from Hugging Face)")
    p.add_argument("--out", type=Path, default=Path(os.environ.get("AGRIVFMBENCH_DATA_DIR", REPO / "data")) / "AgriField40K/full",
                   help="output folder (default: $AGRIVFMBENCH_DATA_DIR/AgriField40K/full)")
    a = p.parse_args()
    src = a.src or Path(snapshot_download(DATASET, repo_type="dataset", allow_patterns="data/*.parquet")) / "data"
    files = sorted(src.expanduser().glob("*.parquet"))
    if not files:
        raise SystemExit(f"no parquet files in {src}")
    a.out.mkdir(parents=True, exist_ok=True)
    seen = set()
    for f in files:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            images = pf.read_row_group(g, columns=["image"]).column("image").combine_chunks()
            for name, data in zip(images.field("path").to_pylist(), images.field("bytes").to_pylist()):
                if name in seen:
                    raise SystemExit(f"duplicate image name {name} in {f.name}")
                seen.add(name)
                (a.out / name).write_bytes(data)
        print(f.name, len(seen), flush=True)
    print(len(seen), "images written to", a.out)


if __name__ == "__main__":
    main()
