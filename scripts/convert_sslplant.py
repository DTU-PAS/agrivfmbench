import argparse
import re
from pathlib import Path

import torch

R = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description="Convert the PlantSSL teacher checkpoint to the timm ViT-B/16 layout.")
    p.add_argument("--src", type=Path, default=R / "checkpoints/sslplant/sslplant_vitb16.pth",
                   help="the authors' checkpoint (default: checkpoints/sslplant/sslplant_vitb16.pth)")
    p.add_argument("--dst", type=Path, default=R / "checkpoints/sslplant/sslplant_vitb16_timm.pth",
                   help="converted weights (default: checkpoints/sslplant/sslplant_vitb16_timm.pth)")
    a = p.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)["teacher"]
    sd = {k.removeprefix("backbone."): v for k, v in ck.items() if k.startswith("backbone.")}
    sd = {re.sub(r"blocks\.\d+\.(?=\d+)", "blocks.", k): v for k, v in sd.items()}
    new = {}
    for k, v in sd.items():
        if k == "mask_token":
            continue
        if k == "pos_embed":
            new[k] = v[:, 1:].clone()
        elif k == "cls_token":
            new[k] = (v + sd["pos_embed"][:, :1]).clone()
        elif k == "register_tokens":
            new["reg_token"] = v.clone()
        else:
            new[k] = v.clone()
    torch.save(new, a.dst)
    print("wrote", a.dst, len(new), "tensors")


if __name__ == "__main__":
    main()
