import argparse
import importlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from data.normalization import mean_std

DATA = Path(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data")) / "SugarBeetDepth"
DMIN, DMAX = 0.8, 1.5
CONFIGS = REPO / "src/configs"
MODELS = sorted(p.stem for p in CONFIGS.glob("*.yaml"))


class DepthSet(Dataset):
    def __init__(self, split, train, mean, std, size):
        self.items = [l.strip().split(",") for l in open(DATA / f"{split}.csv")][1:]
        self.train, self.size = train, size
        self.mean, self.std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        im = Image.open(DATA / self.items[i][0]).convert("RGB")
        d = np.array(Image.open(DATA / self.items[i][1])).astype(np.float32) / 1000.0
        valid = (d > DMIN) & (d < DMAX)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        d, valid = torch.from_numpy(d)[None], torch.from_numpy(valid)[None]
        if self.train:
            if torch.rand(1) < 0.5:
                x, d, valid = x.flip(-1), d.flip(-1), valid.flip(-1)
            x = (x * (0.8 + 0.4 * torch.rand(1)) + 0.1 * (torch.rand(1) - 0.5)).clamp(0, 1)
        x = F.interpolate(x[None], size=(self.size, self.size), mode="bilinear", align_corners=False)[0]
        return (x - self.mean) / self.std, d, valid


def silog(pred_log, gt, valid, lam=0.5):
    g = torch.log(gt.clamp(min=1e-3))
    diff = (pred_log - g)[valid]
    return torch.sqrt((diff ** 2).mean() - lam * diff.mean() ** 2 + 1e-8) * 10.0


@torch.no_grad()
def evaluate(model, loader):
    se, ae, rel, sl, n, d105, bias, sea, na = 0.0, 0.0, 0.0, 0.0, 0, 0, 0.0, 0.0, 0
    for x, d, valid in loader:
        with torch.amp.autocast("cuda"):
            out = model(x.cuda())
        out = F.interpolate(out.float(), size=d.shape[-2:], mode="bilinear", align_corners=False)
        pred = torch.exp(out).cpu()
        for pi, gi, vi in zip(pred, d, valid):
            e = (pi[vi] - gi[vi])
            sea += ((e - e.median()) ** 2).sum().item(); na += e.numel()
        p, g = pred[valid], d[valid]
        bias += (p - g).sum().item()
        se += ((p - g) ** 2).sum().item()
        ae += (p - g).abs().sum().item()
        rel += ((p - g).abs() / g).sum().item()
        sl += ((torch.log(p) - torch.log(g)) ** 2).sum().item()
        d105 += (torch.max(p / g, g / p) < 1.05).sum().item()
        n += g.numel()
    return {"absrel": rel / n, "rmse_m": math.sqrt(se / n), "mae_m": ae / n, "rmse_log": math.sqrt(sl / n), "delta105": d105 / n,
            "bias_m": bias / n, "rmse_m_shift_aligned": math.sqrt(sea / na)}


def model_spec(name):
    """The model's package, arch, checkpoint, extra builder options, and input normalisation, from src/configs."""
    cfg = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    package, args = cfg["package"], cfg["args"]
    ckpt = args["checkpoint_path"]
    if ckpt != "pretrained":
        ckpt = str((REPO / "src" / ckpt).resolve())
    extra = {"train_adapter": args.get("train_adapter", True)} if package == "mae" else {}
    norm = importlib.import_module(f"{package}.model").norm(SimpleNamespace(**args))
    return package, args["arch"], ckpt, extra, norm


def build(name, mode, device, size, checkpoint=None):
    package, arch, ckpt, extra, _ = model_spec(name)
    ckpt, frz = str(checkpoint or ckpt), mode == "frozen"
    if mode == "peft":
        assert package == "mae", "peft mode exists for AgriMAE only"
        extra = {**extra, "adapter_only": True}
    S = size
    if package == "train":
        from downstream.dinov3_upernet import build_dinov3_upernet
        m = build_dinov3_upernet(arch, 16, 4, True, S, 1, ckpt, device, freeze_backbone=frz)
    elif package == "lejepa":
        from lejepa.heads import build_lejepa_upernet
        m = build_lejepa_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz)
    elif package == "fomo4wheat":
        from fomo4wheat.heads import build_fomo4wheat_upernet
        m = build_fomo4wheat_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz)
    elif package == "sprout":
        from sprout.heads import build_sprout_upernet
        m = build_sprout_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz, **extra)
    elif package == "mae":
        from mae.heads import build_mae_upernet
        m = build_mae_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz, **extra)
    elif package == "timm_vit":
        from timm_vit.heads import build_timm_upernet
        m = build_timm_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz)
    elif package == "convnext":
        from convnext.heads import build_convnext_upernet
        m = build_convnext_upernet(arch, ckpt, 1, S, device, freeze_backbone=frz)
    else:
        raise ValueError(package)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS, help="a model name, as for python -m run --model")
    ap.add_argument("--mode", choices=["frozen", "finetune", "peft"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=None, help="head lr (default 3e-4 frozen, 1e-4 fine-tuned)")
    ap.add_argument("--backbone-lr-scale", type=float, default=0.5)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--out", default=None)
    ap.add_argument("--checkpoint", default=None, help="backbone weights instead of the model's default, e.g. the backbone.pth of train.cpt_dietcp with --model dinov3_vitb")
    a = ap.parse_args()
    package, _, _, _, norm = model_spec(a.model)
    size = 518 if package == "fomo4wheat" else 512
    lr = a.lr or (3e-4 if a.mode == "frozen" else 1e-4)
    mean, std = mean_std(norm)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out) if a.out else REPO / f"results/depth/{a.model}/{a.mode}/s{a.seed}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    tr, va, te = (DepthSet(s, s == "train", mean, std, size) for s in ("train", "val", "test"))
    g = torch.Generator().manual_seed(a.seed)
    tl = DataLoader(tr, a.batch_size, shuffle=True, drop_last=True, num_workers=a.num_workers, generator=g)
    vl, tl_test = (DataLoader(d, 8, num_workers=a.num_workers) for d in (va, te))
    ds = [tr[i][1][tr[i][2]] for i in range(0, len(tr), 10)]
    init = float(torch.log(torch.cat(ds).mean()))
    from downstream.dpt_head import to_depth_model
    model = to_depth_model(build(a.model, a.mode, "cuda", size, a.checkpoint), init)
    groups = {"b": [], "h": []}
    for n, p in model.named_parameters():
        if p.requires_grad:
            groups["b" if n.startswith("backbone.") else "h"].append(p)
    opt = torch.optim.AdamW([{"params": groups["b"], "lr_scale": a.backbone_lr_scale},
                             {"params": groups["h"], "lr_scale": 1.0}], lr=lr, weight_decay=a.weight_decay)
    scaler = torch.amp.GradScaler()
    n_tr = sum(p.numel() for g_ in groups.values() for p in g_)
    print(f"{a.model} {a.mode} seed {a.seed}: trainable {n_tr:,}; train/val/test {len(tr)}/{len(va)}/{len(te)}", flush=True)
    steps, best, best_ep, t0 = len(tl), None, -1, time.time()
    for ep in range(a.epochs):
        model.train()
        for i, (x, d, v) in enumerate(tl):
            f = ep + i / steps
            cur = lr * f / a.warmup_epochs if f < a.warmup_epochs else a.min_lr + (lr - a.min_lr) * 0.5 * (
                1 + math.cos(math.pi * (f - a.warmup_epochs) / (a.epochs - a.warmup_epochs)))
            for gp in opt.param_groups:
                gp["lr"] = cur * gp["lr_scale"]
            x, d, v = x.cuda(), d.cuda(), v.cuda()
            with torch.amp.autocast("cuda"):
                pred = model(x)
            pred = F.interpolate(pred.float(), size=d.shape[-2:], mode="bilinear", align_corners=False)
            loss = silog(pred, d, v)
            if not torch.isfinite(loss):
                print("non-finite loss, step skipped", flush=True)
                continue
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        model.eval()
        r = evaluate(model, vl)
        if best is None or r["rmse_m"] < best["val"]["rmse_m"]:
            best, best_ep = {"val": r, "test": evaluate(model, tl_test)}, ep
        print(f"ep {ep:2d} loss {loss.item():.3f} val RMSE {1000 * r['rmse_m']:.1f} mm  (best {1000 * best['val']['rmse_m']:.1f} @ {best_ep}, "
              f"test {1000 * best['test']['rmse_m']:.1f})  {time.time() - t0:.0f}s", flush=True)
    res = {"split": "random_7_3_seed42", "model": a.model, "mode": a.mode, "seed": a.seed, "epochs": a.epochs, "best_epoch": best_ep, "lr": lr,
           "backbone_lr_scale": a.backbone_lr_scale, "trainable_params": n_tr, **best, "train_time_s": time.time() - t0}
    out.write_text(json.dumps(res, indent=1))
    print("RESULT", json.dumps(res))


if __name__ == "__main__":
    main()
