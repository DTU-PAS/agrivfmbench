import argparse
import importlib
import json
import math
import time
from types import SimpleNamespace

import numpy as np
import run_models as rm
import torch
import torch.nn as nn
from engine.common import AverageMeter, adjust_learning_rate
from engine.detection import CocoDetectionMetric
from rerun_with_seed import local_path

REPO = rm.REPO
DATASETS = {"cropandweed": "data.cropandweed_dataset", "usu_corn": "data.usu_corn_dataset"}
BACKBONE_KEYS = {"arch", "patch_size", "n_storage_tokens", "mask_k_bias", "img_size", "time_step", "train_adapter",
                 "adapter_dim"}
P_IDX = (4, 6, 10)


def build_seg_model(pkg, a, ckpt, device):
    seg_args = rm.task_args(pkg, "phenobench", {k: v for k, v in vars(a).items() if k in BACKBONE_KEYS})
    seg_args.freeze_backbone = False
    return rm.build_model(pkg, "phenobench", seg_args, device, checkpoint=ckpt, n_classes=2)


class Pyramid(nn.Module):

    def __init__(self, seg, neck="vitdet"):
        super().__init__()
        self.backbone = seg.backbone
        self.neck = getattr(seg, "neck", None)
        self.feature_indices = list(getattr(seg, "feature_indices", []))
        if not hasattr(self.backbone, "pyramid") and neck == "vitdet":
            from downstream.segformer_head import SimpleFeaturePyramid
            self.neck = SimpleFeaturePyramid(self.backbone.embed_dim).to(next(seg.parameters()).device)

    def channels(self):
        bb = self.backbone
        if hasattr(bb, "pyramid_channels"):
            return list(bb.pyramid_channels)[1:]
        return list(getattr(self.neck, "out_channels", [bb.embed_dim] * 4))[1:]

    def forward(self, x):
        if hasattr(self.backbone, "pyramid"):
            feats = self.backbone.pyramid(x)
        else:
            feats = self.neck(self.backbone.get_intermediate_layers(
                x, n=self.feature_indices, reshape=True, return_class_token=False, norm=True))
        return list(feats)[1:]


class YOLO26NeckHead(nn.Module):

    def __init__(self, in_channels, nc, scale="s"):
        super().__init__()
        from ultralytics.nn.modules import Conv
        from ultralytics.nn.tasks import DetectionModel
        yolo = DetectionModel(f"yolo26{scale}.yaml", ch=3, nc=nc, verbose=False)
        x, chans = torch.zeros(1, 3, 64, 64), {}
        with torch.no_grad():
            for i, m in enumerate(yolo.model[:11]):
                x = m(x)
                chans[i] = x.shape[1]
        self.proj = nn.ModuleList([Conv(c, chans[i], 1) for c, i in zip(in_channels, P_IDX)])
        self.layers = nn.ModuleList(yolo.model[11:])
        self.detect = self.layers[-1]
        self.detect.end2end = True
        self.detect.max_det = 300

    def forward(self, feats):
        y = [None] * 11
        for p, i, f in zip(self.proj, P_IDX, feats):
            y[i] = p(f)
        x = y[10]
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            if type(m).__name__ == "Concat":
                size = x[-1].shape[-2:]
                x = [t if t.shape[-2:] == size else nn.functional.interpolate(t, size=size, mode="nearest") for t in x]
            x = m(x)
            y.append(x)
        return x


class YOLO26Detector(nn.Module):
    def __init__(self, seg, nc, img_size, scale="s", neck="vitdet"):
        super().__init__()
        self.pyramid = Pyramid(seg, neck)
        self.head = YOLO26NeckHead(self.pyramid.channels(), nc, scale)
        dev = next(seg.parameters()).device
        self.head.to(dev)
        with torch.no_grad():
            hs = [f.shape[-1] for f in self.pyramid(torch.zeros(1, 3, img_size, img_size, device=dev))]
        self.head.detect.stride = torch.tensor([img_size / h for h in hs], dtype=torch.float32)
        self.head.detect.bias_init()

    def forward(self, x):
        return self.head(self.pyramid(x))


class _LossModel:

    def __init__(self, detect, hyp, device):
        self.args, self.model, self._p = hyp, [detect], torch.zeros(1, device=device)

    def parameters(self):
        yield self._p


def yolo_batch(targets, img_size, device):
    idx, cls, boxes = [], [], []
    for i, t in enumerate(targets):
        b = t["boxes"]
        if len(b):
            xywh = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
            boxes.append(xywh / img_size)
            cls.append(t["labels"].float() - 1)
            idx.append(torch.full((len(b),), i, dtype=torch.float32))
    if not boxes:
        return {"batch_idx": torch.zeros(0, device=device), "cls": torch.zeros(0, 1, device=device),
                "bboxes": torch.zeros(0, 4, device=device)}
    return {"batch_idx": torch.cat(idx).to(device), "cls": torch.cat(cls).view(-1, 1).to(device),
            "bboxes": torch.cat(boxes).to(device)}


def param_groups(model, weight_decay, backbone_lr_scale):
    g = {k: [] for k in ("bb_d", "bb_nd", "hd_d", "hd_nd")}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        key = ("bb" if name.startswith("pyramid.backbone.") else "hd") + ("_nd" if p.ndim <= 1 or name.endswith(".bias") else "_d")
        g[key].append(p)
    return [{"params": g["bb_nd"], "weight_decay": 0.0, "lr_scale": backbone_lr_scale},
            {"params": g["bb_d"], "weight_decay": weight_decay, "lr_scale": backbone_lr_scale},
            {"params": g["hd_nd"], "weight_decay": 0.0, "lr_scale": 1.0},
            {"params": g["hd_d"], "weight_decay": weight_decay, "lr_scale": 1.0}]


@torch.no_grad()
def evaluate(model, loader, device, img_size, split, class_names, max_batches=None):
    model.eval()
    metric = CocoDetectionMetric(class_names, img_size)
    for b, (images, targets) in enumerate(loader):
        if max_batches and b >= max_batches:
            break
        with torch.amp.autocast("cuda"):
            y = model(torch.stack(images).to(device, non_blocking=True))
        y = (y[0] if isinstance(y, tuple) else y).float().cpu()
        preds = [{"boxes": d[:, :4], "scores": d[:, 4], "labels": d[:, 5].long() + 1} for d in y]
        metric.add_batch(targets, preds)
    s = metric.compute()
    print(f"{split}: mAP@[.5:.95]={s['mAP_50_95']:.4f} mAP@.5={s['mAP_50']:.4f}  " +
          "  ".join(f"{k} {v:.4f}" for k, v in s["per_class_ap_50_95"].items()), flush=True)
    return s


def parse_set(items):
    out = {}
    for kv in items:
        k, v = kv.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="CropAndWeed reference run of this backbone (its args.json is the recipe)")
    p.add_argument("--package", choices=["train", "convnext", "sprout", "fomo4wheat", "mae", "timm_vit"],
                   help="only needed for runs whose args.json does not name the model")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dataset", default="cropandweed", choices=list(DATASETS))
    p.add_argument("--neck", default="vitdet", choices=["vitdet", "multilevel"], help="ViT neck (CNNs: native stages)")
    p.add_argument("--scale", default="s", choices=list("nsmlx"), help="YOLO26 scale of the neck + head")
    p.add_argument("--clip-grad", type=float, default=10.0)
    p.add_argument("--set", nargs="*", default=[], help="override recipe fields, e.g. lr=0.001 epochs=30")
    p.add_argument("--smoke", action="store_true", help="a few steps of train / eval, no checkpoint")
    p.add_argument("--no-wandb", action="store_true")
    cli = p.parse_args()
    cli.package = rm.package_of(REPO / cli.run_dir, cli.package)

    ref = json.loads((REPO / cli.run_dir / "args.json").read_text())
    ref.update(parse_set(cli.set))
    a = SimpleNamespace(**ref)
    a.seed = cli.seed
    a.checkpoint_path = local_path(a.checkpoint_path)
    out = REPO / cli.out_dir
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda"
    torch.cuda.reset_peak_memory_stats()
    (out / "args.json").write_text(json.dumps(dict(vars(a), ref_run_dir=cli.run_dir, package=cli.package, head="yolo26",
                                                   scale=cli.scale, clip_grad=cli.clip_grad,
                                                   dataset=cli.dataset, neck=cli.neck), indent=2))
    ds = importlib.import_module(DATASETS[cli.dataset])
    class_names, nc, build_dataloaders = ds.CLASS_NAMES, ds.NUM_FG_CLASSES, ds.build_dataloaders

    train_loader, val_loader, test_loader = build_dataloaders(a.img_size, a.batch_size, a.num_workers, a.seed,
                                                              norm=rm.norm(cli.package, a))
    print(f"train {len(train_loader.dataset)}  val {len(val_loader.dataset)}  test {len(test_loader.dataset)} images")

    seg = build_seg_model(cli.package, a, a.checkpoint_path, device)
    model = YOLO26Detector(seg, nc, a.img_size, cli.scale, cli.neck).to(device)
    del seg
    model.pyramid.backbone.requires_grad_(True)
    n_bb = sum(q.numel() for q in model.pyramid.backbone.parameters())
    n_all = sum(q.numel() for q in model.parameters())
    print(f"{cli.dataset}: YOLO26-{cli.scale} neck+head ({cli.neck} neck for ViTs) on {cli.package}/{a.arch} ({a.checkpoint_path}), {a.img_size}px, strides "
          f"{model.head.detect.stride.tolist()}; params: backbone {n_bb / 1e6:.1f}M, rest {(n_all - n_bb) / 1e6:.2f}M")

    from ultralytics.utils.loss import E2ELoss
    criterion = E2ELoss(_LossModel(model.head.detect, SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=a.epochs), device))
    optimizer = torch.optim.AdamW(param_groups(model, a.weight_decay, a.backbone_lr_scale), lr=a.lr)
    scaler = torch.amp.GradScaler("cuda")

    use_wandb = not (cli.no_wandb or cli.smoke)
    if use_wandb:
        import wandb
        wandb.init(project=a.wandb_project, entity=a.wandb_entity, name=str(cli.out_dir).replace("/", "_"), dir=str(out),
                   config=dict(vars(a), head="yolo26", scale=cli.scale, package=cli.package))

    best, best_epoch, best_stats, hist, stopped = -1.0, -1, {}, [], False
    t_start, t_train = time.time(), 0.0
    epochs = 1 if cli.smoke else a.epochs
    for epoch in range(epochs):
        model.train()
        meter, t0 = AverageMeter(), time.time()
        for step, (images, targets) in enumerate(train_loader):
            if cli.smoke and step >= 20:
                break
            adjust_learning_rate(optimizer, step / len(train_loader) + epoch, a)
            x = torch.stack(images).to(device, non_blocking=True)
            batch = yolo_batch(targets, a.img_size, device)
            with torch.amp.autocast("cuda"):
                preds = model(x)
            loss, items = criterion({k: {kk: (v.float() if torch.is_tensor(v) else [f.float() for f in v])
                                         for kk, v in d.items()} for k, d in preds.items()}, batch)
            loss = loss.sum() / x.shape[0]
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"loss {loss.item()} at epoch {epoch} step {step}")
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cli.clip_grad)
            scaler.step(optimizer)
            scaler.update()
            meter.update(loss.item(), x.shape[0])
            if step % 50 == 0 or step == len(train_loader) - 1:
                print(f"epoch {epoch} [{step}/{len(train_loader)}] loss={meter.avg:.4f} "
                      + " ".join(f"{k}={float(v):.3f}" for k, v in items.items())
                      + f" lr_bb={optimizer.param_groups[0]['lr']:.2e} lr_head={optimizer.param_groups[-1]['lr']:.2e}", flush=True)
        criterion.update()
        t_train += time.time() - t0
        print(f"epoch {epoch} done in {time.time() - t0:.1f}s loss={meter.avg:.4f} o2m weight={criterion.o2m:.3f}", flush=True)

        s = evaluate(model, val_loader, device, a.img_size, "val", class_names, max_batches=5 if cli.smoke else None)
        if use_wandb:
            wandb.log({"train/loss": meter.avg, "val/mAP_50_95": s["mAP_50_95"], "val/mAP_50": s["mAP_50"]}, step=epoch)
        if s["mAP_50_95"] > best:
            best, best_epoch, best_stats = s["mAP_50_95"], epoch, s
            if not cli.smoke:
                torch.save({"model": model.state_dict(), "epoch": epoch, "val_mAP_50_95": best}, out / "best.pth")
            print(f"  new best {best:.4f}", flush=True)
        hist.append(s["mAP_50_95"])
        pat = getattr(a, "early_stop_patience", 0)
        if pat > 0 and len(hist) > pat and hist[-1] - hist[-(pat + 1)] < a.early_stop_threshold:
            print(f"  early stop at epoch {epoch}", flush=True)
            stopped = True
            break

    if cli.smoke:
        print("smoke ok; peak GPU memory %.1f GB" % (torch.cuda.max_memory_allocated() / 1e9))
        return
    model.load_state_dict(torch.load(out / "best.pth", map_location=device, weights_only=False)["model"])
    test = evaluate(model, test_loader, device, a.img_size, "test", class_names)
    wall = time.time() - t_start
    print(f"done: best val {best:.4f} (epoch {best_epoch}), test mAP@[.5:.95] {test['mAP_50_95']:.4f}, {wall / 3600:.2f} h")
    if use_wandb:
        wandb.log({"test/mAP_50_95": test["mAP_50_95"], "test/mAP_50": test["mAP_50"]})
        wandb.finish()
    (out / "results.json").write_text(json.dumps(dict(
        seed=a.seed, head=f"yolo26{cli.scale}", best_epoch=best_epoch, best_val_mAP_50_95=best, best_val_stats=best_stats,
        test_stats=test, stopped_early=stopped, n_epochs_run=epoch + 1,
        efficiency=dict(n_params=n_all, n_backbone_params=n_bb, total_wall_time_hours=wall / 3600,
                        train_time_hours=t_train / 3600, peak_gpu_memory_gb=torch.cuda.max_memory_allocated() / 1e9,
                        img_size=a.img_size, batch_size=a.batch_size)), indent=2))


if __name__ == "__main__":
    main()
