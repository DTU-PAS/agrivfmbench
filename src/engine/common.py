import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

TASK_KIND = {
    "deepweeds": "cls",
    "phenobench": "seg",
    "weedfrance": "seg",
    "cropandweed": "det",
    "horseradish": "det",
    "usu_corn": "det",
    "cawl": "inst",
}


def str2bool(s):
    return s.lower() == "true"


class AverageMeter:
    def __init__(self):
        self.sum, self.count = 0.0, 0

    def update(self, val, n=1):
        self.sum += val * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(1, self.count)


def add_training_args(p, *, img_size, batch_size, epochs, warmup_epochs, lr, backbone_lr_scale, weight_decay,
                      early_stop_patience, metric, train_fraction=True, img_size_help=None):
    p.add_argument("--output-dir", required=True)
    p.add_argument("--img-size", type=int, default=img_size, help=img_size_help)
    p.add_argument("--batch-size", type=int, default=batch_size)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--freeze-backbone", action="store_true",
                   help="freeze the entire backbone; only the task head is trainable (frozen-backbone linear-probe)")
    p.add_argument("--epochs", type=int, default=epochs)
    p.add_argument("--warmup-epochs", type=int, default=warmup_epochs)
    p.add_argument("--lr", type=float, default=lr, help="head LR; backbone LR = lr * backbone-lr-scale")
    p.add_argument("--backbone-lr-scale", type=float, default=backbone_lr_scale, help="backbone LR relative to head LR")
    p.add_argument("--min-lr", type=float, default=1e-6)
    p.add_argument("--weight-decay", type=float, default=weight_decay)
    p.add_argument("--clip-grad", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    if train_fraction:
        p.add_argument("--train-fraction", type=float, default=1.0,
                       help="label efficiency: train on this fraction of the training images, drawn with --seed; 1.0 = all")
    p.add_argument("--eval-every", type=int, default=1)
    p.add_argument("--early-stop-patience", type=int, default=early_stop_patience,
                   help=f"stop if val {metric} hasn't improved by early-stop-threshold in this many evals (0 disables)")
    p.add_argument("--early-stop-threshold", type=float, default=0.002)
    p.add_argument("--wandb-project", default="AgriVFMBench")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-run-name", default=None)
    p.add_argument("--no-wandb", action="store_true")


def adjust_learning_rate(optimizer, epoch_frac, args):
    if epoch_frac < args.warmup_epochs:
        lr = args.lr * epoch_frac / args.warmup_epochs
    else:
        progress = (epoch_frac - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
        lr = args.min_lr + (args.lr - args.min_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))
    for group in optimizer.param_groups:
        group["lr"] = lr * group.get("lr_scale", 1.0)
    return lr


def build_param_groups(model, weight_decay, backbone_lr_scale, prefix="backbone.", head_lr_names=None):
    groups = {"backbone_decay": [], "backbone_no_decay": [], "head_decay": [], "head_no_decay": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_backbone = name.startswith(prefix) and not (head_lr_names and head_lr_names in name)
        is_no_decay = param.ndim <= 1 or name.endswith(".bias")
        key = ("backbone" if is_backbone else "head") + ("_no_decay" if is_no_decay else "_decay")
        groups[key].append(param)
    return [
        {"params": groups["backbone_no_decay"], "weight_decay": 0.0, "lr_scale": backbone_lr_scale},
        {"params": groups["backbone_decay"], "weight_decay": weight_decay, "lr_scale": backbone_lr_scale},
        {"params": groups["head_no_decay"], "weight_decay": 0.0, "lr_scale": 1.0},
        {"params": groups["head_decay"], "weight_decay": weight_decay, "lr_scale": 1.0},
    ]


def optimizer_step(model, optimizer, scaler, loss, clip_grad):
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
    scaler.step(optimizer)
    scaler.update()


def check_finite(loss_value, epoch, step, detail=None):
    if not math.isfinite(loss_value):
        raise RuntimeError(f"Loss is {loss_value} at epoch {epoch} step {step}" + (f": {detail}" if detail else ""))


def lrs(optimizer):
    return {"backbone_lr": optimizer.param_groups[0]["lr"], "head_lr": optimizer.param_groups[-1]["lr"]}


def describe(model, args, family):
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    if hasattr(family, "describe"):
        mode = family.describe(args, model, n_trainable)
    else:
        mode = "frozen-backbone linear-probe" if args.freeze_backbone else "full fine-tune"
    print(f"trainable params: {n_trainable:,} / {n_total:,} ({mode})")
    return n_trainable, n_total


def _fmt(stats):
    return " ".join(f"{k}={v:.2e}" if k.endswith("_lr") else f"{k}={v:.4f}"
                    for k, v in stats.items() if isinstance(v, float))


class Run:
    def __init__(self, args):
        self.args = args
        self.wall_start = time.time()
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.out_dir = Path(args.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
        self.wandb = None
        if not args.no_wandb:
            import wandb

            wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_run_name,
                       dir=str(self.out_dir), config=vars(args))
            self.wandb = wandb
        self.total_train_time = self.total_eval_time = 0.0
        self.n_images_trained = 0

    def log(self, data, step=None):
        if self.wandb is None:
            return
        if step is None:
            self.wandb.log(data)
        else:
            self.wandb.log(data, step=step)

    def fit(self, model, train_loader, val_loader, train_epoch, evaluate, metric, label, val_log):
        args = self.args
        best_score, best_stats, best_epoch, time_to_best = -1.0, {}, -1, None
        history, stopped_early = [], False
        for epoch in range(args.epochs):
            t0 = time.time()
            train_stats = train_epoch(epoch)
            dt = time.time() - t0
            self.total_train_time += dt
            self.n_images_trained += len(train_loader.dataset)
            print(f"epoch {epoch} done in {dt:.1f}s -- train {_fmt(train_stats)}")
            log = {f"train/{k}": v for k, v in train_stats.items()}
            if (epoch + 1) % args.eval_every == 0 or epoch == args.epochs - 1:
                t_eval = time.time()
                val_stats = evaluate(val_loader, "val")
                self.total_eval_time += time.time() - t_eval
                log.update({f"val/{k}": v for k, v in val_log(val_stats).items()})
                score = metric(val_stats)
                if score > best_score:
                    best_score, best_stats, best_epoch = score, val_stats, epoch
                    time_to_best = time.time() - self.wall_start
                    torch.save({"model": model.state_dict(), "epoch": epoch, f"val_{label.key}": best_score},
                               self.out_dir / "best.pth")
                    print(f"  new best {label.text}={best_score:.4f} -- saved {self.out_dir / 'best.pth'}")
                history.append((epoch, score))
                if args.early_stop_patience > 0 and len(history) > args.early_stop_patience:
                    past_epoch, past = history[-(args.early_stop_patience + 1)]
                    if score - past < args.early_stop_threshold:
                        print(f"  early stop: val {label.text} hasn't improved by {args.early_stop_threshold} in the last "
                              f"{args.early_stop_patience} evals (epoch {past_epoch}: {past:.4f} -> epoch {epoch}: {score:.4f})")
                        stopped_early = True
            self.log(log, step=epoch)
            if stopped_early:
                break
        torch.save({"model": model.state_dict(), "epoch": epoch}, self.out_dir / "last.pth")
        self.fit_state = dict(best_epoch=best_epoch, stopped_early=stopped_early, final_epoch=epoch,
                              n_epochs_run=epoch + 1, time_to_best=time_to_best)
        return best_score, best_stats

    def load_best(self, model):
        ckpt = torch.load(self.out_dir / "best.pth", map_location=self.device, weights_only=False)
        model.load_state_dict(ckpt["model"])

    def finish(self, results, n_trainable, n_total, summary):
        args, s = self.args, self.fit_state
        total_wall_time = time.time() - self.wall_start
        peak_mem_gb = torch.cuda.max_memory_allocated(self.device) / 1e9 if self.device == "cuda" else None
        images_per_sec = self.n_images_trained / self.total_train_time if self.total_train_time > 0 else None
        optimizer_state_gb = 2 * n_trainable * 4 / 1e9
        best_ckpt = self.out_dir / "best.pth"
        checkpoint_size_gb = best_ckpt.stat().st_size / 1e9 if best_ckpt.exists() else None
        t_best = s["time_to_best"]
        print(f"done ({'early stopped' if s['stopped_early'] else 'ran to completion'} at epoch {s['final_epoch']}). {summary}")
        if peak_mem_gb:
            print(f"wall time: {total_wall_time / 3600:.3f}h  (train: {self.total_train_time / 3600:.3f}h, "
                  f"eval: {self.total_eval_time / 3600:.3f}h)  peak GPU mem: {peak_mem_gb:.2f}GB")
        else:
            print(f"wall time: {total_wall_time / 3600:.3f}h")
        if images_per_sec:
            print(f"throughput: {images_per_sec:.2f} img/s  time-to-best: {t_best / 3600:.3f}h  "
                  f"optimizer state: {optimizer_state_gb:.2f}GB  checkpoint: {checkpoint_size_gb:.2f}GB")
        out = {"seed": args.seed, "best_epoch": s["best_epoch"], **results,
               "stopped_early": s["stopped_early"], "final_epoch": s["final_epoch"], "n_epochs_run": s["n_epochs_run"],
               "efficiency": {
                   "n_trainable_params": n_trainable,
                   "n_total_params": n_total,
                   "trainable_fraction": n_trainable / n_total,
                   "total_wall_time_sec": total_wall_time,
                   "total_wall_time_hours": total_wall_time / 3600,
                   "total_train_time_sec": self.total_train_time,
                   "total_eval_time_sec": self.total_eval_time,
                   "time_to_best_sec": t_best,
                   "time_to_best_hours": t_best / 3600 if t_best is not None else None,
                   "gpu_hours": total_wall_time / 3600,
                   "avg_epoch_time_sec": self.total_train_time / max(1, s["n_epochs_run"]),
                   "images_per_sec": images_per_sec,
                   "n_images_trained": self.n_images_trained,
                   "peak_gpu_memory_gb": peak_mem_gb,
                   "optimizer_state_gb": optimizer_state_gb,
                   "checkpoint_size_gb": checkpoint_size_gb,
                   "batch_size": args.batch_size,
                   "img_size": args.img_size,
                   "device_name": torch.cuda.get_device_name(self.device) if self.device == "cuda" else "cpu",
               }}
        (self.out_dir / "results.json").write_text(json.dumps(out, indent=2))
        if self.wandb is not None:
            self.wandb.finish()


class Label:
    def __init__(self, key, text):
        self.key, self.text = key, text
