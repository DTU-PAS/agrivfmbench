import numpy as np
import torch
import torch.nn as nn
from engine.common import (
    AverageMeter,
    Label,
    Run,
    add_training_args,
    adjust_learning_rate,
    build_param_groups,
    check_finite,
    describe,
    lrs,
    optimizer_step,
)

from data import deepweeds_dataset as dataset

LABEL = Label("macro_f1", "macro_f1")


class ClassificationMetric:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion = np.zeros((num_classes, num_classes))

    def add_batch(self, gt, pred):
        label = self.num_classes * gt.astype(int) + pred.astype(int)
        self.confusion += np.bincount(label, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)

    def accuracy(self):
        return np.diag(self.confusion).sum() / (self.confusion.sum() + 1e-15)

    def per_class(self):
        tp = np.diag(self.confusion)
        precision = tp / (self.confusion.sum(0) + 1e-15)
        recall = tp / (self.confusion.sum(1) + 1e-15)
        f1 = 2 * precision * recall / (precision + recall + 1e-15)
        return precision, recall, f1

    def macro_f1(self):
        _, _, f1 = self.per_class()
        return np.nanmean(f1), f1


def add_args(p, task, **defaults):
    add_training_args(p, metric="macro-F1", **defaults)
    p.add_argument("--dropout", type=float, default=0.0)


def train_one_epoch(model, criterion, loader, optimizer, scaler, device, epoch, args):
    model.train()
    loss_meter = AverageMeter()
    metric = ClassificationMetric(dataset.NUM_CLASSES)
    for step, (images, targets) in enumerate(loader):
        adjust_learning_rate(optimizer, step / len(loader) + epoch, args)
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        loss_value = loss.item()
        check_finite(loss_value, epoch, step)
        optimizer_step(model, optimizer, scaler, loss, args.clip_grad)
        loss_meter.update(loss_value, n=images.size(0))
        metric.add_batch(targets.detach().cpu().numpy(), outputs.argmax(dim=1).detach().cpu().numpy())
        if step % 20 == 0 or step == len(loader) - 1:
            lr = lrs(optimizer)
            print(f"epoch {epoch} [{step}/{len(loader)}] loss={loss_meter.avg:.4f} acc={metric.accuracy():.4f} "
                  f"backbone_lr={lr['backbone_lr']:.2e} head_lr={lr['head_lr']:.2e}")
    return {"loss": loss_meter.avg, "accuracy": metric.accuracy(), "macro_f1": metric.macro_f1()[0], **lrs(optimizer)}


@torch.no_grad()
def evaluate(model, criterion, loader, device, split_name="val"):
    model.eval()
    loss_meter = AverageMeter()
    metric = ClassificationMetric(dataset.NUM_CLASSES)
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        loss_meter.update(loss.item(), n=images.size(0))
        metric.add_batch(targets.cpu().numpy(), outputs.argmax(dim=1).cpu().numpy())
    acc = metric.accuracy()
    macro_f1, per_class_f1 = metric.macro_f1()
    precision, recall, _ = metric.per_class()
    print(f"{split_name}: loss={loss_meter.avg:.4f} acc={acc:.4f} macro_f1={macro_f1:.4f}")
    names = dataset.CLASS_NAMES
    for name, f1, p, r in zip(names, per_class_f1, precision, recall):
        print(f"  {name:16s} F1={f1:.4f} precision={p:.4f} recall={r:.4f}")
    return {
        "loss": loss_meter.avg,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": dict(zip(names, per_class_f1.tolist())),
        "per_class_precision": dict(zip(names, precision.tolist())),
        "per_class_recall": dict(zip(names, recall.tolist())),
    }


def _flat(stats):
    return {k: v for k, v in stats.items() if not k.startswith("per_class")}


def main(parser, family, task="deepweeds"):
    args = parser.parse_args()
    family.check(args, task)
    run = Run(args)
    device = run.device
    train_loader, val_loader, test_loader = dataset.build_dataloaders(
        args.img_size, args.batch_size, args.num_workers, train_fraction=args.train_fraction,
        subset_seed=args.seed, norm=family.norm(args))
    print(f"train: {len(train_loader.dataset)} images, val: {len(val_loader.dataset)} images, "
          f"test: {len(test_loader.dataset)} images")
    class_weights = dataset.compute_class_weights(train_loader.dataset.class_counts())
    print(f"class weights (sqrt-dampened inverse frequency): "
          f"{dict(zip(dataset.CLASS_NAMES, [round(w, 3) for w in class_weights]))}")
    model = family.build(args, task, dataset.NUM_CLASSES, device)
    n_trainable, n_total = describe(model, args, family)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(build_param_groups(model, args.weight_decay, args.backbone_lr_scale), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()

    best, best_stats = run.fit(
        model, train_loader, val_loader,
        lambda epoch: train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, epoch, args),
        lambda loader, split: evaluate(model, criterion, loader, device, split),
        metric=lambda s: s["macro_f1"], label=LABEL, val_log=_flat)
    run.load_best(model)
    test_stats = evaluate(model, criterion, test_loader, device, "test")
    run.log({f"test/{k}": v for k, v in _flat(test_stats).items()})
    run.finish(
        {"best_val_macro_f1": best, "best_val_stats": best_stats, "test_stats": test_stats,
         "class_weights": dict(zip(dataset.CLASS_NAMES, class_weights))},
        n_trainable, n_total,
        f"best val macro_f1={best:.4f}  test macro_f1={test_stats['macro_f1']:.4f}  test acc={test_stats['accuracy']:.4f}")
