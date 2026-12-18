import os

import numpy as np
import torch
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

from data import phenobench_dataset, weedfrance_dataset
from downstream.loss import SegmentationLoss

DATASETS = {"phenobench": phenobench_dataset, "weedfrance": weedfrance_dataset}
CLASS_WEIGHTS = {"phenobench": [1.0, 3.0, 13.0], "weedfrance": [1.0, 4.0, 6.0]}
DEFAULT_PHENOBENCH_ROOT = os.path.join(os.environ.get("AGRIVFMBENCH_DOWNSTREAM_DIR", "data"), "PhenoBench/PhenoBench")
LABEL = Label("mIoU", "mIoU")


class SegmentationMetric:
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.confusion = np.zeros((num_classes, num_classes))

    def add_batch(self, gt, pred):
        mask = (gt >= 0) & (gt < self.num_classes)
        label = self.num_classes * gt[mask].astype(int) + pred[mask]
        self.confusion += np.bincount(label, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)

    def mean_iou(self):
        intersection = np.diag(self.confusion)
        union = self.confusion.sum(1) + self.confusion.sum(0) - intersection
        iou = intersection / (union + 1e-15)
        return np.nanmean(iou), iou

    def pixel_accuracy(self):
        return np.diag(self.confusion).sum() / (self.confusion.sum() + 1e-15)


def add_args(p, task, **defaults):
    add_training_args(p, metric="mIoU", **defaults)
    if task == "phenobench":
        p.add_argument("--phenobench-root", default=DEFAULT_PHENOBENCH_ROOT)
    else:
        p.add_argument("--val-fraction", type=float, default=0.15)
        p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--class-weight", type=float, nargs=3, default=CLASS_WEIGHTS[task],
                   help="background/crop/weed loss weights, sqrt-dampened inverse class frequency of this dataset")


def build_dataloaders(args, task, norm):
    if task == "phenobench":
        train, val = phenobench_dataset.build_dataloaders(
            args.phenobench_root, args.img_size, args.batch_size, args.num_workers, args.seed,
            train_fraction=args.train_fraction, norm=norm)
        return train, val, None
    return weedfrance_dataset.build_dataloaders(
        args.img_size, args.batch_size, args.num_workers, args.seed, args.val_fraction, args.test_fraction,
        train_fraction=args.train_fraction, norm=norm)


def train_one_epoch(model, criterion, loader, optimizer, scaler, device, epoch, args, num_classes):
    model.train()
    loss_meter = AverageMeter()
    metric = SegmentationMetric(num_classes)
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
            print(f"epoch {epoch} [{step}/{len(loader)}] loss={loss_meter.avg:.4f} mIoU={metric.mean_iou()[0]:.4f} "
                  f"backbone_lr={lr['backbone_lr']:.2e} head_lr={lr['head_lr']:.2e}")
    return {"loss": loss_meter.avg, "mIoU": metric.mean_iou()[0], **lrs(optimizer)}


@torch.no_grad()
def evaluate(model, criterion, loader, device, class_names, split_name="val"):
    model.eval()
    loss_meter = AverageMeter()
    metric = SegmentationMetric(len(class_names))
    for images, targets in loader:
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda"):
            outputs = model(images)
            loss = criterion(outputs, targets)
        loss_meter.update(loss.item(), n=images.size(0))
        metric.add_batch(targets.cpu().numpy(), outputs.argmax(dim=1).cpu().numpy())
    miou, class_ious = metric.mean_iou()
    pixel_acc = metric.pixel_accuracy()
    print(f"{split_name}: loss={loss_meter.avg:.4f} mIoU={miou:.4f} pixel_acc={pixel_acc:.4f}")
    for name, iou in zip(class_names, class_ious):
        print(f"  {name:12s} IoU={iou:.4f}")
    return {"loss": loss_meter.avg, "mIoU": miou, "pixel_acc": pixel_acc,
            "class_ious": dict(zip(class_names, class_ious.tolist()))}


def _val_log(stats):
    log = {k: v for k, v in stats.items() if k != "class_ious"}
    log.update({f"iou_{name}": iou for name, iou in stats["class_ious"].items()})
    return log


def main(parser, family, task):
    ds = DATASETS[task]
    args = parser.parse_args()
    family.check(args, task)
    run = Run(args)
    device = run.device
    train_loader, val_loader, test_loader = build_dataloaders(args, task, family.norm(args))
    sizes = f"train: {len(train_loader.dataset)} images, val: {len(val_loader.dataset)} images"
    print(sizes + (f", test: {len(test_loader.dataset)} images" if test_loader else ""))
    model = family.build(args, task, ds.NUM_CLASSES, device)
    n_trainable, n_total = describe(model, args, family)
    criterion = SegmentationLoss(weight=args.class_weight, num_classes=ds.NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(build_param_groups(model, args.weight_decay, args.backbone_lr_scale), lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()

    best, best_stats = run.fit(
        model, train_loader, val_loader,
        lambda epoch: train_one_epoch(model, criterion, train_loader, optimizer, scaler, device, epoch, args,
                                      ds.NUM_CLASSES),
        lambda loader, split: evaluate(model, criterion, loader, device, ds.CLASS_NAMES, split),
        metric=lambda s: s["mIoU"], label=LABEL, val_log=_val_log)
    results = {"best_mIoU": best, "best_class_ious": best_stats.get("class_ious", {})}
    summary = f"best val mIoU={best:.4f}"
    if test_loader is not None:
        run.load_best(model)
        test_stats = evaluate(model, criterion, test_loader, device, ds.CLASS_NAMES, "test")
        run.log({f"test/{k}": v for k, v in test_stats.items() if k != "class_ious"})
        results["test_stats"] = test_stats
        summary += f"  test mIoU={test_stats['mIoU']:.4f}"
    run.finish(results, n_trainable, n_total, summary)
