import contextlib
import io

import numpy as np
import torch
from engine.common import (
    TASK_KIND,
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
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from data import cawl_dataset, cropandweed_dataset, horseradish_dataset, usu_corn_dataset

DATASETS = {"cropandweed": cropandweed_dataset, "horseradish": horseradish_dataset,
            "usu_corn": usu_corn_dataset, "cawl": cawl_dataset}
TRAIN_FRACTION = {"cropandweed"}
PER_CLASS = ("per_class_ap_50_95", "per_class_ap_50")


def _encode_mask(mask_uint8):
    rle = mask_utils.encode(np.asfortranarray(mask_uint8))
    rle["counts"] = rle["counts"].decode("utf-8")
    return rle


def _xywh(box):
    x1, y1, x2, y2 = box.tolist()
    return [x1, y1, x2 - x1, y2 - y1]


class CocoMetric:
    def __init__(self, class_names, img_size, iou_types=("bbox",)):
        self.class_names = class_names
        self.img_size = img_size
        self.iou_types = iou_types
        self.masks = "segm" in iou_types
        self.gt_images, self.gt_annotations, self.dt_annotations = [], [], []
        self.ann_id = 1
        self.seen_image_ids = set()

    def add_batch(self, targets, predictions):
        for target, pred in zip(targets, predictions):
            image_id = int(target["image_id"].item())
            if image_id not in self.seen_image_ids:
                self.seen_image_ids.add(image_id)
                self.gt_images.append({"id": image_id, "width": self.img_size, "height": self.img_size})
                boxes = target["boxes"].cpu().numpy()
                labels = target["labels"].cpu().numpy()
                masks = target["masks"].cpu().numpy() if self.masks else [None] * len(boxes)
                for box, label, mask in zip(boxes, labels, masks):
                    bbox = _xywh(box)
                    ann = {"id": self.ann_id, "image_id": image_id, "category_id": int(label), "bbox": bbox,
                           "area": bbox[2] * bbox[3], "iscrowd": 0}
                    if self.masks:
                        mask_u8 = mask.astype(np.uint8)
                        ann.update(area=float(mask_u8.sum()), segmentation=_encode_mask(mask_u8))
                    self.gt_annotations.append(ann)
                    self.ann_id += 1
            boxes = pred["boxes"].cpu().numpy()
            scores = pred["scores"].cpu().numpy()
            labels = pred["labels"].cpu().numpy()
            masks = (pred["masks"].cpu().numpy() > 0.5).astype(np.uint8) if self.masks else [None] * len(boxes)
            for box, score, label, mask in zip(boxes, scores, labels, masks):
                det = {"image_id": image_id, "category_id": int(label), "bbox": _xywh(box), "score": float(score)}
                if self.masks:
                    det["segmentation"] = _encode_mask(mask[0])
                self.dt_annotations.append(det)

    def _summarize(self, coco_gt, iou_type):
        if not self.dt_annotations:
            empty = dict.fromkeys(self.class_names, 0.0)
            return {"mAP_50_95": 0.0, "mAP_50": 0.0, "per_class_ap_50_95": empty, "per_class_ap_50": dict(empty)}
        with contextlib.redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(self.dt_annotations)
            coco_eval = COCOeval(coco_gt, coco_dt, iouType=iou_type)
            coco_eval.evaluate()
            coco_eval.accumulate()
            coco_eval.summarize()
        precisions = coco_eval.eval["precision"]
        per_class_ap_50_95, per_class_ap_50 = {}, {}
        for k, name in enumerate(self.class_names):
            p_full = precisions[:, :, k, 0, -1]
            p_full = p_full[p_full > -1]
            per_class_ap_50_95[name] = float(p_full.mean()) if p_full.size else float("nan")
            p_50 = precisions[0, :, k, 0, -1]
            p_50 = p_50[p_50 > -1]
            per_class_ap_50[name] = float(p_50.mean()) if p_50.size else float("nan")
        stats = coco_eval.stats
        return {"mAP_50_95": float(stats[0]), "mAP_50": float(stats[1]),
                "per_class_ap_50_95": per_class_ap_50_95, "per_class_ap_50": per_class_ap_50}

    def compute(self):
        categories = [{"id": i + 1, "name": name} for i, name in enumerate(self.class_names)]
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt = COCO()
            coco_gt.dataset = {"images": self.gt_images, "annotations": self.gt_annotations, "categories": categories}
            coco_gt.createIndex()
        out = {t: self._summarize(coco_gt, t) for t in self.iou_types}
        return out if self.masks else out["bbox"]


def CocoDetectionMetric(class_names, img_size):
    return CocoMetric(class_names, img_size, ("bbox",))


def CocoInstanceSegMetric(class_names, img_size):
    return CocoMetric(class_names, img_size, ("segm", "bbox"))


def add_args(p, task, **defaults):
    add_training_args(p, metric="segm mAP@[.5:.95]" if task == "cawl" else "mAP@[.5:.95]",
                      train_fraction=task in TRAIN_FRACTION, **defaults)


def build_dataloaders(args, task, norm):
    kwargs = {"train_fraction": args.train_fraction} if task in TRAIN_FRACTION else {}
    return DATASETS[task].build_dataloaders(args.img_size, args.batch_size, args.num_workers, args.seed, norm=norm,
                                            **kwargs)


def train_one_epoch(model, loader, optimizer, scaler, device, epoch, args):
    model.train()
    loss_meter = AverageMeter()
    for step, (images, targets) in enumerate(loader):
        adjust_learning_rate(optimizer, step / len(loader) + epoch, args)
        images = [img.to(device, non_blocking=True) for img in images]
        targets = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]
        with torch.amp.autocast("cuda"):
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
        loss_value = loss.item()
        check_finite(loss_value, epoch, step, loss_dict)
        optimizer_step(model, optimizer, scaler, loss, args.clip_grad)
        loss_meter.update(loss_value, n=len(images))
        if step % 20 == 0 or step == len(loader) - 1:
            lr = lrs(optimizer)
            loss_str = " ".join(f"{k}={v.item():.4f}" for k, v in loss_dict.items())
            print(f"epoch {epoch} [{step}/{len(loader)}] loss={loss_meter.avg:.4f} ({loss_str}) "
                  f"backbone_lr={lr['backbone_lr']:.2e} head_lr={lr['head_lr']:.2e}")
    return {"loss": loss_meter.avg, **lrs(optimizer)}


@torch.no_grad()
def evaluate(model, loader, device, img_size, class_names, masks=False, split_name="val"):
    model.eval()
    metric = (CocoInstanceSegMetric if masks else CocoDetectionMetric)(class_names, img_size)
    for images, targets in loader:
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.amp.autocast("cuda"):
            predictions = model(images)
        metric.add_batch(targets, [{k: v.cpu() for k, v in p.items()} for p in predictions])
    stats = metric.compute()
    if masks:
        s, b = stats["segm"], stats["bbox"]
        print(f"{split_name}: segm mAP@[.5:.95]={s['mAP_50_95']:.4f} segm mAP@.5={s['mAP_50']:.4f}  "
              f"bbox mAP@[.5:.95]={b['mAP_50_95']:.4f} bbox mAP@.5={b['mAP_50']:.4f}")
    else:
        print(f"{split_name}: mAP@[.5:.95]={stats['mAP_50_95']:.4f} mAP@.5={stats['mAP_50']:.4f}")
        for name in stats["per_class_ap_50_95"]:
            print(f"  {name:12s} AP@[.5:.95]={stats['per_class_ap_50_95'][name]:.4f}  "
                  f"AP@.5={stats['per_class_ap_50'][name]:.4f}")
    return stats


def _flat(stats):
    if "segm" in stats:
        return {f"{t}_{k}": v for t in ("segm", "bbox") for k, v in stats[t].items() if k not in PER_CLASS}
    return {k: v for k, v in stats.items() if k not in PER_CLASS}


def main(parser, family, task):
    ds = DATASETS[task]
    masks = TASK_KIND[task] == "inst"
    args = parser.parse_args()
    family.check(args, task)
    run = Run(args)
    device = run.device
    train_loader, val_loader, test_loader = build_dataloaders(args, task, family.norm(args))
    print(f"train: {len(train_loader.dataset)} images, val: {len(val_loader.dataset)} images, "
          f"test: {len(test_loader.dataset)} images")
    model = family.build(args, task, ds.NUM_FG_CLASSES, device)
    n_trainable, n_total = describe(model, args, family)
    stem_head_lr = ".conv_stem." if getattr(args, "conv_stem_head_lr", False) else None
    optimizer = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay, args.backbone_lr_scale, prefix="backbone.body.backbone.",
                           head_lr_names=stem_head_lr),
        lr=args.lr)
    scaler = torch.cuda.amp.GradScaler()

    if masks:
        metric, label = (lambda s: s["segm"]["mAP_50_95"]), Label("segm_mAP_50_95", "segm mAP@[.5:.95]")
    else:
        metric, label = (lambda s: s["mAP_50_95"]), Label("mAP_50_95", "mAP@[.5:.95]")
    best, best_stats = run.fit(
        model, train_loader, val_loader,
        lambda epoch: train_one_epoch(model, train_loader, optimizer, scaler, device, epoch, args),
        lambda loader, split: evaluate(model, loader, device, args.img_size, ds.CLASS_NAMES, masks, split),
        metric=metric, label=label, val_log=_flat)
    run.load_best(model)
    test_stats = evaluate(model, test_loader, device, args.img_size, ds.CLASS_NAMES, masks, "test")
    run.log({f"test/{k}": v for k, v in _flat(test_stats).items()})
    if masks:
        summary = (f"best val segm mAP@[.5:.95]={best:.4f}  test segm mAP@[.5:.95]={test_stats['segm']['mAP_50_95']:.4f}"
                   f"  test bbox mAP@[.5:.95]={test_stats['bbox']['mAP_50_95']:.4f}")
    else:
        summary = (f"best val mAP@[.5:.95]={best:.4f}  test mAP@[.5:.95]={test_stats['mAP_50_95']:.4f}"
                   f"  test mAP@.5={test_stats['mAP_50']:.4f}")
    run.finish({f"best_val_{label.key}": best, "best_val_stats": best_stats, "test_stats": test_stats},
               n_trainable, n_total, summary)
