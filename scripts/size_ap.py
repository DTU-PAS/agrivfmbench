import argparse
import contextlib
import io
import json

import run_models as rm
import torch
from engine import detection
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO = rm.REPO
PATCH = 16
BINS = [("<1 patch", 0, 1), ("1-2 patches", 1, 2), ("2-4 patches", 2, 4), (">=4 patches", 4, 1e5)]


@torch.no_grad()
def predict(model, loader, device, img_size, class_names):
    metric = detection.CocoDetectionMetric(class_names, img_size)
    for images, targets in loader:
        images = [img.to(device, non_blocking=True) for img in images]
        with torch.amp.autocast("cuda"):
            preds = model(images)
        metric.add_batch(targets, [{k: v.cpu() for k, v in p.items()} for p in preds])
    return metric


def size_ap(metric, class_names, img_size, ref_size):
    scale = img_size / ref_size
    edges = [(lo * PATCH * scale) ** 2 for _, lo, _ in BINS] + [(BINS[-1][2] * PATCH * scale) ** 2]
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = {"images": metric.gt_images, "annotations": metric.gt_annotations,
                      "categories": [{"id": i + 1, "name": n} for i, n in enumerate(class_names)]}
        gt.createIndex()
        ev = COCOeval(gt, gt.loadRes(metric.dt_annotations), iouType="bbox")
        ev.params.areaRng = [[0, 1e10]] + [[edges[i], edges[i + 1]] for i in range(len(BINS))]
        ev.params.areaRngLbl = ["all"] + [b[0] for b in BINS]
        ev.evaluate()
        ev.accumulate()
    prec = ev.eval["precision"]

    def ap(k, a):
        p = prec[:, :, k, a, -1] if k is not None else prec[:, :, :, a, -1]
        p = p[p > -1]
        return float(p.mean()) if p.size else float("nan")

    def n_gt(k, a):
        lo, hi = ev.params.areaRng[a]
        return sum(1 for g in metric.gt_annotations
                   if lo <= g["area"] < hi and (k is None or g["category_id"] == k + 1))

    out = {}
    for a, lbl in enumerate(ev.params.areaRngLbl):
        out[lbl] = {"all": ap(None, a), "n_all": n_gt(None, a)}
        for k, name in enumerate(class_names):
            out[lbl][name] = ap(k, a)
            out[lbl][f"n_{name}"] = n_gt(k, a)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--task", default="cropandweed", choices=["cropandweed", "horseradish", "usu_corn"])
    p.add_argument("--ref-size", type=int, default=512, help="input size the size bins are defined at")
    p.add_argument("--run-dir", action="append", required=True)
    p.add_argument("--out", action="append", required=True)
    a = p.parse_args()
    assert len(a.run_dir) == len(a.out)
    class_names = rm.dataset(a.task).CLASS_NAMES
    for run_dir, out in zip(a.run_dir, a.out):
        run, out = (REPO / run_dir).resolve(), (REPO / out).resolve()
        if out.exists():
            print("skip", out)
            continue
        package = rm.package_of(run, a.package)
        args = rm.run_args(package, a.task, run)
        _, _, test_loader = detection.build_dataloaders(args, a.task, rm.norm(package, args))
        model = rm.load_model(package, a.task, run, "cuda", args)
        metric = predict(model, test_loader, "cuda", args.img_size, class_names)
        res = size_ap(metric, class_names, args.img_size, a.ref_size)
        ref = json.loads((run / "results.json").read_text())["test_stats"]["mAP_50_95"]
        res["check"] = {"results_json_test_mAP": ref, "recomputed_all": res["all"]["all"],
                        "img_size": args.img_size, "ref_size": a.ref_size, "run_dir": run_dir}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2))
        flag = "" if abs(ref - res["all"]["all"]) < 5e-3 else "  MISMATCH"
        print(run_dir, " ".join(f"{k}={v['all']:.3f}(n={v['n_all']})" for k, v in res.items() if k != "check"), flag,
              flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
