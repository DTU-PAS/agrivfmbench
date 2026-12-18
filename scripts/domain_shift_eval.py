import argparse
import json
from pathlib import Path

import run_models as rm
import torch
from engine.segmentation import DEFAULT_PHENOBENCH_ROOT, SegmentationMetric

from data import phenobench_dataset, weedfrance_dataset

REPO = rm.REPO


def load(package, task, run):
    args = rm.run_args(package, task, run)
    return rm.load_model(package, task, run, "cuda", args), rm.norm(package, args), args.img_size


@torch.no_grad()
def score(model, loader):
    metric = SegmentationMetric(3)
    for images, targets in loader:
        with torch.amp.autocast("cuda"):
            out = model(images.cuda())
        metric.add_batch(targets.numpy(), out.argmax(1).cpu().numpy())
    miou, iou = metric.mean_iou()
    return {"mIoU": float(miou), "background": float(iou[0]), "crop": float(iou[1]), "weed": float(iou[2]),
            "pixel_acc": float(metric.pixel_accuracy())}


def loaders(size, norm):
    _, pb_val = phenobench_dataset.build_dataloaders(DEFAULT_PHENOBENCH_ROOT, size, 8, 4, 0, norm=norm)
    _, _, wf_test = weedfrance_dataset.build_dataloaders(size, 8, 4, 0, norm=norm)
    return pb_val, wf_test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--wf-run", required=True, help="WeedFrance run directory with args.json and best.pth")
    p.add_argument("--pb-run", help="PhenoBench run directory of the same backbone (optional)")
    p.add_argument("--name", required=True, help="output name, results go to results/domain_shift/<name>.json")
    a = p.parse_args()
    out_dir = REPO / "results/domain_shift"
    out_dir.mkdir(parents=True, exist_ok=True)
    wf_run = Path(a.wf_run).resolve()
    model, norm, size = load(rm.package_of(wf_run, a.package), "weedfrance", wf_run)
    pb_val, wf_test = loaders(size, norm)
    res = {"label": a.name, "img_size": size}
    res["wf_to_wf"] = score(model, wf_test)
    res["wf_to_pb"] = score(model, pb_val)
    del model
    torch.cuda.empty_cache()
    if a.pb_run:
        pb_run = Path(a.pb_run).resolve()
        model, _, pb_size = load(rm.package_of(pb_run, a.package), "phenobench", pb_run)
        assert pb_size == size, (pb_size, size)
        res["pb_to_pb"] = score(model, pb_val)
        res["pb_to_wf"] = score(model, wf_test)
        del model
        torch.cuda.empty_cache()
    (out_dir / f"{a.name}.json").write_text(json.dumps(res, indent=1))
    f = lambda k: f"{100 * res[k]['mIoU']:.1f}" if k in res else "--"
    print(f"{a.name}: PB->PB {f('pb_to_pb')}  PB->WF {f('pb_to_wf')}  |  WF->WF {f('wf_to_wf')}  WF->PB {f('wf_to_pb')}", flush=True)


if __name__ == "__main__":
    main()
