import argparse
import contextlib
import importlib
import io
import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from engine import classification, detection, segmentation
from engine.common import TASK_KIND
from run import build_parser, config_path, find_config, load_config



def family(package):
    return importlib.import_module(f"{package}.model")


def dataset(task):
    if task == "deepweeds":
        return classification.dataset
    return {**segmentation.DATASETS, **detection.DATASETS}[task]


def num_classes(task):
    ds = dataset(task)
    return ds.NUM_FG_CLASSES if TASK_KIND[task] in ("det", "inst") else ds.NUM_CLASSES


def package_of(run_dir, package=None):
    if package:
        return package
    saved = json.loads((Path(run_dir) / "args.json").read_text())
    if "model" not in saved:
        raise SystemExit(f"{run_dir}/args.json does not name its model; pass --package")
    return load_config(config_path(saved["model"]))["package"]


def task_args(package, task, saved):
    parser, _ = build_parser(load_config(find_config(package, saved)), task)
    defaults = {x.dest: x.default for x in parser._actions if x.dest != "help"}
    if "neck" in defaults and "neck" not in saved:
        saved = {**saved, "neck": "multilayer"}
    return argparse.Namespace(**{**defaults, **saved})


def run_args(package, task, run_dir):
    return task_args(package, task, json.loads((Path(run_dir) / "args.json").read_text()))


def norm(package, args):
    return family(package).norm(args)


def build_model(package, task, args, device, checkpoint="random", n_classes=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return family(package).build(args, task, n_classes or num_classes(task), device, checkpoint=checkpoint)


def load_model(package, task, run_dir, device="cuda", args=None):
    args = args or run_args(package, task, run_dir)
    model = build_model(package, task, args, device)
    state = torch.load(Path(run_dir) / "best.pth", map_location=device, weights_only=False)["model"]
    model.load_state_dict(state)
    return model.to(device).eval()
