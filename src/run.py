import argparse
import importlib
from pathlib import Path

import yaml

from engine import classification, detection, segmentation
from utils.recipe import RecipeParser

ENGINES = {
    "deepweeds": classification,
    "phenobench": segmentation,
    "weedfrance": segmentation,
    "cropandweed": detection,
    "horseradish": detection,
    "usu_corn": detection,
    "cawl": detection,
}
TRAINING_KEYS = ("img_size", "batch_size", "epochs", "warmup_epochs", "lr", "backbone_lr_scale", "weight_decay",
                 "early_stop_patience")
CONFIG_DIR = Path(__file__).resolve().parent / "configs"
MODELS = sorted(f.stem for f in CONFIG_DIR.glob("*.yaml"))


def config_path(model):
    if model.endswith((".yaml", ".yml")):
        return Path(model)
    if model not in MODELS:
        raise SystemExit(f"unknown --model {model}; choose from {', '.join(MODELS)} or give a .yaml file")
    return CONFIG_DIR / f"{model}.yaml"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def find_config(package, saved=None):
    saved = saved or {}
    configs = [(path, load_config(path)) for path in sorted(CONFIG_DIR.glob("*.yaml"))]
    configs = [(path, c) for path, c in configs if c["package"] == package]
    if not configs:
        raise FileNotFoundError(f"no config in {CONFIG_DIR} for package {package}")
    def score(c):
        args = {k: v for k, v in c["args"].items() if k != "checkpoint_path"}
        if any(saved.get(k) != v for k, v in args.items()):
            return None
        same_weights = Path(str(saved.get("checkpoint_path"))).name == Path(c["args"].get("checkpoint_path", "")).name
        return same_weights, len(args)

    scored = [(score(c), path) for path, c in configs if score(c) is not None]
    if scored:
        return max(scored, key=lambda x: x[0])[1]
    for path, c in configs:
        if saved.get("arch") == c["args"].get("arch"):
            return path
    return configs[0][0]


def build_parser(config, task):
    if task not in config["tasks"]:
        raise SystemExit(f"the model has no settings for --task {task}")
    recipe = config["tasks"][task]
    finetune = dict(recipe["finetune"])
    missing = [k for k in TRAINING_KEYS if k not in finetune]
    if missing:
        raise SystemExit(f"the {task} finetune settings of the model lack {missing}")
    family = importlib.import_module(f"{config['package']}.model")
    p = RecipeParser(frozen=recipe.get("frozen"),
                     description="Train and evaluate one backbone on one task. Flags override the model's settings.")
    p.add_argument("--model", required=True, help=f"one of {', '.join(MODELS)}, or a .yaml file with the same layout")
    p.add_argument("--task", required=True, choices=list(ENGINES))
    family.add_args(p, task)
    ENGINES[task].add_args(p, task, **{k: finetune.pop(k) for k in TRAINING_KEYS})
    defaults = {**config.get("args", {}), **finetune}
    actions = {a.dest: a for a in p._actions}
    unknown = [k for k in defaults if k not in actions]
    if unknown:
        raise SystemExit(f"the model settings set options that --task {task} does not take: {unknown}")
    for k in defaults:
        actions[k].required = False
    p.set_defaults(**defaults)
    for k, v in recipe.get("frozen", {}).items():
        if k not in actions:
            raise SystemExit(f"the {task} frozen settings of the model set an unknown option: {k}")
    return p, family


def main():
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--model")
    pre.add_argument("--task", choices=list(ENGINES))
    known, _ = pre.parse_known_args()
    if not (known.model and known.task):
        usage = argparse.ArgumentParser(description="Train and evaluate one backbone on one task. Flags override the "
                                        "model's settings. Give --model and --task with -h to list every option.",
                                        allow_abbrev=False)
        usage.add_argument("--model", required=True, choices=MODELS)
        usage.add_argument("--task", required=True, choices=list(ENGINES))
        usage.parse_args()
    parser, family = build_parser(load_config(config_path(known.model)), known.task)
    ENGINES[known.task].main(parser, family, known.task)


if __name__ == "__main__":
    main()
