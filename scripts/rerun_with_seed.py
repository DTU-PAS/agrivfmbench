import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TASK = {
    "deepweeds": "deepweeds",
    "phenobench": "phenobench",
    "weedfrance": "weedfrance",
    "cropandweed": "cropandweed",
    "horseradish": "horseradish",
    "usu_corn": "usu_corn",
    "cropandweedandleaf": "cawl",
    "cawl": "cawl",
}
REPLACED = {"seed", "output_dir", "wandb_run_name", "checkpoint_path"}
COMMAND = {"config", "model", "task"}
REMOVED = {"use_lora", "lora_rank", "lora_alpha", "lora_target", "lora_dropout", "lora_train_norm", "lora_skip_blocks",
           "use_adaptformer", "adapter_bottleneck_dim", "adapter_dropout", "adapter_scale", "adapter_train_norm",
           "adapter_skip_blocks"}


def is_root(key):
    return key.endswith(("_root", "_dir")) and key != "output_dir"


def local_path(p):
    if p in (None, "pretrained", "random"):
        return p
    if not os.path.isabs(p):
        p = os.path.normpath(REPO / "src" / p)
    if os.path.exists(p):
        return p
    raise FileNotFoundError(f"checkpoint {p} not found on this machine")


def to_cli(parser, args):
    actions = {a.dest: a for a in parser._actions if a.option_strings}
    cli, dropped = [], []
    for k, v in args.items():
        if k not in actions:
            dropped.append(k)
            continue
        a, flag = actions[k], actions[k].option_strings[-1]
        if isinstance(a, argparse._StoreTrueAction):
            cli += [flag] if v else []
        elif isinstance(a, argparse._StoreFalseAction):
            cli += [] if v else [flag]
        elif v is None:
            continue
        elif isinstance(v, list):
            cli += [flag] + [str(x).lower() if isinstance(x, bool) else str(x) for x in v]
        elif isinstance(v, bool):
            cli += [flag, str(v).lower()]
        else:
            cli += [flag, str(v)]
    return cli, dropped


def same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        try:
            return abs(float(a) - float(b)) <= 1e-12 * max(1.0, abs(float(a)))
        except (TypeError, ValueError):
            return False
    return a == b


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True, help="the existing (seed-0) run dir with args.json")
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or "
                   "sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--task", required=True, choices=list(TASK))
    p.add_argument("--model", help="the model name for run.py (default: the one whose settings match the run)")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--wandb-name", help="default: <task>_<out-dir parts>")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="also change this argument (args.json key), e.g. train_fraction=0.1 for label efficiency; "
                        "repeatable. Exempt from the round-trip check, everything else must still match")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    run_dir = (REPO / a.run_dir).resolve()
    out_dir = Path(os.path.abspath(REPO / a.out_dir))
    if (out_dir / "results.json").exists():
        print(f"[skip] {out_dir} already has results.json")
        return
    ref = json.loads((run_dir / "args.json").read_text())
    assert not (ref.get("use_lora") or ref.get("use_adaptformer")), "LoRA/AdaptFormer fine-tuning is not part of this release"
    saved_model = ref.get("model")
    ref = {k: v for k, v in ref.items() if k not in REMOVED | COMMAND}
    sys.path.insert(0, str(REPO / "src"))
    from run import CONFIG_DIR, build_parser, config_path, find_config, load_config

    task = TASK[a.task]
    if a.model or saved_model:
        config = config_path(a.model or saved_model)
    elif a.package:
        config = find_config(a.package, ref)
    else:
        raise SystemExit(f"{run_dir}/args.json does not name its model; pass --package or --model")
    package = load_config(config)["package"]
    model = config.stem if config.parent == CONFIG_DIR else str(config.resolve())
    parser, _ = build_parser(load_config(config), task)
    command = ["--model", model, "--task", task]

    if "neck" in {x.dest for x in parser._actions} and "neck" not in ref:
        ref["neck"] = "multilayer"
    args = {k: v for k, v in ref.items() if not is_root(k)}
    args["seed"] = a.seed
    args["output_dir"] = str(out_dir)
    args["wandb_run_name"] = a.wandb_name or "_".join(out_dir.relative_to(REPO).parts[-5:])
    args["checkpoint_path"] = local_path(ref.get("checkpoint_path"))
    overrides = dict(kv.split("=", 1) for kv in a.set)
    dests = {x.dest for x in parser._actions}
    unknown = [k for k in overrides if k not in dests]
    assert not unknown, f"--set keys --task {task} does not take: {unknown}"
    args.update(overrides)
    if "checkpoint_path" in overrides:
        args["checkpoint_path"] = local_path(overrides["checkpoint_path"])
    cli, dropped = to_cli(parser, args)
    assert not dropped, f"args.json keys --task {task} does not take: {dropped}"

    ns = vars(parser.parse_args(command + cli))
    diff = {k: (ref[k], ns.get(k)) for k in ref
            if k not in REPLACED and k not in overrides and not is_root(k) and not same(ref[k], ns.get(k))}
    assert not diff, f"command does not reproduce {run_dir}/args.json: {diff}"
    for k, v in ns.items():
        if is_root(k) and isinstance(v, str) and not os.path.exists(v):
            raise FileNotFoundError(f"--{k.replace('_', '-')} {v} does not exist on this machine")

    cmd = [sys.executable, "-m", "run"] + command + cli
    print(" ".join(cmd[2:]), flush=True)
    if a.dry_run:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "seed_source.json").write_text(json.dumps({"reference_run": str(run_dir), "seed": a.seed,
                                                          "package": package, "model": model,
                                                          "overrides": overrides}, indent=1))
    with open(out_dir / "run.log", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO / "src", stdout=log, stderr=subprocess.STDOUT).returncode
    sys.exit(rc)


if __name__ == "__main__":
    main()
