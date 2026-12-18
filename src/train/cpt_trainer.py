import os
import socket
import subprocess
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]
TORCHRUN = Path(sys.executable).parent / "torchrun"
CONFIG_FILE = "dinov3/configs/dinov3_ssl_pretrain.yaml"
DATA_DIR = Path(os.environ.get("AGRIVFMBENCH_DATA_DIR", REPO_ROOT / "data"))
CKPT_DIR = Path(os.environ.get("AGRIVFMBENCH_CKPT_DIR", REPO_ROOT / "checkpoints"))

ARCH_CKPTS = {"vit_base": CKPT_DIR / "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"}

def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def latest_checkpoint(out_dir):
    ckpt_dir = out_dir / "ckpt"
    if not ckpt_dir.is_dir():
        return None
    numeric = [p for p in ckpt_dir.iterdir() if p.name.isdigit()]
    if not numeric:
        return None
    return max(numeric, key=lambda p: int(p.name))


def train_full_finetune(out_dir, cfg, run_name):
    expected_last_iter = cfg["epochs"] * cfg["official_epoch_length"] - 1
    existing = latest_checkpoint(out_dir)
    if existing is not None and int(existing.name) >= expected_last_iter:
        print(f"[skip] {out_dir.name}: checkpoint already exists at {existing}")
        return existing
    if existing is not None:
        saved = OmegaConf.load(out_dir / "config.yaml")
        mismatches = [
            f"{key}: saved={saved_val} requested={want}"
            for key, saved_val, want in [
                ("optim.lr", saved.optim.lr, cfg["lr"]),
                ("optim.epochs", saved.optim.epochs, cfg["epochs"]),
                ("train.batch_size_per_gpu", saved.train.batch_size_per_gpu, cfg["batch_size_per_gpu"]),
            ]
            if float(saved_val) != float(want)
        ]
        if mismatches:
            raise RuntimeError(
                f"{out_dir} has an incomplete run (checkpoint {existing.name}) with a different "
                f"config -- refusing to resume into it: {'; '.join(mismatches)}"
            )
        print(f"[resume] {out_dir.name}: continuing from checkpoint {existing.name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "backbones"
    export_dir.mkdir(exist_ok=True)
    epoch0 = export_dir / "epoch_000.pth"
    if not epoch0.exists():
        epoch0.symlink_to(cfg["ckpt"])
    cmd = [
        str(TORCHRUN),
        "--nnodes=1",
        "--rdzv-backend=static",
        "--master-addr=127.0.0.1",
        f"--master-port={free_port()}",
        "--nproc_per_node=1",
        "-m", "dinov3.train.train",
        "--config-file", CONFIG_FILE,
        "--output-dir", str(out_dir),
        f"student.arch={cfg['arch']}",
        f"student.pretrained_weights={cfg['ckpt']}",
        f"optim.epochs={cfg['epochs']}",
        f"optim.lr={cfg['lr']}",
        f"optim.warmup_epochs={cfg['warmup_epochs']}",
        f"teacher.warmup_teacher_temp_epochs={cfg['teacher_warmup_epochs']}",
        f"train.OFFICIAL_EPOCH_LENGTH={cfg['official_epoch_length']}",
        f"train.batch_size_per_gpu={cfg['batch_size_per_gpu']}",
        f"checkpointing.period={cfg['checkpointing_period']}",
        f"checkpointing.max_to_keep={cfg['max_to_keep']}",
        f"checkpointing.export_teacher_every={cfg['export_every_epochs'] * cfg['official_epoch_length']}",
        "knn_eval.enabled=false",
        "evaluation.eval_period_iterations=0",
        f"wandb.run_name={run_name}",
    ]
    lora = cfg.get("lora")
    if lora is None:
        cmd += ["lora.enabled=false", "adapter.enabled=false"]
    else:
        cmd += [
            "lora.enabled=true",
            "adapter.enabled=false",
            f"lora.rank={lora['rank']}",
            f"lora.alpha={lora['alpha']}",
            f"lora.dropout={lora['dropout']}",
            f"lora.enable_q={str(lora['enable_q']).lower()}",
            f"lora.enable_k={str(lora['enable_k']).lower()}",
            f"lora.enable_v={str(lora['enable_v']).lower()}",
            f"lora.enable_proj={str(lora['enable_proj']).lower()}",
            f"lora.enable_mlp={str(lora['enable_mlp']).lower()}",
            f"lora.train_norm={str(lora['train_norm']).lower()}",
            f"lora.train_cls_token={str(lora['train_cls_token']).lower()}",
            f"lora.skip_blocks={list(lora['skip_blocks'])}",
            f"lora.fully_unfrozen_blocks={list(lora['fully_unfrozen_blocks'])}",
        ]
    for key, cfg_key in [
        ("student.drop_path_rate", "drop_path_rate"),
        ("optim.weight_decay", "weight_decay"),
        ("optim.weight_decay_end", "weight_decay_end"),
        ("optim.layerwise_decay", "layerwise_decay"),
        ("optim.freeze_last_layer_epochs", "freeze_last_layer_epochs"),
        ("teacher.momentum_teacher", "teacher_momentum"),
    ]:
        if cfg.get(cfg_key) is not None:
            cmd.append(f"{key}={cfg[cfg_key]}")
    if cfg.get("num_workers"):
        cmd.append(f"train.num_workers={cfg['num_workers']}")
    cmd += list(cfg.get("extra_overrides", ()))
    if cfg.get("compile"):
        cmd.append("train.compile=true")
    env = dict(os.environ, AGRIVFMBENCH_DATA_DIR=str(DATA_DIR), AGRIVFMBENCH_CKPT_DIR=str(CKPT_DIR))
    log_path = out_dir / "run.log"
    print(f"[train] {out_dir.name} -> {log_path}")
    with open(log_path, "a") as logf:
        result = subprocess.run(
            cmd, cwd=str(REPO_ROOT / "src"), env=env, stdout=logf, stderr=subprocess.STDOUT,
        )
    if result.returncode != 0:
        raise RuntimeError(f"training failed for {out_dir.name} (exit {result.returncode}); see {log_path}")
    final_ckpt = latest_checkpoint(out_dir)
    if final_ckpt is None:
        raise RuntimeError(f"training exited 0 but no checkpoint found under {out_dir / 'ckpt'}")
    if int(final_ckpt.name) < expected_last_iter:
        raise RuntimeError(
            f"training exited 0 but latest checkpoint {final_ckpt} is far short of the expected "
            f"final iteration {expected_last_iter} -- looks like it stopped early."
        )
    return final_ckpt
