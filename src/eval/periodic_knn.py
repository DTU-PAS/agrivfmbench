import json
import logging
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from eval.backbone_loading import load_backbone_entry
from eval.deepweeds_config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DECISION_K,
    DEEPWEEDS_ROOT,
    IMG_SIZE,
    KS,
    NUM_CLASSES,
    NUM_WORKERS,
    TEMPERATURE,
    TRAIN_CSV,
    VAL_CSV,
)
from eval.knn import CsvImageDataset, evaluate_checkpoint, make_transform

logger = logging.getLogger("dinov3")


def build_deepweeds_loaders():
    transform = make_transform(IMG_SIZE)
    train_loader = DataLoader(
        CsvImageDataset(DEEPWEEDS_ROOT, TRAIN_CSV, transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    val_loader = DataLoader(
        CsvImageDataset(DEEPWEEDS_ROOT, VAL_CSV, transform),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )
    return train_loader, val_loader


class PlateauTracker:

    def __init__(self, patience, threshold):
        self.patience = patience
        self.threshold = threshold
        self.history = []
        self.best_macro = None
        self.best_step = None

    def update(self, step, macro):
        self.history.append((step, macro))
        is_new_best = self.best_macro is None or macro > self.best_macro
        if is_new_best:
            self.best_macro = macro
            self.best_step = step
        if len(self.history) <= self.patience:
            plateaued = False
        else:
            past_step, past_macro = self.history[-(self.patience + 1)]
            improvement = macro - past_macro
            plateaued = improvement < self.threshold
        return plateaued, is_new_best


def evaluate_checkpoint_dir(
    ckpt_dir,
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    device,
    train_loader,
    val_loader,
    lora_cfg=None,
    label="",
    adapter_cfg=None,
):
    entry = {"path": str(ckpt_dir), "lora": lora_cfg, "adapter": adapter_cfg}
    backbone, _, _ = load_backbone_entry(
        entry,
        arch,
        patch_size,
        n_storage_tokens,
        mask_k_bias,
        IMG_SIZE,
        device,
        label=label,
    )
    result = evaluate_checkpoint(
        backbone,
        train_loader,
        val_loader,
        device,
        KS,
        NUM_CLASSES,
        CLASS_NAMES,
        TEMPERATURE,
        verbose=False,
    )
    del backbone
    torch.cuda.empty_cache()
    return result


def decision_macro(result):
    return result[DECISION_K]["macro"]


def log_result(
    output_dir, step, result, use_wandb, plateau_flag=None, label=None
):
    macro = result[DECISION_K]["macro"]
    overall = result[DECISION_K]["overall"]
    tag = f" [{label}]" if label else ""
    logger.info(
        "kNN eval%s @ step %s: macro@%d=%.4f  overall@%d=%.4f",
        tag,
        step,
        DECISION_K,
        macro,
        DECISION_K,
        overall,
    )
    if plateau_flag:
        logger.warning(
            "kNN macro@%d has not improved by more than the plateau threshold "
            "over the last several checkpoints -- representation may be saturating "
            "(step %s).",
            DECISION_K,
            step,
        )

    log_path = Path(output_dir) / "knn_eval_log.json"
    entries = json.loads(log_path.read_text()) if log_path.exists() else []
    entries.append(
        {
            "step": step,
            "label": label,
            **{f"macro@{k}": result[k]["macro"] for k in KS},
            **{f"overall@{k}": result[k]["overall"] for k in KS},
        }
    )
    log_path.write_text(json.dumps(entries, indent=2))

    if use_wandb:
        import wandb

        prefix = "knn_baseline" if label == "baseline" else "knn"
        payload = {}
        for k in KS:
            payload[f"{prefix}/macro@{k}"] = result[k]["macro"]
            payload[f"{prefix}/overall@{k}"] = result[k]["overall"]
        if plateau_flag is not None:
            payload["knn/plateau_warning"] = float(plateau_flag)
        wandb.log(payload, step=step)
