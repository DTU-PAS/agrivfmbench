# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import argparse
import gc
import logging
import math
import os
import sys
import uuid
from functools import partial
from pathlib import Path

import torch
import torch.distributed
import wandb
from omegaconf import OmegaConf
from torch.distributed._tensor import DTensor
from torch.distributed.device_mesh import DeviceMesh

import dinov3.distributed as distributed
from adapters.adaptformer import (
    apply_adaptformer,
    reset_adaptformer_parameters,
)
from adapters.lora import apply_lora, reset_lora_parameters
from data.dataloader import build_dataloader
from dinov3.checkpointer import (
    find_latest_checkpoint,
    keep_checkpoint_copy,
    keep_last_n_checkpoints,
    load_checkpoint,
    register_dont_save_hooks,
    save_checkpoint,
)
from dinov3.configs import setup_config, setup_job, setup_multidistillation
from dinov3.data import MaskingGenerator, collate_data_and_cast
from dinov3.logging import MetricLogger, setup_logging
from dinov3.train.cosine_lr_scheduler import (
    CosineScheduler,
    linear_warmup_cosine_decay,
)
from dinov3.train.multidist_meta_arch import MultiDistillationMetaArch
from dinov3.train.ssl_meta_arch import SSLMetaArch
from eval.deepweeds_config import DECISION_K
from eval.periodic_knn import (
    PlateauTracker,
    build_deepweeds_loaders,
    decision_macro,
    evaluate_checkpoint_dir,
    log_result,
)
from utils.misc import freeze_parameters

assert torch.__version__ >= (2, 1)
torch.backends.cuda.matmul.allow_tf32 = (
    True  # pytorch 1.12 sets this to false by default
)
torch.backends.cudnn.benchmark = False  # True

logger = logging.getLogger("dinov3")


def get_args_parser(add_help: bool = True):
    parser = argparse.ArgumentParser("DINOv3 training", add_help=add_help)
    parser.add_argument(
        "--config-file", default="", metavar="FILE", help="path to config file"
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Whether to not attempt to resume from the checkpoint directory. ",
    )
    parser.add_argument(
        "--eval-only", action="store_true", help="perform evaluation only"
    )
    parser.add_argument(
        "--eval", type=str, default="", help="Eval type to perform"
    )
    parser.add_argument(
        "--eval_pretrained_weights",
        type=str,
        default="",
        help="Path to pretrained weights",
    )
    parser.add_argument(
        "opts",
        help="""
Modify config options at the end of the command. For Yacs configs, use
space-separated "PATH.KEY VALUE" pairs.
For python-based LazyConfig, use "path.key=value".
        """.strip(),
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--output-dir",
        default="./local_dino",
        type=str,
        help="Path to save logs and checkpoints.",
    )
    parser.add_argument("--seed", default=0, type=int, help="RNG seed")
    parser.add_argument(
        "--benchmark-codebase",
        action="store_true",
        help="test the codebase for a few iters",
    )
    parser.add_argument("--test-ibot", action="store_true", help="test ibot")
    parser.add_argument(
        "--profiling", action="store_true", help="do profiling"
    )
    parser.add_argument(
        "--dump-fsdp-weights", action="store_true", help="dump fsdp weights"
    )
    parser.add_argument(
        "--record_ref_losses",
        action="store_true",
        help="record reference losses",
    )
    parser.add_argument("--ref_losses_path", default="", type=str)
    parser.add_argument(
        "--multi-distillation",
        action="store_true",
        help="run multi-distillation",
    )

    return parser


def apply_lora_to_ssl_meta_arch(model, cfg):
    """Wrap student+teacher backbones' attn.qkv/attn.proj/mlp.* Linears with
    LoRA adapters. Applied to *both* -- not just the student -- because
    SSLMetaArch.update_ema() pairs student/teacher parameters positionally
    (zip over .parameters(), matched by iteration order, not by name), so
    they must stay structurally identical or the EMA update silently
    corrupts itself by averaging mismatched parameters together.

    Call this under the same `with torch.device("meta")` context as model
    construction, before model.prepare_for_distributed_training() -- FSDP2
    only shards parameters that exist in the module tree at wrapping time.
    """
    lora_kwargs = dict(
        rank=cfg.lora.rank,
        alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        enable_q=cfg.lora.enable_q,
        enable_k=cfg.lora.enable_k,
        enable_v=cfg.lora.enable_v,
        enable_proj=cfg.lora.enable_proj,
        enable_mlp=cfg.lora.enable_mlp,
        skip_blocks=tuple(cfg.lora.skip_blocks),
    )
    apply_lora(model.student.backbone, **lora_kwargs)
    apply_lora(model.teacher.backbone, **lora_kwargs)


def adapter_cfg_from(cfg):
    """apply_adaptformer() kwargs for this run, or None if adapters are off."""
    if not cfg.adapter.enabled:
        return None
    return dict(
        bottleneck_dim=cfg.adapter.bottleneck_dim,
        dropout=cfg.adapter.dropout,
        scale=cfg.adapter.scale,
        skip_blocks=tuple(cfg.adapter.skip_blocks),
    )


def apply_adaptformer_to_ssl_meta_arch(model, cfg):
    """Wraps every transformer block's .mlp in student+teacher backbones
    with a parallel AdaptFormer adapter (the "Semantic Module" -- see
    adapters/adaptformer.py). Applied to both for the same update_ema()
    positional-pairing reason as apply_lora_to_ssl_meta_arch above; same
    meta-device timing requirement too.
    """
    adapter_kwargs = dict(
        bottleneck_dim=cfg.adapter.bottleneck_dim,
        dropout=cfg.adapter.dropout,
        scale=cfg.adapter.scale,
        skip_blocks=tuple(cfg.adapter.skip_blocks),
    )
    apply_adaptformer(model.student.backbone, **adapter_kwargs)
    apply_adaptformer(model.teacher.backbone, **adapter_kwargs)


def log_training_summary(cfg, model, max_iter, global_batch_size):
    """One-time pretty-printed banner: core run config + a trainable-
    parameter breakdown, so a glance at the top of the log (or wandb's
    console tab) tells you what's actually training without grepping
    through param_groups' per-tensor debug lines.
    """
    if not distributed.is_main_process():
        return

    def yn(b):
        return "Y" if b else "N"

    width = 88
    rule, thin = "=" * width, "-" * width
    lines = [rule, "  AgriVFMBench -- Training Summary", rule]
    lines.append(
        f"  Architecture          {cfg.student.arch} (patch {cfg.student.patch_size})"
    )
    lines.append(
        f"  Device / world size   {cfg.MODEL.DEVICE} x{distributed.get_world_size()}"
    )
    lines.append(
        f"  Precision             {cfg.compute_precision.param_dtype} param / "
        f"{cfg.compute_precision.reduce_dtype} reduce"
    )
    lines.append(
        f"  Pretrained weights    {cfg.student.pretrained_weights or '(none -- training from scratch)'}"
    )
    lines.append(f"  Dataset               {cfg.train.dataset_path}")
    lines.append(thin)
    lines.append(
        f"  Batch size            {cfg.train.batch_size_per_gpu}/gpu x "
        f"{distributed.get_world_size()} = {global_batch_size} global"
    )
    lines.append(
        f"  Epochs                {cfg.optim.epochs}  "
        f"({cfg.train.OFFICIAL_EPOCH_LENGTH} steps/epoch, {max_iter} steps total)"
    )
    lines.append(
        f"  Optimizer             {cfg.optim.optimizer}   lr={cfg.optim.lr:.2e}   "
        f"wd={cfg.optim.weight_decay:.4f}->{cfg.optim.weight_decay_end:.4f}   "
        f"clip_grad={cfg.optim.clip_grad}"
    )
    lines.append(f"  Output dir            {cfg.train.output_dir}")
    lines.append(
        f"  W&B                   {cfg.wandb.project} / {cfg.wandb.entity} / "
        f"{cfg.wandb.run_name or '(auto-named)'}"
    )
    if cfg.lora.enabled:
        lines.append(thin)
        lines.append(
            f"  LoRA                  rank={cfg.lora.rank} alpha={cfg.lora.alpha} "
            f"dropout={cfg.lora.dropout}   q={yn(cfg.lora.enable_q)} k={yn(cfg.lora.enable_k)} "
            f"v={yn(cfg.lora.enable_v)} proj={yn(cfg.lora.enable_proj)} mlp={yn(cfg.lora.enable_mlp)}   "
            f"train_norm={yn(cfg.lora.train_norm)}"
        )
        if list(cfg.lora.skip_blocks):
            lines.append(
                f"                        skip_blocks={list(cfg.lora.skip_blocks)}"
            )
        if list(cfg.lora.fully_unfrozen_blocks) or cfg.lora.train_cls_token:
            lines.append(
                f"                        fully_unfrozen_blocks={list(cfg.lora.fully_unfrozen_blocks)} "
                f"train_cls_token={yn(cfg.lora.train_cls_token)}"
            )

    student_params = list(model.student.named_parameters())
    total = sum(p.numel() for _, p in student_params)
    trainable_params = [(n, p) for n, p in student_params if p.requires_grad]
    trainable = sum(p.numel() for _, p in trainable_params)
    pct = 100 * trainable / total if total else 0.0

    lines += [rule, "  Parameters (student)", rule]
    lines.append(f"  Total:      {total:>15,}")
    lines.append(f"  Trainable:  {trainable:>15,}   ({pct:.2f}%)")
    lines.append(thin)
    lines.append("  Trainable parameter names:")
    groups: dict[str, list[str]] = {}
    for name, _ in trainable_params:
        top, _, rest = name.partition(".")
        groups.setdefault(top, []).append(rest or top)
    for top, names in groups.items():
        lines.append(f"    [{top}] ({len(names)})")
        lines.extend(f"      {n}" for n in names)
    lines.append(rule)

    logger.info("\n".join(lines))


def load_pretrained_backbone(model, checkpoint_path, process_group):
    """Initialize student+teacher backbone from a released hub-style
    checkpoint (a flat backbone-only state_dict, e.g.
    checkpoints/dinov3_vitb16_pretrain_*.pth).

    Distinct from `student.resume_from_teacher_chkpt`, which expects
    DINOv3's own full training-checkpoint format ({"teacher": {...}}
    including head weights). Heads and loss centers keep the fresh
    `model.init_weights()` values, since this checkpoint has no heads.
    """
    logger.info(f"Loading pretrained backbone from {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    state_dict = {f"backbone.{k}": v for k, v in state_dict.items()}
    # AdaptFormer wraps each block's .mlp as MlpWithAdapter, which moves the
    # pretrained fc1/fc2 under .mlp.base_mlp -- remap or they never load.
    if any(".mlp.base_mlp." in k for k in model.student.state_dict()):
        state_dict = {
            k.replace(".mlp.", ".mlp.base_mlp.", 1): v for k, v in state_dict.items()
        }

    world_mesh = DeviceMesh.from_group(process_group, "cuda")
    keys_not_sharded = (
        "backbone.rope_embed.periods",
        "qkv.bias_mask",
    )
    state_dict = {
        k: (
            v
            if any(nk in k for nk in keys_not_sharded)
            else torch.distributed.tensor.distribute_tensor(
                v, world_mesh, src_data_rank=None
            )
        )
        for k, v in state_dict.items()
    }
    missing, unexpected = model.student.load_state_dict(
        state_dict, strict=False
    )
    logger.info(
        f"Loaded pretrained backbone. missing={missing} unexpected={unexpected}"
    )
    # Only heads and freshly added PEFT params (LoRA, adapters) may be absent
    # from a backbone-only checkpoint; anything else is a silent partial load.
    bad_missing = [
        k for k in missing
        if k.startswith("backbone.") and "lora_" not in k and ".adapter." not in k
    ]
    assert not unexpected and not bad_missing, (
        f"pretrained backbone partially loaded: unexpected={unexpected} "
        f"missing={bad_missing}"
    )
    model.model_ema.load_state_dict(model.student.state_dict())


def export_teacher_backbone(cfg, ckpt_path, epoch):
    """Save the teacher backbone from a just-written DCP training checkpoint
    as a flat state_dict at <output_dir>/backbones/epoch_XXX.pth --
    same format as the stock checkpoints/*.pth, so every downstream loader
    (eval.backbone_loading.load_checkpoint, student.pretrained_weights)
    reads it directly. Reuses the eval loader's DCP-reading path rather
    than gathering from the live FSDP model, and builds on CPU so it never
    competes with training for GPU memory.
    """
    from eval.backbone_loading import load_backbone_entry

    out_path = Path(
        cfg.train.output_dir, "backbones", f"epoch_{epoch:03d}.pth"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entry = str(ckpt_path)
    if cfg.lora.enabled:
        # LoRA runs: build the backbone WITH the same LoRA wrapping so the
        # DCP load fills lora_A/lora_B (plus fully-unfrozen blocks, norms,
        # cls_token -- those are ordinary backbone keys), then fold the LoRA
        # deltas into the weights. A plain load would silently drop them.
        entry = {
            "path": str(ckpt_path),
            "lora": dict(
                rank=cfg.lora.rank,
                alpha=cfg.lora.alpha,
                enable_q=cfg.lora.enable_q,
                enable_k=cfg.lora.enable_k,
                enable_v=cfg.lora.enable_v,
                enable_proj=cfg.lora.enable_proj,
                enable_mlp=cfg.lora.enable_mlp,
                skip_blocks=tuple(cfg.lora.skip_blocks),
            ),
        }
    adapter_cfg = adapter_cfg_from(cfg)
    if adapter_cfg:
        # AdaptFormer can't be merged into the weights: rebuild the adapters
        # so the DCP load fills them, keep their keys in the export, and
        # record the config in a sidecar so loaders can rebuild them.
        entry = {"path": entry} if isinstance(entry, str) else entry
        entry["adapter"] = adapter_cfg
    backbone, _, _ = load_backbone_entry(
        entry,
        cfg.student.arch,
        cfg.student.patch_size,
        cfg.student.n_storage_tokens,
        cfg.student.mask_k_bias,
        cfg.crops.global_crops_size,
        "cpu",
    )
    state_dict = backbone.state_dict()
    if cfg.lora.enabled:
        backbone.eval()  # LoRA layers merge (W += scaling * B @ A) in eval mode
        state_dict = {k: v for k, v in backbone.state_dict().items() if "lora_" not in k}
    # Write-then-rename so a job killed mid-save never leaves a truncated
    # file that looks like a finished export.
    tmp_path = out_path.with_suffix(".pth.tmp")
    torch.save(state_dict, tmp_path)
    if adapter_cfg:
        import json

        out_path.with_suffix(".adapter.json").write_text(
            json.dumps({**adapter_cfg, "skip_blocks": list(adapter_cfg["skip_blocks"])})
        )
    tmp_path.rename(out_path)
    logger.info(f"Exported teacher backbone: {out_path}")


def log_object_growth(prev_counts):
    """Log which Python object types grew since the last call -- a cheap
    once-per-checkpoint probe for the slow host-RAM growth (~1GB/h) seen in
    long runs. Returns the new counts for the next call."""
    from collections import Counter

    counts = Counter(type(o).__name__ for o in gc.get_objects())
    if prev_counts is not None:
        growth = (counts - prev_counts).most_common(8)
        logger.info(
            "Object growth since last checkpoint (total %d): %s",
            sum(counts.values()),
            ", ".join(f"{name}+{n}" for name, n in growth),
        )
    return counts


def build_optimizer(cfg, params_groups):
    return torch.optim.AdamW(
        params_groups, betas=(cfg.optim.adamw_beta1, cfg.optim.adamw_beta2)
    )


def build_schedulers(cfg):
    if "schedules" in cfg:
        logger.info("Using schedules v2")
        return build_schedulers_v2(cfg)

    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    lr = dict(
        base_value=cfg.optim["lr"],
        final_value=cfg.optim["min_lr"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.optim["warmup_epochs"] * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=0,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    wd = dict(
        base_value=cfg.optim["weight_decay"],
        final_value=cfg.optim["weight_decay_end"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    momentum = dict(
        base_value=cfg.teacher["momentum_teacher"],
        final_value=cfg.teacher["final_momentum_teacher"],
        total_iters=cfg.optim["epochs"] * OFFICIAL_EPOCH_LENGTH,
        trunc_extra=cfg.optim["schedule_trunc_extra"],
    )
    teacher_temp = dict(
        base_value=cfg.teacher["teacher_temp"],
        final_value=cfg.teacher["teacher_temp"],
        total_iters=cfg.teacher["warmup_teacher_temp_epochs"]
        * OFFICIAL_EPOCH_LENGTH,
        warmup_iters=cfg.teacher["warmup_teacher_temp_epochs"]
        * OFFICIAL_EPOCH_LENGTH,
        start_warmup_value=cfg.teacher["warmup_teacher_temp"],
    )

    lr_schedule = CosineScheduler(**lr)
    wd_schedule = CosineScheduler(**wd)
    momentum_schedule = CosineScheduler(**momentum)
    teacher_temp_schedule = CosineScheduler(**teacher_temp)
    last_layer_lr_schedule = CosineScheduler(**lr)

    last_layer_lr_schedule.schedule[
        : cfg.optim["freeze_last_layer_epochs"] * OFFICIAL_EPOCH_LENGTH
    ] = 0  # mimicking the original schedules
    logger.info("Schedulers ready.")
    return (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    )


def build_schedulers_v2(cfg):
    iter_per_epoch = cfg.train.OFFICIAL_EPOCH_LENGTH
    total_iterations = cfg.train.OFFICIAL_EPOCH_LENGTH * cfg.optim.epochs
    logger.info(f"Total training iterations {total_iterations}")

    # LR scaling rules
    lr_peak = cfg.schedules.lr.peak
    lr_end = cfg.schedules.lr.end
    if cfg.optim.scaling_rule == "linear_wrt_256":
        lr_peak *= (
            cfg.train.batch_size_per_gpu * distributed.get_world_size() / 256.0
        )
        lr_end *= (
            cfg.train.batch_size_per_gpu * distributed.get_world_size() / 256.0
        )
        logger.info(
            f"Scaling rule {cfg.optim.scaling_rule}, LR peak {cfg.schedules.lr.peak} -> {lr_peak}, LR end {cfg.schedules.lr.end} -> {lr_end}"
        )
    elif cfg.optim.scaling_rule == "sqrt_wrt_1024":
        lr_peak *= 4 * math.sqrt(
            cfg.train.batch_size_per_gpu
            * distributed.get_world_size()
            / 1024.0
        )
        lr_end *= 4 * math.sqrt(
            cfg.train.batch_size_per_gpu
            * distributed.get_world_size()
            / 1024.0
        )
        logger.info(
            f"Scaling rule {cfg.optim.scaling_rule}, LR peak {cfg.schedules.lr.peak} -> {lr_peak}, LR end {cfg.schedules.lr.end} -> {lr_end}"
        )
    else:
        logger.info(f"No scaling rule for {cfg.optim.scaling_rule=}")

    lr = linear_warmup_cosine_decay(
        start=cfg.schedules.lr.start,
        peak=lr_peak,
        end=lr_end,
        warmup_iterations=iter_per_epoch * cfg.schedules.lr.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.lr.cosine_epochs
            if "cosine_epochs" in cfg.schedules.lr
            else None
        ),
    )
    last_layer_lr = lr.copy()
    last_layer_lr[
        : iter_per_epoch * cfg.schedules.lr.freeze_last_layer_epochs
    ] = 0
    weight_decay = linear_warmup_cosine_decay(
        start=cfg.schedules.weight_decay.start,
        peak=cfg.schedules.weight_decay.peak,
        end=cfg.schedules.weight_decay.end,
        warmup_iterations=iter_per_epoch
        * cfg.schedules.weight_decay.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.weight_decay.cosine_epochs
            if "cosine_epochs" in cfg.schedules.weight_decay
            else None
        ),
    )
    momentum = linear_warmup_cosine_decay(
        start=cfg.schedules.momentum.start,
        peak=cfg.schedules.momentum.peak,
        end=cfg.schedules.momentum.end,
        warmup_iterations=iter_per_epoch
        * cfg.schedules.momentum.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.momentum.cosine_epochs
            if "cosine_epochs" in cfg.schedules.momentum
            else None
        ),
    )
    teacher_temp = linear_warmup_cosine_decay(
        start=cfg.schedules.teacher_temp.start,
        peak=cfg.schedules.teacher_temp.peak,
        end=cfg.schedules.teacher_temp.end,
        warmup_iterations=iter_per_epoch
        * cfg.schedules.teacher_temp.warmup_epochs,
        total_iterations=total_iterations,
        cosine_iterations=(
            iter_per_epoch * cfg.schedules.teacher_temp.cosine_epochs
            if "cosine_epochs" in cfg.schedules.teacher_temp
            else None
        ),
    )
    return lr, weight_decay, momentum, teacher_temp, last_layer_lr


def apply_optim_scheduler(optimizer, lr, wd, last_layer_lr, backbone_lr_multiplier=1.0):
    for param_group in optimizer.param_groups:
        is_last_layer = param_group["is_last_layer"]
        lr_multiplier = param_group["lr_multiplier"]
        if param_group.get("submodel") == "backbone":
            lr_multiplier = lr_multiplier * backbone_lr_multiplier
        wd_multiplier = param_group["wd_multiplier"]
        param_group["weight_decay"] = wd * wd_multiplier
        if is_last_layer:
            param_group["lr"] = last_layer_lr * lr_multiplier
        else:
            param_group["lr"] = lr * lr_multiplier


def do_test(cfg, model, iteration, process_group, do_low_freq=False):
    # dump a sharded checkpoint
    eval_dir = Path(cfg.train.output_dir) / "eval" / str(iteration)
    if distributed.is_subgroup_main_process():
        eval_dir.mkdir(parents=True, exist_ok=True)
    if cfg.train.sharded_eval_checkpoint:
        ckpt_path = eval_dir / "sharded_teacher_checkpoint"
        if distributed.is_subgroup_main_process():
            ckpt_path.mkdir(parents=True, exist_ok=True)
        torch.distributed.barrier()
        teacher_backbone = model.model_ema
        save_checkpoint(
            ckpt_dir=ckpt_path,
            iteration=iteration,
            model=teacher_backbone,
            overwrite=True,
            process_group=process_group,
        )
        if not distributed.is_subgroup_main_process():
            return
    else:
        new_state_dict = model.model_ema.state_dict()
        for k, tensor in list(new_state_dict.items()):
            if isinstance(tensor, DTensor):
                new_state_dict[k] = tensor.full_tensor()
        if not distributed.is_subgroup_main_process():
            return
        # save teacher checkpoint
        ckpt_path = eval_dir / "teacher_checkpoint.pth"
        torch.save({"teacher": new_state_dict}, ckpt_path)
        logger.info("Saved eval checkpoint: %s", ckpt_path)


def infinite_loader(data_loader):
    """Restart `data_loader` forever; do_train iterates by step, not by epoch."""
    while True:
        yield from data_loader


def build_data_loader_from_cfg(
    cfg,
    model,
    start_iter,
):
    # Collate function
    img_size = cfg.crops.global_crops_size
    patch_size = int(
        cfg.student.patch_size * cfg.crops.teacher_to_student_resolution_scale
    )
    n_tokens = (img_size // patch_size) ** 2
    mask_generator = MaskingGenerator(
        input_size=(img_size // patch_size, img_size // patch_size),
        max_num_patches=0.5 * img_size // patch_size * img_size // patch_size,
    )

    collate_fn = partial(
        collate_data_and_cast,
        mask_ratio_tuple=cfg.ibot.mask_ratio_min_max,
        mask_probability=cfg.ibot.mask_sample_probability,
        dtype={
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[cfg.compute_precision.param_dtype],
        n_tokens=n_tokens,
        mask_generator=mask_generator,
        random_circular_shift=cfg.ibot.mask_random_circular_shift,
    )

    data_loader = build_dataloader(
        data_path=cfg.train.dataset_path,
        transform=model.build_data_augmentation_dino(cfg),
        collate_fn=collate_fn,
        batch_size=cfg.train.batch_size_per_gpu,
        num_workers=cfg.train.num_workers,
        pin_mem=True,
        seed=cfg.train.seed + start_iter + 1,
        prefetch_factor=cfg.train.get("prefetch_factor", 2),
    )
    return infinite_loader(data_loader)


def do_train(cfg, model, resume=False):
    process_subgroup = distributed.get_process_subgroup()
    ckpt_dir = Path(cfg.train.output_dir, "ckpt").expanduser()
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    if cfg.lora.enabled:
        # lora_A/lora_B were constructed under torch.device("meta") in main()
        # (see apply_lora_to_ssl_meta_arch), so the nan-fill that happens
        # right after FSDP wrapping left them at the NaN sentinel -- give
        # them real values before anything reads/trains on them.
        reset_lora_parameters(model)
        logger.info(
            "LoRA enabled: rank=%d alpha=%d dropout=%s q=%s k=%s v=%s proj=%s mlp=%s train_norm=%s "
            "skip_blocks=%s fully_unfrozen_blocks=%s train_cls_token=%s",
            cfg.lora.rank,
            cfg.lora.alpha,
            cfg.lora.dropout,
            cfg.lora.enable_q,
            cfg.lora.enable_k,
            cfg.lora.enable_v,
            cfg.lora.enable_proj,
            cfg.lora.enable_mlp,
            cfg.lora.train_norm,
            list(cfg.lora.skip_blocks),
            list(cfg.lora.fully_unfrozen_blocks),
            cfg.lora.train_cls_token,
        )
    if cfg.adapter.enabled:
        # Same NaN-sentinel reasoning as reset_lora_parameters above.
        reset_adaptformer_parameters(model)
        logger.info(
            "AdaptFormer enabled: bottleneck_dim=%d dropout=%s scale=%s skip_blocks=%s",
            cfg.adapter.bottleneck_dim,
            cfg.adapter.dropout,
            cfg.adapter.scale,
            list(cfg.adapter.skip_blocks),
        )
    if cfg.lora.enabled or cfg.adapter.enabled:
        freeze_parameters(
            model.student.backbone,
            train_lora=True,
            train_norm=cfg.lora.train_norm,
            fully_unfrozen_blocks=tuple(cfg.lora.fully_unfrozen_blocks),
            train_cls_token=cfg.lora.train_cls_token,
        )
        # Teacher never trains via gradient, only via EMA copy from the
        # student -- freeze_parameters() above only touched the student, and
        # the blanket self.teacher.requires_grad_(False) in __init__ ran
        # before LoRA/AdaptFormer existed, so their new teacher-side
        # parameters need this too.
        model.teacher.requires_grad_(False)
    # Optimizer
    optimizer = build_optimizer(cfg, model.get_params_groups())
    (
        lr_schedule,
        wd_schedule,
        momentum_schedule,
        teacher_temp_schedule,
        last_layer_lr_schedule,
    ) = build_schedulers(cfg)
    if cfg.multidistillation.enabled:
        register_dont_save_hooks(
            model,
            dont_save=[
                k
                for k, _ in model.state_dict().items()
                if k.startswith("teacher")
            ],
        )
    model.init_weights()
    if cfg.student.pretrained_weights:
        load_pretrained_backbone(
            model, cfg.student.pretrained_weights, process_subgroup
        )
    start_iter = 0
    if resume and (last_checkpoint_dir := find_latest_checkpoint(ckpt_dir)):
        logger.info(f"Checkpoint found {last_checkpoint_dir}")
        start_iter = (
            load_checkpoint(
                last_checkpoint_dir,
                model=model,
                optimizer=optimizer,
                strict_loading=False,
                process_group=process_subgroup,
            )
            + 1
        )
        export_every = cfg.checkpointing.export_teacher_every
        if (
            export_every
            and start_iter % export_every == 0
            and distributed.is_subgroup_main_process()
        ):
            epoch = start_iter // cfg.train.OFFICIAL_EPOCH_LENGTH
            if not Path(
                cfg.train.output_dir,
                "backbones",
                f"epoch_{epoch:03d}.pth",
            ).exists():
                export_teacher_backbone(cfg, last_checkpoint_dir, epoch)
    OFFICIAL_EPOCH_LENGTH = cfg.train.OFFICIAL_EPOCH_LENGTH
    max_iter = cfg.optim.epochs * OFFICIAL_EPOCH_LENGTH
    if cfg.multidistillation.enabled:
        global_batch_size = cfg.multidistillation.global_batch_size
    else:
        global_batch_size = (
            cfg.train.batch_size_per_gpu * distributed.get_world_size()
        )

    # Build data loader
    data_loader = build_data_loader_from_cfg(
        cfg=cfg,
        model=model,
        start_iter=start_iter,
    )

    # Metric logging
    logger.info("Starting training from iteration %d", start_iter)
    use_wandb = distributed.is_main_process()
    if use_wandb:
        # Persist the run id in output_dir so a job resumed after hitting
        # the HPC walltime keeps logging into the same W&B run.
        wandb_id_file = Path(cfg.train.output_dir, "wandb_run_id.txt")
        if wandb_id_file.exists():
            wandb_id = wandb_id_file.read_text().strip()
        else:
            wandb_id = uuid.uuid4().hex[:8]
            wandb_id_file.write_text(wandb_id)
        wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=cfg.wandb.run_name,
            id=wandb_id,
            dir=cfg.train.output_dir,
            config=OmegaConf.to_container(cfg, resolve=True),
            resume="allow",
        )
    metrics_file = os.path.join(cfg.train.output_dir, "training_metrics.json")
    metric_logger = MetricLogger(
        delimiter="  ", output_file=metrics_file, use_wandb=use_wandb
    )
    log_training_summary(cfg, model, max_iter, global_batch_size)

    # Periodic frozen-encoder kNN eval (monitoring only -- see eval/periodic_knn.py).
    knn_eval_enabled = (
        cfg.knn_eval.enabled and distributed.is_subgroup_main_process()
    )
    if knn_eval_enabled:
        lora_cfg_for_eval = None
        if cfg.lora.enabled:
            lora_cfg_for_eval = dict(
                rank=cfg.lora.rank,
                alpha=cfg.lora.alpha,
                enable_q=cfg.lora.enable_q,
                enable_k=cfg.lora.enable_k,
                enable_v=cfg.lora.enable_v,
                enable_proj=cfg.lora.enable_proj,
                enable_mlp=cfg.lora.enable_mlp,
                skip_blocks=tuple(cfg.lora.skip_blocks),
            )
        knn_train_loader, knn_val_loader = build_deepweeds_loaders()
        plateau_tracker = PlateauTracker(
            cfg.knn_eval.plateau_patience, cfg.knn_eval.plateau_threshold
        )
        if start_iter == 0 and cfg.student.pretrained_weights:
            logger.info(
                "kNN baseline eval on stock pretrained weights (before continued pretraining)..."
            )
            baseline_result = evaluate_checkpoint_dir(
                cfg.student.pretrained_weights,
                cfg.student.arch,
                cfg.student.patch_size,
                cfg.student.n_storage_tokens,
                cfg.student.mask_k_bias,
                "cuda",
                knn_train_loader,
                knn_val_loader,
                lora_cfg=None,
                label="baseline",
            )
            log_result(
                cfg.train.output_dir,
                0,
                baseline_result,
                use_wandb,
                label="baseline",
            )

    # Manual garbage collection
    gc.disable()
    gc.collect()

    # Training loop
    student = model.student
    iteration = start_iter
    num_gram_updates = 0
    if (
        cfg.gram.use_loss
        and model.has_gram_teacher
        and cfg.gram.rep_update
        and start_iter > 0
        and start_iter >= cfg.gram.it_first_update
    ):
        # If `start_iter == it_first_update`, we have performed one gram teacher update after
        # iteration `start_iter - 1`, except if we are starting training from scratch and `start_iter == 0`.
        num_gram_updates = math.ceil(
            (start_iter + 1 - cfg.gram.it_first_update)
            / cfg.gram.update_frequency
        )
        logger.info(
            f"Gram was updated {num_gram_updates} times before iteration {start_iter}"
        )
    consecutive_nan_count = 0
    object_counts = None
    backbone_freeze_iters = cfg.optim.backbone_freeze_epochs * OFFICIAL_EPOCH_LENGTH
    # Backbone LR ramp after the head warm-up: without it the backbone goes from
    # frozen straight to the (already warmed-up) peak LR, with fresh AdamW moments.
    backbone_warmup_iters = cfg.optim.get("backbone_warmup_epochs", 0) * OFFICIAL_EPOCH_LENGTH
    backbone_trainable = [p for p in model.student.backbone.parameters() if p.requires_grad]
    if backbone_freeze_iters or cfg.optim.backbone_lr_multiplier != 1.0:
        logger.info(
            "Backbone: %d trainable tensors, LR multiplier %s, frozen (head warm-up) for the first %d iterations,"
            " then LR ramped linearly over %d iterations",
            len(backbone_trainable), cfg.optim.backbone_lr_multiplier, backbone_freeze_iters, backbone_warmup_iters,
        )
    for data in metric_logger.log_every(
        data_loader,
        print_freq=10,
        header="Training",
        n_iterations=max_iter,
        start_iteration=start_iter,
    ):
        it = iteration
        data["global_batch_size"] = global_batch_size
        if iteration > max_iter:
            return

        # Garbage collection (trigger manually so it happens on all ranks at the same time)
        # Only needed to keep ranks in lockstep -- on a single GPU it's pure
        # cost, and with this run's slowly growing heap each full collection
        # took ~47s (vs ~37s for the 150 steps between them) by hour 4,
        # halving throughput. Python's automatic GC still runs.
        if (iteration + 1) % 150 == 0 and distributed.get_world_size() > 1:
            logger.info("Garbage collection")
            gc.collect()

        if cfg.gram.use_loss and model.gram_it_load_ema_teacher == it:
            logger.info(
                f"Loading EMA teacher into Gram teacher before iteration {it}"
            )
            model.gram_load_ema_teacher()

        # Learning rates and other schedules
        lr = lr_schedule[it]
        wd = wd_schedule[it]
        mom = momentum_schedule[it]
        teacher_temp = teacher_temp_schedule[it]
        last_layer_lr = last_layer_lr_schedule[it]
        backbone_lr_multiplier = cfg.optim.backbone_lr_multiplier
        if backbone_warmup_iters:
            backbone_lr_multiplier *= min(1.0, max(0, it - backbone_freeze_iters + 1) / backbone_warmup_iters)
        apply_optim_scheduler(
            optimizer, lr, wd, last_layer_lr, backbone_lr_multiplier
        )

        # Forward backward
        optimizer.zero_grad(set_to_none=True)
        total_loss, metrics_dict = model.forward_backward(
            data, teacher_temp=teacher_temp, iteration=it
        )

        # Gradient clipping
        if cfg.optim.clip_grad:
            for k, v in student.items():
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    v.parameters(),
                    max_norm=cfg.optim.clip_grad,
                )
                metrics_dict[f"{k}_grad_norm"] = (
                    grad_norm.full_tensor().item()
                    if isinstance(grad_norm, torch.distributed.tensor.DTensor)
                    else grad_norm.item()
                )

        # Reduce total_loss to check for NaNs, reduce metrics for logging
        total_loss_all_ranks = total_loss.new_empty(
            distributed.get_subgroup_size()
        )
        torch.distributed.all_gather_into_tensor(
            total_loss_all_ranks,
            total_loss.detach(),
            group=distributed.get_process_subgroup(),
        )
        total_loss = total_loss_all_ranks.mean()
        metrics_values = torch.stack(
            [
                torch.as_tensor(
                    v, dtype=torch.float32, device=total_loss.device
                ).detach()
                for v in metrics_dict.values()
            ]
        )
        torch.distributed.all_reduce(
            metrics_values,
            op=torch.distributed.ReduceOp.AVG,
            group=distributed.get_process_subgroup(),
        )
        metrics_dict = dict(zip(metrics_dict.keys(), metrics_values))
        if total_loss_all_ranks.isnan().any():
            consecutive_nan_count += 1
            which_ranks = (
                total_loss_all_ranks.isnan().nonzero().flatten().tolist()
            )
            logger.warning("NaN loss detected on ranks: %s", which_ranks)
            logger.warning("Consecutive NaNs: %d", consecutive_nan_count)
            metrics_dict_str = "\n".join(
                [f"{k}: {v}" for k, v in metrics_dict.items()]
            )
            logger.warning("All-reduced metrics:\n%s", metrics_dict_str)
            if consecutive_nan_count > 2 and not cfg.multidistillation.enabled:
                msg = "Too many consecutive nans detected in loss, aborting..."
                logger.error(msg)
                raise RuntimeError(msg)
        else:
            consecutive_nan_count = 0
        # Step optimizer
        if it < backbone_freeze_iters:
            # Head warm-up: drop the backbone's grads so AdamW skips those
            # params entirely (no update, no moment accumulation from the
            # still-random heads' targets).
            for p in backbone_trainable:
                p.grad = None
        optimizer.step()
        model.update_ema(mom)

        # [GRAM] Update gram teacher when using gram teacher and frequent updates
        if (
            cfg.gram.use_loss
            and model.gram_rep_update
            and (it + 1) >= model.gram_it_first_update
            and (it + 1) % model.gram_update_frequency == 0
            and (
                cfg.gram.max_updates is None
                or num_gram_updates < cfg.gram.max_updates
            )
        ):
            logger.info(
                f"Updating Gram teacher from EMA teacher after iteration {it}"
            )
            model.update_gram()
            num_gram_updates += 1

        # Log metrics
        metric_logger.update(lr=lr)
        metric_logger.update(backbone_lr=lr * backbone_lr_multiplier)
        metric_logger.update(wd=wd)
        metric_logger.update(mom=mom)
        metric_logger.update(last_layer_lr=last_layer_lr)
        metric_logger.update(total_loss=total_loss, **metrics_dict)

        # Submit evaluation jobs
        if (
            cfg.evaluation.eval_period_iterations > 0
            and (iteration + 1) % cfg.evaluation.eval_period_iterations == 0
            # and iteration != max_iter - 1
        ):
            do_test(
                cfg,
                model,
                f"training_{iteration}",
                process_group=process_subgroup,
            )
            torch.cuda.synchronize()

        # Checkpointing
        if (iteration + 1) % cfg.checkpointing.period == 0:
            torch.cuda.synchronize()
            save_checkpoint(
                ckpt_dir / str(iteration),
                iteration=iteration,
                model=model,
                optimizer=optimizer,
                overwrite=True,
                process_group=process_subgroup,
            )
            if distributed.is_subgroup_main_process():
                object_counts = log_object_growth(object_counts)
                keep_last_n_checkpoints(
                    ckpt_dir, cfg.checkpointing.max_to_keep
                )
                if (
                    "keep_every" in cfg.checkpointing
                    and (iteration + 1) % cfg.checkpointing.keep_every == 0
                ):
                    keep_checkpoint_copy(ckpt_dir / str(iteration))
                export_every = cfg.checkpointing.export_teacher_every
                if export_every and (iteration + 1) % export_every == 0:
                    export_teacher_backbone(
                        cfg,
                        ckpt_dir / str(iteration),
                        (iteration + 1) // OFFICIAL_EPOCH_LENGTH,
                    )
                checkpoint_count = (iteration + 1) // cfg.checkpointing.period
                if (
                    knn_eval_enabled
                    and checkpoint_count
                    % cfg.knn_eval.eval_every_n_checkpoints
                    == 0
                ):
                    result = evaluate_checkpoint_dir(
                        ckpt_dir / str(iteration),
                        cfg.student.arch,
                        cfg.student.patch_size,
                        cfg.student.n_storage_tokens,
                        cfg.student.mask_k_bias,
                        "cuda",
                        knn_train_loader,
                        knn_val_loader,
                        lora_cfg=lora_cfg_for_eval,
                        adapter_cfg=adapter_cfg_from(cfg),
                    )
                    plateaued, is_new_best = plateau_tracker.update(
                        iteration, decision_macro(result)
                    )
                    log_result(
                        cfg.train.output_dir,
                        iteration,
                        result,
                        use_wandb,
                        plateau_flag=plateaued,
                    )
                    if is_new_best:
                        logger.info(
                            "New best kNN checkpoint (macro@%d=%.4f) at step %d -- keeping a permanent copy",
                            DECISION_K,
                            plateau_tracker.best_macro,
                            iteration,
                        )
                        keep_checkpoint_copy(ckpt_dir / str(iteration))

        iteration = iteration + 1
    metric_logger.synchronize_between_processes()
    if use_wandb:
        wandb.finish()

    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def main(argv=None):
    if argv is None:
        args = get_args_parser().parse_args()
    else:
        args = get_args_parser().parse_args(argv[1:])
        args.output_dir = sys.argv[1]
    if args.multi_distillation:
        print("performing multidistillation run")
        cfg = setup_multidistillation(args)
        torch.distributed.barrier()
        logger.info("setup_multidistillation done")
        assert cfg.MODEL.META_ARCHITECTURE == "MultiDistillationMetaArch"
    else:
        setup_job(output_dir=args.output_dir, seed=args.seed)
        cfg = setup_config(args, strict_cfg=False)
        logger.info(cfg)
        setup_logging(
            output=os.path.join(os.path.abspath(args.output_dir), "nan_logs"),
            name="nan_logger",
        )
    meta_arch = {
        "SSLMetaArch": SSLMetaArch,
        "MultiDistillationMetaArch": MultiDistillationMetaArch,
    }.get(cfg.MODEL.META_ARCHITECTURE)
    if meta_arch is None:
        raise ValueError(
            f"Unknown MODEL.META_ARCHITECTURE {cfg.MODEL.META_ARCHITECTURE}"
        )
    logger.info(f"Making meta arch {meta_arch.__name__}")
    with torch.device("meta"):
        model = meta_arch(cfg)
        if cfg.lora.enabled:
            apply_lora_to_ssl_meta_arch(model, cfg)
        if cfg.adapter.enabled:
            apply_adaptformer_to_ssl_meta_arch(model, cfg)
    model.prepare_for_distributed_training()
    # Fill all values with `nans` so that we identify
    # non-initialized values
    model._apply(
        lambda t: torch.full_like(
            t,
            fill_value=math.nan
            if t.dtype.is_floating_point
            else (2 ** (t.dtype.itemsize * 8 - 1)),
            device="cuda",
        ),
        recurse=True,
    )
    logger.info(f"Model after distributed:\n{model}")
    if args.eval_only:
        model.init_weights()
        iteration = (
            model.get_checkpointer_class()(
                model, save_dir=cfg.train.output_dir
            )
            .resume_or_load(cfg.MODEL.WEIGHTS, resume=not args.no_resume)
            .get("iteration", -1)
            + 1
        )
        return do_test(cfg, model, f"manual_{iteration}")
    do_train(cfg, model, resume=not args.no_resume)


if __name__ == "__main__":
    main()
