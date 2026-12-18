import argparse
from pathlib import Path

from train.cpt_trainer import ARCH_CKPTS, REPO_ROOT, train_full_finetune

ARCH = "vit_base"


def hybrid_overrides(knn_every_checkpoints, act_ckpt, backbone_freeze_epochs, backbone_lr_mult):
    o = [
        "lora.enabled=true",
        "lora.rank=64",
        "lora.alpha=64",
        "lora.dropout=0.0",
        "lora.enable_q=true",
        "lora.enable_k=false",
        "lora.enable_v=true",
        "lora.enable_proj=false",
        "lora.enable_mlp=false",
        "lora.skip_blocks=[11]",
        "lora.fully_unfrozen_blocks=[11]",
        "lora.train_cls_token=true",
        "lora.train_norm=true",
        "lora.lr_multiplier=1.0",
        "adapter.enabled=false",
        "optim.weight_decay=0.0",
        "optim.weight_decay_end=0.0",
        "optim.layerwise_decay=1.0",
        "optim.clip_grad=3.0",
        "optim.freeze_last_layer_epochs=3",
        "optim.min_lr=1.0e-06",
        f"optim.backbone_freeze_epochs={backbone_freeze_epochs}",
        f"optim.backbone_lr_multiplier={backbone_lr_mult}",
        "teacher.momentum_teacher=0.994",
        "teacher.final_momentum_teacher=1.0",
        "teacher.warmup_teacher_temp=0.04",
        "teacher.teacher_temp=0.07",
        "dino.koleo_loss_weight=0.1",
        "student.drop_path_rate=0.0",
        "crops.global_crops_size=224",
        "crops.local_crops_size=96",
        "crops.local_crops_number=8",
        "knn_eval.enabled=true",
        f"knn_eval.eval_every_n_checkpoints={knn_every_checkpoints}",
    ]
    if act_ckpt:
        o.append("train.checkpointing=true")
    return o


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size-per-gpu", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--epoch-length", type=int, default=125, help="train.OFFICIAL_EPOCH_LENGTH")
    p.add_argument("--knn-every-epochs", type=int, default=5)
    p.add_argument("--export-every-epochs", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=14)
    p.add_argument("--act-ckpt", action="store_true", help="activation checkpointing (memory for speed)")
    p.add_argument("--backbone-freeze-epochs", type=int, default=10,
                   help="head warm-up: no backbone updates for the first N epochs (0 = off)")
    p.add_argument("--backbone-lr-mult", type=float, default=0.1,
                   help="LR multiplier for all trainable backbone params (LoRA, block 11, norms, cls); heads keep 1.0")
    p.add_argument("--run-suffix", default="")
    p.add_argument("--out", type=Path, help="output folder (default: runs/cpt/<run name>)")
    p.add_argument("--smoke-test", action="store_true", help="2 epochs x 20 steps, kNN + export each epoch")
    args = p.parse_args()

    tag, ckpt = "vitb", ARCH_CKPTS[ARCH]
    common = dict(
        arch=ARCH, ckpt=ckpt, lr=args.lr, batch_size_per_gpu=args.batch_size_per_gpu,
        num_workers=args.num_workers, compile=False,
    )
    if args.smoke_test:
        cfg = dict(
            common, epochs=2, warmup_epochs=1, teacher_warmup_epochs=1,
            official_epoch_length=20, checkpointing_period=20, max_to_keep=1, export_every_epochs=1,
            extra_overrides=hybrid_overrides(1, args.act_ckpt, 1, args.backbone_lr_mult),
        )
        name = f"{tag}_lora_hybrid_smoketest_b{args.batch_size_per_gpu}{'_actckpt' if args.act_ckpt else ''}"
    else:
        cfg = dict(
            common, epochs=args.epochs, warmup_epochs=10, teacher_warmup_epochs=30,
            official_epoch_length=args.epoch_length,
            checkpointing_period=args.epoch_length, max_to_keep=2,
            export_every_epochs=args.export_every_epochs,
            extra_overrides=hybrid_overrides(
                args.knn_every_epochs, args.act_ckpt, args.backbone_freeze_epochs, args.backbone_lr_mult
            ),
        )
        name = (f"{tag}_lora_hybrid_cpt_40k_{args.epochs}ep_lr{args.lr:.0e}_b{args.batch_size_per_gpu}"
                f"_hw{args.backbone_freeze_epochs}_bb{args.backbone_lr_mult:g}{args.run_suffix}")
    out_dir = args.out.resolve() if args.out else REPO_ROOT / "runs/cpt" / name
    ckpt = train_full_finetune(out_dir, cfg, name)
    print(f"\n{name}: done -- last checkpoint {ckpt}, merged exports in {out_dir / 'backbones'}")


if __name__ == "__main__":
    main()
