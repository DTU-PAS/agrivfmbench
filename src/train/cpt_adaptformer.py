import argparse
from pathlib import Path

from train.cpt_explora import hybrid_overrides
from train.cpt_trainer import ARCH_CKPTS, REPO_ROOT, train_full_finetune

ARCH = "vit_base"


def adaptformer_overrides(knn_every_checkpoints, act_ckpt, backbone_freeze_epochs, backbone_lr_mult,
                          bottleneck_dim, scale):
    o = [x for x in hybrid_overrides(knn_every_checkpoints, act_ckpt, backbone_freeze_epochs, backbone_lr_mult)
         if not x.startswith(("lora.", "adapter."))]
    return o + [
        "lora.enabled=false",
        "lora.train_norm=false",
        "lora.train_cls_token=false",
        "lora.fully_unfrozen_blocks=[]",
        "adapter.enabled=true",
        f"adapter.bottleneck_dim={bottleneck_dim}",
        "adapter.dropout=0.0",
        f"adapter.scale={scale}",
        "adapter.skip_blocks=[]",
        "adapter.lr_multiplier=1.0",
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--bottleneck-dim", type=int, default=512)
    p.add_argument("--scale", type=float, default=0.1)
    p.add_argument("--batch-size-per-gpu", type=int, default=256)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--epoch-length", type=int, default=125, help="train.OFFICIAL_EPOCH_LENGTH")
    p.add_argument("--knn-every-epochs", type=int, default=5)
    p.add_argument("--export-every-epochs", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=14)
    p.add_argument("--act-ckpt", action="store_true", help="activation checkpointing (memory for speed)")
    p.add_argument("--backbone-freeze-epochs", type=int, default=10,
                   help="head warm-up: no adapter updates for the first N epochs (0 = off)")
    p.add_argument("--backbone-lr-mult", type=float, default=1.0,
                   help="LR multiplier for the adapters; heads keep 1.0")
    p.add_argument("--n-prototypes", type=int, default=65536,
                   help="DINO and iBOT head prototypes (2048 = ImageNet's ~20 images/prototype at 40k images)")
    p.add_argument("--run-suffix", default="")
    p.add_argument("--out", type=Path, help="output folder (default: runs/cpt/<run name>)")
    p.add_argument("--smoke-test", action="store_true", help="2 epochs x 20 steps, kNN + export each epoch")
    args = p.parse_args()

    tag, ckpt = "vitb", ARCH_CKPTS[ARCH]
    common = dict(
        arch=ARCH, ckpt=ckpt, lr=args.lr, batch_size_per_gpu=args.batch_size_per_gpu,
        num_workers=args.num_workers, compile=False,
    )
    peft = dict(bottleneck_dim=args.bottleneck_dim, scale=args.scale)
    protos = [f"dino.head_n_prototypes={args.n_prototypes}", f"ibot.head_n_prototypes={args.n_prototypes}"]
    variant = (f"_p{args.n_prototypes}" if args.n_prototypes != 65536 else "")
    if args.smoke_test:
        cfg = dict(
            common, epochs=2, warmup_epochs=1, teacher_warmup_epochs=1,
            official_epoch_length=20, checkpointing_period=20, max_to_keep=1, export_every_epochs=1,
            extra_overrides=adaptformer_overrides(1, args.act_ckpt, 1, args.backbone_lr_mult, **peft) + protos,
        )
        name = f"{tag}_adaptformer_smoketest_b{args.batch_size_per_gpu}{'_actckpt' if args.act_ckpt else ''}"
    else:
        cfg = dict(
            common, epochs=args.epochs, warmup_epochs=10, teacher_warmup_epochs=30,
            official_epoch_length=args.epoch_length,
            checkpointing_period=args.epoch_length, max_to_keep=2,
            export_every_epochs=args.export_every_epochs,
            extra_overrides=adaptformer_overrides(
                args.knn_every_epochs, args.act_ckpt, args.backbone_freeze_epochs, args.backbone_lr_mult, **peft
            ) + protos,
        )
        name = (f"{tag}_adaptformer{args.bottleneck_dim}_cpt_40k_{args.epochs}ep_lr{args.lr:.0e}"
                f"_b{args.batch_size_per_gpu}_hw{args.backbone_freeze_epochs}{variant}{args.run_suffix}")
    out_dir = args.out.resolve() if args.out else REPO_ROOT / "runs/cpt" / name
    ckpt = train_full_finetune(out_dir, cfg, name)
    print(f"\n{name}: done -- last checkpoint {ckpt}, exports (+ adapter sidecars) in {out_dir / 'backbones'}")


if __name__ == "__main__":
    main()
