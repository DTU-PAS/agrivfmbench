from engine.common import TASK_KIND, str2bool
from engine.options import VIT_DECODERS, add_decoder, add_neck, apply_decoder

from mae.heads import build_mae_classifier, build_mae_fasterrcnn, build_mae_maskrcnn, build_mae_upernet

DEFAULT_AGRIMAE_CHECKPOINT = "../checkpoints/agrimae_vitb.pth"


def add_args(p, task):
    p.add_argument("--checkpoint-path", default=DEFAULT_AGRIMAE_CHECKPOINT,
                   help="'random', or a raw MAE-family encoder checkpoint")
    p.add_argument("--arch", default="vit_base", choices=["vit_base", "vit_large"],
                   help="agri-mae's own checkpoint is ViT-B only")
    p.add_argument("--train-adapter", type=str2bool, default=True,
                   help="must match how checkpoint_path was pretrained: true for agri-mae, false for ImageNet MAE")
    p.add_argument("--adapter-dim", type=int, default=512)
    p.add_argument("--adapter-only", type=str2bool, default=False,
                   help="PEFT mode: freeze everything except the adapter; ignored with --freeze-backbone")
    kind = TASK_KIND[task]
    if kind == "seg":
        add_decoder(p, VIT_DECODERS)
    elif kind in ("det", "inst"):
        add_neck(p)


def check(args, task):
    if args.img_size % 16:
        raise ValueError(f"--img-size must be a multiple of 16; got {args.img_size}")


def norm(args):
    return "imagenet"


def _adapter_only(args):
    return args.adapter_only and not args.freeze_backbone


def describe(args, model, n_trainable):
    n_adapter = sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and ".adapter." in n)
    mode = ("frozen-backbone linear-probe" if args.freeze_backbone
            else "adapter-only" if _adapter_only(args) else "full fine-tune")
    return f"{mode}: {n_adapter:,} adapter + {n_trainable - n_adapter:,} head"


def build(args, task, num_classes, device, checkpoint=None):
    ckpt = checkpoint or args.checkpoint_path
    adapter = dict(freeze_backbone=args.freeze_backbone, train_adapter=args.train_adapter,
                   adapter_dim=args.adapter_dim, adapter_only=_adapter_only(args))
    kind = TASK_KIND[task]
    if kind == "cls":
        return build_mae_classifier(args.arch, ckpt, num_classes, args.img_size, device, dropout=args.dropout,
                                    **adapter)
    if kind == "seg":
        model = build_mae_upernet(args.arch, ckpt, num_classes, args.img_size, device, **adapter)
        return apply_decoder(model, args.decoder, num_classes)
    builder = build_mae_fasterrcnn if kind == "det" else build_mae_maskrcnn
    return builder(args.arch, ckpt, num_classes, args.img_size, device, neck=args.neck, **adapter)
