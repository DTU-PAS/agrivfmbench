from engine.common import TASK_KIND
from engine.options import VIT_DECODERS, add_decoder, add_neck, apply_decoder

from lejepa.heads import (
    build_lejepa_classifier,
    build_lejepa_fasterrcnn,
    build_lejepa_maskrcnn,
    build_lejepa_upernet,
)


def add_args(p, task):
    p.add_argument("--checkpoint-path", required=True,
                   help="'random', or model.safetensors downloaded from OK-AI/lejepa-vitb16-pretrain-in1k")
    p.add_argument("--arch", default="vit_base", choices=["vit_base"])
    kind = TASK_KIND[task]
    if kind == "seg":
        add_decoder(p, VIT_DECODERS)
    elif kind in ("det", "inst"):
        add_neck(p)


def check(args, task):
    if args.img_size % 16:
        raise ValueError(f"--img-size must be a multiple of 16 (patch size); got {args.img_size}")


def norm(args):
    return "imagenet"


def build(args, task, num_classes, device, checkpoint=None):
    ckpt = checkpoint or args.checkpoint_path
    kind = TASK_KIND[task]
    if kind == "cls":
        return build_lejepa_classifier(args.arch, ckpt, num_classes, device, freeze_backbone=args.freeze_backbone,
                                       dropout=args.dropout)
    if kind == "seg":
        model = build_lejepa_upernet(args.arch, ckpt, num_classes, args.img_size, device,
                                     freeze_backbone=args.freeze_backbone)
        return apply_decoder(model, args.decoder, num_classes)
    builder = build_lejepa_fasterrcnn if kind == "det" else build_lejepa_maskrcnn
    return builder(args.arch, ckpt, num_classes, args.img_size, device, freeze_backbone=args.freeze_backbone,
                   neck=args.neck)
