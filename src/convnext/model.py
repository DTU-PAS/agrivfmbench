from engine.common import TASK_KIND
from engine.options import add_decoder, apply_decoder

from convnext.backbone import CONVNEXT_MODELS
from convnext.heads import (
    build_convnext_classifier,
    build_convnext_fasterrcnn,
    build_convnext_maskrcnn,
    build_convnext_upernet,
)


def add_args(p, task):
    p.add_argument("--checkpoint-path", default="pretrained",
                   help="'pretrained' (hub weights), 'random', or a local weights file")
    p.add_argument("--arch", required=True, choices=list(CONVNEXT_MODELS))
    if TASK_KIND[task] == "seg":
        add_decoder(p, ["upernet", "segformer"])


def check(args, task):
    if TASK_KIND[task] != "cls" and args.img_size % 32:
        raise ValueError(f"--img-size must be a multiple of 32 (ConvNeXt total stride); got {args.img_size}")


def norm(args):
    return CONVNEXT_MODELS[args.arch][1]


def build(args, task, num_classes, device, checkpoint=None):
    ckpt = checkpoint or args.checkpoint_path
    kind = TASK_KIND[task]
    if kind == "cls":
        return build_convnext_classifier(args.arch, ckpt, num_classes, device, freeze_backbone=args.freeze_backbone,
                                         dropout=args.dropout, img_size=args.img_size)
    if kind == "seg":
        model = build_convnext_upernet(args.arch, ckpt, num_classes, args.img_size, device,
                                       freeze_backbone=args.freeze_backbone)
        return apply_decoder(model, args.decoder, num_classes)
    builder = build_convnext_fasterrcnn if kind == "det" else build_convnext_maskrcnn
    return builder(args.arch, ckpt, num_classes, args.img_size, device, freeze_backbone=args.freeze_backbone)
