from engine.common import TASK_KIND
from engine.options import VIT_DECODERS, add_decoder, add_neck, apply_decoder

from timm_vit.backbone import TIMM_MODELS
from timm_vit.heads import build_timm_classifier, build_timm_fasterrcnn, build_timm_maskrcnn, build_timm_upernet


def add_args(p, task):
    p.add_argument("--checkpoint-path", default="pretrained",
                   help="'pretrained' (hub weights), 'random', or a local weights file")
    p.add_argument("--arch", required=True, choices=list(TIMM_MODELS))
    kind = TASK_KIND[task]
    if kind == "seg":
        add_decoder(p, VIT_DECODERS)
    elif kind in ("det", "inst"):
        add_neck(p)


def check(args, task):
    if args.img_size % 16:
        raise ValueError(f"--img-size must be a multiple of 16 (patch size); got {args.img_size}")


def norm(args):
    return TIMM_MODELS[args.arch][1]


def build(args, task, num_classes, device, checkpoint=None):
    ckpt = checkpoint or args.checkpoint_path
    kind = TASK_KIND[task]
    if kind == "cls":
        return build_timm_classifier(args.arch, ckpt, num_classes, device, freeze_backbone=args.freeze_backbone,
                                     dropout=args.dropout, img_size=args.img_size)
    if kind == "seg":
        model = build_timm_upernet(args.arch, ckpt, num_classes, args.img_size, device,
                                   freeze_backbone=args.freeze_backbone)
        return apply_decoder(model, args.decoder, num_classes)
    builder = build_timm_fasterrcnn if kind == "det" else build_timm_maskrcnn
    return builder(args.arch, ckpt, num_classes, args.img_size, device, freeze_backbone=args.freeze_backbone,
                   neck=args.neck)
