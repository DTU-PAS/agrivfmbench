from engine.common import TASK_KIND
from engine.options import VIT_DECODERS, add_decoder, add_neck, apply_decoder

from sprout.backbone import DEFAULT_TIME_STEP
from sprout.heads import (
    build_sprout_classifier,
    build_sprout_fasterrcnn,
    build_sprout_full_seg,
    build_sprout_maskrcnn,
    build_sprout_upernet,
)


def add_args(p, task):
    p.add_argument("--checkpoint-path", required=True, help="'random', or a raw SPROUT-{B,L}_step=*.ckpt")
    p.add_argument("--arch", default="vit_base", choices=["vit_base", "vit_large", "vit_small"],
                   help="vit_base=SPROUT-B, vit_large=SPROUT-L")
    p.add_argument("--time-step", type=int, default=DEFAULT_TIME_STEP,
                   help="fixed diffusion timestep the backbone is run at")
    kind = TASK_KIND[task]
    if kind == "cls":
        return
    p.add_argument("--freeze-part", choices=["stem", "transformer"], default=None,
                   help="full fine-tuning with one half of the backbone frozen: the CNN stem or the DiT transformer")
    p.add_argument("--reinit-stem", action="store_true", help="replace the pretrained CNN stem with a fresh one")
    p.add_argument("--reinit-transformer", action="store_true",
                   help="replace the pretrained DiT transformer with a fresh one (stem stays pretrained)")
    if kind == "seg":
        add_decoder(p, VIT_DECODERS)
        p.add_argument("--full-model", action="store_true",
                       help="SPROUT as released for segmentation: the whole pretrained U-DiT with its up-path and a "
                            "1x1 class conv, instead of the trunk with the UPerNet head")
    else:
        add_neck(p)
    if kind == "det":
        p.add_argument("--backbone-chunk", type=int, default=0,
                       help="run the backbone on at most this many images at a time (same output, less memory); "
                            "0 = whole batch")


def check(args, task):
    if args.img_size % 16:
        raise ValueError(f"--img-size must be a multiple of 16; got {args.img_size}")
    if getattr(args, "full_model", False):
        assert not (args.reinit_stem or args.reinit_transformer or args.freeze_part), \
            "--full-model: full fine-tuning or --freeze-backbone only"


def norm(args):
    return "imagenet"


def build(args, task, num_classes, device, checkpoint=None):
    ckpt = checkpoint or args.checkpoint_path
    kind = TASK_KIND[task]
    common = dict(freeze_backbone=args.freeze_backbone, time_step=args.time_step)
    if kind == "cls":
        return build_sprout_classifier(args.arch, ckpt, num_classes, device, dropout=args.dropout, **common)
    parts = dict(freeze_part=args.freeze_part, reinit_stem=args.reinit_stem, reinit_transformer=args.reinit_transformer)
    if kind == "seg":
        if args.full_model:
            model = build_sprout_full_seg(args.arch, ckpt, num_classes, device, **common)
        else:
            model = build_sprout_upernet(args.arch, ckpt, num_classes, args.img_size, device, **common, **parts)
        return apply_decoder(model, args.decoder, num_classes)
    if kind == "det":
        return build_sprout_fasterrcnn(args.arch, ckpt, num_classes, args.img_size, device, neck=args.neck,
                                       backbone_chunk=args.backbone_chunk, **common, **parts)
    return build_sprout_maskrcnn(args.arch, ckpt, num_classes, args.img_size, device, neck=args.neck, **common, **parts)
