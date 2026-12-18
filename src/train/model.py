from engine.common import TASK_KIND, str2bool
from engine.options import VIT_DECODERS, add_decoder, add_neck, apply_decoder

from downstream.dinov3_classifier import build_dinov3_classifier
from downstream.dinov3_fpn_detector import build_dinov3_fasterrcnn, build_dinov3_maskrcnn
from downstream.dinov3_upernet import build_dinov3_upernet


def add_args(p, task):
    p.add_argument("--checkpoint-path", required=True,
                   help="'random', a flat .pth (stock), or a DCP dir (continued-pretrained)")
    p.add_argument("--arch", default="vit_base", choices=["vit_large", "vit_base", "vit_small"])
    p.add_argument("--patch-size", type=int, default=16)
    p.add_argument("--n-storage-tokens", type=int, default=4)
    p.add_argument("--mask-k-bias", type=str2bool, default=True)
    kind = TASK_KIND[task]
    if kind == "cls":
        return
    if kind == "seg":
        add_decoder(p, VIT_DECODERS)
        stems = ["replace"]
    else:
        add_neck(p)
        stems = ["tokens", "head", "replace"]
    p.add_argument("--conv-stem", choices=stems, default=None,
                   help="full fine-tuning only: SPROUT-B's CNN stem (downstream/conv_stem.py), added to the patch "
                        "tokens, to the tapped features, or in place of the patch embedding")
    p.add_argument("--conv-stem-input", choices=["full", "patch"], default="full",
                   help="patch = equal-parameter control: the stem sees the image pooled to the patch grid")
    if kind == "inst":
        p.add_argument("--conv-stem-norm", type=str2bool, default=False, help="LayerNorm after the stem projection")
        p.add_argument("--conv-stem-head-lr", type=str2bool, default=False,
                       help="train the stem at the head learning rate instead of the backbone one")


def check(args, task):
    pass


def norm(args):
    return "imagenet"


def build(args, task, num_classes, device, checkpoint=None):
    common = (args.arch, args.patch_size, args.n_storage_tokens, args.mask_k_bias, args.img_size, num_classes,
              checkpoint or args.checkpoint_path, device)
    kind = TASK_KIND[task]
    if kind == "cls":
        return build_dinov3_classifier(*common, freeze_backbone=args.freeze_backbone, dropout=args.dropout)
    stem = dict(conv_stem=args.conv_stem, conv_stem_input=args.conv_stem_input)
    if kind == "seg":
        model = build_dinov3_upernet(*common, freeze_backbone=args.freeze_backbone, **stem)
        return apply_decoder(model, args.decoder, num_classes)
    if kind == "det":
        return build_dinov3_fasterrcnn(*common, freeze_backbone=args.freeze_backbone, neck=args.neck, **stem)
    return build_dinov3_maskrcnn(*common, freeze_backbone=args.freeze_backbone, neck=args.neck,
                                 conv_stem_norm=args.conv_stem_norm, **stem)
