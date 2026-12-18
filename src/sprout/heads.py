import torch
from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection.anchor_utils import (
    AnchorGenerator,
)

from downstream.dinov3_classifier import DINOv3Classifier
from downstream.dinov3_fpn_detector import (
    DEFAULT_ANCHOR_ASPECT_RATIOS,
    DEFAULT_ANCHOR_SIZES,
    DINOv3DetectionBackbone,
    build_neck,
)
from downstream.dinov3_upernet import DINOv3UperNet
from sprout.backbone import DEFAULT_TIME_STEP, SIZE_CONFIGS, SproutEncoder, build_sprout_backbone


def _build_and_adapt_backbone(
    arch,
    checkpoint_path,
    time_step,
    device,
    freeze_backbone,
):
    backbone = build_sprout_backbone(
        arch, checkpoint_path, device, time_step=time_step
    )
    backbone.requires_grad_(not freeze_backbone)
    backbone.train()
    return backbone


def build_sprout_classifier(
    arch,
    checkpoint_path,
    num_classes,
    device,
    freeze_backbone=False,
    dropout=0.0,
    time_step=DEFAULT_TIME_STEP,
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        time_step,
        device,
        freeze_backbone,
    )
    return DINOv3Classifier(
        backbone, num_classes=num_classes, dropout=dropout
    ).to(device)


def build_sprout_upernet(
    arch,
    checkpoint_path,
    num_classes,
    img_size,
    device,
    freeze_backbone=False,
    time_step=DEFAULT_TIME_STEP,
    reinit_stem=False,
    reinit_transformer=False,
    freeze_part=None,
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        time_step,
        device,
        freeze_backbone,
    )
    _apply_stem_ablation(
        backbone, arch, time_step, freeze_part, reinit_stem,
        full_finetune=not freeze_backbone,
        reinit_transformer=reinit_transformer,
    )
    return DINOv3UperNet(
        backbone, num_classes=num_classes, img_size=img_size
    ).to(device)


def _chunk_intermediate_layers(backbone, chunk):
    whole = backbone.get_intermediate_layers

    def cat(parts):
        if isinstance(parts[0], torch.Tensor):
            return torch.cat(parts)
        return type(parts[0])(cat(list(p)) for p in zip(*parts))

    def chunked(x, *args, **kwargs):
        if x.shape[0] <= chunk:
            return whole(x, *args, **kwargs)
        return cat([whole(c, *args, **kwargs) for c in x.split(chunk)])

    backbone.get_intermediate_layers = chunked


def _apply_stem_ablation(backbone, arch, time_step, freeze_part, reinit_stem, full_finetune,
                         reinit_transformer=False):
    assert full_finetune or not (freeze_part or reinit_stem or reinit_transformer), \
        "stem tests are for full fine-tuning only"
    if reinit_stem or reinit_transformer:
        fresh = SproutEncoder(**SIZE_CONFIGS[arch], time_step=time_step)
    if reinit_stem:
        backbone.input_blocks.load_state_dict(fresh.input_blocks.state_dict())
    if reinit_transformer:
        backbone.transformer.load_state_dict(fresh.transformer.state_dict())
    if freeze_part:
        frozen = {"stem": backbone.input_blocks, "transformer": backbone.transformer}[freeze_part]
        frozen.requires_grad_(False)
        backbone.time_embed.requires_grad_(False)


def build_sprout_fasterrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    time_step=DEFAULT_TIME_STEP,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    backbone_chunk=0,
    freeze_part=None,
    reinit_stem=False,
    reinit_transformer=False,
    neck="multilayer",
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        time_step,
        device,
        freeze_backbone,
    )
    if backbone_chunk:
        assert freeze_backbone
        _chunk_intermediate_layers(backbone, backbone_chunk)
    _apply_stem_ablation(
        backbone, arch, time_step, freeze_part, reinit_stem,
        full_finetune=not freeze_backbone,
        reinit_transformer=reinit_transformer,
    )

    det_backbone = DINOv3DetectionBackbone(backbone)
    fpn = build_neck(det_backbone, neck, fpn_out_channels).to(device)
    for p in fpn.fpn.parameters():
        p.requires_grad = True

    num_levels = (
        len(det_backbone.feature_indices) + 1
    )
    aspect_ratios = anchor_aspect_ratios * num_levels
    anchor_gen = AnchorGenerator(
        sizes=anchor_sizes, aspect_ratios=aspect_ratios
    )

    model = FasterRCNN(
        backbone=fpn,
        num_classes=num_fg_classes + 1,
        rpn_anchor_generator=anchor_gen,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        min_size=img_size,
        max_size=img_size,
    ).to(device)
    return model


def build_sprout_maskrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    time_step=DEFAULT_TIME_STEP,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    freeze_part=None,
    reinit_stem=False,
    reinit_transformer=False,
    neck="multilayer",
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        time_step,
        device,
        freeze_backbone,
    )
    _apply_stem_ablation(
        backbone, arch, time_step, freeze_part, reinit_stem,
        full_finetune=not freeze_backbone,
        reinit_transformer=reinit_transformer,
    )

    det_backbone = DINOv3DetectionBackbone(backbone)
    fpn = build_neck(det_backbone, neck, fpn_out_channels).to(device)
    for p in fpn.fpn.parameters():
        p.requires_grad = True

    num_levels = len(det_backbone.feature_indices) + 1
    aspect_ratios = anchor_aspect_ratios * num_levels
    anchor_gen = AnchorGenerator(
        sizes=anchor_sizes, aspect_ratios=aspect_ratios
    )

    model = MaskRCNN(
        backbone=fpn,
        num_classes=num_fg_classes + 1,
        rpn_anchor_generator=anchor_gen,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        min_size=img_size,
        max_size=img_size,
    ).to(device)
    return model


class SproutFullSeg(torch.nn.Module):

    def __init__(self, unet, num_classes, time_step, freeze_backbone=False):
        super().__init__()
        self.time_step, self.freeze_backbone = time_step, freeze_backbone
        self.backbone = unet
        self.decode_head = torch.nn.Conv2d(unet.out[0].num_channels, num_classes, 1)

    def forward(self, x):
        t = torch.full((x.shape[0],), self.time_step, device=x.device, dtype=torch.long)
        if self.freeze_backbone:
            with torch.no_grad():
                feats = self.backbone(x, t)
            return self.decode_head(feats)
        return self.decode_head(self.backbone(x, t))


def build_sprout_full_seg(arch, checkpoint_path, num_classes, device, time_step=DEFAULT_TIME_STEP, pretrained=True,
                          freeze_backbone=False):
    from sprout.full_unet import UNetModel
    assert arch == "vit_base", "only SPROUT-B (config sprout-B-seg.yaml) is wired up"
    cfg = SIZE_CONFIGS[arch]
    unet = UNetModel(
        image_size=cfg["image_size"], in_channels=3, model_channels=cfg["model_channels"],
        attention_resolutions=[8, 16], num_res_blocks=list(cfg["num_res_blocks"]), channel_mult=list(cfg["channel_mult"]),
        num_heads=8, use_spatial_transformer=True, context_dim=cfg["context_dim"], transformer_depth=1,
        use_checkpoint=cfg["use_checkpoint"], resblock_updown=True, use_scale_shift_norm=True,
        dit_depth=cfg["dit_depth"], dit_num_heads=cfg["dit_num_heads"], dit_dim=cfg["dit_dim"], num_classes=num_classes)
    if pretrained:
        raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        raw = raw.get("state_dict", raw)
        pre = "model.diffusion_model."
        w = {k[len(pre):]: v for k, v in raw.items() if k.startswith(pre)}
        own = unet.state_dict()
        keep = {k: v for k, v in w.items() if k in own and own[k].shape == v.shape}
        missing, unexpected = unet.load_state_dict(keep, strict=False)
        skipped = sorted(k for k in w if k not in keep)
        print(f"SPROUT full: loaded {len(keep)} tensors; not loaded from checkpoint: {skipped}; not in checkpoint: {missing}")
        assert not unexpected and set(missing) <= {"out.2.weight", "out.2.bias"}, f"unexpected checkpoint mismatch: {missing}"
    ch = unet.out[2].in_channels
    unet.out = torch.nn.Sequential(unet.out[0], torch.nn.SiLU())
    unet.out[0].num_channels = ch
    model = SproutFullSeg(unet, num_classes, time_step, freeze_backbone).to(device)
    if freeze_backbone:
        model.backbone.requires_grad_(False)
        model.backbone.eval()
    return model
