from collections import OrderedDict

import torch.nn as nn
from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops.feature_pyramid_network import (
    FeaturePyramidNetwork,
    LastLevelMaxPool,
)

from adapters.adaptformer import apply_adaptformer
from downstream.conv_stem import attach_conv_stem
from downstream.dinov3_upernet import compute_feature_indices
from eval.backbone_loading import (
    adapter_sidecar_config,
    assert_finite,
    build_backbone,
    load_checkpoint,
)

DEFAULT_ANCHOR_SIZES = ((32,), (64,), (128,), (256,), (512,))
DEFAULT_ANCHOR_ASPECT_RATIOS = ((0.5, 1.0, 2.0),)


class DINOv3DetectionBackbone(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        depth = len(backbone.blocks)
        self.feature_indices = compute_feature_indices(depth)
        self.embed_dim = backbone.embed_dim

    def forward(self, x):
        feats = self.backbone.get_intermediate_layers(
            x,
            n=list(self.feature_indices),
            reshape=True,
            return_class_token=False,
            norm=True,
        )
        if getattr(self.backbone, "conv_stem_where", None) == "head":
            stem = self.backbone.conv_stem(x)
            feats = [f + stem.to(f.dtype) for f in feats]
        return OrderedDict((str(i), f) for i, f in enumerate(feats))


class DINOv3FPN(nn.Module):

    def __init__(self, backbone, fpn_out_channels=256):
        super().__init__()
        self.body = backbone
        num_outs = len(backbone.feature_indices)
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[backbone.embed_dim] * num_outs,
            out_channels=fpn_out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = (
            fpn_out_channels
        )

    def forward(self, x):
        return self.fpn(self.body(x))


class LayerNorm2d(nn.Module):

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=eps)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class DINOv3SimpleFPN(nn.Module):

    def __init__(self, backbone, fpn_out_channels=256):
        super().__init__()
        self.body = backbone
        d = backbone.embed_dim
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, stride=2), LayerNorm2d(d // 2), nn.GELU(),
                          nn.ConvTranspose2d(d // 2, d // 4, 2, stride=2)),
            nn.ConvTranspose2d(d, d // 2, 2, stride=2),
            nn.Identity(),
            nn.MaxPool2d(2, stride=2),
        ])
        self.fpn = FeaturePyramidNetwork(
            in_channels_list=[d // 4, d // 2, d, d],
            out_channels=fpn_out_channels,
            extra_blocks=LastLevelMaxPool(),
        )
        self.out_channels = fpn_out_channels

    def forward(self, x):
        last = list(self.body(x).values())[-1]
        return self.fpn(OrderedDict((str(i), m(last)) for i, m in enumerate(self.scales)))


def build_neck(det_backbone, neck, fpn_out_channels):
    if neck == "vitdet":
        return DINOv3SimpleFPN(det_backbone, fpn_out_channels=fpn_out_channels)
    assert neck == "multilayer", neck
    return DINOv3FPN(det_backbone, fpn_out_channels=fpn_out_channels)


def _build_backbone_fpn_and_anchors(
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    checkpoint_path,
    device,
    freeze_backbone,
    fpn_out_channels,
    anchor_sizes,
    anchor_aspect_ratios,
    conv_stem=None,
    conv_stem_input="full",
    conv_stem_norm=False,
    neck="multilayer",
):
    backbone = build_backbone(
        arch, patch_size, n_storage_tokens, mask_k_bias, img_size, device
    )
    pretrained_adapter = adapter_sidecar_config(checkpoint_path)
    if pretrained_adapter:
        apply_adaptformer(backbone, **pretrained_adapter)
    load_checkpoint(backbone, checkpoint_path)
    assert_finite(backbone, checkpoint_path)

    backbone.requires_grad_(not freeze_backbone)
    if conv_stem:
        assert not freeze_backbone
        attach_conv_stem(backbone, conv_stem, conv_stem_input, out_norm=conv_stem_norm)
    backbone.train()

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
    return fpn, anchor_gen


def build_dinov3_fasterrcnn(
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    num_fg_classes,
    checkpoint_path,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    conv_stem=None,
    conv_stem_input="full",
    neck="multilayer",
    box_detections_per_img=100,
):
    fpn, anchor_gen = _build_backbone_fpn_and_anchors(
        arch,
        patch_size,
        n_storage_tokens,
        mask_k_bias,
        img_size,
        checkpoint_path,
        device,
        freeze_backbone,
        fpn_out_channels,
        anchor_sizes,
        anchor_aspect_ratios,
        conv_stem,
        conv_stem_input,
        neck=neck,
    )
    model = FasterRCNN(
        backbone=fpn,
        num_classes=num_fg_classes + 1,
        rpn_anchor_generator=anchor_gen,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        min_size=img_size,
        max_size=img_size,
        box_detections_per_img=box_detections_per_img,
    ).to(device)
    return model


def build_dinov3_maskrcnn(
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    num_fg_classes,
    checkpoint_path,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    conv_stem=None,
    conv_stem_input="full",
    conv_stem_norm=False,
    neck="multilayer",
):
    fpn, anchor_gen = _build_backbone_fpn_and_anchors(
        arch,
        patch_size,
        n_storage_tokens,
        mask_k_bias,
        img_size,
        checkpoint_path,
        device,
        freeze_backbone,
        fpn_out_channels,
        anchor_sizes,
        anchor_aspect_ratios,
        conv_stem=conv_stem,
        conv_stem_input=conv_stem_input,
        conv_stem_norm=conv_stem_norm,
        neck=neck,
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
