from collections import OrderedDict

import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork, LastLevelMaxPool

from convnext.backbone import build_convnext_backbone
from downstream.dinov3_classifier import DINOv3Classifier
from downstream.dinov3_fpn_detector import DEFAULT_ANCHOR_ASPECT_RATIOS, DEFAULT_ANCHOR_SIZES
from downstream.upernet import UPerHead


class PyramidUperNet(nn.Module):

    def __init__(self, backbone, num_classes, img_size, channels=512, pool_scales=(1, 2, 3, 6)):
        super().__init__()
        self.backbone = backbone
        self.img_size = img_size
        self.decode_head = UPerHead(in_channels=list(backbone.pyramid_channels), in_index=[0, 1, 2, 3],
                                    pool_scales=pool_scales, channels=channels, dropout_ratio=0.1,
                                    num_classes=num_classes, align_corners=False)

    def forward(self, x):
        logits = self.decode_head(self.backbone.pyramid(x))
        return F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)


class _PyramidBody(nn.Module):

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        return OrderedDict((str(i), f) for i, f in enumerate(self.backbone.pyramid(x)))


class PyramidFPN(nn.Module):

    def __init__(self, backbone, fpn_out_channels=256):
        super().__init__()
        self.body = _PyramidBody(backbone)
        self.fpn = FeaturePyramidNetwork(in_channels_list=list(backbone.pyramid_channels), out_channels=fpn_out_channels,
                                         extra_blocks=LastLevelMaxPool())
        self.out_channels = fpn_out_channels

    def forward(self, x):
        return self.fpn(self.body(x))


def _build_backbone(arch, checkpoint_path, img_size, device, freeze_backbone):
    backbone = build_convnext_backbone(arch, checkpoint_path, img_size=img_size, device=device)
    backbone.requires_grad_(not freeze_backbone)
    backbone.train()
    return backbone


def _fpn_and_anchors(backbone, fpn_out_channels, anchor_sizes, anchor_aspect_ratios, device):
    fpn = PyramidFPN(backbone, fpn_out_channels=fpn_out_channels).to(device)
    for p in fpn.fpn.parameters():
        p.requires_grad = True
    return fpn, AnchorGenerator(sizes=anchor_sizes, aspect_ratios=anchor_aspect_ratios * 5)


def build_convnext_classifier(arch, checkpoint_path, num_classes, device, freeze_backbone=False, dropout=0.0,
                              img_size=224):
    backbone = _build_backbone(arch, checkpoint_path, img_size, device, freeze_backbone)
    return DINOv3Classifier(backbone, num_classes=num_classes, dropout=dropout).to(device)


def build_convnext_upernet(arch, checkpoint_path, num_classes, img_size, device, freeze_backbone=False):
    backbone = _build_backbone(arch, checkpoint_path, img_size, device, freeze_backbone)
    return PyramidUperNet(backbone, num_classes=num_classes, img_size=img_size).to(device)


def _rcnn(cls, arch, checkpoint_path, num_fg_classes, img_size, device, freeze_backbone, fpn_out_channels,
          anchor_sizes, anchor_aspect_ratios):
    backbone = _build_backbone(arch, checkpoint_path, img_size, device, freeze_backbone)
    fpn, anchor_gen = _fpn_and_anchors(backbone, fpn_out_channels, anchor_sizes, anchor_aspect_ratios, device)
    return cls(
        backbone=fpn,
        num_classes=num_fg_classes + 1,
        rpn_anchor_generator=anchor_gen,
        image_mean=[0.0, 0.0, 0.0],
        image_std=[1.0, 1.0, 1.0],
        min_size=img_size,
        max_size=img_size,
    ).to(device)


def build_convnext_fasterrcnn(arch, checkpoint_path, num_fg_classes, img_size, device, freeze_backbone=False,
                              fpn_out_channels=256, anchor_sizes=DEFAULT_ANCHOR_SIZES,
                              anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS):
    return _rcnn(FasterRCNN, arch, checkpoint_path, num_fg_classes, img_size, device, freeze_backbone,
                 fpn_out_channels, anchor_sizes, anchor_aspect_ratios)


def build_convnext_maskrcnn(arch, checkpoint_path, num_fg_classes, img_size, device, freeze_backbone=False,
                            fpn_out_channels=256, anchor_sizes=DEFAULT_ANCHOR_SIZES,
                            anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS):
    return _rcnn(MaskRCNN, arch, checkpoint_path, num_fg_classes, img_size, device, freeze_backbone,
                 fpn_out_channels, anchor_sizes, anchor_aspect_ratios)
