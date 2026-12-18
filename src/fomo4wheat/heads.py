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
from downstream.exact_rcnn_geometry import use_exact_geometry
from fomo4wheat.backbone import build_fomo4wheat_backbone


def _build_and_adapt_backbone(
    arch, checkpoint_path, device, freeze_backbone
):
    backbone = build_fomo4wheat_backbone(arch, checkpoint_path, device=device)
    backbone.requires_grad_(not freeze_backbone)
    backbone.train()
    return backbone


def build_fomo4wheat_classifier(
    arch,
    checkpoint_path,
    num_classes,
    device,
    freeze_backbone=False,
    dropout=0.0,
):
    backbone = _build_and_adapt_backbone(
        arch, checkpoint_path, device, freeze_backbone
    )
    return DINOv3Classifier(
        backbone, num_classes=num_classes, dropout=dropout
    ).to(device)


def build_fomo4wheat_upernet(
    arch,
    checkpoint_path,
    num_classes,
    img_size,
    device,
    freeze_backbone=False,
):
    backbone = _build_and_adapt_backbone(
        arch, checkpoint_path, device, freeze_backbone
    )
    return DINOv3UperNet(
        backbone, num_classes=num_classes, img_size=img_size
    ).to(device)


def build_fomo4wheat_fasterrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    neck="multilayer",
    box_detections_per_img=100,
):
    backbone = _build_and_adapt_backbone(
        arch, checkpoint_path, device, freeze_backbone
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
        size_divisible=14,
        box_detections_per_img=box_detections_per_img,
    ).to(device)
    use_exact_geometry(model)
    return model


def build_fomo4wheat_maskrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    neck="multilayer",
):
    backbone = _build_and_adapt_backbone(
        arch, checkpoint_path, device, freeze_backbone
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
        size_divisible=14,
    ).to(device)
    use_exact_geometry(model)
    return model
