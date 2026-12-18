from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection.anchor_utils import (
    AnchorGenerator,
)

from adapters.peft_utils import freeze_backbone_for_peft
from downstream.dinov3_classifier import DINOv3Classifier
from downstream.dinov3_fpn_detector import (
    DEFAULT_ANCHOR_ASPECT_RATIOS,
    DEFAULT_ANCHOR_SIZES,
    DINOv3DetectionBackbone,
    build_neck,
)
from downstream.dinov3_upernet import DINOv3UperNet
from mae.backbone import build_mae_backbone


def _build_and_adapt_backbone(
    arch,
    checkpoint_path,
    img_size,
    device,
    freeze_backbone,
    train_adapter,
    adapter_dim,
    adapter_only,
):
    backbone = build_mae_backbone(
        arch,
        checkpoint_path,
        device,
        img_size=img_size,
        train_adapter=train_adapter,
        adapter_dim=adapter_dim,
    )
    if adapter_only:
        assert train_adapter, (
            "adapter_only=True needs train_adapter=True (nothing to selectively train otherwise)"
        )
        freeze_backbone_for_peft(
            backbone, train_lora=False, train_adapter=True, train_norm=False
        )
    else:
        backbone.requires_grad_(not freeze_backbone)
    backbone.train()
    return backbone


def build_mae_classifier(
    arch,
    checkpoint_path,
    num_classes,
    img_size,
    device,
    freeze_backbone=False,
    train_adapter=False,
    adapter_dim=512,
    adapter_only=False,
    dropout=0.0,
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        img_size,
        device,
        freeze_backbone,
        train_adapter,
        adapter_dim,
        adapter_only,
    )
    return DINOv3Classifier(
        backbone, num_classes=num_classes, dropout=dropout
    ).to(device)


def build_mae_upernet(
    arch,
    checkpoint_path,
    num_classes,
    img_size,
    device,
    freeze_backbone=False,
    train_adapter=False,
    adapter_dim=512,
    adapter_only=False,
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        img_size,
        device,
        freeze_backbone,
        train_adapter,
        adapter_dim,
        adapter_only,
    )
    return DINOv3UperNet(
        backbone, num_classes=num_classes, img_size=img_size
    ).to(device)


def build_mae_fasterrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    train_adapter=False,
    adapter_dim=512,
    adapter_only=False,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    neck="multilayer",
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        img_size,
        device,
        freeze_backbone,
        train_adapter,
        adapter_dim,
        adapter_only,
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
        size_divisible=16,
    ).to(device)
    return model


def build_mae_maskrcnn(
    arch,
    checkpoint_path,
    num_fg_classes,
    img_size,
    device,
    freeze_backbone=False,
    fpn_out_channels=256,
    train_adapter=False,
    adapter_dim=512,
    adapter_only=False,
    anchor_sizes=DEFAULT_ANCHOR_SIZES,
    anchor_aspect_ratios=DEFAULT_ANCHOR_ASPECT_RATIOS,
    neck="multilayer",
):
    backbone = _build_and_adapt_backbone(
        arch,
        checkpoint_path,
        img_size,
        device,
        freeze_backbone,
        train_adapter,
        adapter_dim,
        adapter_only,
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
        size_divisible=16,
    ).to(device)
    return model
