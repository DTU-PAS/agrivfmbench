import torch.nn as nn
import torch.nn.functional as F

from adapters.adaptformer import apply_adaptformer
from downstream.conv_stem import attach_conv_stem
from downstream.upernet import MultiLevelNeck, UPerHead
from eval.backbone_loading import (
    adapter_sidecar_config,
    assert_finite,
    build_backbone,
    load_checkpoint,
)


def compute_feature_indices(depth):
    return (
        depth // 4 - 1,
        depth // 2 - 1,
        3 * depth // 4 - 1,
        depth - 1,
    )


class DINOv3UperNet(nn.Module):

    def __init__(
        self,
        backbone,
        num_classes,
        img_size,
        channels=512,
        pool_scales=(1, 2, 3, 6),
    ):
        super().__init__()
        self.backbone = backbone
        self.img_size = img_size
        depth = len(backbone.blocks)
        self.feature_indices = compute_feature_indices(depth)
        embed_dim = backbone.embed_dim

        self.neck = MultiLevelNeck(
            in_channels=[embed_dim] * 4,
            out_channels=embed_dim,
            scales=[4, 2, 1, 0.5],
        )
        self.decode_head = UPerHead(
            in_channels=[embed_dim] * 4,
            in_index=[0, 1, 2, 3],
            pool_scales=pool_scales,
            channels=channels,
            dropout_ratio=0.1,
            num_classes=num_classes,
            align_corners=False,
        )

    def forward(self, x):
        feats = self.backbone.get_intermediate_layers(
            x,
            n=list(self.feature_indices),
            reshape=True,
            return_class_token=False,
            norm=True,
        )
        feats = self.neck(feats)
        logits = self.decode_head(feats)
        return F.interpolate(
            logits, size=x.shape[-2:], mode="bilinear", align_corners=False
        )


def build_dinov3_upernet(
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    num_classes,
    checkpoint_path,
    device,
    freeze_backbone=False,
    conv_stem=None,
    conv_stem_input="full",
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
        assert conv_stem == "replace" and not freeze_backbone
        attach_conv_stem(backbone, conv_stem, conv_stem_input)
    backbone.train()

    model = DINOv3UperNet(
        backbone, num_classes=num_classes, img_size=img_size
    ).to(device)
    return model
