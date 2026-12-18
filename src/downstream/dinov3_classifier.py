import torch.nn as nn

from adapters.adaptformer import apply_adaptformer
from eval.backbone_loading import (
    adapter_sidecar_config,
    assert_finite,
    build_backbone,
    load_checkpoint,
)


class DINOv3Classifier(nn.Module):
    def __init__(self, backbone, num_classes, dropout=0.0):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x):
        _, cls_token = self.backbone.get_intermediate_layers(
            x,
            n=1,
            reshape=False,
            return_class_token=True,
            norm=True,
        )[0]
        return self.head(self.dropout(cls_token))


def build_dinov3_classifier(
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    num_classes,
    checkpoint_path,
    device,
    freeze_backbone=False,
    dropout=0.0,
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
    backbone.train()

    model = DINOv3Classifier(
        backbone, num_classes=num_classes, dropout=dropout
    ).to(device)
    return model
