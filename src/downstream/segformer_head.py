import torch
import torch.nn as nn
import torch.nn.functional as F

from downstream.dpt_head import head_in_channels


class SegFormerHead(nn.Module):
    def __init__(self, in_channels, num_classes, embed_dim=256, dropout=0.1):
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(c, embed_dim, kernel_size=1) for c in in_channels])
        self.fuse = nn.Sequential(
            nn.Conv2d(embed_dim * len(in_channels), embed_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout)
        self.cls_seg = nn.Conv2d(embed_dim, num_classes, kernel_size=1)

    def forward(self, feats):
        size = feats[0].shape[2:]
        x = [F.interpolate(p(f), size=size, mode="bilinear", align_corners=False) for p, f in zip(self.proj, feats)]
        return self.cls_seg(self.dropout(self.fuse(torch.cat(x, dim=1))))


def to_seg_segformer_model(seg_model, num_classes, embed_dim=256):
    chans = head_in_channels(seg_model)
    assert chans and len(chans) == 4, "unexpected decode head"
    dev = next(seg_model.parameters()).device
    seg_model.decode_head = SegFormerHead(chans, num_classes, embed_dim).to(dev)
    return seg_model


class SimpleFeaturePyramid(nn.Module):

    def __init__(self, d):
        super().__init__()
        from downstream.dinov3_fpn_detector import LayerNorm2d
        self.out_channels = [d // 4, d // 2, d, d]
        self.scales = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(d, d // 2, 2, stride=2), LayerNorm2d(d // 2), nn.GELU(),
                          nn.ConvTranspose2d(d // 2, d // 4, 2, stride=2)),
            nn.ConvTranspose2d(d, d // 2, 2, stride=2),
            nn.Identity(),
            nn.MaxPool2d(2, stride=2),
        ])

    def forward(self, feats):
        last = feats[-1]
        return [m(last) for m in self.scales]


def to_seg_segformer_vitdet_model(seg_model, num_classes, embed_dim=256):
    assert hasattr(seg_model, "neck") and not hasattr(seg_model.backbone, "pyramid_channels"), "ViT segmentation models only"
    dev = next(seg_model.parameters()).device
    seg_model.neck = SimpleFeaturePyramid(seg_model.backbone.embed_dim).to(dev)
    seg_model.decode_head = SegFormerHead(seg_model.neck.out_channels, num_classes, embed_dim).to(dev)
    return seg_model
