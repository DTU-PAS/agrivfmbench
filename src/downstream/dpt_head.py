
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvUnit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class FusionBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.rcu1, self.rcu2 = ResidualConvUnit(c), ResidualConvUnit(c)
        self.out = nn.Conv2d(c, c, 1)

    def forward(self, x, skip=None):
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=True)
            x = x + self.rcu1(skip)
        x = self.rcu2(x)
        return self.out(F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True))


class DPTDepthHead(nn.Module):
    def __init__(self, in_channels, features=256, init_log_depth=0.0, out_channels=1):
        super().__init__()
        self.proj = nn.ModuleList(nn.Conv2d(c, features, 3, padding=1, bias=False) for c in in_channels)
        self.fuse = nn.ModuleList(FusionBlock(features) for _ in in_channels)
        self.head = nn.Sequential(
            nn.Conv2d(features, features // 2, 3, padding=1), nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(features // 2, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, out_channels, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, init_log_depth)

    def forward(self, feats):
        p = [proj(f) for proj, f in zip(self.proj, feats)]
        x = self.fuse[0](p[3])
        x = self.fuse[1](x, p[2])
        x = self.fuse[2](x, p[1])
        x = self.fuse[3](x, p[0])
        return self.head(x)


def head_in_channels(model):
    bb = model.backbone
    return list(bb.pyramid_channels) if hasattr(bb, "pyramid_channels") else [bb.embed_dim] * 4


def to_depth_model(seg_model, init_log_depth):
    chans = head_in_channels(seg_model)
    assert chans and len(chans) == 4, "unexpected decode head"
    dev = next(seg_model.parameters()).device
    seg_model.decode_head = DPTDepthHead(chans, 256, init_log_depth).to(dev)
    return seg_model
