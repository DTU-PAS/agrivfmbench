import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiLevelNeck(nn.Module):

    def __init__(self, in_channels, out_channels, scales):
        super().__init__()
        assert len(in_channels) == len(scales)
        self.scales = scales
        self.lateral_convs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_ch, out_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for in_ch in in_channels
            ]
        )

    def forward(self, inputs):
        assert len(inputs) == len(self.scales)
        outs = []
        for feat, conv, scale in zip(inputs, self.lateral_convs, self.scales):
            feat = conv(feat)
            if scale == 1.0:
                outs.append(feat)
            else:
                h, w = feat.shape[2:]
                outs.append(
                    F.interpolate(
                        feat,
                        size=(int(h * scale), int(w * scale)),
                        mode="bilinear",
                        align_corners=False,
                    )
                )
        return tuple(outs)


class PPM(nn.Module):

    def __init__(self, in_channels, out_channels, pool_scales):
        super().__init__()
        self.stages = nn.ModuleList(
            [
                nn.Sequential(
                    nn.AdaptiveAvgPool2d(scale),
                    nn.Conv2d(
                        in_channels, out_channels, kernel_size=1, bias=False
                    ),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
                for scale in pool_scales
            ]
        )

    def forward(self, x):
        outs = []
        for stage in self.stages:
            pooled = stage(x)
            outs.append(
                F.interpolate(
                    pooled,
                    size=x.shape[2:],
                    mode="bilinear",
                    align_corners=False,
                )
            )
        return outs


class ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UPerHead(nn.Module):

    def __init__(
        self,
        in_channels,
        in_index,
        pool_scales,
        channels,
        num_classes,
        dropout_ratio=0.1,
        align_corners=False,
    ):
        super().__init__()
        self.in_index = in_index
        self.align_corners = align_corners

        self.ppm = PPM(
            in_channels=in_channels[-1],
            out_channels=channels,
            pool_scales=pool_scales,
        )
        ppm_out_channels = in_channels[-1] + len(pool_scales) * channels
        self.ppm_bottleneck = ConvBNReLU(ppm_out_channels, channels)

        self.lateral_convs = nn.ModuleList(
            [
                ConvBNReLU(in_ch, channels, kernel_size=1, padding=0)
                for in_ch in in_channels[:-1]
            ]
        )
        self.fpn_convs = nn.ModuleList(
            [ConvBNReLU(channels, channels) for _ in in_channels[:-1]]
        )

        num_levels = len(in_channels)
        self.fusion_conv = ConvBNReLU(channels * num_levels, channels)
        self.dropout = nn.Dropout2d(dropout_ratio)
        self.cls_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, inputs):
        feats = [inputs[i] for i in self.in_index]

        ppm_outs = self.ppm(feats[-1])
        ppm_out = torch.cat([feats[-1]] + ppm_outs, dim=1)
        ppm_out = self.ppm_bottleneck(ppm_out)

        laterals = [conv(f) for conv, f in zip(self.lateral_convs, feats[:-1])]

        fpn_outs = []
        prev = ppm_out
        for lateral, fpn_conv in zip(
            reversed(laterals), reversed(self.fpn_convs)
        ):
            prev = F.interpolate(
                prev,
                size=lateral.shape[2:],
                mode="bilinear",
                align_corners=self.align_corners,
            )
            prev = prev + lateral
            fpn_outs.append(fpn_conv(prev))
        fpn_outs = fpn_outs[::-1]

        target_size = fpn_outs[0].shape[2:]
        upsampled = [
            F.interpolate(
                f,
                size=target_size,
                mode="bilinear",
                align_corners=self.align_corners,
            )
            for f in fpn_outs
        ]
        upsampled.append(
            F.interpolate(
                ppm_out,
                size=target_size,
                mode="bilinear",
                align_corners=self.align_corners,
            )
        )

        fused = torch.cat(upsampled, dim=1)
        fused = self.fusion_conv(fused)
        fused = self.dropout(fused)
        return self.cls_seg(fused)
