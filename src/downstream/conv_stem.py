import torch
import torch.nn as nn
import torch.nn.functional as F

from sprout.backbone import DEFAULT_TIME_STEP, SIZE_CONFIGS, _build_input_blocks
from sprout.unet_stem import linear, timestep_embedding


class ConvStem(nn.Module):
    def __init__(self, embed_dim, input="full", patch_size=16, time_step=DEFAULT_TIME_STEP, zero_init=True, out_norm=False):
        super().__init__()
        assert input in ("full", "patch")
        cfg = SIZE_CONFIGS["vit_base"]
        time_dim = cfg["dit_dim"]
        self.model_channels, self.time_step = cfg["model_channels"], time_step
        self.input, self.patch_size = input, patch_size
        self.time_embed = nn.Sequential(
            linear(self.model_channels, time_dim), nn.SiLU(), linear(time_dim, time_dim))
        self.input_blocks, ch = _build_input_blocks(
            self.model_channels, cfg["channel_mult"], cfg["num_res_blocks"], time_dim,
            cfg["use_checkpoint"], cfg["use_scale_shift_norm"], in_channels=cfg["in_channels"])
        assert 2 ** (len(cfg["channel_mult"]) - 1) == patch_size
        self.proj = nn.Conv2d(ch, embed_dim, 1)
        self.out_norm = nn.LayerNorm(embed_dim) if out_norm else None
        if zero_init:
            nn.init.zeros_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        if self.input == "patch":
            x = F.interpolate(F.avg_pool2d(x, self.patch_size), scale_factor=self.patch_size, mode="nearest")
        t = torch.full((x.shape[0],), self.time_step, device=x.device, dtype=torch.long)
        emb = self.time_embed(timestep_embedding(t, self.model_channels))
        h = x
        for module in self.input_blocks:
            h = module(h, emb)
        h = self.proj(h)
        if self.out_norm is not None:
            h = self.out_norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return h


def attach_conv_stem(vit, where, input="full", out_norm=False):
    assert where in ("tokens", "head", "replace")
    device = next(vit.parameters()).device
    vit.conv_stem = ConvStem(vit.embed_dim, input=input, patch_size=vit.patch_size, zero_init=where != "replace", out_norm=out_norm).to(device)
    vit.conv_stem_where = where
    if where == "tokens":
        vit.patch_embed.register_forward_hook(
            lambda _, inp, out: out + vit.conv_stem(inp[0]).permute(0, 2, 3, 1).to(out.dtype))
    elif where == "replace":
        vit.patch_embed.register_forward_hook(
            lambda _, inp, out: vit.conv_stem(inp[0]).permute(0, 2, 3, 1).to(out.dtype))
    return vit.conv_stem
