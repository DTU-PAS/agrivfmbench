from functools import partial

import torch
import torch.nn as nn
from timm.layers import PatchEmbed
from timm.models.vision_transformer import Attention, Mlp

ARCH_CONFIGS = {
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12),
    "vit_large": dict(embed_dim=1024, depth=24, num_heads=16),
}
PATCH_SIZE = 16

MAE_CHECKPOINTS = {
    "mae (base, ImageNet)": dict(
        path="../checkpoints/mae_visualize_vit_base.pth",
        arch="vit_base",
        train_adapter=False,
    ),
    "mae (large, ImageNet)": dict(
        path="../checkpoints/mae_visualize_vit_large.pth",
        arch="vit_large",
        train_adapter=False,
    ),
    "agrimae": dict(
        path="../checkpoints/agrimae_vitb.pth",
        arch="vit_base",
        train_adapter=True,
        adapter_dim=512,
    ),
}


class FeatureGatedAdapter(nn.Module):

    def __init__(self, dim, bottleneck_dim=512):
        super().__init__()
        self.scale_out = 0.1
        self.down = nn.Linear(dim, bottleneck_dim)
        self.act = nn.ReLU()
        self.up = nn.Linear(bottleneck_dim, dim)

    def forward(self, x):
        return self.up(self.act(self.down(x))) * self.scale_out


class Block(nn.Module):

    def __init__(
        self, dim, num_heads, mlp_ratio, norm_layer, train_adapter, adapter_dim
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=True)
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio))
        self.train_adapter = train_adapter
        if train_adapter:
            self.adapter = FeatureGatedAdapter(dim, adapter_dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        adapt_x = self.adapter(x) if self.train_adapter else None
        residual = x
        x = self.mlp(self.norm2(x))
        if self.train_adapter:
            x = x + adapt_x
        return residual + x


class MaeEncoder(nn.Module):

    def __init__(
        self,
        img_size,
        embed_dim,
        depth,
        num_heads,
        mlp_ratio=4.0,
        train_adapter=False,
        adapter_dim=512,
    ):
        super().__init__()
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(img_size, PATCH_SIZE, 3, embed_dim)
        num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )
        self.blocks = nn.ModuleList(
            [
                Block(
                    embed_dim,
                    num_heads,
                    mlp_ratio,
                    norm_layer,
                    train_adapter,
                    adapter_dim,
                )
                for _ in range(depth)
            ]
        )
        self.norm = norm_layer(embed_dim)
        self.embed_dim = embed_dim

    def get_intermediate_layers(
        self, x, n=1, reshape=False, return_class_token=False, norm=False
    ):
        depth = len(self.blocks)
        indices = (
            set(range(depth - n, depth)) if isinstance(n, int) else set(n)
        )
        order = sorted(indices)

        b = x.shape[0]
        x = self.patch_embed(x)
        h = w = int(x.shape[1] ** 0.5)
        x = (
            torch.cat([self.cls_token.expand(b, -1, -1), x], dim=1)
            + self.pos_embed
        )

        captured = {}
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i in indices:
                captured[i] = x

        results = []
        for i in order:
            feat = self.norm(captured[i]) if norm else captured[i]
            cls_tok, patch_tok = feat[:, 0], feat[:, 1:]
            if reshape:
                patch_tok = patch_tok.transpose(1, 2).reshape(b, -1, h, w)
            results.append(
                (patch_tok, cls_tok) if return_class_token else patch_tok
            )
        return results


# Position-embedding interpolation as in MAE's interpolate_pos_embed
# (https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py), itself based on DeiT.
def _interpolate_pos_embed(encoder, checkpoint_sd):
    pos_embed_checkpoint = checkpoint_sd["pos_embed"]
    embedding_size = pos_embed_checkpoint.shape[-1]
    num_patches = encoder.patch_embed.num_patches
    num_extra_tokens = encoder.pos_embed.shape[1] - num_patches
    orig_size = int((pos_embed_checkpoint.shape[1] - num_extra_tokens) ** 0.5)
    new_size = int(num_patches**0.5)
    if orig_size == new_size:
        return
    extra_tokens = pos_embed_checkpoint[:, :num_extra_tokens]
    pos_tokens = pos_embed_checkpoint[:, num_extra_tokens:]
    pos_tokens = pos_tokens.reshape(
        -1, orig_size, orig_size, embedding_size
    ).permute(0, 3, 1, 2)
    pos_tokens = torch.nn.functional.interpolate(
        pos_tokens,
        size=(new_size, new_size),
        mode="bicubic",
        align_corners=False,
    )
    pos_tokens = pos_tokens.permute(0, 2, 3, 1).flatten(1, 2)
    checkpoint_sd["pos_embed"] = torch.cat([extra_tokens, pos_tokens], dim=1)


_DROP_PREFIXES = ("decoder_", "teacher.", "layer_heads.")
_DROP_EXACT = {"mask_token"}


def _load_encoder_checkpoint(encoder, checkpoint_path):
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    filtered = {
        k: v
        for k, v in sd.items()
        if not k.startswith(_DROP_PREFIXES) and k not in _DROP_EXACT
    }

    _interpolate_pos_embed(encoder, filtered)
    missing, unexpected = encoder.load_state_dict(filtered, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected}"
    bad_missing = [k for k in missing if "adapter" in k]
    assert not bad_missing, (
        f"train_adapter=True but adapter weights missing from checkpoint "
        f"{checkpoint_path} -- wrong train_adapter setting for this checkpoint? missing: {bad_missing}"
    )


def build_mae_backbone(
    arch,
    checkpoint_path,
    device,
    img_size=224,
    train_adapter=False,
    adapter_dim=512,
):
    if arch not in ARCH_CONFIGS:
        raise ValueError(
            f"arch must be one of {list(ARCH_CONFIGS)}, got {arch!r}"
        )

    encoder = MaeEncoder(
        img_size=img_size,
        train_adapter=train_adapter,
        adapter_dim=adapter_dim,
        **ARCH_CONFIGS[arch],
    )
    encoder.to(device)

    if checkpoint_path != "random":
        _load_encoder_checkpoint(encoder, checkpoint_path)

    bad = [
        n
        for n, t in encoder.state_dict().items()
        if not torch.isfinite(t.float()).all()
    ]
    assert not bad, f"non-finite values after load in: {bad}"
    return encoder
