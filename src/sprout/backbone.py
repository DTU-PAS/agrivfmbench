import torch
import torch.nn as nn

from sprout.DITmodel_cls import DiT
from sprout.unet_stem import (
    ResBlock,
    TimestepEmbedSequential,
    conv_nd,
    linear,
    timestep_embedding,
)

DEFAULT_TIME_STEP = 50

SIZE_CONFIGS = {
    "vit_base": dict(
        image_size=256,
        in_channels=3,
        model_channels=96,
        num_res_blocks=(1, 2, 2, 2, 4),
        channel_mult=(1, 2, 2, 2, 4),
        resblock_updown=True,
        use_scale_shift_norm=True,
        use_checkpoint=True,
        dit_depth=12,
        dit_num_heads=6,
        dit_dim=384,
        context_dim=768,
    ),
    "vit_small": dict(
        image_size=256,
        in_channels=3,
        model_channels=64,
        num_res_blocks=(1, 2, 2, 2, 4),
        channel_mult=(1, 2, 2, 2, 4),
        resblock_updown=True,
        use_scale_shift_norm=True,
        use_checkpoint=True,
        dit_depth=12,
        dit_num_heads=4,
        dit_dim=256,
        context_dim=768,
    ),
    "vit_large": dict(
        image_size=256,
        in_channels=3,
        model_channels=128,
        num_res_blocks=(1, 2, 2, 4, 4),
        channel_mult=(1, 2, 2, 4, 4),
        resblock_updown=True,
        use_scale_shift_norm=True,
        use_checkpoint=True,
        dit_depth=12,
        dit_num_heads=12,
        dit_dim=768,
        context_dim=768,
    ),
}


def _build_input_blocks(
    model_channels,
    channel_mult,
    num_res_blocks,
    time_embed_dim,
    use_checkpoint,
    use_scale_shift_norm,
    in_channels=3,
    dims=2,
):
    input_blocks = nn.ModuleList(
        [
            TimestepEmbedSequential(
                conv_nd(dims, in_channels, model_channels, 3, padding=1)
            )
        ]
    )
    ch = model_channels
    for level, mult in enumerate(channel_mult):
        for _ in range(num_res_blocks[level]):
            input_blocks.append(
                TimestepEmbedSequential(
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout=0,
                        out_channels=mult * model_channels,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                )
            )
            ch = mult * model_channels
        if level != len(channel_mult) - 1:
            out_ch = ch
            input_blocks.append(
                TimestepEmbedSequential(
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout=0,
                        out_channels=out_ch,
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                        down=True,
                    )
                )
            )
            ch = out_ch
    return input_blocks, ch


class SproutEncoder(nn.Module):

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        num_res_blocks,
        channel_mult,
        resblock_updown,
        use_scale_shift_norm,
        use_checkpoint,
        dit_depth,
        dit_num_heads,
        dit_dim,
        context_dim,
        time_step=DEFAULT_TIME_STEP,
    ):
        super().__init__()
        assert resblock_updown, (
            "SPROUT's released configs always use resblock_updown=True for the down-path; ResBlock(down=True) is what unet_stem.py implements"
        )
        time_embed_dim = dit_dim
        self.model_channels = model_channels
        self.time_step = time_step

        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )
        self.input_blocks, stem_out_channels = _build_input_blocks(
            model_channels,
            channel_mult,
            num_res_blocks,
            time_embed_dim,
            use_checkpoint,
            use_scale_shift_norm,
            in_channels=in_channels,
        )

        dit_f_size = image_size // (2 ** (len(channel_mult) - 1))
        self.transformer = DiT(
            input_size=dit_f_size,
            in_channels=stem_out_channels,
            hidden_size=dit_dim,
            depth=dit_depth,
            num_heads=dit_num_heads,
            patch_size=1,
            base_size=dit_f_size,
            cls_token_out_dim=context_dim,
        )

        self.embed_dim = dit_dim
        self.final_norm = nn.LayerNorm(
            dit_dim, elementwise_affine=False, eps=1e-6
        )

    @property
    def blocks(self):
        return self.transformer.blocks

    def _stem_forward(self, x, emb):
        h = x
        for module in self.input_blocks:
            h = module(h, emb)
        return h

    def get_intermediate_layers(
        self, x, n=1, reshape=False, return_class_token=False, norm=False
    ):
        depth = len(self.transformer.blocks)
        indices = (
            set(range(depth - n, depth)) if isinstance(n, int) else set(n)
        )
        order = sorted(indices)

        batch_size = x.shape[0]
        t = torch.full(
            (batch_size,), self.time_step, device=x.device, dtype=torch.long
        )
        emb = self.time_embed(timestep_embedding(t, self.model_channels))

        h = self._stem_forward(x, emb)

        dit = self.transformer
        tok = dit.in_proj(h)
        b, c, hh, ww = tok.shape
        freqs_cis_cos, freqs_cis_sin, pos_embed = dit.reset_pos_embed(hh, ww)
        pos_embed = pos_embed.to(tok.device)
        tok = tok.reshape(b, c, hh * ww).transpose(1, 2)
        tok = (
            torch.cat([dit.cls_token.expand(b, -1, -1), tok], dim=1)
            + pos_embed
        )

        captured = {}
        for i, block in enumerate(dit.blocks):
            tok = block(tok, emb, freqs_cis_cos, freqs_cis_sin)
            if i in indices:
                captured[i] = tok

        results = []
        for i in order:
            feat = captured[i]
            if norm:
                feat = self.final_norm(feat)
            cls_tok, patch_tok = feat[:, 0], feat[:, 1:]
            if reshape:
                patch_tok = patch_tok.transpose(1, 2).reshape(b, c, hh, ww)
            results.append(
                (patch_tok, cls_tok) if return_class_token else patch_tok
            )
        return results


def _load_encoder_checkpoint(encoder, checkpoint_path):
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "state_dict" in raw:
        raw = raw["state_dict"]
    prefix = "model.diffusion_model."
    unet_weight = {
        k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)
    }
    assert unet_weight, (
        f"no '{prefix}*' keys found in {checkpoint_path} -- unexpected checkpoint format (expected an LDM-style state_dict)"
    )

    own_keys = set(encoder.state_dict().keys())
    filtered = {k: v for k, v in unet_weight.items() if k in own_keys}
    missing, unexpected = encoder.load_state_dict(filtered, strict=False)
    assert not missing and not unexpected, (
        f"SproutEncoder <-> checkpoint mismatch after stripping '{prefix}' -- "
        f"missing: {missing}, unexpected: {unexpected}"
    )


def build_sprout_backbone(
    arch, checkpoint_path, device, time_step=DEFAULT_TIME_STEP
):
    if arch not in SIZE_CONFIGS:
        raise ValueError(
            f"arch must be one of {list(SIZE_CONFIGS)}, got {arch!r}"
        )

    encoder = SproutEncoder(**SIZE_CONFIGS[arch], time_step=time_step)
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
