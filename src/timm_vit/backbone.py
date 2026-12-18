import os
import sys
from pathlib import Path

import torch
import torch.nn as nn

TIMM_MODELS = {
    "vit_base_sup_in21k": ("vit_base_patch16_224.augreg2_in21k_ft_in1k", "half"),
    "siglip2_vit_base": ("vit_base_patch16_siglip_224.v2_webli", "half"),
    "sam_vit_base": ("samvit_base_patch16.sa1b", "imagenet"),
    "leafvision_vit_base": ("vit_base_patch16_224", "leafvision"),
    "sslplant_vit_base": ("vit_base_patch16_224", "sslplant"),
}
LOCAL_WEIGHTS = {"leafvision_vit_base": "leafvision/LeafVision_DINO_vit_base.pth",
                 "sslplant_vit_base": "sslplant/sslplant_vitb16_timm.pth"}
LOCAL_KWARGS = {"sslplant_vit_base": dict(class_token=True, reg_tokens=4, no_embed_class=True, init_values=1.0)}


class TimmBackbone(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.embed_dim = model.embed_dim
        self.blocks = model.blocks
        self.is_sam = type(model).__name__ == "VisionTransformerSAM"
        self.has_cls = not self.is_sam and getattr(model, "cls_token", None) is not None

    def get_intermediate_layers(
        self, x, n=1, reshape=False, return_class_token=False, norm=False
    ):
        if self.is_sam:
            spatial = self.model.forward_intermediates(
                x, indices=n, output_fmt="NCHW", intermediates_only=True
            )
            prefix = [None] * len(spatial)
        elif not self.has_cls:
            spatial = self.model.forward_intermediates(
                x, indices=n, norm=norm, output_fmt="NCHW", intermediates_only=True
            )
            prefix = [None] * len(spatial)
        else:
            out = self.model.forward_intermediates(
                x,
                indices=n,
                norm=norm,
                output_fmt="NCHW",
                intermediates_only=True,
                return_prefix_tokens=True,
            )
            spatial = [s for s, _ in out]
            prefix = [p for _, p in out]

        results = []
        for feat, pre in zip(spatial, prefix):
            tokens = feat.flatten(2).transpose(1, 2)
            patch = feat if reshape else tokens
            if not return_class_token:
                results.append(patch)
                continue
            cls = pre[:, 0] if self.has_cls else tokens.mean(1)
            results.append((patch, cls))
        return tuple(results)


def _build_sam_at(name, img_size, pretrained, kwargs):
    import timm
    import torch.nn.functional as F

    model = timm.create_model(name, pretrained=False, img_size=img_size, **kwargs)
    if not pretrained:
        return model
    src = timm.create_model(name, pretrained=True, **kwargs).state_dict()
    dst = model.state_dict()
    for k, v in src.items():
        if v.shape == dst[k].shape:
            continue
        if k == "pos_embed":
            v = F.interpolate(
                v.permute(0, 3, 1, 2), size=dst[k].shape[1:3], mode="bicubic", align_corners=False
            ).permute(0, 2, 3, 1)
        elif k.endswith(("rel_pos_h", "rel_pos_w")):
            v = F.interpolate(
                v.t()[None], size=dst[k].shape[0], mode="linear", align_corners=False
            )[0].t()
        else:
            raise RuntimeError(f"unexpected shape mismatch for {k}: {v.shape} vs {dst[k].shape}")
        src[k] = v
    model.load_state_dict(src)
    return model


def build_timm_backbone(arch, checkpoint_path="pretrained", img_size=224, device="cuda"):
    import timm

    if arch not in TIMM_MODELS:
        raise ValueError(f"arch must be one of {list(TIMM_MODELS)}, got {arch!r}")
    name = TIMM_MODELS[arch][0]
    kwargs = dict(num_classes=0)
    if arch in LOCAL_WEIGHTS:
        model = timm.create_model(name, pretrained=False, dynamic_img_size=True, global_pool="", **LOCAL_KWARGS.get(arch, {}), **kwargs)
        if checkpoint_path != "random":
            path = checkpoint_path
            if path == "pretrained":
                ckpt_dir = os.environ.get("AGRIVFMBENCH_CKPT_DIR") or str(Path(__file__).resolve().parents[2] / "checkpoints")
                path = os.path.join(ckpt_dir, LOCAL_WEIGHTS[arch])
            model.load_state_dict(torch.load(path, map_location="cpu"), strict=True)
        bad = [n for n, t in model.state_dict().items() if not torch.isfinite(t.float()).all()]
        assert not bad, f"non-finite values after load in: {bad}"
        return TimmBackbone(model.to(device))
    if checkpoint_path not in ("pretrained", "random"):
        kwargs["pretrained_cfg_overlay"] = dict(file=checkpoint_path)
    if name.startswith("samvit"):
        model = _build_sam_at(name, img_size, checkpoint_path != "random", kwargs)
    else:
        model = timm.create_model(
            name,
            pretrained=checkpoint_path != "random",
            dynamic_img_size=True,
            global_pool="",
            **kwargs,
        )

    bad = [n for n, t in model.state_dict().items() if not torch.isfinite(t.float()).all()]
    assert not bad, f"non-finite values after load in: {bad}"
    return TimmBackbone(model.to(device))


if __name__ == "__main__":
    if "--download" in sys.argv:
        for arch in TIMM_MODELS:
            build_timm_backbone(arch, device="cpu")
            print(f"cached {arch} ({TIMM_MODELS[arch][0]})")
