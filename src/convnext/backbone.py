import sys

import torch
import torch.nn as nn

CONVNEXT_MODELS = {
    "convnext_base_dinov3": ("convnext_base.dinov3_lvd1689m", "imagenet"),
    "convnext_small_dinov3": ("convnext_small.dinov3_lvd1689m", "imagenet"),
    "convnext_tiny_dinov3": ("convnext_tiny.dinov3_lvd1689m", "imagenet"),
    "mobilenetv4_conv_small": ("mobilenetv4_conv_small.e2400_r224_in1k", "imagenet"),
    "convnext_base_sup_in22k": ("convnext_base.fb_in22k_ft_in1k", "imagenet"),
}


class ConvNeXtBackbone(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.pyramid_channels = [info["num_chs"] for info in model.feature_info][-4:]
        if hasattr(model, "stages"):
            self.embed_dim = model.num_features
            self.blocks = [b for s in model.stages for b in s.blocks]
        else:
            was_training = model.training
            model.eval()
            with torch.no_grad():
                self.embed_dim = model.forward_head(model.forward_features(torch.zeros(1, 3, 64, 64, device=next(model.parameters()).device)), pre_logits=True).shape[1]
            model.train(was_training)
            self.blocks = [b for s in model.blocks for b in s]
        self.has_cls = False

    def pyramid(self, x):
        return self.model.forward_intermediates(x, indices=4, intermediates_only=True, norm=False)

    @torch.no_grad()
    def block_outputs(self, x):
        outs, hooks = [], [b.register_forward_hook(lambda m, i, o: outs.append(o)) for b in self.blocks]
        try:
            self.model.forward_features(x)
        finally:
            for h in hooks:
                h.remove()
        return outs

    def get_intermediate_layers(self, x, n=1, reshape=False, return_class_token=False, norm=False):
        feat = self.model.forward_features(x)
        cls = self.model.forward_head(feat, pre_logits=True)
        patch = feat if reshape else feat.flatten(2).transpose(1, 2)
        return ((patch, cls),) if return_class_token else (patch,)


def build_convnext_backbone(arch, checkpoint_path="pretrained", img_size=224, device="cuda"):
    import timm

    if arch not in CONVNEXT_MODELS:
        raise ValueError(f"arch must be one of {list(CONVNEXT_MODELS)}, got {arch!r}")
    kwargs = dict(num_classes=0)
    if checkpoint_path not in ("pretrained", "random"):
        kwargs["pretrained_cfg_overlay"] = dict(file=checkpoint_path)
    model = timm.create_model(CONVNEXT_MODELS[arch][0], pretrained=checkpoint_path != "random", **kwargs)
    bad = [n for n, t in model.state_dict().items() if not torch.isfinite(t.float()).all()]
    assert not bad, f"non-finite values after load in: {bad}"
    return ConvNeXtBackbone(model.to(device))


if __name__ == "__main__":
    if "--download" in sys.argv:
        for arch in CONVNEXT_MODELS:
            build_convnext_backbone(arch, device="cpu")
            print(f"cached {arch} ({CONVNEXT_MODELS[arch][0]})")
