import math

import torch
import torch.nn as nn


class AdaptFormer(nn.Module):

    def __init__(self, dim, bottleneck_dim=64, dropout=0.0, scale=0.1):
        super().__init__()
        self.down_proj = nn.Linear(dim, bottleneck_dim)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(p=dropout)
        self.up_proj = nn.Linear(bottleneck_dim, dim)
        self.scale = scale

        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.down_proj.weight, a=math.sqrt(5))
            nn.init.zeros_(self.down_proj.bias)
            nn.init.zeros_(self.up_proj.weight)
            nn.init.zeros_(self.up_proj.bias)

    def forward(self, x):
        h = self.down_proj(x)
        h = self.act(h)
        h = self.dropout(h)
        h = self.up_proj(h)
        return h * self.scale


class MlpWithAdapter(nn.Module):

    def __init__(
        self, base_mlp, dim, bottleneck_dim=64, dropout=0.0, scale=0.1
    ):
        super().__init__()
        self.base_mlp = base_mlp
        self.adapter = AdaptFormer(
            dim, bottleneck_dim=bottleneck_dim, dropout=dropout, scale=scale
        )

    def forward(self, x):
        return self.base_mlp(x) + self.adapter(x)

    def forward_list(self, x_list):
        return [self.forward(x) for x in x_list]


def _replace_module(model: nn.Module, name: str, new_module: nn.Module):
    parent_name, child_name = (
        name.rsplit(".", 1) if "." in name else ("", name)
    )
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, new_module)


def apply_adaptformer(
    model: nn.Module,
    bottleneck_dim: int = 64,
    dropout: float = 0.0,
    scale: float = 0.1,
    skip_blocks: tuple[int, ...] = (),
) -> nn.Module:
    for name, module in list(model.named_modules()):
        if name.split(".")[-1] != "mlp":
            continue
        if isinstance(module, MlpWithAdapter):
            continue
        if any(
            f"blocks.{i}." in name or name.endswith(f"blocks.{i}")
            for i in skip_blocks
        ):
            continue
        first = getattr(module, "fc1", None) or getattr(module, "w12", None)
        if first is None:
            continue

        dim = first.in_features
        new_module = MlpWithAdapter(
            base_mlp=module,
            dim=dim,
            bottleneck_dim=bottleneck_dim,
            dropout=dropout,
            scale=scale,
        ).to(device=first.weight.device, dtype=first.weight.dtype)
        _replace_module(model, name, new_module)

    return model


def reset_adaptformer_parameters(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, AdaptFormer):
            module.reset_parameters()
