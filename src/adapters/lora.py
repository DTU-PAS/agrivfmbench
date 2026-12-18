# Adapted from LoRA (https://github.com/microsoft/LoRA/blob/main/loralib/layers.py).
# Copyright (c) Microsoft Corporation. Licensed under the MIT License.
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer:
    def __init__(
        self, r: int, lora_alpha: int, lora_dropout: float, merge_weights: bool
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        self.lora_dropout = (
            nn.Dropout(p=lora_dropout) if lora_dropout > 0.0 else (lambda x: x)
        )
        self.merged = False
        self.merge_weights = merge_weights


class LoRALinear(nn.Linear, LoRALayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        merge_weights: bool = True,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(
            self,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )
        if r > 0:
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(
                self.weight.new_zeros((out_features, r))
            )
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False
        self.reset_parameters()

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def merge(self):
        if self.merge_weights and not self.merged and self.r > 0:
            self.weight.data += (self.lora_B @ self.lora_A) * self.scaling
        self.merged = True

    def unmerge(self):
        if self.merge_weights and self.merged and self.r > 0:
            self.weight.data -= (self.lora_B @ self.lora_A) * self.scaling
        self.merged = False

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        self.unmerge() if mode else self.merge()

    def forward(self, x: torch.Tensor):
        result = F.linear(x, self.weight, bias=self.bias)
        if self.r > 0 and not self.merged:
            result = (
                result
                + (self.lora_dropout(x) @ self.lora_A.T @ self.lora_B.T)
                * self.scaling
            )
        return result


class MergedLinear(nn.Linear, LoRALayer):

    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        enable_lora: list[bool] = (False, False, False),
        merge_weights: bool = True,
        mask_k_bias: bool = False,
        **kwargs,
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoRALayer.__init__(
            self,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )
        assert out_features % len(enable_lora) == 0, (
            "enable_lora must divide out_features (i.e. have length 3 for qkv)"
        )
        self.enable_lora = list(enable_lora)
        self.mask_k_bias = mask_k_bias
        if mask_k_bias and self.bias is not None:
            self.register_buffer("bias_mask", torch.ones_like(self.bias))

        self.chunk_size = out_features // len(enable_lora)
        if r > 0 and any(enable_lora):
            self.lora_A = nn.Parameter(
                self.weight.new_zeros((r * sum(enable_lora), in_features))
            )
            self.lora_B = nn.Parameter(
                self.weight.new_zeros((self.chunk_size * sum(enable_lora), r))
            )
            self.scaling = self.lora_alpha / self.r
            self.weight.requires_grad = False
        self.reset_parameters()

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, "lora_A"):
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def _masked_bias(self):
        if self.bias is None:
            return None
        return (
            self.bias * self.bias_mask.to(self.bias.dtype)
            if self.mask_k_bias
            else self.bias
        )

    def merge_ab(self):
        r = self.lora_A.shape[0] // sum(self.enable_lora)
        blocks = []
        i = 0
        for enabled in self.enable_lora:
            if enabled:
                a = self.lora_A[i * r : (i + 1) * r]
                b = self.lora_B[
                    i * self.chunk_size : (i + 1) * self.chunk_size
                ]
                blocks.append(b @ a)
                i += 1
            else:
                blocks.append(
                    self.weight.new_zeros(
                        (self.chunk_size, self.weight.shape[1])
                    )
                )
        return torch.cat(blocks, dim=0)

    def train(self, mode: bool = True):
        nn.Linear.train(self, mode)
        if mode and self.merge_weights and self.merged:
            if self.r > 0 and any(self.enable_lora):
                self.weight.data -= self.merge_ab() * self.scaling
            self.merged = False
        elif not mode and self.merge_weights and not self.merged:
            if self.r > 0 and any(self.enable_lora):
                self.weight.data += self.merge_ab() * self.scaling
            self.merged = True

    def forward(self, x: torch.Tensor):
        bias = self._masked_bias()
        if self.merged:
            return F.linear(x, self.weight, bias=bias)
        result = F.linear(x, self.weight, bias=bias)
        if self.r > 0 and any(self.enable_lora):
            result = (
                result
                + (self.lora_dropout(x) @ self.merge_ab().T) * self.scaling
            )
        return result


def _replace_module(model: nn.Module, name: str, new_module: nn.Module):
    parent_name, child_name = (
        name.rsplit(".", 1) if "." in name else ("", name)
    )
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child_name, new_module)


def apply_lora(
    model: nn.Module,
    rank: int = 64,
    alpha: int = 1,
    lora_dropout: float = 0.0,
    enable_q: bool = True,
    enable_k: bool = False,
    enable_v: bool = True,
    enable_proj: bool = False,
    enable_mlp: bool = False,
    skip_blocks: tuple[int, ...] = (),
) -> nn.Module:
    for name, module in list(model.named_modules()):
        if any(
            f"blocks.{i}." in name or name.endswith(f"blocks.{i}")
            for i in skip_blocks
        ):
            continue

        if isinstance(module, nn.Linear) and name.endswith("attn.qkv"):
            mask_k_bias = hasattr(module, "bias_mask")
            new_module = MergedLinear(
                in_features=module.in_features,
                out_features=module.out_features,
                r=rank,
                lora_alpha=alpha,
                lora_dropout=lora_dropout,
                enable_lora=[enable_q, enable_k, enable_v],
                bias=module.bias is not None,
                mask_k_bias=mask_k_bias,
                merge_weights=False,
            ).to(device=module.weight.device, dtype=module.weight.dtype)
            with torch.no_grad():
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
                if mask_k_bias:
                    new_module.bias_mask.data.copy_(module.bias_mask.data)
            _replace_module(model, name, new_module)

        elif (
            enable_proj
            and isinstance(module, nn.Linear)
            and name.endswith("attn.proj")
        ) or (
            enable_mlp and isinstance(module, nn.Linear) and ".mlp." in name
        ):
            new_module = LoRALinear(
                in_features=module.in_features,
                out_features=module.out_features,
                r=rank,
                lora_alpha=alpha,
                lora_dropout=lora_dropout,
                bias=module.bias is not None,
                merge_weights=False,
            ).to(device=module.weight.device, dtype=module.weight.dtype)
            with torch.no_grad():
                new_module.weight.data.copy_(module.weight.data)
                if module.bias is not None:
                    new_module.bias.data.copy_(module.bias.data)
            _replace_module(model, name, new_module)

    return model


def reset_lora_parameters(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, (LoRALinear, MergedLinear)) and hasattr(
            module, "lora_A"
        ):
            nn.init.kaiming_uniform_(module.lora_A, a=math.sqrt(5))
            nn.init.zeros_(module.lora_B)
