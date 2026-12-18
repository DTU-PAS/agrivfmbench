import pickle
import re
from pathlib import Path

import torch
from dinov2_arch.models.vision_transformer import (
    vit_base,
    vit_large,
)

ARCH_BUILDERS = {"vit_base": vit_base, "vit_large": vit_large,
                 "dinov2_vit_base": vit_base}

COMMON_KWARGS = dict(
    patch_size=14,
    num_register_tokens=4,
    init_values=1e-5,
    ffn_layer="swiglufused",
    block_chunks=0,
)


class _Placeholder:

    def __init__(self, *args, **kwargs):
        self.__dict__.update(kwargs)

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


class _UnpicklerToleratingMissingDinov2Package(pickle.Unpickler):

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (_Placeholder,), {})


class _FakePickleModule:
    Unpickler = _UnpicklerToleratingMissingDinov2Package
    load = pickle.load


def _flatten_pickled_module(obj, prefix, out):
    d = getattr(obj, "__dict__", None)
    if d is None:
        return
    for name, p in d.get("_parameters", {}).items():
        if p is not None:
            out[f"{prefix}{name}"] = p.detach().clone()
    for name, b in d.get("_buffers", {}).items():
        if b is not None:
            out[f"{prefix}{name}"] = b.detach().clone()
    for name, sub in d.get("_modules", {}).items():
        if sub is not None:
            _flatten_pickled_module(sub, f"{prefix}{name}.", out)


_CHUNKED_BLOCK_KEY = re.compile(r"^blocks\.\d+\.(\d+)\.(.*)$")


def _load_raw_checkpoint_as_flat_state_dict(checkpoint_path):
    module_obj = torch.load(
        checkpoint_path,
        map_location="cpu",
        pickle_module=_FakePickleModule,
        weights_only=False,
    )
    flat = {}
    _flatten_pickled_module(module_obj, "", flat)
    remapped = {}
    for k, v in flat.items():
        m = _CHUNKED_BLOCK_KEY.match(k)
        remapped[f"blocks.{m.group(1)}.{m.group(2)}" if m else k] = v
    return remapped


def _load_any_checkpoint_as_flat_state_dict(checkpoint_path):
    try:
        sd = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and all(isinstance(v, torch.Tensor) for v in sd.values()):
            return sd
    except Exception:
        pass
    return _load_raw_checkpoint_as_flat_state_dict(checkpoint_path)


def build_fomo4wheat_backbone(
    arch, checkpoint_path, img_size=518, device="cuda"
):
    if arch not in ARCH_BUILDERS:
        raise ValueError(
            f"arch must be one of {list(ARCH_BUILDERS)}, got {arch!r}"
        )

    kwargs = dict(COMMON_KWARGS)
    if arch == "dinov2_vit_base":
        kwargs.update(ffn_layer="mlp", init_values=1.0)
    backbone = ARCH_BUILDERS[arch](img_size=img_size, **kwargs)
    backbone.to(device)

    if checkpoint_path != "random":
        state_dict = _load_any_checkpoint_as_flat_state_dict(checkpoint_path)
        sidecar = Path(checkpoint_path).with_suffix(".adapter.json")
        if sidecar.exists():
            import json

            from adapters.adaptformer import apply_adaptformer

            adapter_cfg = json.loads(sidecar.read_text())
            adapter_cfg["skip_blocks"] = tuple(adapter_cfg.get("skip_blocks", ()))
            apply_adaptformer(backbone, **adapter_cfg)
        missing, unexpected = backbone.load_state_dict(
            state_dict, strict=False
        )
        assert not missing and not unexpected, (
            f"missing: {missing}, unexpected: {unexpected}"
        )

    bad = [
        n
        for n, t in backbone.state_dict().items()
        if not torch.isfinite(t.float()).all()
    ]
    assert not bad, f"non-finite values after load in: {bad}"
    return backbone
