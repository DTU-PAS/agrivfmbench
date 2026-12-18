from pathlib import Path

import torch

from dinov3.configs.config import get_default_config
from dinov3.models import build_model


def build_backbone(
    arch, patch_size, n_storage_tokens, mask_k_bias, img_size, device
):
    cfg = get_default_config()
    cfg.student.arch = arch
    cfg.student.patch_size = patch_size
    cfg.student.n_storage_tokens = n_storage_tokens
    cfg.student.mask_k_bias = mask_k_bias
    backbone, _ = build_model(
        cfg.student, only_teacher=True, img_size=img_size, device=device
    )
    backbone.to(device)
    backbone.init_weights()
    backbone.eval()
    return backbone


def load_checkpoint(backbone, checkpoint_path):
    if checkpoint_path == "random":
        return
    if Path(checkpoint_path).is_dir():
        import torch.distributed.checkpoint as dcp
        import torch.distributed.checkpoint.filesystem as dcpfs

        wrapper = torch.nn.ModuleDict(
            {
                "model": torch.nn.ModuleDict(
                    {"teacher": torch.nn.ModuleDict({"backbone": backbone})}
                )
            }
        )
        state_dict = wrapper.state_dict()
        dcp.load(
            state_dict,
            storage_reader=dcpfs.FileSystemReader(str(checkpoint_path)),
            planner=dcp.default_planner.DefaultLoadPlanner(
                allow_partial_load=True
            ),
        )
        wrapper.load_state_dict(state_dict)
    else:
        state_dict = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        missing, unexpected = backbone.load_state_dict(
            state_dict, strict=False
        )
        assert not unexpected, f"unexpected keys: {unexpected}"


def adapter_sidecar_config(checkpoint_path):
    if checkpoint_path == "random" or Path(checkpoint_path).is_dir():
        return None
    sidecar = Path(checkpoint_path).with_suffix(".adapter.json")
    if not sidecar.exists():
        return None
    import json

    cfg = json.loads(sidecar.read_text())
    cfg["skip_blocks"] = tuple(cfg.get("skip_blocks", ()))
    return cfg


def assert_finite(backbone, label):
    bad = [
        n
        for n, t in backbone.state_dict().items()
        if not torch.isfinite(t.float()).all()
    ]
    if bad:
        raise RuntimeError(
            f"'{label}': non-finite values after load in: {bad}"
        )


def load_backbone_entry(
    entry,
    arch,
    patch_size,
    n_storage_tokens,
    mask_k_bias,
    img_size,
    device,
    label="",
):
    from adapters.adaptformer import apply_adaptformer
    from adapters.lora import apply_lora

    path, lora_cfg, adapter_cfg = (
        (entry["path"], entry.get("lora"), entry.get("adapter"))
        if isinstance(entry, dict)
        else (entry, None, None)
    )
    adapter_cfg = adapter_cfg or adapter_sidecar_config(path)
    backbone = build_backbone(
        arch, patch_size, n_storage_tokens, mask_k_bias, img_size, device
    )
    if lora_cfg:
        apply_lora(backbone, **lora_cfg)
    if adapter_cfg:
        apply_adaptformer(backbone, **adapter_cfg)
    load_checkpoint(backbone, path)
    assert_finite(backbone, label or path)
    return backbone, path, lora_cfg
