import torch
from dinov2_arch.models.vision_transformer import vit_base
from safetensors.torch import load_file

ARCH_BUILDERS = {"vit_base": vit_base}

COMMON_KWARGS = dict(
    patch_size=16,
    block_chunks=0,
)

_CHECKPOINT_PREFIX = "backbone."
_DISCARDED_PREFIX = "backbone.cva_module_proj."


def _load_raw_checkpoint_as_flat_state_dict(checkpoint_path):
    raw = load_file(checkpoint_path)
    return {
        k[len(_CHECKPOINT_PREFIX):]: v
        for k, v in raw.items()
        if k.startswith(_CHECKPOINT_PREFIX) and not k.startswith(_DISCARDED_PREFIX)
    }


def build_lejepa_backbone(arch, checkpoint_path, img_size=224, device="cuda"):
    if arch not in ARCH_BUILDERS:
        raise ValueError(f"arch must be one of {list(ARCH_BUILDERS)}, got {arch!r}")

    backbone = ARCH_BUILDERS[arch](img_size=img_size, **COMMON_KWARGS)
    backbone.to(device)

    if checkpoint_path != "random":
        state_dict = _load_raw_checkpoint_as_flat_state_dict(checkpoint_path)
        missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
        missing = [m for m in missing if m != "mask_token"]
        assert not missing and not unexpected, (
            f"missing: {missing}, unexpected: {unexpected}"
        )

    bad = [
        n for n, t in backbone.state_dict().items() if not torch.isfinite(t.float()).all()
    ]
    assert not bad, f"non-finite values after load in: {bad}"
    return backbone
