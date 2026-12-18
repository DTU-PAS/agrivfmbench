def freeze_parameters(
    model,
    train_lora=True,
    train_norm=False,
    fully_unfrozen_blocks=(),
    train_cls_token=False,
):
    fully_unfrozen_blocks = tuple(fully_unfrozen_blocks)
    for name, p in model.named_parameters():
        if any(
            f"blocks.{i}." in name or name.endswith(f"blocks.{i}")
            for i in fully_unfrozen_blocks
        ):
            p.requires_grad = True
        elif train_cls_token and "cls_token" in name:
            p.requires_grad = True
        elif "lora" in name:
            p.requires_grad = train_lora
        elif "adapter" in name:
            p.requires_grad = True
        elif "norm" in name.lower() and "teacher" not in name:
            p.requires_grad = train_norm
        elif "decoder" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False
