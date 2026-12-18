def freeze_backbone_for_peft(
    model, train_lora=True, train_adapter=True, train_norm=False
):
    for name, p in model.named_parameters():
        if (
            (train_lora and ("lora_A" in name or "lora_B" in name))
            or (train_adapter and ".adapter." in name)
            or (train_norm and "norm" in name.lower())
        ):
            p.requires_grad = True
        else:
            p.requires_grad = False
