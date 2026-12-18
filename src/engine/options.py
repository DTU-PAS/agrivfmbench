VIT_DECODERS = ["upernet", "segformer", "segformer_vitdet"]


def add_decoder(p, choices):
    p.add_argument("--decoder", choices=choices, default="upernet",
                   help="UPerNet (the paper's protocol); segformer = SegFormer all-MLP head, segformer_vitdet = ViTDet "
                        "neck + SegFormer (deployment figure)")


def add_neck(p):
    p.add_argument("--neck", choices=["multilayer", "vitdet"], default="vitdet",
                   help="multilayer = FPN on four same-stride block outputs; vitdet = ViTDet simple feature pyramid "
                        "from the last block")


def apply_decoder(model, decoder, num_classes):
    if decoder == "upernet":
        return model
    from downstream import segformer_head

    build = {"segformer": segformer_head.to_seg_segformer_model,
             "segformer_vitdet": segformer_head.to_seg_segformer_vitdet_model}[decoder]
    print(f"decode head: {decoder}")
    return build(model, num_classes)
