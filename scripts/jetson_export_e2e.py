import argparse
import collections
import contextlib
import io
import json
import os
import time

import numpy as np
import run_models as rm
import torch
from rerun_with_seed import local_path

REPO = rm.REPO


def bake_rope(module, patch, size):
    n = 0
    for mod in module.modules():
        if mod.__class__.__name__ == "RopePositionEmbedding":
            with torch.no_grad():
                sin, cos = mod(H=size // patch, W=size // patch)
            mod.forward = lambda *, H, W, _s=sin.float(), _c=cos.float(): (_s, _c)
            n += 1
    return n


def bake_pos_embed(module, size):
    import timm.models.vision_transformer as tv
    from timm.layers import resample_abs_pos_embed
    n = 0
    for mod in module.modules():
        if getattr(mod, "dynamic_img_size", False) and hasattr(mod, "pos_embed") and hasattr(mod, "patch_embed"):
            grid = (size // mod.patch_embed.patch_size[0], size // mod.patch_embed.patch_size[1])
            with torch.no_grad():
                const = resample_abs_pos_embed(mod.pos_embed, grid, num_prefix_tokens=0 if getattr(mod, "no_embed_class", False) else mod.num_prefix_tokens).detach().clone()
            tv.resample_abs_pos_embed = lambda *a, _c=const, **k: _c
            n += 1
    return n


def write_inputs(task, size, norm, path, n=64):
    """The first n test images (PhenoBench: val), through the task's own eval transform, as float16."""
    with contextlib.redirect_stdout(io.StringIO()):
        if task == "phenobench":
            from engine.segmentation import DEFAULT_PHENOBENCH_ROOT
            ds = rm.dataset(task).build_dataloaders(DEFAULT_PHENOBENCH_ROOT, size, 8, 0, 0, norm=norm)[1].dataset
        else:
            ds = rm.dataset(task).build_dataloaders(size, 8, 0, norm=norm)[2].dataset
    imgs = [ds[i][0].half() for i in range(min(n, len(ds)))]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(imgs, path)
    print(f"wrote {len(imgs)} test images to {path}")


def main():
    p = argparse.ArgumentParser(description="Export a whole fine-tuned model (image -> output) to ONNX for timing on a Jetson. "
                                            "Writes <out>/trt/<label>_<task>_<size>_e2e.onnx, the 64 timing inputs "
                                            "<out>/inputs/<task>_<size>.pt, and for DINOv3 the TensorRT 10.3 fix in <out>/trt_fixed/.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--package", help="the run's backbone package (train, timm_vit, convnext, mae, lejepa, fomo4wheat, or sprout); only needed for runs whose args.json does not name the model")
    p.add_argument("--task", choices=["deepweeds", "phenobench", "cropandweed", "usu_corn"], required=True)
    p.add_argument("--label", required=True, help="model name in the results, without underscores")
    p.add_argument("--ckpt", default=None, help="fine-tuned best.pth; omit to time with the untrained head")
    p.add_argument("--out", required=True, help="folder to copy to the Jetson")
    p.add_argument("--opset", type=int, default=18)
    p.add_argument("--decoder", choices=["segformer", "segformer_vitdet"], default=None,
                   help="phenobench: SegFormer head on the native / bilinear-neck maps, or ViTDet neck + SegFormer (ViTs); "
                        "default: the run's own decoder")
    p.add_argument("--img-size", type=int, default=None, help="override the run's image size (usu_corn: 640; FoMo4Wheat 518)")
    a = p.parse_args()
    assert "_" not in a.label, "--label must not contain underscores"
    out = REPO / a.out
    (out / "trt").mkdir(parents=True, exist_ok=True)
    task = "deepweeds" if a.task == "deepweeds" else "phenobench"
    a.package = rm.package_of(REPO / a.run_dir, a.package)
    args = rm.run_args(a.package, task, REPO / a.run_dir)
    args.freeze_backbone = False
    if a.img_size:
        args.img_size = a.img_size
    pre = local_path(args.checkpoint_path)
    ckpt = pre if pre == "pretrained" or (pre and os.path.exists(pre)) else "random"
    with contextlib.redirect_stdout(io.StringIO()):
        if a.task == "usu_corn":
            import train_detection_yolo26 as ty
            model = ty.YOLO26Detector(ty.build_seg_model(a.package, args, ckpt, "cpu"), 3, args.img_size, "s", "vitdet")
            model.head.detect.export = True
        elif a.task == "cropandweed":
            import train_detection_yolo26 as ty
            model = ty.YOLO26Detector(ty.build_seg_model(a.package, args, ckpt, "cpu"), 2, args.img_size, args.scale)
            model.head.detect.export = True
        else:
            if task == "phenobench":
                dec = a.decoder or args.decoder
                args.decoder = dec if dec in ("segformer", "segformer_vitdet") else "segformer"
            model = rm.build_model(a.package, task, args, "cpu", checkpoint=ckpt)
    if a.ckpt:
        sd = torch.load(REPO / a.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("model", sd))
    model.eval()
    weights = "fine-tuned" if a.ckpt else ("pretrained backbone, untrained head" if ckpt != "random" else "random weights")
    s = args.img_size
    x = torch.randn(1, 3, s, s)
    name = f"{a.label}_{a.task}_{s}_e2e"
    path = out / "trt" / f"{name}.onnx"
    print(f"== {a.label} {a.task} {s}px ({weights})")
    nrope = bake_rope(model, getattr(args, "patch_size", 16), s)
    npos = bake_pos_embed(model, s) if a.package == "timm_vit" else 0
    if nrope or npos:
        print(f"baked {nrope} rope / {npos} timm position embedding(s)")
    with torch.no_grad():
        ref = model(x)
    t0 = time.time()
    with torch.no_grad():
        torch.onnx.export(model, (x,), str(path), input_names=["image"], output_names=["logits"], opset_version=a.opset,
                          dynamo=True, do_constant_folding=True)
    print("export ok %.0fs" % (time.time() - t0))
    import onnx
    import onnxruntime as ort
    onnx.checker.check_model(str(path))
    ops = collections.Counter(n.op_type for n in onnx.load(str(path)).graph.node)
    print("nodes:", sum(ops.values()))
    res = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    r, o = ref.numpy().ravel(), res.ravel()
    print(f"out {tuple(ref.shape)} rel max diff {np.abs(r - o).max() / (np.abs(r).max() + 1e-12):.2e} "
          f"cos {float(np.dot(r, o) / (np.linalg.norm(r) * np.linalg.norm(o) + 1e-12)):.6f}")
    if a.package == "train":
        import jetson_onnx_unfuse
        import jetson_qk_layers
        (out / "trt_fixed").mkdir(exist_ok=True)
        jetson_onnx_unfuse.main(str(path), str(out / "trt_fixed" / f"{name}.onnx"))
        (out / "trt_fixed" / f"{name}.spec").write_text(jetson_qk_layers.fp32_layers(str(out / "trt_fixed" / f"{name}.onnx")))
    inputs = out / "inputs" / f"{a.task}_{s}.pt"
    if not inputs.exists():
        write_inputs(a.task, s, rm.norm(a.package, args), inputs)
    (out / "trt" / f"{name}.json").write_text(json.dumps(dict(label=a.label, task=a.task, img_size=s, run_dir=a.run_dir,
                                                      package=a.package, weights=weights, ckpt=a.ckpt,
                                                      decoder=a.decoder or getattr(args, "decoder", None)), indent=1))


if __name__ == "__main__":
    main()
