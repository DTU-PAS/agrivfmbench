import argparse
import json
import os
import random
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
OUT_ROOT = REPO / "results/cka"
TASKS = ["deepweeds", "weedfrance", "cropandweed", "cropandweedandleaf"]
PATCHES_PER_IMAGE = 16
IMG_EXT = (".jpg", ".jpeg", ".png")


def split_images(task, split):
    if task == "deepweeds":
        import csv

        from eval.knn_eval import task_setup
        root, csvs, _ = task_setup(task)
        with open(csvs[split]) as fh:
            return [f"{root}/{r['Filename']}" for r in csv.DictReader(fh)]
    if task == "weedfrance":
        from data.weedfrance_dataset import DATA_ROOT
        d = f"{DATA_ROOT}/{split}/images"
    elif task == "cropandweed":
        from data.cropandweed_dataset import CROPANDWEED_ROOT
        d = f"{CROPANDWEED_ROOT}/images/{split}"
    else:
        from data.cawl_dataset import CROPANDWEEDANDLEAF_ROOT
        d = f"{CROPANDWEEDANDLEAF_ROOT}/{split}/images"
    return sorted(f"{d}/{f}" for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def image_list(task, n):
    paths = []
    for split in ("test", "val", "train"):
        ps = split_images(task, split)
        paths += ps if len(paths) + len(ps) <= n else random.Random(0).sample(ps, n - len(paths))
        if len(paths) >= n:
            break
    return paths


def depth_of(backbone):
    for attr in ("blocks", "model.blocks", "transformer.blocks"):
        m = backbone
        try:
            for a in attr.split("."):
                m = getattr(m, a)
            return len(m)
        except AttributeError:
            continue
    raise ValueError(f"no transformer blocks found in {type(backbone).__name__}")


def load_into(backbone, path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for key in ("model", "state_dict", "teacher"):
        if isinstance(ck, dict) and key in ck and isinstance(ck[key], dict):
            ck = ck[key]
    ref = backbone.state_dict()
    params = {n for n, _ in backbone.named_parameters()}
    anchor = max(params, key=len)
    prefixes = {k[: len(k) - len(anchor)] for k in ck if k.endswith(anchor)}
    prefix = max(prefixes, key=lambda p: sum(p + n in ck for n in params)) if prefixes else ""
    new, missing = {}, []
    for name, t in ref.items():
        v = ck.get(prefix + name)
        if v is None:
            if name in params:
                missing.append(name)
            continue
        if v.shape != t.shape:
            if "pos_embed" in name and v.dim() == 3:
                v = resize_pos_embed(v, t.shape)
            else:
                raise ValueError(f"{name}: {tuple(v.shape)} vs {tuple(t.shape)}")
        new[name] = v
    assert not missing, f"{len(missing)} parameters not in {path} (prefix {prefix!r}): {missing[:5]}"
    backbone.load_state_dict(new, strict=False)
    return len(new), prefix


def resize_pos_embed(v, shape):
    import torch.nn.functional as F
    n_prefix = v.shape[1] - int((v.shape[1]) ** 0.5) ** 2
    n_prefix = n_prefix if n_prefix in (0, 1) else 1
    prefix, grid = v[:, :n_prefix], v[:, n_prefix:]
    s_old, s_new = int(grid.shape[1] ** 0.5), int((shape[1] - n_prefix) ** 0.5)
    grid = grid.reshape(1, s_old, s_old, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid.float(), size=(s_new, s_new), mode="bicubic", align_corners=False)
    return torch.cat([prefix, grid.permute(0, 2, 3, 1).reshape(1, s_new * s_new, -1)], 1)


@torch.no_grad()
def extract(backbone, paths, depth, device, norm="imagenet"):
    from PIL import Image

    from eval.knn import make_transform
    tf = make_transform(224, norm)
    g = torch.Generator().manual_seed(0)
    pat, img = [[] for _ in range(depth)], [[] for _ in range(depth)]
    for i in range(0, len(paths), 32):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 32]]).to(device)
        if hasattr(backbone, "block_outputs"):
            outs = backbone.block_outputs(x)
            gc = outs[-1].shape[-1]
            coarse = torch.stack([torch.randperm(gc * gc, generator=g)[:PATCHES_PER_IMAGE] for _ in range(len(x))])
            for b, o in enumerate(outs):
                o = o.float()
                h, w = o.shape[-2:]
                flat = (((coarse // gc * 2 + 1) * h) // (2 * gc)) * w + ((coarse % gc * 2 + 1) * w) // (2 * gc)
                t = o.flatten(2).transpose(1, 2)
                pat[b].append(torch.gather(t, 1, flat.to(device)[..., None].expand(-1, -1, t.shape[-1]))
                              .reshape(-1, t.shape[-1]).cpu())
                img[b].append(t.mean(1).cpu())
            continue
        outs = backbone.get_intermediate_layers(x, n=list(range(depth)), reshape=True, norm=False)
        for b, o in enumerate(outs):
            o = (o[0] if isinstance(o, (list, tuple)) else o).float()
            t = o.flatten(2).transpose(1, 2)
            if b == 0:
                idx = torch.stack([torch.randperm(t.shape[1], generator=g)[:PATCHES_PER_IMAGE]
                                   for _ in range(len(t))]).to(device)
            pat[b].append(torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[-1])).reshape(-1, t.shape[-1]).cpu())
            img[b].append(t.mean(1).cpu())
    return [(torch.cat(p), torch.cat(m)) for p, m in zip(pat, img)]


def cka(x, y, standardise=False):
    x, y = x.double().cuda(), y.double().cuda()
    x, y = x - x.mean(0), y - y.mean(0)
    if standardise:
        x, y = x / (x.std(0) + 1e-6), y / (y.std(0) + 1e-6)
    return float((y.T @ x).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm()))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="eval.knn_eval.MODELS name (the reference version)")
    p.add_argument("--task", required=True, choices=TASKS)
    p.add_argument("--other", required=True, help="MODELS name of the same family, or a checkpoint path")
    p.add_argument("--label", required=True, help="name of the comparison in the output file")
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--adaptformer", action="store_true", help="the other checkpoint has AdaptFormer adapters (bottleneck 512, scale 0.1 as in the AdaptFormer CPT): add them before loading")
    a = p.parse_args()

    from eval.knn_eval import MODELS, build_backbone
    package, arch, ckpt, extra, norm = MODELS[a.model]
    if a.other in MODELS:
        assert MODELS[a.other][:2] == (package, arch) and MODELS[a.other][4] == norm, "different model family"
        other_path = MODELS[a.other][2]
    else:
        other_path = a.other

    device = "cuda"
    backbone = build_backbone(package, arch, ckpt, extra, 2, device).float()
    depth = depth_of(backbone)
    paths = image_list(a.task, a.n)
    ref = extract(backbone, paths, depth, device, norm)
    if a.adaptformer:
        from adapters.adaptformer import apply_adaptformer
        apply_adaptformer(backbone, bottleneck_dim=512, scale=0.1)
        backbone = backbone.to(device).float()
    n_loaded, prefix = load_into(backbone, other_path)
    other = extract(backbone, paths, depth, device, norm)

    blocks = [{"block": b, "cka_patch_std": cka(ref[b][0], other[b][0], standardise=True),
               "cka_patch": cka(ref[b][0], other[b][0]), "cka_img": cka(ref[b][1], other[b][1])}
              for b in range(depth)]
    out = {"model": a.model, "reference": str(ckpt), "other": str(other_path), "label": a.label,
           "task": a.task, "n_images": len(paths), "patches_per_image": PATCHES_PER_IMAGE,
           "tensors_loaded": n_loaded, "checkpoint_prefix": prefix, "norm": norm or "imagenet", "blocks": blocks}
    d = OUT_ROOT / a.task
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{a.model}__{a.label}.json").write_text(json.dumps(out, indent=1))
    print(f"{a.model} vs {a.label} on {a.task} ({len(paths)} images): cka_patch_std "
          + " ".join(f"{r['cka_patch_std']:.3f}" for r in blocks), flush=True)


if __name__ == "__main__":
    main()
