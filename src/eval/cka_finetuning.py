import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--other", required=True, help="the fine-tuned checkpoint (best.pth of a run)")
    p.add_argument("--n", type=int, default=1000)
    a = p.parse_args()
    prev_f = REPO / f"results/cka/{a.task}/{a.model}__fullft.json"
    prev = json.loads(prev_f.read_text()) if prev_f.exists() else None
    from eval.knn_eval import MODELS, build_backbone
    package, arch, ckpt, extra, norm = MODELS[a.model]
    from eval.cka_blocks import cka, depth_of, extract, image_list, load_into
    backbone = build_backbone(package, arch, ckpt, extra, 2, "cuda").float()
    depth = depth_of(backbone)
    paths = image_list(a.task, prev["n_images"] if prev else a.n)
    ref = extract(backbone, paths, depth, "cuda", norm)
    load_into(backbone, a.other)
    other = extract(backbone, paths, depth, "cuda", norm)
    m = [[cka(ref[i][0], other[j][0], standardise=True) for j in range(depth)] for i in range(depth)]
    diag = [m[i][i] for i in range(depth)]
    out = {"model": a.model, "task": a.task, "other": a.other, "n_images": len(paths), "matrix": m}
    if prev:
        out["max_diag_diff_vs_stored"] = max(abs(d - b["cka_patch_std"]) for d, b in zip(diag, prev["blocks"]))
        print(a.model, a.task, "max |diag - stored| =", round(out["max_diag_diff_vs_stored"], 4), flush=True)
    f = REPO / f"results/cka/{a.task}/{a.model}__fullft_matrix.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
