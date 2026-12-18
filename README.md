# AgriVFMBench: Are Vision Foundation Models Ready for Agricultural Robots in the Field?

<p align="center">
  <a href="https://dtu-pas.github.io/agrivfmbench/"><img src="https://img.shields.io/badge/🌐-Project%20Page-green" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.35027"><img src="https://img.shields.io/badge/arXiv-2612.35027-b31b1b" alt="arXiv"></a>
</p>

<p align="center">
  <a href="https://scholar.google.com/citations?user=upyzrnkAAAAJ">Vasileios Tzouras</a> ·
  <a href="https://scholar.google.com/citations?user=LVACmX4AAAAJ">Paraskevas Pegios</a> ·
  <a href="https://scholar.google.com/citations?user=YAx9230AAAAJ">Lazaros Nalpantidis</a>
</p>

<p align="center">
  <em>Technical University of Denmark (DTU) · Pioneer Centre for Artificial Intelligence</em>
</p>

---

<p align="center">
  <img src="docs/figs/fig_teaser.png" alt="General-purpose and agricultural VFMs on eight axes, from worst (inside) to best (outside)" width="560">
</p>

Official repository for the paper *"AgriVFMBench: Are Vision Foundation Models Ready for Agricultural Robots in the Field?"*, an open benchmark of vision foundation models (VFMs) for agricultural robots. It evaluates 17 backbones, spanning general-purpose VFMs, agricultural VFMs, and ImageNet-pretrained models, on five in-field tasks and nine public datasets from ground robots, unmanned aerial vehicles (UAVs), and handheld and fixed cameras. Every backbone is evaluated frozen and fine-tuned with the same task heads, and selected models are also tested for label efficiency, robustness, domain shift, and inference speed and energy on an NVIDIA Jetson Orin Nano.

## Tasks and datasets

| Task | Metric | Dataset | Platform | Country |
|---|---|---|---|---|
| Classification | Accuracy | [DeepWeeds](https://github.com/AlexOlsen/DeepWeeds) | Fixed camera | Australia |
| Semantic segmentation | mIoU | [PhenoBench](https://www.phenobench.org) | UAV | Germany |
| | | [WeedFrance](https://huggingface.co/datasets/Project-AgML/weed_segmentation_france) | Robot | France |
| Detection | Box mAP<sub>50:95</sub> | [CropAndWeed](https://github.com/cropandweed/cropandweed-dataset) | Handheld | Austria |
| | | [Horseradish](https://huggingface.co/datasets/Project-AgML/horseradish_weed_detection) | Handheld, robot | USA |
| | | [USU Corn](https://huggingface.co/datasets/Project-AgML/USU-Corn-WeedDB_detection) | UAV | USA |
| | | [RumexWeeds](https://huggingface.co/datasets/dtu-pcas/RumexWeeds) | Robot | Denmark |
| Instance segmentation | Mask mAP<sub>50:95</sub> | [CropAndWeedAndLeaf (CAWL)](https://zenodo.org/records/20116408) | Handheld | Austria |
| Depth estimation | RMSE (mm) | [Sugar Beets](https://www.ipb.uni-bonn.de/data/sugarbeets2016) | Robot | Germany |

Each dataset keeps its own license.

## Dataset splits

DeepWeeds, PhenoBench, and RumexWeeds use their official splits. The other datasets ship without a usable train / val / test split, so we made our own, as described below. The [`splits/`](splits) folder lists the exact images in each split of all nine datasets, with copies of the official lists for convenience.

| Dataset | Split | Train / val / test | List |
|---|---|---|---|
| DeepWeeds | Official, subset 0 | 10,501 / 3,501 / 3,507 | [`splits/deepweeds`](splits/deepweeds) |
| PhenoBench | Official train and val (test labels are hidden) | 1,407 / 772 / – | [`splits/phenobench`](splits/phenobench) |
| WeedFrance | Ours: stratified by crop and year, 70 / 15 / 15 | 689 / 148 / 148 | [`splits/weedfrance`](splits/weedfrance) |
| CropAndWeed | Ours: random by image, 60 / 20 / 20 | 4,623 / 1,541 / 1,541 | [`splits/cropandweed`](splits/cropandweed) |
| Horseradish | Ours: duplicates removed, random by image, 80 / 10 / 10 | 1,658 / 207 / 208 | [`splits/horseradish`](splits/horseradish) |
| USU Corn | Ours: grouped by source image, about 82.5 / 8.75 / 8.75 | 661 / 70 / 69 | [`splits/usu_corn`](splits/usu_corn) |
| RumexWeeds | Official `dataset_splits/` (four protocols) | see below | [`splits/rumexweeds`](splits/rumexweeds) |
| CAWL | Ours: random by plant group, 70 / 15 / 15 | 241 / 52 / 52 | [`splits/cawl`](splits/cawl) |
| Sugar Beets (depth) | Ours: random by frame, 70 / 15 / 15 | 1,463 / 313 / 314 | [`splits/sugarbeets_depth`](splits/sugarbeets_depth) |
| Sugar Beets (segmentation, domain shift only) | Ours: held-out days, test only | – / – / 1,510 | [`splits/sugarbeets_seg`](splits/sugarbeets_seg) |

### Official splits

- **DeepWeeds.** We use subset 0 of the official five-fold labels: `train_subset0.csv`, `val_subset0.csv`, and `test_subset0.csv` from the [`labels/`](https://github.com/AlexOlsen/DeepWeeds/tree/master/labels) folder. We train on the full, unbalanced train split (not `train_subset0_balanced.csv`). `splits/deepweeds/{train,val,test}.csv` are copies of these three files (`Filename,Label`).
- **PhenoBench.** We train on the official `train/` split and report on `val/`, because the labels of `test/` are hidden. We keep three classes: soil, crop, and weed. The partial-crop (3) and partial-weed (4) labels are mapped to soil (0), and 255 is ignored. `splits/phenobench/{train,val}.txt` list the image names.
- **RumexWeeds.** We use the split files in the dataset's `dataset_splits/` folder. Both dock species are merged into one class, *Rumex*, and images are downscaled by a factor of two to 960 × 600 px, with the boxes scaled to match. `splits/rumexweeds/` holds copies of the twelve split files used, which list image paths relative to the dataset root.

  | Protocol | Split files | Train / val / test |
  |---|---|---|
  | Same farms (random) | `random_{train,val,test}.txt` | 2,796 / 1,411 / 1,303 |
  | Unseen farm: Lundholm | `lundholm_{train,val,test}.txt` | 2,505 / 877 / 2,128 |
  | Unseen farm: Stengård | `stengard_{train,val,test}.txt` | 1,896 / 812 / 2,802 |
  | Unseen season: Stengård, Oct. | `20211006_stengard_{train,val,test}.txt` | 3,162 / 1,080 / 1,268 |

### Splits we created

- **WeedFrance.** The Hugging Face release, `Project-AgML/weed_segmentation_france`, has a single split of 985 images. We concatenate its eight parquet shards in order (`train-00000` to `train-00007`), group the rows by `(crop, year)`, and draw the split with NumPy seed 0. Within each group, 15% of the rows go to val, 15% to test, and the rest to train, with at least one image each in val and test:

  ```python
  import numpy as np

  groups = {}
  for i, (crop, year) in enumerate(zip(crops, years)):   # parquet row order
      groups.setdefault((crop, year), []).append(i)
  rng = np.random.default_rng(0)
  train, val, test = [], [], []
  for idx in groups.values():                             # insertion order
      rng.shuffle(idx)
      n_val = max(1, round(len(idx) * 0.15))
      n_test = max(1, round(len(idx) * 0.15))
      val += idx[:n_val]
      test += idx[n_val:n_val + n_test]
      train += idx[n_val + n_test:]
  train, val, test = sorted(train), sorted(val), sorted(test)
  ```

  `splits/weedfrance/{train,val,test}.csv` list the parquet row (`hf_row`), the original file name (`image`), the crop, and the year.
- **CropAndWeed.** We use the `CropOrWeed2` bounding boxes (two classes, crop
  and weed) on all 7,705 images that have them. We split them at random by
  image, 60 / 20 / 20. `splits/cropandweed/{train,val,test}.txt` list the image
  names, e.g. `ave-0035-0005`.
- **Horseradish.** The Hugging Face release, `Project-AgML/horseradish_weed_detection`, has 2,697 rows, split into 2,102 / 398 / 197 by its `split` column. We found that 624 of the train rows are exact byte-for-byte duplicates of other rows, so we dropped them, which leaves 2,073 unique images. Since the duplicates had to be removed anyway, we discarded the original split and re-split the images at random by image, 80 / 10 / 10. The release has no session or tile metadata, so the split cannot be grouped. `splits/horseradish/{train,val,test}.csv` list the parquet row (`hf_row`, 0-based), the original file name, and the original split.
- **USU Corn.** The Hugging Face release, `Project-AgML/USU-Corn-WeedDB_detection`, has 800 tiles of 640 × 640 px, cut from UAV images. Its `split` column splits by tile, so tiles of the same UAV image fall into different splits. We instead split by `base_image_index`: the 64 source images go 41 / 12 / 11 into train / val / test, keeping the release's tile proportions. No source image is shared between splits. `splits/usu_corn/{train,val,test}.csv` list the parquet row, the tile file name, `base_image_index`, the tile offsets, and the original split.
- **CAWL.** The Zenodo release has 345 single-plant images and no held-out
  split: its `test.txt` lists all 345 images. We split them 70 / 15 / 15 into
  groups at random. The 141 `ave-` images are grouped by plant, using the
  `ave-<photo>-<plant>` prefix of the file name (115 plants), so near-duplicate
  crops of one plant stay in one split. Each of the 204 `vwg-` images is its
  own group, which gives 319 groups in total.
  `splits/cawl/{train,val,test}.txt` list the image names.
- **Sugar Beets (depth).** We use the Kinect RGB-D frames of one recording
  chunk per date, for seven dates from 18 May 2016 on:
  `bonirob_2016-05-18-11-28-44_1`, `05-23-11-07-45_6`, `05-27-10-16-47_3`,
  `05-31-15-00-34_4`, `06-06-12-51-31_5`, `06-10-12-24-04_1`, and
  `06-14-11-06-42_3`. Every colour and depth pair gets the same fixed crop,
  rows 40–296 and columns 128–384 of the 424 × 512 frame. This gives 2,090
  pairs of 256 × 256 px, with depth in millimetres. We split the frames at
  random: 70% for training (seed 42), and the remaining 30% halved at random
  into val and test. `splits/sugarbeets_depth/{train,val,test}.csv` list the
  chunk and the Kinect frame index (`camera/kinect/color/color_<frame>.png` and
  `depth/depth_<frame>.png`).
- **Sugar Beets (segmentation, domain shift only).** For the cross-platform test, models fine-tuned on PhenoBench are evaluated unchanged on the official crop and weed annotations of Sugar Beets 2016. The test split holds five days spread over the season: 28 April and 4, 12, 18, and 27 May 2016, for 1,510 images. Masks map black to soil, green to crop, and red to weed, and all other colours are ignored. `splits/sugarbeets_seg/test.csv` lists the images, relative to the extracted annotation release. For the other domain-shift directions, PhenoBench models are tested on the WeedFrance test split, and WeedFrance models on the PhenoBench val split.

### Label-efficiency subsets

For label efficiency, we train on 1, 2, 5, 10, and 25% of the training split of DeepWeeds, CropAndWeed, and PhenoBench. The val and test splits stay unchanged. For a fraction *f* (0.01 to 0.25) of a training split with *n* images and each seed *s* ∈ {0, 1, 2}, the subset keeps the first ⌈*f* · *n*⌉ indices of `np.random.default_rng(s).permutation(n)`, with at least one image. These indices refer to the training list in the order of the split files: sorted file names, and CSV order for DeepWeeds. For DeepWeeds, the draw is made per class: one generator goes through the classes in label order and permutes each class's indices, with *n* the size of that class, so every class keeps at least one image. One seed's subsets are nested: 1% ⊂ 2% ⊂ 5% ⊂ 10% ⊂ 25%.

### kNN evaluation

Weighted kNN accuracy uses the same splits: the train split is the reference set, and the test split is scored. CropAndWeed and CAWL use square crops around every labelled box or leaf mask, resized to 224 px, with the same minimum sizes as in training.

## Backbones

| Group | Models |
|---|---|
| General-purpose VFMs | [DINOv3](https://github.com/facebookresearch/dinov3) (ViT-S, ViT-B), [DINOv3 ConvNeXt](https://github.com/facebookresearch/dinov3) (T, S, B), [SigLIP 2](https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli), [SAM image encoder](https://huggingface.co/timm/samvit_base_patch16.sa1b) |
| ImageNet-pretrained | [Supervised ViT](https://huggingface.co/timm/vit_base_patch16_224.augreg2_in21k_ft_in1k), [LeJEPA](https://huggingface.co/OK-AI/lejepa-vitb16-pretrain-in1k), [MAE](https://github.com/facebookresearch/mae), [MobileNetV4](https://huggingface.co/timm/mobilenetv4_conv_small.e2400_r224_in1k) |
| Agricultural VFMs | [FoMo4Wheat](https://huggingface.co/PheniX-Lab/FoMo4Wheat), [SPROUT](https://github.com/UTokyo-FieldPhenomics-Lab/SPROUT) (S, B), [LeafVision](https://github.com/LABA-SNU/LeafVision), [PlantSSL](https://github.com/ilyassmoummad/sslplant), [AgriMAE](https://huggingface.co/dtu-pcas/AgriMAE) |

## How to run

### Setup

```bash
git clone https://github.com/DTU-PAS/agrivfmbench.git
cd agrivfmbench
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export AGRIVFMBENCH_DOWNSTREAM_DIR=$PWD/data AGRIVFMBENCH_DATA_DIR=$PWD/data AGRIVFMBENCH_CKPT_DIR=$PWD/checkpoints
```

All training and evaluation modules run from `src/`. FoMo4Wheat uses `xformers` if it is installed. Without it, set `XFORMERS_DISABLED=1`.

### Data

Download each dataset from the link in the table above. Then place its images in the splits of [`splits/`](splits), in this layout under `$AGRIVFMBENCH_DOWNSTREAM_DIR`:

```text
DeepWeeds/                          all images in one folder + lp_labels/{train,val,test}_subset0.csv
PhenoBench/PhenoBench/{train,val}/{images,semantics}/
weed_segmentation_france_images/{train,val,test}/{images,masks}/
CropAndWeedSplits/{images,bboxes}/{train,val,test}/
horseradish_weed_images/{train,val,test}/{images,labels}/
usu_corn_weeddb_images/{train,val,test}/{images,labels}/
CropAndWeedAndLeaf/{train,val,test}/{images,labels}/
```

Each label file has the same name as its image:

- **Detection** (CropAndWeed, Horseradish, USU Corn): one headerless CSV per image, one box per line, `left,top,right,bottom,label` in pixels.
  - CropAndWeed: the `CropOrWeed2` CSVs as released (two extra stem columns are ignored).
  - Horseradish and USU Corn: converted from the Hugging Face `objects` column, where each box is `[x, y, w, h]` and becomes `x,y,x+w,y+h,category`.
- **WeedFrance masks:** the colour PNGs of the release.
- **CAWL labels:** the released YOLO segmentation `.txt` files.
- **PhenoBench:** used as released.

RumexWeeds and Sugar Beets are converted by scripts, which write to `$AGRIVFMBENCH_DOWNSTREAM_DIR`:

```bash
python scripts/prepare_rumex.py <RumexWeeds folder>                     # -> RumexWeedsDet/<protocol>
python scripts/prepare_sugarbeets_depth.py <bonirob_* chunks...>        # -> SugarBeetDepth, split from splits/sugarbeets_depth
python scripts/prepare_sugarbeets_seg.py <ijrr_sugarbeets_2016_annotations>   # -> SugarBeetSeg
```

Continual pretraining uses [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K). `python scripts/prepare_agrifield.py` downloads it and writes its 39,963 train and validation images to `$AGRIVFMBENCH_DATA_DIR/AgriField40K/full`.

### Pretrained weights

ConvNeXt, MobileNetV4, SigLIP 2, SAM, and the supervised ViT download through `timm`. Download the others from the links in the backbone table into `checkpoints/`, at the path below:

| Model | `--model` | Weights |
|---|---|---|
| DINOv3-S/B | `dinov3_vits`, `dinov3_vitb` | `checkpoints/dinov3_vit{s,b}16_pretrain_lvd1689m-*.pth` |
| DINOv3 ConvNeXt-T/S/B | `dinov3_convnextt`, `dinov3_convnexts`, `dinov3_convnextb` | `timm` |
| MobileNetV4 | `mobilenetv4_small` | `timm` |
| SigLIP 2 | `siglip2_vitb` | `timm` |
| SAM | `sam_vitb` | `timm` |
| Supervised ViT | `sup_vitb` | `timm` |
| LeJEPA | `lejepa_vitb` | `checkpoints/lejepa/model.safetensors` |
| MAE | `mae_vitb` | `checkpoints/mae_visualize_vit_base.pth` |
| AgriMAE | `agrimae_vitb` | `checkpoints/agrimae_vitb.pth` |
| FoMo4Wheat | `fomo4wheat_vitb` | `checkpoints/fomo4wheat/weight/FoMo4Wheat_base.pth` |
| SPROUT-S/B | `sprout_vits`, `sprout_vitb` | `checkpoints/sprout/weight/SPROUT_{small,base}.ckpt` |
| LeafVision | `leafvision_vitb` | `checkpoints/leafvision/LeafVision_DINO_vit_base.pth` |
| PlantSSL | `sslplant_vitb` | `checkpoints/sslplant/sslplant_vitb16_timm.pth` |

For PlantSSL, save the authors' checkpoint as `checkpoints/sslplant/sslplant_vitb16.pth` and convert it with `python scripts/convert_sslplant.py`.

### Training and evaluation

Run from `src/` with a model from the table above and one of the tasks `deepweeds`, `phenobench`, `weedfrance`, `cropandweed`, `horseradish`, `usu_corn`, or `cawl`:

```bash
cd src
# fine-tuned
python -m run --model sprout_vitb --task cropandweed \
    --seed 0 --output-dir ../runs/fullft/sprout_vitb/cropandweed/s0 --no-wandb
# frozen: the same command with --freeze-backbone
python -m run --model dinov3_convnextb --task cropandweed --freeze-backbone \
    --seed 0 --output-dir ../runs/frozen/dinov3_convnextb/cropandweed/s0 --no-wandb
```

Each model's frozen and fine-tuned settings for every task are in `src/configs/`. Flags on the command line override them. With `--model` and `--task`, `--help` lists every option.

- **Seeds.** `--seed 0`, `1`, and `2`. To run an existing run again with another seed, changing nothing else, use `python scripts/rerun_with_seed.py --run-dir <run> --task <task> --seed 1 --out-dir <dir>`.
- **Label efficiency.** Add `--train-fraction 0.01` (also `0.02`, `0.05`, `0.1`, and `0.25`) for DeepWeeds, CropAndWeed, and PhenoBench.
- **RumexWeeds.** Use `--task horseradish` with `AGRIVFMBENCH_DOWNSTREAM_DIR=$AGRIVFMBENCH_DOWNSTREAM_DIR/RumexWeedsDet/<protocol>`, where the protocol is `random`, `lundholm`, `stengard`, or `stengard_oct`.
- **Architecture and pretraining.** For SPROUT, `--freeze-part stem` or `--freeze-part transformer` freezes its convolutional input layers or its transformer, and `--reinit-stem` or `--reinit-transformer` starts them from random weights. For DINOv3, `--conv-stem replace` replaces the patch embedding with a randomly initialised convolutional stem.

### Other experiments

| Experiment | Command |
|---|---|
| Depth estimation | `cd src && python ../scripts/train_depth.py --model dinov3_vitb --mode frozen --seed 0` (`--mode finetune` for fine-tuning; `--checkpoint <backbone.pth>` for DIET-CP) |
| kNN accuracy | `cd src && python -m eval.knn_eval --task cropandweed --model dinov3_vitb` (also `deepweeds`, `cropandweedandleaf`) |
| CKA, between models | `cd src && python -m eval.cka_across_models --task usu_corn` |
| CKA, before vs. after fine-tuning | `cd src && python -m eval.cka_finetuning --model sprout_vitb --task cropandweed --other <run>/best.pth` |
| AP by object size | `python scripts/size_ap.py --task cropandweed --ref-size 512 --run-dir <run> --out <json>` |
| Robustness | `python scripts/robustness_eval.py cache cropandweed --size 512`, then `python scripts/robustness_eval.py eval cropandweed --run-dir <run> --name <name>` |
| Domain shift | `python scripts/domain_shift_eval.py --wf-run <WeedFrance run> --pb-run <PhenoBench run> --name <name>` (PhenoBench ↔ WeedFrance) and `python scripts/domain_shift_sugarbeets.py --pb-run <PhenoBench run> --name <name> --split test` |
| Continual pretraining | `cd src && python -m train.cpt_adaptformer --out <dir>`, `python -m train.cpt_explora --out <dir>` (ExPLoRA; both on [AgriField-40K](https://huggingface.co/datasets/dtu-pcas/AgriField-40K)), `python -m train.cpt_dietcp --task deepweeds --out <dir>` (DIET-CP) |
| Real-time detector | `python scripts/train_detection_yolo26.py --run-dir <CropAndWeed run> --out-dir <dir>` |
| Jetson timing | see below |

Model names are the same as for `--model`.

To evaluate a continually pretrained backbone, train with `--model dinov3_vitb --checkpoint-path <file>`. For AdaptFormer and ExPLoRA, `<file>` is an export in `<dir>/backbones/`. For DIET-CP, it is `<dir>/backbone.pth`.

### Jetson timing

Export each model on a computer with `onnx` and `onnxruntime` installed. `--task` is `deepweeds`, `phenobench`, `cropandweed`, or `usu_corn`:

```bash
python scripts/jetson_export_e2e.py --run-dir <run> --task deepweeds --label DINOv3-B --ckpt <run>/best.pth --out jetson
```

`--label` is the model name in the results, without underscores. Copy `jetson/` and `scripts/` to the Jetson. There, `JETSON_ENV` is a script that activates a Python environment with PyTorch for JetPack. Then run:

```bash
JETSON_ROOT=$PWD/jetson JETSON_ENV=<env script> bash scripts/jetson_e2e_run.sh
```

It builds a TensorRT FP16 engine for every export and times each one in two sessions. Results go to `jetson/results/e2e_a/rows.jsonl` and `jetson/results/e2e_b/rows.jsonl`. The paper's runs used the MAXN SUPER power mode, with `sudo jetson_clocks` run first.

## Citation

```bibtex
@misc{agrivfmbench,
  title         = {AgriVFMBench: Are Vision Foundation Models Ready for Agricultural Robots in the Field?},
  author        = {Vasileios Tzouras and Paraskevas Pegios and Lazaros Nalpantidis},
  year          = {2026},
  eprint        = {2612.35027},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2612.35027}
}
```

## License

This code is released under the [MIT License](LICENSE), except for the third-party code below, which keeps its original license:

- `src/dinov3`: [DINOv3](https://github.com/facebookresearch/dinov3), under the [DINOv3 License](src/dinov3/LICENSE.md).
- `src/dinov2_arch`: [DINOv2](https://github.com/facebookresearch/dinov2) code as distributed with [FoMo4Wheat](https://huggingface.co/PheniX-Lab/FoMo4Wheat), under the [Apache License 2.0](src/dinov2_arch/LICENSE) and the [FoMo4Wheat MIT License](src/dinov2_arch/LICENSE-FoMo4Wheat).
- `src/adapters/lora.py`: adapted from [LoRA](https://github.com/microsoft/LoRA), under the MIT License (Copyright (c) Microsoft Corporation).
- `src/sprout`: `full_utils.py`, `full_unet.py`, `full_attention_rope.py`, and `unet_stem.py` come from [SPROUT](https://github.com/UTokyo-FieldPhenomics-Lab/SPROUT), under the Apache License 2.0 + NO CLAUDE License ([src/sprout/LICENSE](src/sprout/LICENSE)). `DITmodel_cls.py` is [DiT](https://github.com/facebookresearch/DiT) code distributed with SPROUT, under CC BY-NC 4.0 ([src/sprout/LICENSE-DiT](src/sprout/LICENSE-DiT)). The remaining files in `src/sprout` build on this code and are distributed under the SPROUT license.

The real-time detector script (`scripts/train_detection_yolo26.py`) uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is installed separately and licensed under AGPL-3.0; work built on that script must follow its terms.
