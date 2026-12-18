import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

from data.normalization import mean_std


class CsvImageDataset(Dataset):

    def __init__(self, root, csv_path, transform):
        self.root = Path(root)
        self.transform = transform
        with open(csv_path, newline="") as f:
            self.samples = [
                (row["Filename"], int(row["Label"]))
                for row in csv.DictReader(f)
            ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        image = Image.open(self.root / filename).convert("RGB")
        return self.transform(image), label


def make_transform(img_size, norm="imagenet"):
    mean, std = mean_std(norm)
    return v2.Compose(
        [
            v2.Resize((img_size, img_size)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean=mean, std=std),
        ]
    )


@torch.no_grad()
def extract_embeddings(backbone, loader, device):
    feats, labels = [], []
    for images, batch_labels in loader:
        images = images.to(device)
        _, cls_token = backbone.get_intermediate_layers(
            images, n=1, reshape=False, return_class_token=True, norm=True
        )[0]
        feats.append(F.normalize(cls_token.float(), dim=-1).cpu())
        labels.append(batch_labels)
    return torch.cat(feats), torch.cat(labels)


def weighted_knn_predict(
    train_feats, train_labels, val_feats, k, num_classes, temperature
):
    similarity = (
        val_feats @ train_feats.T
    )
    topk_sim, topk_idx = similarity.topk(k, dim=1)
    topk_labels = train_labels[topk_idx]
    weights = topk_sim.div(temperature).exp()
    one_hot = F.one_hot(topk_labels, num_classes).float()
    votes = (one_hot * weights.unsqueeze(-1)).sum(
        dim=1
    )
    return votes.argmax(dim=1)


def report_accuracy(preds, labels, num_classes, class_names, verbose=True):
    overall = (preds == labels).float().mean().item()
    per_class = []
    for c in range(num_classes):
        mask = labels == c
        acc = (
            (preds[mask] == labels[mask]).float().mean().item()
            if mask.any()
            else float("nan")
        )
        per_class.append(acc)
    macro = sum(a for a in per_class if a == a) / sum(
        1 for a in per_class if a == a
    )
    if verbose:
        print(
            f"  overall accuracy: {overall:.4f}   macro (per-class mean): {macro:.4f}"
        )
        for name, acc, n in zip(
            class_names,
            per_class,
            [(labels == c).sum().item() for c in range(num_classes)],
        ):
            print(
                f"    {name:16s} n={n:5d}  acc={acc:.4f}"
                if acc == acc
                else f"    {name:16s} n=0"
            )
    return {"overall": overall, "macro": macro, "per_class": per_class}


def evaluate_checkpoint(
    backbone,
    train_loader,
    val_loader,
    device,
    ks,
    num_classes,
    class_names,
    temperature=0.07,
    verbose=True,
):
    train_feats, train_labels = extract_embeddings(
        backbone, train_loader, device
    )
    val_feats, val_labels = extract_embeddings(backbone, val_loader, device)
    results = {}
    for k in ks:
        if verbose:
            print(f" k={k}:")
        preds = weighted_knn_predict(
            train_feats, train_labels, val_feats, k, num_classes, temperature
        )
        results[k] = report_accuracy(
            preds, val_labels, num_classes, class_names, verbose=verbose
        )
    return results
