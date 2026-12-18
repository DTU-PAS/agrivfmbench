import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, ignore_index=255, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets, weight=None):
        ce_loss = F.cross_entropy(
            inputs, targets, weight=weight, reduction="none"
        )
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.ignore_index is not None:
            mask = targets != self.ignore_index
            focal_loss = focal_loss[mask]

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


class DiceLoss(nn.Module):
    def __init__(self, num_classes, smooth=1.0, ignore_index=255):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_index = ignore_index

    def forward(self, inputs, targets):
        mask = targets != self.ignore_index
        targets = targets.clone()
        targets[~mask] = 0

        inputs = F.softmax(inputs, dim=1)
        targets_one_hot = (
            F.one_hot(targets, num_classes=self.num_classes)
            .permute(0, 3, 1, 2)
            .float()
        )

        mask = mask.unsqueeze(1).float()
        inputs = inputs * mask
        targets_one_hot = targets_one_hot * mask

        inputs = inputs.reshape(inputs.shape[0], self.num_classes, -1)
        targets_one_hot = targets_one_hot.reshape(
            targets_one_hot.shape[0], self.num_classes, -1
        )

        intersection = (inputs * targets_one_hot).sum(-1)
        cardinality = inputs.sum(-1) + targets_one_hot.sum(-1)
        dice_score = (2.0 * intersection + self.smooth) / (
            cardinality + self.smooth
        )

        valid = targets_one_hot.sum(-1) > 0
        dice_score = dice_score * valid
        return 1 - dice_score[:, 1:].sum() / (valid[:, 1:].sum() + 1e-6)


class SegmentationLoss(nn.Module):
    def __init__(
        self, weight=None, gamma=2.0, num_classes=3, ignore_index=255
    ):
        super().__init__()
        self.focal = FocalLoss(gamma=gamma, ignore_index=ignore_index)
        self.dice = DiceLoss(
            num_classes=num_classes, ignore_index=ignore_index
        )
        if weight is not None:
            self.register_buffer(
                "weight", torch.tensor(weight, dtype=torch.float32)
            )
        else:
            self.weight = None

    def forward(self, inputs, targets):
        weight = (
            self.weight.to(inputs.device) if self.weight is not None else None
        )
        f_loss = self.focal(inputs, targets, weight=weight)
        d_loss = self.dice(inputs, targets)
        return f_loss + d_loss
