import math

import torch
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops import MultiScaleRoIAlign
from torchvision.ops.poolers import _filter_input, _multiscale_roi_align, initLevelMapper


class ExactAnchorGenerator(AnchorGenerator):

    def forward(self, image_list, feature_maps):
        grid_sizes = [f.shape[-2:] for f in feature_maps]
        image_size = image_list.tensors.shape[-2:]
        dtype, device = feature_maps[0].dtype, feature_maps[0].device
        strides = [[torch.tensor(image_size[0] / g[0], dtype=torch.float32, device=device),
                    torch.tensor(image_size[1] / g[1], dtype=torch.float32, device=device)] for g in grid_sizes]
        self.set_cell_anchors(dtype, device)
        per_map = self.grid_anchors(grid_sizes, strides)
        return [torch.cat(per_map) for _ in range(len(image_list.image_sizes))]


class ExactRoIAlign(MultiScaleRoIAlign):

    def forward(self, x, boxes, image_shapes):
        feats = _filter_input(x, self.featmap_names)
        if self.scales is None or self.map_levels is None:
            h = max(s[0] for s in image_shapes)
            self.scales = [f.shape[-2] / h for f in feats]
            lvl = [round(-math.log2(s)) for s in self.scales]
            self.map_levels = initLevelMapper(lvl[0], lvl[-1], canonical_scale=self.canonical_scale,
                                              canonical_level=self.canonical_level)
        return _multiscale_roi_align(feats, boxes, self.output_size, self.sampling_ratio, self.scales, self.map_levels)


def _exact_pool(p):
    return ExactRoIAlign(p.featmap_names, p.output_size, p.sampling_ratio,
                         canonical_scale=p.canonical_scale, canonical_level=p.canonical_level)


def use_exact_geometry(model):
    ag = model.rpn.anchor_generator
    model.rpn.anchor_generator = ExactAnchorGenerator(ag.sizes, ag.aspect_ratios)
    rh = model.roi_heads
    rh.box_roi_pool = _exact_pool(rh.box_roi_pool)
    if getattr(rh, "mask_roi_pool", None) is not None:
        rh.mask_roi_pool = _exact_pool(rh.mask_roi_pool)
    return model
