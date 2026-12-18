"""DPA-P2PNet point detector for the v3 backbone test and v3 pass 1.

Backbone + 3-level FPN + deformable point proposals + multi-scale decoding.
The model returns point coordinates and ``nc+1`` class logits. There is no
polygon head and no mask head here.

Loss follows the released prompter criterion:
  Hungarian cost = -p_class + point_cost * L2_px
  cross-entropy with background weight eos_coef
  MSE point loss with coefficient reg_loss_coef
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _mlp(inp: int, hidden: int, num_layers: int, out: int, drop: float = 0.1) -> nn.Module:
    layers = []
    dims = [inp] + [hidden] * (num_layers - 1)
    for n, k in zip(dims, dims[1:]):
        layers += [nn.Linear(n, k), nn.ReLU(inplace=True), nn.Dropout(drop)]
    layers.append(nn.Linear(dims[-1], out))
    return nn.Sequential(*layers)


def hungarian_point_match(pred_logits, pred_coords, gt_points, gt_classes, point_cost=0.1):
    """Return matched prediction and GT indices under the point matching cost."""
    if len(gt_points) == 0:
        empty = torch.empty(0, dtype=torch.long, device=pred_logits.device)
        return empty, empty
    probs = pred_logits.softmax(-1)
    cost_class = -probs[:, gt_classes]
    cost_point = torch.cdist(pred_coords, gt_points)
    cost = (cost_class + point_cost * cost_point).detach().cpu().numpy()
    rows, cols = linear_sum_assignment(cost)
    return (torch.as_tensor(rows, device=pred_logits.device, dtype=torch.long),
            torch.as_tensor(cols, device=pred_logits.device, dtype=torch.long))


class SimpleFPN(nn.Module):
    """Three-output FPN at strides 4, 8 and 16 from four backbone levels."""

    def __init__(self, in_channels, out_channels: int = 256, num_outs: int = 3):
        super().__init__()
        self.num_outs = num_outs
        self.lateral = nn.ModuleList([nn.Conv2d(c, out_channels, 1) for c in in_channels])
        self.output = nn.ModuleList(
            [nn.Conv2d(out_channels, out_channels, 3, padding=1) for _ in range(num_outs)]
        )

    def forward(self, feats):
        """Fuse four backbone levels into three pyramid levels."""
        laterals = [conv(feat) for conv, feat in zip(self.lateral, feats)]
        for idx in range(len(laterals) - 1, 0, -1):
            laterals[idx - 1] = laterals[idx - 1] + F.interpolate(
                laterals[idx], size=laterals[idx - 1].shape[-2:], mode='nearest'
            )
        return [self.output[i](laterals[i]) for i in range(self.num_outs)]


class P2PNetModel(nn.Module):
    """Deformable proposal-aware P2PNet."""

    def __init__(
        self,
        nc: int,
        backbone: str = 'convnext_small',
        in_channels=(96, 192, 384, 768),
        space: int = 8,
        hidden_dim: int = 256,
        dropout: float = 0.1,
        imgsz: int = 256,
        pretrained: bool = True,
        mean=_IMAGENET_MEAN,
        std=_IMAGENET_STD,
        eos_coef: float = 0.4,
        point_cost: float = 0.1,
        reg_loss_coef: float = 5e-3,
        cls_loss_coef: float = 1.0,
    ):
        super().__init__()
        self.nc = int(nc)
        self.imgsz = int(imgsz)
        self.space = int(space)
        self.strides = [4, 8, 16]
        self.hidden_dim = int(hidden_dim)
        self.eos_coef = float(eos_coef)
        self.point_cost = float(point_cost)
        self.reg_loss_coef = float(reg_loss_coef)
        self.cls_loss_coef = float(cls_loss_coef)

        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        self.neck = SimpleFPN(in_channels, hidden_dim, num_outs=len(self.strides))
        self.deform_layer = _mlp(hidden_dim, hidden_dim, 2, 2, drop=dropout)
        self.conv = nn.Conv2d(hidden_dim * len(self.strides), hidden_dim, 3, padding=1)
        self.reg_head = _mlp(hidden_dim, hidden_dim, 2, 2, drop=dropout)
        self.cls_head = _mlp(hidden_dim, hidden_dim, 2, self.nc + 1, drop=dropout)

        self.register_buffer('mean', torch.tensor(tuple(mean), dtype=torch.float).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(tuple(std), dtype=torch.float).view(1, 3, 1, 1))

        self.names = {}
        self.args = None
        self.training_args = {}
        self.yaml = {'nc': self.nc, 'architecture': 'p2pnet', 'backbone': backbone}
        self.stride = torch.tensor(self.strides)

    def _anchors(self, height: int, width: int, device) -> torch.Tensor:
        ys = torch.arange(0, height, self.space, device=device) + self.space / 2
        xs = torch.arange(0, width, self.space, device=device) + self.space / 2
        grid = torch.stack(torch.meshgrid(ys, xs, indexing='ij'), dim=-1)
        return grid.unsqueeze(0)

    def forward(self, images: torch.Tensor):
        """Return predicted points and class logits for one image batch."""
        x = (images - self.mean) / self.std
        feats = self.neck(self.backbone(x))
        _, _, height, width = images.shape
        anchors = self._anchors(height, width, images.device).expand(images.shape[0], -1, -1, -1)
        sizes = [torch.tensor([feat.shape[3], feat.shape[2]], device=images.device, dtype=torch.float)
                 for feat in feats]

        grid = 2.0 * anchors / self.strides[0] / sizes[0] - 1.0
        roi = F.grid_sample(feats[0], grid, mode='bilinear', align_corners=True)
        delta = self.deform_layer(roi.permute(0, 2, 3, 1))
        deformed = anchors + delta

        rois = []
        for idx, feat in enumerate(feats):
            grid = 2.0 * deformed / self.strides[idx] / sizes[idx] - 1.0
            rois.append(F.grid_sample(feat, grid, mode='bilinear', align_corners=True))
        roi = self.conv(torch.cat(rois, dim=1)).permute(0, 2, 3, 1)

        coords = (deformed + self.reg_head(roi)).flatten(1, 2)
        logits = self.cls_head(roi).flatten(1, 2)
        return {'pred_coords': coords, 'pred_logits': logits}

    def _targets(self, batch):
        """Return per-image GT points in pixels and GT classes."""
        batch_idx = batch['batch_idx'].long()
        classes = batch['cls'].long()
        points = batch['bboxes'][:, :2] * float(self.imgsz)
        groups = []
        for index in range(int(batch['img'].shape[0])):
            mask = batch_idx == index
            groups.append((points[mask], classes[mask]))
        return groups

    def _match(self, pred_logits, pred_coords, gt_points, gt_classes):
        return hungarian_point_match(
            pred_logits, pred_coords, gt_points, gt_classes, self.point_cost
        )

    def loss(self, batch):
        """Return (total_loss, [cls_loss, reg_loss])."""
        out = self.forward(batch['img'])
        pred_logits = out['pred_logits']
        pred_coords = out['pred_coords']
        groups = self._targets(batch)

        weight = torch.ones(self.nc + 1, device=pred_logits.device)
        weight[-1] = self.eos_coef

        cls_logits = []
        cls_targets = []
        reg_total = pred_coords.new_zeros(())
        num_points = 0
        for image_idx, (gt_points, gt_classes) in enumerate(groups):
            logits = pred_logits[image_idx]
            coords = pred_coords[image_idx]
            target = torch.full((logits.shape[0],), self.nc, dtype=torch.long, device=logits.device)
            if len(gt_points):
                rows, cols = self._match(logits, coords, gt_points, gt_classes)
                target[rows] = gt_classes[cols]
                reg_total = reg_total + F.mse_loss(coords[rows], gt_points[cols], reduction='none').sum()
            cls_logits.append(logits)
            cls_targets.append(target)
            num_points += len(gt_points)

        cls_total = F.cross_entropy(torch.cat(cls_logits, dim=0), torch.cat(cls_targets, dim=0), weight)
        reg_total = reg_total / (num_points + 1e-7)
        loss_items = torch.stack([self.cls_loss_coef * cls_total, self.reg_loss_coef * reg_total])
        return loss_items.sum(), loss_items


def build_p2pnet(training_config: dict, nc: int, imgsz: int) -> P2PNetModel:
    """Build the model from a training recipe."""
    return P2PNetModel(
        nc=nc,
        backbone=training_config.get('p2pnet_backbone', 'convnext_small'),
        in_channels=tuple(training_config.get('p2pnet_in_channels', (96, 192, 384, 768))),
        space=int(training_config.get('p2pnet_space', 8)),
        hidden_dim=int(training_config.get('p2pnet_hidden_dim', 256)),
        dropout=float(training_config.get('p2pnet_dropout', 0.1)),
        imgsz=imgsz,
        pretrained=bool(training_config.get('p2pnet_pretrained', True)),
        mean=tuple(training_config.get('p2pnet_mean', _IMAGENET_MEAN)),
        std=tuple(training_config.get('p2pnet_std', _IMAGENET_STD)),
        eos_coef=float(training_config.get('p2pnet_eos_coef', 0.4)),
        point_cost=float(training_config.get('p2pnet_point_cost', 0.1)),
        reg_loss_coef=float(training_config.get('p2pnet_reg_loss_coef', 5e-3)),
        cls_loss_coef=float(training_config.get('p2pnet_cls_loss_coef', 1.0)),
    )
