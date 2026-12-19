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

from raycasted.data.etl.ops.iou import polar_iou_torch
from raycasted.model.blocks.star_distances_analytical import (
    _normed_rays_to_vertices,
    analytical_gt_rays,
    build_ray_directions,
)
from raycasted.model.nulite_detr_loss import _log_space_ray_loss, _points_inside_star
from raycasted.model.polygon_head import PolygonHead, sample_patches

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


def one_to_many_assign(anchors, gt_points, gt_classes, topk, nc):
    """Assign each GT its topk nearest anchors. The nearest GT wins a conflict.

    Return (target, valid, owner) for one image. ``target`` is the class per
    anchor with ``nc`` as background. ``valid`` marks assigned anchors.
    ``owner`` indexes the GT for each anchor.
    """
    num_anchors = anchors.shape[0]
    target = torch.full((num_anchors,), nc, dtype=torch.long, device=anchors.device)
    if len(gt_points) == 0:
        empty = torch.zeros(num_anchors, dtype=torch.bool, device=anchors.device)
        return target, empty, torch.zeros(num_anchors, dtype=torch.long, device=anchors.device)
    dist = torch.cdist(anchors.float(), gt_points.float())
    k = min(int(topk), num_anchors)
    topk_idx = torch.topk(dist, k, dim=0, largest=False).indices
    candidate = torch.zeros_like(dist, dtype=torch.bool)
    candidate.scatter_(0, topk_idx, True)
    min_dist, owner = dist.masked_fill(~candidate, float('inf')).min(dim=1)
    valid = torch.isfinite(min_dist)
    target[valid] = gt_classes[owner[valid]]
    return target, valid, owner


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

    aux_one_to_many = False
    progloss = False
    progress = 0.0
    pass2 = False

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
        aux_one_to_many: bool = False,
        aux_topk: int = 4,
        aux_weight: float = 0.5,
        progloss: bool = False,
        progloss_o2o=(0.2, 0.9),
        progloss_o2m=(0.8, 0.1),
        pass2: bool = False,
        n_rays: int = 64,
        poly_hidden: int = 64,
        ray_loss_coef: float = 0.05,
        piou_loss_coef: float = 0.05,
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
        self.aux_one_to_many = bool(aux_one_to_many)
        self.aux_topk = int(aux_topk)
        self.aux_weight = float(aux_weight)
        self.progloss = bool(progloss)
        self.progloss_o2o = tuple(float(value) for value in progloss_o2o)
        self.progloss_o2m = tuple(float(value) for value in progloss_o2m)
        self.progress = 0.0
        self.pass2 = bool(pass2)
        self.n_rays = int(n_rays)
        self.ray_loss_coef = float(ray_loss_coef)
        self.piou_loss_coef = float(piou_loss_coef)
        if self.progloss and not self.aux_one_to_many:
            raise ValueError('ProgLoss requires aux_one_to_many=True')

        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True)
        self.neck = SimpleFPN(in_channels, hidden_dim, num_outs=len(self.strides))
        self.deform_layer = _mlp(hidden_dim, hidden_dim, 2, 2, drop=dropout)
        self.conv = nn.Conv2d(hidden_dim * len(self.strides), hidden_dim, 3, padding=1)
        self.reg_head = _mlp(hidden_dim, hidden_dim, 2, 2, drop=dropout)
        self.cls_head = _mlp(hidden_dim, hidden_dim, 2, self.nc + 1, drop=dropout)
        if self.aux_one_to_many:
            self.aux_reg_head = _mlp(hidden_dim, hidden_dim, 2, 2, drop=dropout)
            self.aux_cls_head = _mlp(hidden_dim, hidden_dim, 2, self.nc + 1, drop=dropout)
        else:
            self.aux_reg_head = None
            self.aux_cls_head = None
        if self.pass2:
            self.p1_conv = nn.Conv2d(hidden_dim, poly_hidden, kernel_size=1)
            self.polygon_head = PolygonHead(
                roi_dim=hidden_dim,
                scale_channels=(poly_hidden, hidden_dim, hidden_dim),
                patch_channels=int(poly_hidden),
                out_rays=self.n_rays,
                dropout=dropout,
            )
        else:
            self.p1_conv = None
            self.polygon_head = None

        self.register_buffer('mean', torch.tensor(tuple(mean), dtype=torch.float).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(tuple(std), dtype=torch.float).view(1, 3, 1, 1))

        self.names = {}
        self.args = None
        self.training_args = {}
        self.yaml = {'nc': self.nc, 'architecture': 'p2pnet', 'backbone': backbone}
        self.stride = torch.tensor(self.strides)

    def set_progress(self, epoch: int, epochs: int):
        """Set the fraction of training completed for the ProgLoss schedule."""
        self.progress = 0.0 if epochs <= 1 else min(max(epoch / (epochs - 1), 0.0), 1.0)

    def set_pass2_only(self):
        """Freeze every parameter except the pass-2 head."""
        if not self.pass2:
            raise RuntimeError('set_pass2_only requires pass2=True')
        for name, param in self.named_parameters():
            trainable = name.startswith('p1_conv.') or name.startswith('polygon_head.')
            param.requires_grad_(trainable)

    def _anchors(self, height: int, width: int, device) -> torch.Tensor:
        ys = torch.arange(0, height, self.space, device=device) + self.space / 2
        xs = torch.arange(0, width, self.space, device=device) + self.space / 2
        grid = torch.stack(torch.meshgrid(ys, xs, indexing='ij'), dim=-1)
        return grid.unsqueeze(0)

    def forward(self, images: torch.Tensor, return_aux: bool = False, return_features: bool = False):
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
        output = {'pred_coords': coords, 'pred_logits': logits}
        if return_aux and self.aux_one_to_many:
            output['aux_coords'] = (deformed + self.aux_reg_head(roi)).flatten(1, 2)
            output['aux_logits'] = self.aux_cls_head(roi).flatten(1, 2)
        if return_features and self.pass2:
            output['p1'] = self.p1_conv(F.interpolate(feats[0], scale_factor=2, mode='nearest'))
            output['roi_flat'] = roi.reshape(roi.shape[0], -1, roi.shape[-1])
            output['feats'] = feats
        return output

    def _targets(self, batch):
        """Return per-image GT points, classes and normalized polygons."""
        batch_idx = batch['batch_idx'].long()
        classes = batch['cls'].long()
        bboxes = batch['bboxes']
        points = bboxes[:, :2] * float(self.imgsz)
        groups = []
        for index in range(int(batch['img'].shape[0])):
            mask = batch_idx == index
            groups.append((points[mask], classes[mask], bboxes[mask]))
        return groups

    def _match(self, pred_logits, pred_coords, gt_points, gt_classes):
        return hungarian_point_match(
            pred_logits, pred_coords, gt_points, gt_classes, self.point_cost
        )

    def loss(self, batch):
        """Return (total_loss, [cls_loss, reg_loss, aux terms if enabled])."""
        use_aux = bool(getattr(self, 'aux_one_to_many', False))
        use_pass2 = bool(getattr(self, 'pass2', False))
        out = self.forward(batch['img'], return_aux=use_aux, return_features=use_pass2)
        pred_logits = out['pred_logits']
        pred_coords = out['pred_coords']
        groups = self._targets(batch)

        weight = torch.ones(self.nc + 1, device=pred_logits.device)
        weight[-1] = self.eos_coef

        cls_logits = []
        cls_targets = []
        reg_total = pred_coords.new_zeros(())
        num_points = 0
        aux_cls_logits = []
        aux_cls_targets = []
        aux_reg_total = pred_coords.new_zeros(())
        aux_num = 0
        anchors = None
        ray_total = pred_coords.new_zeros(())
        piou_total = pred_coords.new_zeros(())
        poly_count = 0
        ray_cos = ray_sin = feats = p1 = roi_flat = None
        if use_pass2:
            ray_cos, ray_sin = build_ray_directions(
                self.n_rays, device=pred_coords.device, dtype=pred_coords.dtype
            )
            feats = out['feats']
            p1 = out['p1']
            roi_flat = out['roi_flat']
        if use_aux:
            _, _, height, width = batch['img'].shape
            anchors = self._anchors(height, width, pred_logits.device)[0].reshape(-1, 2)

        for image_idx, (gt_points, gt_classes, gt_polys) in enumerate(groups):
            logits = pred_logits[image_idx]
            coords = pred_coords[image_idx]
            target = torch.full((logits.shape[0],), self.nc, dtype=torch.long, device=logits.device)
            if len(gt_points):
                rows, cols = self._match(logits, coords, gt_points, gt_classes)
                target[rows] = gt_classes[cols]
                reg_total = reg_total + F.mse_loss(coords[rows], gt_points[cols], reduction='none').sum()
                if use_pass2:
                    p = coords[rows]
                    gt_sel = gt_polys[cols]
                    gt_xy_px = gt_sel[:, :2] * float(self.imgsz)
                    gt_rays_norm = gt_sel[:, 2:2 + self.n_rays]
                    gt_vertices = _normed_rays_to_vertices(
                        gt_xy_px, gt_rays_norm, float(self.imgsz), ray_cos, ray_sin
                    )
                    inside = _points_inside_star(
                        p, gt_xy_px, gt_rays_norm * float(self.imgsz), self.n_rays
                    ).diagonal()
                    if inside.any():
                        p_in = p[inside]
                        roi_in = roi_flat[image_idx][rows[inside]]
                        patches = sample_patches(
                            p_in,
                            [p1[image_idx:image_idx + 1],
                             feats[0][image_idx:image_idx + 1],
                             feats[1][image_idx:image_idx + 1]],
                            strides=(2, 4, 8),
                            windows=(32, 16, 8),
                        )
                        pred_rays = self.polygon_head(
                            patches, roi_in, p_in, float(self.imgsz)
                        )
                        target_rays = analytical_gt_rays(
                            p_in.detach(), gt_vertices[inside], ray_cos, ray_sin,
                            float(self.imgsz),
                        )
                        ray_total = ray_total + _log_space_ray_loss(pred_rays, target_rays).mean()
                        piou = polar_iou_torch(pred_rays, gt_rays_norm[inside])
                        piou_total = piou_total - torch.log(piou.clamp(min=1e-4)).mean()
                        poly_count += 1
            cls_logits.append(logits)
            cls_targets.append(target)
            num_points += len(gt_points)
            if use_aux:
                aux_target, valid, owner = one_to_many_assign(
                    anchors, gt_points, gt_classes, self.aux_topk, self.nc
                )
                aux_cls_logits.append(out['aux_logits'][image_idx])
                aux_cls_targets.append(aux_target)
                if valid.any():
                    aux_reg_total = aux_reg_total + F.mse_loss(
                        out['aux_coords'][image_idx][valid], gt_points[owner[valid]],
                        reduction='none'
                    ).sum()
                aux_num += int(valid.sum())

        use_progloss = bool(getattr(self, 'progloss', False)) and use_aux
        if use_progloss:
            progress = float(getattr(self, 'progress', 0.0))
            o2o_start, o2o_end = self.progloss_o2o
            o2m_start, o2m_end = self.progloss_o2m
            w_o2o = o2o_start + (o2o_end - o2o_start) * progress
            w_o2m = o2m_start + (o2m_end - o2m_start) * progress
        else:
            w_o2o = 1.0
            w_o2m = float(getattr(self, 'aux_weight', 0.5))

        cls_total = F.cross_entropy(torch.cat(cls_logits, dim=0), torch.cat(cls_targets, dim=0), weight)
        reg_total = reg_total / (num_points + 1e-7)
        items = [w_o2o * self.cls_loss_coef * cls_total, w_o2o * self.reg_loss_coef * reg_total]
        if use_aux:
            aux_cls_total = F.cross_entropy(
                torch.cat(aux_cls_logits, dim=0), torch.cat(aux_cls_targets, dim=0), weight
            )
            if use_progloss:
                aux_cls_total = aux_cls_total / max(int(getattr(self, 'aux_topk', 1)), 1)
            aux_reg_total = aux_reg_total / (aux_num + 1e-7)
            items.append(w_o2m * self.cls_loss_coef * aux_cls_total)
            items.append(w_o2m * self.reg_loss_coef * aux_reg_total)
        if use_pass2:
            ray_total = ray_total / max(poly_count, 1)
            piou_total = piou_total / max(poly_count, 1)
            items.append(self.ray_loss_coef * ray_total)
            items.append(self.piou_loss_coef * piou_total)
        loss_items = torch.stack(items)
        return loss_items.sum(), loss_items

    def predict_polygons(self, images: torch.Tensor):
        """Return per-image polygons in pixels, labels and scores."""
        if not self.pass2:
            raise RuntimeError('predict_polygons requires pass2=True')
        out = self.forward(images, return_features=True)
        return self.predict_polygons_from_outputs(out)

    def predict_polygons_from_outputs(self, out: dict):
        """Return per-image polygons from a return_features=True forward output."""
        pred_coords = out['pred_coords']
        pred_logits = out['pred_logits']
        feats = out['feats']
        p1 = out['p1']
        roi_flat = out['roi_flat']
        results = []
        for image_idx in range(pred_coords.shape[0]):
            probs = pred_logits[image_idx].softmax(-1)
            classes = probs.argmax(-1)
            valid = classes < self.nc
            idx = valid.nonzero(as_tuple=False).flatten()
            if len(idx) == 0:
                results.append({
                    'polys': pred_coords.new_zeros((0, 2 + self.n_rays)),
                    'labels': classes.new_zeros((0,)),
                    'scores': probs.new_zeros((0,)),
                })
                continue
            points = pred_coords[image_idx][idx]
            roi = roi_flat[image_idx][idx]
            patches = sample_patches(
                points,
                [p1[image_idx:image_idx + 1],
                 feats[0][image_idx:image_idx + 1],
                 feats[1][image_idx:image_idx + 1]],
                strides=(2, 4, 8),
                windows=(32, 16, 8),
            )
            rays = self.polygon_head(patches, roi, points, float(self.imgsz))
            polys = torch.cat([points, rays * float(self.imgsz)], dim=-1)
            results.append({
                'polys': polys,
                'labels': classes[idx],
                'scores': probs[idx].max(-1).values,
            })
        return results


def build_p2pnet(training_config: dict, nc: int, imgsz: int) -> P2PNetModel:
    """Build the model from a training recipe."""
    model = P2PNetModel(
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
        aux_one_to_many=bool(training_config.get('p2pnet_aux_one_to_many', False)),
        aux_topk=int(training_config.get('p2pnet_aux_topk', 4)),
        aux_weight=float(training_config.get('p2pnet_aux_weight', 0.5)),
        progloss=bool(training_config.get('p2pnet_progloss', False)),
        progloss_o2o=tuple(training_config.get('p2pnet_progloss_o2o', (0.2, 0.9))),
        progloss_o2m=tuple(training_config.get('p2pnet_progloss_o2m', (0.8, 0.1))),
        pass2=bool(training_config.get('p2pnet_pass2', False)),
        n_rays=int(training_config.get('p2pnet_n_rays', 64)),
        poly_hidden=int(training_config.get('p2pnet_poly_hidden', 64)),
        ray_loss_coef=float(training_config.get('p2pnet_ray_loss_coef', 0.05)),
        piou_loss_coef=float(training_config.get('p2pnet_piou_loss_coef', 0.05)),
    )
    if bool(training_config.get('p2pnet_pass2_only', False)):
        model.set_pass2_only()
    return model
