"""NuLite DETR loss: Hungarian 1:1 matching + focal empty column + ray losses.

The matcher follows the LSP-DETR cost form: focal class cost, centroid L1,
log-space radial cost from the predicted centroid, and a hard 9999 veto when
the predicted centroid falls outside the GT polygon. The loss uses focal over
``nc+1`` classes (last column = explicit no-object), Huber centroid loss,
log-space ray L1, and ``-log(pIoU)``. Pure 1:1 assignment: no NMS.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from raycasted.data.etl.ops.iou import polar_iou_torch
from raycasted.data.etl.utils import constants as _const
from raycasted.model.blocks.star_distances_analytical import (
    _analytical_ray_distances_paired,
    _normed_rays_to_vertices,
    analytical_gt_rays,
    build_ray_directions,
)


def _log_space_ray_loss(pred_rays: torch.Tensor, target_rays: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """L1 loss in log-space for ray distances."""
    log_pred = torch.clamp(pred_rays, min=eps).log()
    log_tgt = torch.clamp(target_rays, min=eps).log()
    return (log_pred - log_tgt).abs().mean(-1)


def _points_inside_star(pred_xy, gt_xy, gt_rays, n_rays):
    """Test whether each predicted centroid lies inside each GT star polygon."""
    nq = pred_xy.shape[0]
    n_gt = gt_xy.shape[0]
    dx = pred_xy[:, 0].unsqueeze(1) - gt_xy[:, 0].unsqueeze(0)
    dy = pred_xy[:, 1].unsqueeze(1) - gt_xy[:, 1].unsqueeze(0)
    dist = (dx * dx + dy * dy).sqrt()

    phi = torch.remainder(torch.atan2(dy, dx), 2 * math.pi)
    angle_step = 2 * math.pi / n_rays
    idx = phi / angle_step
    i0 = idx.floor().long().clamp(0, n_rays - 1)
    frac = idx - i0.float()
    i1 = (i0 + 1) % n_rays

    gt_rays_exp = gt_rays.unsqueeze(0).expand(nq, n_gt, n_rays)
    r0 = gt_rays_exp.gather(2, i0.unsqueeze(-1)).squeeze(-1)
    r1 = gt_rays_exp.gather(2, i1.unsqueeze(-1)).squeeze(-1)
    d_phi = r0 * (1 - frac) + r1 * frac
    return dist <= d_phi


class RayCastHungarianMatcher(nn.Module):
    """Class-aware Hungarian matcher with the LSP-DETR polygon cost."""

    def __init__(self, n_rays=None, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.n_rays = n_rays or _const.N_RAYS

    def forward(self, pred_polygons, pred_scores, gt_polygons, gt_cls, gt_groups):
        """Compute one-to-one matching between queries and ground truth per image."""
        bs, nq, _ = pred_scores.shape
        if sum(gt_groups) == 0:
            return [(torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)) for _ in range(bs)]

        pred_scores = pred_scores.detach().sigmoid()
        pred_polygons = pred_polygons.detach()
        gt_poly_split = gt_polygons.split(gt_groups)
        gt_cls_split = gt_cls.split(gt_groups)

        indices = []
        gt_offset = 0
        for bi in range(bs):
            p_scores = pred_scores[bi]
            p_poly = pred_polygons[bi]
            g_poly = gt_poly_split[bi]
            g_cls = gt_cls_split[bi]
            n_gt = g_poly.shape[0]
            if n_gt == 0:
                indices.append((torch.tensor([], dtype=torch.long), torch.tensor([], dtype=torch.long)))
                continue

            pred_sel = p_scores[:, g_cls]
            neg_cost = (1 - self.alpha) * (pred_sel**self.gamma) * (-(1 - pred_sel + 1e-8).log())
            pos_cost = self.alpha * ((1 - pred_sel) ** self.gamma) * (-(pred_sel + 1e-8).log())
            cost_class = pos_cost - neg_cost

            pred_rays = p_poly[:, 2:]
            gt_rays = g_poly[:, 2:]
            pred_xy = p_poly[:, :2]
            gt_xy = g_poly[:, :2]

            cost_xy = (pred_xy.unsqueeze(1) - gt_xy.unsqueeze(0)).abs().sum(-1)
            inside = _points_inside_star(pred_xy, gt_xy, gt_rays, self.n_rays)
            cost_radial = torch.ones(nq, n_gt, device=pred_polygons.device, dtype=pred_polygons.dtype)
            i_in, j_in = inside.nonzero(as_tuple=True)
            if len(i_in) > 0:
                ray_cos, ray_sin = build_ray_directions(
                    self.n_rays, device=pred_polygons.device, dtype=pred_polygons.dtype
                )
                gt_vertices = _normed_rays_to_vertices(gt_xy, gt_rays, 1.0, ray_cos, ray_sin)
                dnorm = _analytical_ray_distances_paired(pred_xy[i_in], gt_vertices[j_in], ray_cos, ray_sin)
                log_pred = torch.clamp(pred_rays[i_in], min=1e-4).log()
                log_tgt = torch.clamp(dnorm, min=1e-4).log()
                cost_radial[i_in, j_in] = (log_pred - log_tgt).abs().mean(-1)
            cost_inside = 9999.0 * (~inside).float()
            cost = cost_class + cost_xy + cost_radial + cost_inside
            cost[cost.isnan() | cost.isinf()] = 1e6

            i, j = linear_sum_assignment(cost.cpu())
            indices.append((torch.tensor(i, dtype=torch.long), torch.tensor(j, dtype=torch.long) + gt_offset))
            gt_offset += n_gt
        return indices


class NuLiteDETRLoss(nn.Module):
    """Detection loss for the NuLite DETR head: focal cls + xy + ray L1 + pIoU."""

    def __init__(self, nc=80, loss_gain=None, n_rays=None, aux_loss=True):
        super().__init__()
        if loss_gain is None:
            loss_gain = {'class': 2.0, 'xy': 500.0, 'l1': 14.0, 'piou': 3.0, 'no_object': 1.0}
        self.nc = nc
        self.loss_gain = loss_gain
        self.aux_loss = aux_loss
        self.n_rays = n_rays or _const.N_RAYS
        self.matcher = RayCastHungarianMatcher(n_rays=self.n_rays)
        self.alpha = 0.25
        self.gamma = 2.0
        self.device = torch.device('cpu')

    def _get_loss_class(self, pred_scores, targets, num_gts, postfix=''):
        bs, nq = pred_scores.shape[:2]
        name = f'loss_class{postfix}'
        one_hot = torch.zeros((bs, nq, self.nc + 1), dtype=torch.int64, device=targets.device)
        one_hot.scatter_(2, targets.unsqueeze(-1), 1)

        per_col = torch.ones(self.nc + 1, device=one_hot.device, dtype=pred_scores.dtype)
        per_col[-1] = self.loss_gain['no_object']
        loss_cls = F.binary_cross_entropy_with_logits(
            pred_scores, one_hot.float(), weight=per_col.view(1, 1, -1), reduction='none'
        )
        pred_prob = pred_scores.sigmoid()
        p_t = one_hot.float() * pred_prob + (1 - one_hot.float()) * (1 - pred_prob)
        loss_cls = loss_cls * (1.0 - p_t) ** self.gamma
        alpha = torch.as_tensor(self.alpha, device=pred_scores.device, dtype=pred_scores.dtype)
        alpha_factor = one_hot.float() * alpha + (1 - one_hot.float()) * (1 - alpha)
        loss_cls = (loss_cls * alpha_factor).mean(1).sum()
        loss_cls /= max(num_gts, 1) / nq
        return {name: loss_cls.squeeze() * self.loss_gain['class']}

    def _get_loss_bbox(self, pred_polygons, gt_polygons, crop_size, postfix=''):
        name_xy = f'loss_xy{postfix}'
        name_l1 = f'loss_l1{postfix}'
        name_piou = f'loss_piou{postfix}'
        name_smooth = f'loss_smooth{postfix}'
        if len(gt_polygons) == 0:
            zeros = torch.tensor(0.0, device=pred_polygons.device)
            return {name_xy: zeros, name_l1: zeros, name_piou: zeros, name_smooth: zeros}

        pred_xy = pred_polygons[:, :2].float()
        gt_xy = gt_polygons[:, :2].float()
        pred_rays = pred_polygons[:, 2:].float()
        gt_rays_static = gt_polygons[:, 2:].float()
        n_gt = len(gt_polygons)

        loss_xy = F.huber_loss(pred_xy, gt_xy, reduction='none', delta=0.05).mean(-1)
        loss_xy = self.loss_gain['xy'] * loss_xy.sum() / n_gt

        crop_size = float(crop_size)
        pred_xy_px = pred_xy * crop_size
        gt_centroids_px = gt_xy * crop_size
        ray_cos, ray_sin = build_ray_directions(self.n_rays, device=pred_rays.device, dtype=pred_rays.dtype)
        gt_vertices = _normed_rays_to_vertices(gt_centroids_px, gt_rays_static, crop_size, ray_cos, ray_sin)
        analytical_target = analytical_gt_rays(pred_xy_px.detach(), gt_vertices, ray_cos, ray_sin, crop_size)
        loss_l1 = self.loss_gain['l1'] * _log_space_ray_loss(pred_rays, analytical_target).sum() / n_gt

        piou = polar_iou_torch(pred_rays, gt_rays_static)
        loss_piou = self.loss_gain['piou'] * (-torch.log(piou.clamp(min=1e-4))).sum() / n_gt
        loss_smooth = torch.tensor(0.0, device=pred_rays.device)
        return {
            name_xy: loss_xy.squeeze(),
            name_l1: loss_l1.squeeze(),
            name_piou: loss_piou.squeeze(),
            name_smooth: loss_smooth,
        }

    @staticmethod
    def _get_index(match_indices):
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(match_indices)])
        src_idx = torch.cat([src for (src, _) in match_indices])
        dst_idx = torch.cat([dst for (_, dst) in match_indices])
        return (batch_idx, src_idx), dst_idx

    def _get_loss(self, pred_polygons, pred_scores, gt_polygons, gt_cls, gt_groups, crop_size, postfix=''):
        bs = pred_polygons.shape[0]
        nq = pred_polygons.shape[1]
        num_gts = sum(gt_groups)
        match_indices = self.matcher(pred_polygons, pred_scores, gt_polygons, gt_cls, gt_groups)
        (batch_idx, src_idx), dst_idx = self._get_index(match_indices)

        targets = torch.full((bs, nq), self.nc, device=pred_scores.device, dtype=torch.long)
        targets[batch_idx, src_idx] = gt_cls[dst_idx]

        pred_polygons_assigned = torch.cat(
            [
                t[i] if len(i) > 0 else torch.zeros(0, t.shape[-1], device=pred_polygons.device)
                for t, (i, _) in zip(pred_polygons, match_indices)
            ]
        )
        gt_polygons_assigned = torch.cat(
            [
                t[j] if len(j) > 0 else torch.zeros(0, t.shape[-1], device=pred_polygons.device)
                for t, (_, j) in zip(gt_polygons.unsqueeze(0).repeat(bs, 1, 1), match_indices)
            ]
        )
        loss = {}
        loss.update(self._get_loss_class(pred_scores, targets, num_gts, postfix))
        loss.update(self._get_loss_bbox(pred_polygons_assigned, gt_polygons_assigned, crop_size, postfix))
        return loss

    def _get_loss_aux(self, pred_polygons, pred_scores, gt_polygons, gt_cls, gt_groups, crop_size, postfix=''):
        loss = torch.zeros(4, device=pred_polygons.device)
        for aux_polygons, aux_scores in zip(pred_polygons, pred_scores):
            loss_ = self._get_loss(
                aux_polygons, aux_scores, gt_polygons, gt_cls, gt_groups, crop_size, postfix=postfix
            )
            loss[0] += loss_[f'loss_class{postfix}']
            loss[1] += loss_[f'loss_xy{postfix}']
            loss[2] += loss_[f'loss_l1{postfix}']
            loss[3] += loss_[f'loss_piou{postfix}']
        return {
            f'loss_class_aux{postfix}': loss[0],
            f'loss_xy_aux{postfix}': loss[1],
            f'loss_l1_aux{postfix}': loss[2],
            f'loss_piou_aux{postfix}': loss[3],
            f'loss_smooth_aux{postfix}': torch.tensor(0.0, device=pred_polygons.device),
        }

    def forward(self, preds, targets):
        """Compute total detection loss (cls + xy + ray L1 + polar IoU + aux)."""
        gt_polygons = targets['bboxes']
        gt_cls = targets['cls']
        gt_groups = targets['gt_groups']
        crop_size = float(targets.get('imgsz', 256))
        dec_polygons, dec_scores = preds
        self.device = dec_polygons.device

        loss = self._get_loss(
            dec_polygons[-1], dec_scores[-1], gt_polygons, gt_cls, gt_groups, crop_size
        )
        if self.aux_loss:
            loss.update(
                self._get_loss_aux(
                    dec_polygons[:-1], dec_scores[:-1], gt_polygons, gt_cls, gt_groups, crop_size
                )
            )
            loss['loss_smooth_aux'] = torch.tensor(0.0, device=dec_polygons.device)
        return loss
