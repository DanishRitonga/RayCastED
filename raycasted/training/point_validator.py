"""Validation for the point detector used by the v3 backbone test.

Reports argmax-only binary and multiclass F1 plus the duplicate rate. The
trainer selects ``best.pt`` by the mean of those two F1 values, matching the
v3 plan. The released 12 px NMS variant is also reported but not used for
selection.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial.distance import cdist

from raycasted.evals.eval_points import get_tp, point_nms


def _f1(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) else 0.0


class PointValidator:
    """Aggregate point metrics over the validation loader."""

    def __init__(self, dataloader=None, save_dir=None, args=None):
        self.dataloader = dataloader
        self.save_dir = save_dir
        self.args = args

    @torch.no_grad()
    def __call__(self, trainer=None, model=None, progress=None):
        """Run the loader and return point metrics."""
        if model is None:
            model = trainer.ema.ema if trainer is not None and trainer.ema is not None else trainer.model
        model.eval()
        device = trainer.device if trainer is not None else next(model.parameters()).device
        imgsz = float(trainer.args.imgsz if trainer is not None else 256)
        loader = self.dataloader or trainer.val_loader
        num_classes = int(getattr(model, 'nc', 5))

        def _empty():
            return {'det_pred': 0, 'det_gt': 0, 'det_tp': 0,
                    'cls_pred': np.zeros(num_classes), 'cls_gt': np.zeros(num_classes),
                    'cls_tp': np.zeros(num_classes), 'dup': 0, 'dup_total': 0}

        argmax = _empty()
        nms = _empty()

        def _accumulate(state, points, scores, classes, gt_points, gt_classes, nc, use_nms):
            if use_nms and len(points):
                points, scores, classes = point_nms(points, scores, classes, 12.0)
            state['det_pred'] += len(points)
            state['det_gt'] += len(gt_points)
            state['det_tp'] += get_tp(points, scores, gt_points, 12.0)
            for c in range(nc):
                mask = classes == c
                c_points, c_scores = points[mask], scores[mask]
                c_gt = gt_points[gt_classes == c]
                state['cls_pred'][c] += len(c_points)
                state['cls_gt'][c] += len(c_gt)
                state['cls_tp'][c] += get_tp(c_points, c_scores, c_gt, 12.0)
            if len(gt_points) and len(points):
                counts = (cdist(gt_points, points) <= 12.0).sum(axis=1)
                state['dup'] += int((counts >= 2).sum())
            state['dup_total'] += len(gt_points)

        total = len(loader)
        for index, batch in enumerate(loader):
            images = batch['img'].to(device)
            out = model(images)
            probs = out['pred_logits'].softmax(-1)
            coords = out['pred_coords']
            batch_idx = batch['batch_idx'].long()
            classes_all = batch['cls'].long()
            points_all = batch['bboxes'][:, :2] * imgsz
            for image_idx in range(images.shape[0]):
                mask = batch_idx == image_idx
                gt_points = points_all[mask].cpu().numpy()
                gt_classes = classes_all[mask].cpu().numpy()
                pred_classes = probs[image_idx].argmax(-1)
                scores = probs[image_idx].max(-1).values
                valid = pred_classes < num_classes
                points = coords[image_idx][valid].cpu().numpy()
                scores = scores[valid].cpu().numpy()
                pred_classes = pred_classes[valid].cpu().numpy()
                _accumulate(argmax, points, scores, pred_classes, gt_points, gt_classes, num_classes, False)
                _accumulate(nms, points, scores, pred_classes, gt_points, gt_classes, num_classes, True)
            if progress is not None:
                progress(index + 1, total)

        def _summary(state):
            det_p = state['det_tp'] / state['det_pred'] if state['det_pred'] else 0.0
            det_r = state['det_tp'] / state['det_gt'] if state['det_gt'] else 0.0
            cls_p = [state['cls_tp'][c] / state['cls_pred'][c] if state['cls_pred'][c] else 0.0
                     for c in range(num_classes)]
            cls_r = [state['cls_tp'][c] / state['cls_gt'][c] if state['cls_gt'][c] else 0.0
                     for c in range(num_classes)]
            return (det_p, det_r, _f1(det_p, det_r),
                    float(np.mean(cls_p)), float(np.mean(cls_r)),
                    float(np.mean([_f1(p, r) for p, r in zip(cls_p, cls_r)])),
                    state['dup'] / state['dup_total'] if state['dup_total'] else 0.0)

        det_p, det_r, det_f1, cls_p, cls_r, cls_f1, dup = _summary(argmax)
        nms_p, nms_r, nms_f1, nms_cp, nms_cr, nms_cf1, nms_dup = _summary(nms)
        return {
            'metrics/detF1': det_f1,
            'metrics/clsF1': cls_f1,
            'metrics/detPrecision': det_p,
            'metrics/detRecall': det_r,
            'metrics/clsPrecision': cls_p,
            'metrics/clsRecall': cls_r,
            'metrics/precision': det_p,
            'metrics/recall': det_r,
            'metrics/duplicate': dup,
            'metrics/detF1_nms': nms_f1,
            'metrics/clsF1_nms': nms_cf1,
            'metrics/detPrecision_nms': nms_p,
            'metrics/detRecall_nms': nms_r,
            'metrics/clsPrecision_nms': nms_cp,
            'metrics/clsRecall_nms': nms_cr,
            'metrics/duplicate_nms': nms_dup,
        }
