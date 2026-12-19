"""Validation for the point detector used by the v3 backbone test.

Reports argmax-only binary and multiclass F1 plus the duplicate rate. The
trainer selects ``best.pt`` by the mean of those two F1 values, matching the
v3 plan. The released 12 px NMS variant is also reported but not used for
selection. A pass-2 model with a validation parquet also reports per-image-mean
binary and multiclass PQ using the ``eval_lsp.py`` protocol. The ``pq_every``
argument limits that readout to selected epochs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist

from raycasted.evals.eval_points import get_tp, point_nms


def _f1(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) else 0.0


class PointValidator:
    """Aggregate point metrics over the validation loader."""

    def __init__(self, dataloader=None, save_dir=None, args=None, val_parquet=None, pq_every=1):
        self.dataloader = dataloader
        self.save_dir = save_dir
        self.args = args
        self.val_parquet = val_parquet
        self.pq_every = max(1, int(pq_every))
        self._gt = None
        self._roi_ids = None
        self._rasterize = None
        self._binary_pq = None

    def _pq_due(self, trainer):
        """Return whether the current epoch computes PQ."""
        if self.pq_every <= 1 or trainer is None:
            return True
        epoch = int(getattr(trainer, 'epoch', 0)) + 1
        epochs = int(getattr(trainer, 'epochs', 0) or 0)
        end_epoch = getattr(trainer, 'end_epoch', None)
        final = (epochs > 0 and epoch >= epochs) or (
            end_epoch is not None and epoch >= int(end_epoch)
        )
        return epoch == 1 or final or epoch % self.pq_every == 0

    def _prepare_pq(self, loader):
        """Load the validation parquet and map loader tiles to ROI ids."""
        if self._gt is not None:
            return
        from raycasted.evals import eval_lsp

        parquet_path = Path(self.val_parquet)
        if not parquet_path.exists():
            raise FileNotFoundError(f'p2pnet_val_parquet not found: {parquet_path}')
        tile_paths = getattr(loader.dataset, 'tile_paths', None)
        if tile_paths is None:
            raise ValueError('Validation PQ needs dataset.tile_paths.')
        rois = [eval_lsp.roi_id_from_path(tile_path) for tile_path in tile_paths]
        if any(roi < 0 for roi in rois):
            raise ValueError('Validation tile names must contain _roi_<id>.')
        self._gt = eval_lsp.ParquetGT(parquet_path)
        if len(rois) != len(self._gt):
            raise ValueError(
                f'Validation tiles ({len(rois)}) do not match parquet rows ({len(self._gt)}).'
            )
        self._roi_ids = rois
        self._rasterize = eval_lsp.rasterize_polys
        self._binary_pq = eval_lsp._binary_pq

    def _accumulate_pq(self, state, poly_out, tile_index, imgsz):
        """Accumulate per-image binary and multiclass PQ for one tile."""
        size = int(imgsz)
        polys = poly_out['polys'].detach().cpu().numpy()
        labels = poly_out['labels'].detach().cpu().numpy().astype(int)
        if len(polys):
            pred_masks, pred_labels = self._rasterize(polys, size, size, labels)
        else:
            pred_masks, pred_labels = [], np.zeros((0,), dtype=int)
        gt_masks, gt_labels, _ = self._gt.get(self._roi_ids[tile_index])
        result = self._binary_pq(pred_masks, gt_masks)
        if result is not None:
            state['bpq_s'] += result[2]
            state['bpq_n'] += 1
        class_pq = []
        for cls in sorted({int(c) for c in gt_labels}):
            pred_cls = [m for m, lbl in zip(pred_masks, pred_labels) if lbl == cls]
            gt_cls = [m for m, lbl in zip(gt_masks, gt_labels) if lbl == cls]
            result = self._binary_pq(pred_cls, gt_cls)
            if result is not None:
                class_pq.append(result[2])
        if class_pq:
            state['mpq_s'] += float(np.mean(class_pq))
            state['mpq_n'] += 1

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
        use_pq = (
            bool(getattr(model, 'pass2', False))
            and bool(self.val_parquet)
            and self._pq_due(trainer)
        )
        if use_pq:
            self._prepare_pq(loader)
        pq_state = {'bpq_s': 0.0, 'bpq_n': 0, 'mpq_s': 0.0, 'mpq_n': 0}
        tile_offset = 0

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
            if use_pq:
                out = model(images, return_features=True)
                polygons = model.predict_polygons_from_outputs(out)
            else:
                out = model(images)
                polygons = None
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
                if use_pq:
                    self._accumulate_pq(pq_state, polygons[image_idx], tile_offset + image_idx, imgsz)
            tile_offset += images.shape[0]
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
        metrics = {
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
        if use_pq:
            metrics['metrics/bPQ'] = (
                pq_state['bpq_s'] / pq_state['bpq_n'] if pq_state['bpq_n'] else 0.0
            )
            metrics['metrics/mPQ'] = (
                pq_state['mpq_s'] / pq_state['mpq_n'] if pq_state['mpq_n'] else 0.0
            )
        return metrics
