"""RayCastED — standalone polygon validation metrics and loop.

Computes polar-IoU mAP and bPQ (via polar IoU) without Ultralytics.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from raycasted.data.etl.ops.iou import polar_iou_pairwise_flat_torch
from raycasted.data.etl.utils import constants as _val_const
from raycasted.data.etl.utils.constants import configure_rays
from raycasted.model.metrics import compute_bpq_from_iou
from raycasted.training.metrics import DetMetrics, Metric, ap_per_class

RAYCAST_DIM = 2 + _val_const.N_RAYS


class RayCastDetMetrics(DetMetrics):
    """Polygon detection metrics: polar mAP + bPQ (from polar IoU)."""

    def __init__(self, names=None):
        """Initialize polygon metric tracks."""
        super().__init__(names or {})
        self.shapely = Metric()
        self.stats = dict(tp_shapely=[], conf=[], pred_cls=[], target_cls=[], target_img=[])
        self.box = Metric()
        self.bpq_sum = 0.0
        self.bpq_count = 0
        self.bsq_sum = 0.0
        self.bdq_sum = 0.0

    def process(self, save_dir=Path('.'), plot=False, on_plot=None):
        """Compute mAP from polygon true-positive stats."""
        stats = {k: np.concatenate(v, 0) for k, v in self.stats.items()}
        if len(stats.get('target_cls', [])) > 0:
            self.nt_per_class = np.bincount(stats['target_cls'].astype(int), minlength=len(self.names))
            self.nt_per_image = np.bincount(stats['target_img'].astype(int), minlength=len(self.names))
        else:
            self.nt_per_class = np.zeros(len(self.names), dtype=int)
            self.nt_per_image = np.zeros(len(self.names), dtype=int)
        if len(stats.get('tp_shapely', [])) == 0:
            return stats
        results = ap_per_class(
            stats['tp_shapely'],
            stats['conf'],
            stats['pred_cls'],
            stats['target_cls'],
            plot=plot,
            save_dir=save_dir,
            names=self.names,
            on_plot=on_plot,
            prefix='Poly',
        )[2:]
        self.shapely.nc = len(self.names)
        self.shapely.update(results)
        return stats

    @property
    def keys(self):
        """Return metric key names."""
        return [
            'metrics/precision(P)',
            'metrics/recall(P)',
            'metrics/mAP50(P)',
            'metrics/mAP50-95(P)',
            'metrics/bPQ',
            'metrics/bSQ',
            'metrics/bDQ',
        ]

    def mean_results(self):
        """Return mean polygon AP, bPQ, bSQ, bDQ."""
        n = max(self.bpq_count, 1)
        return self.shapely.mean_results() + [
            self.bpq_sum / n,
            self.bsq_sum / n,
            self.bdq_sum / n,
        ]

    def class_result(self, i):
        """Return per-class results for the polygon AP track."""
        return self.shapely.class_result(i)

    @property
    def maps(self):
        """Return per-class polygon AP."""
        return self.shapely.maps

    @property
    def fitness(self):
        """Fitness: 0.3 * mAP50 + 0.7 * bPQ."""
        map50 = self.shapely.mean_results()[2]
        bpq = self.bpq_sum / max(self.bpq_count, 1)
        return 0.3 * map50 + 0.7 * bpq

    @property
    def results_dict(self):
        """Return all metrics as a dict."""
        keys = [*self.keys, 'fitness']
        values = [*self.mean_results(), self.fitness]
        return dict(zip(keys, values))

    def update_bpq(self, bpq: float, bsq: float, bdq: float):
        """Accumulate per-image bPQ components."""
        self.bpq_sum += bpq
        self.bsq_sum += bsq
        self.bdq_sum += bdq
        self.bpq_count += 1


class RayCastValidator:
    """Standalone polygon validator with polar IoU and bPQ."""

    def __init__(self, dataloader=None, save_dir=None, args=None, _callbacks=None):
        """Initialize validator state."""
        self.args = args if args is not None else SimpleNamespace(
            task='detect', conf=0.001, half=False, single_cls=False, plots=False
        )
        self.dataloader = dataloader
        self.save_dir = Path(save_dir) if save_dir else Path('.')
        self.callbacks = _callbacks or {}
        self.device = torch.device('cpu')
        self.training = False
        self.iouv = torch.linspace(0.5, 0.95, 10)
        self.niou = self.iouv.numel()
        self.metrics = RayCastDetMetrics()
        self.raycast_dim = RAYCAST_DIM
        self.n_rays = _val_const.N_RAYS
        self.seen = 0
        self.names = {}
        self.nc = 0
        self.end2end = False
        self.jdict = []
        self.confusion_matrix = None
        self.plt = None
        self.on_plot = None
        self.last_loss_items = None

    def get_desc(self):
        """Return formatted metric header."""
        return ('%22s' + '%11s' * 9) % (
            'Class',
            'Images',
            'Instances',
            'Poly(P',
            'R',
            'mAP50',
            'mAP50-95)',
            'bPQ',
            'bSQ',
            'bDQ',
        )

    def preprocess(self, batch):
        """Move batch to device without /255 (dataset already normalizes)."""
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type == 'cuda')
        batch['img'] = batch['img'].half() if getattr(self.args, 'half', False) else batch['img'].float()
        return batch

    def init_metrics(self, model):
        """Initialize metric state from model metadata."""
        self.names = model.names
        self.nc = len(model.names)
        self.end2end = getattr(model, 'end2end', False)
        self.seen = 0
        self.jdict = []
        self.metrics = RayCastDetMetrics(names=model.names)
        self.confusion_matrix = None
        head = getattr(model, 'detr', model)
        self.raycast_dim = getattr(head, 'raycast_dim', RAYCAST_DIM)
        self.n_rays = getattr(head, 'n_rays', _val_const.N_RAYS)
        configure_rays(self.n_rays)

    def finalize_metrics(self, *args, **kwargs):
        """No plotting finalization needed."""

    def match_predictions(self, pred_classes, true_classes, iou, use_scipy: bool = False):
        """Match predictions to ground-truth objects using IoU thresholds."""
        correct = np.zeros((pred_classes.shape[0], self.iouv.shape[0])).astype(bool)
        correct_class = true_classes[:, None] == pred_classes
        iou = iou * correct_class
        iou = iou.cpu().numpy()
        for i, threshold in enumerate(self.iouv.cpu().tolist()):
            if use_scipy:
                import scipy.optimize

                cost_matrix = iou * (iou >= threshold)
                if cost_matrix.any():
                    labels_idx, detections_idx = scipy.optimize.linear_sum_assignment(cost_matrix, maximize=True)
                    valid = cost_matrix[labels_idx, detections_idx] > 0
                    if valid.any():
                        correct[detections_idx[valid], i] = True
            else:
                matches = np.nonzero(iou >= threshold)
                matches = np.array(matches).T
                if matches.shape[0]:
                    if matches.shape[0] > 1:
                        matches = matches[iou[matches[:, 0], matches[:, 1]].argsort()[::-1]]
                        matches = matches[np.unique(matches[:, 1], return_index=True)[1]]
                        matches = matches[np.unique(matches[:, 0], return_index=True)[1]]
                    correct[matches[:, 1].astype(int), i] = True
        return torch.tensor(correct, dtype=torch.bool, device=pred_classes.device)

    def postprocess(self, preds):
        """Decode raw query outputs into per-image polygon predictions (no NMS)."""
        pred_tensor = preds[0] if isinstance(preds, (list, tuple)) else preds
        all_scores = pred_tensor[..., self.raycast_dim :]
        no_obj = all_scores[..., -1]
        real_scores = all_scores[..., :-1]
        is_bg = all_scores.argmax(dim=-1) == all_scores.shape[-1] - 1
        conf = 1.0 - no_obj.sigmoid()
        cls = real_scores.argmax(dim=-1)
        outputs = []
        for i in range(pred_tensor.shape[0]):
            mask = (conf[i] > self.args.conf) & (~is_bg[i])
            outputs.append(
                {
                    'bboxes': pred_tensor[i, mask, : self.raycast_dim],
                    'conf': conf[i, mask],
                    'cls': cls[i, mask],
                }
            )
        return outputs

    def _prepare_batch(self, si, batch):
        """Extract per-image GT polygons and denormalize to pixel space."""
        idx = batch['batch_idx'] == si
        cls = batch['cls'][idx].flatten()
        poly = batch['bboxes'][idx]
        imgsz = batch['img'].shape[2:]
        if cls.numel():
            crop_size = imgsz[0]
            poly = poly.clone()
            poly[:, 0] *= crop_size
            poly[:, 1] *= crop_size
            poly[:, 2:] *= crop_size
        return {
            'cls': cls,
            'bboxes': poly,
            'ori_shape': batch['ori_shape'][si],
            'imgsz': imgsz,
            'ratio_pad': batch['ratio_pad'][si],
            'im_file': batch['im_file'][si],
        }

    def _prepare_pred(self, pred):
        """Apply single-class compatibility."""
        if getattr(self.args, 'single_cls', False):
            pred['cls'] *= 0
        return pred

    def _process_batch(self, preds, batch):
        """Compute GPU polar IoU matrix and TP matrix."""
        n_pred = preds['cls'].shape[0]
        n_gt = batch['cls'].shape[0]
        if n_gt == 0 or n_pred == 0:
            return {
                'tp_shapely': np.zeros((n_pred, self.niou), dtype=bool),
                'iou_matrix': np.zeros((n_pred, n_gt), dtype=np.float32),
            }
        pred_rays = preds['bboxes'][:, 2:]
        gt_rays = batch['bboxes'][:, 2:]
        pred_exp = pred_rays[:, None, :].expand(n_pred, n_gt, self.n_rays)
        gt_exp = gt_rays[None, :, :].expand(n_pred, n_gt, self.n_rays)
        iou_matrix = polar_iou_pairwise_flat_torch(pred_exp, gt_exp)
        tp_shapely = self.match_predictions(preds['cls'], batch['cls'], iou_matrix.T).cpu().numpy()
        return {'tp_shapely': tp_shapely, 'iou_matrix': iou_matrix.cpu().numpy()}

    def _update_metric_track(self, metrics, predn, pbatch):
        """Update one metric track for a single image."""
        cls = pbatch['cls'].cpu().numpy()
        no_pred = predn['cls'].shape[0] == 0
        batch_result = self._process_batch(predn, pbatch)
        metrics.update_stats(
            {
                **{k: v for k, v in batch_result.items() if k != 'iou_matrix'},
                'target_cls': cls,
                'target_img': np.unique(cls),
                'conf': np.zeros(0) if no_pred else predn['conf'].cpu().numpy(),
                'pred_cls': np.zeros(0) if no_pred else predn['cls'].cpu().numpy(),
            }
        )
        bpq, bsq, bdq = compute_bpq_from_iou(batch_result['iou_matrix'])
        metrics.update_bpq(bpq, bsq, bdq)

    def update_metrics(self, preds, batch):
        """Update metrics from decoded predictions and GT batch."""
        for si, pred in enumerate(preds):
            self.seen += 1
            pbatch = self._prepare_batch(si, batch)
            predn = self._prepare_pred(pred)
            self._update_metric_track(self.metrics, predn, pbatch)

    def get_stats(self):
        """Compute and return validation metrics."""
        self.metrics.process(save_dir=self.save_dir, plot=False, on_plot=self.on_plot)
        results = self.metrics.results_dict
        self.metrics.clear_stats()
        return results

    def __call__(self, trainer=None, model=None, progress=None):
        """Run validation over the dataloader and return metric dict."""
        if trainer is not None:
            self.training = True
            self.device = trainer.device
            model = trainer.ema.ema if getattr(trainer, 'ema', None) is not None else trainer.model
            dataloader = trainer.val_loader
            loss_names = getattr(trainer, 'loss_names', ())
        else:
            self.training = False
            model = model or getattr(self, 'model', None)
            dataloader = self.dataloader
            loss_names = ()
        model.eval()
        self.init_metrics(model)
        val_loss = None
        total_batches = len(dataloader)
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader, start=1):
                batch = self.preprocess(batch)
                preds = model(batch['img'])
                if loss_names:
                    _, items = model.loss(batch, preds)
                    val_loss = items.detach() if val_loss is None else val_loss + items.detach()
                decoded = self.postprocess(preds)
                self.update_metrics(decoded, batch)
                if progress is not None:
                    progress(batch_idx, total_batches)
        results = self.get_stats()
        if val_loss is not None:
            n = max(len(dataloader), 1)
            avg = (val_loss / n).cpu().tolist()
            for name, value in zip(loss_names, avg):
                results[f'val/{name}'] = float(value)
        return {k: round(float(v), 5) for k, v in results.items()}
