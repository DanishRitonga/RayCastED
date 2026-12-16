"""Standalone polygon detection metrics (ported AP core, no Ultralytics dependency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def _smooth(y: np.ndarray, f: float = 0.05) -> np.ndarray:
    """Box filter of fraction f."""
    nf = round(len(y) * f * 2) // 2 + 1
    p = np.ones(nf // 2)
    yp = np.concatenate((p * y[0], y, p * y[-1]), 0)
    return np.convolve(yp, np.ones(nf) / nf, mode='valid')


def _compute_ap(recall: np.ndarray, precision: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Compute average precision via 101-point interpolation."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trap = getattr(np, 'trapezoid', None) or np.trapz
    ap = trap(np.interp(x, mrec, mpre), x)
    return ap, mpre, mrec


def ap_per_class(
    tp: np.ndarray,
    conf: np.ndarray,
    pred_cls: np.ndarray,
    target_cls: np.ndarray,
    plot: bool = False,
    on_plot=None,
    save_dir: Path = Path(),
    names: dict | None = None,
    eps: float = 1e-16,
    prefix: str = '',
) -> tuple:
    """Compute per-class precision, recall, F1 and AP from TP matrices."""
    i = np.argsort(-conf)
    tp, conf, pred_cls = tp[i], conf[i], pred_cls[i]

    unique_classes, nt = np.unique(target_cls, return_counts=True)
    nc = unique_classes.shape[0]
    x = np.linspace(0, 1, 1000)
    prec_values = []
    ap = np.zeros((nc, tp.shape[1]))
    p_curve = np.zeros((nc, 1000))
    r_curve = np.zeros((nc, 1000))
    for ci, c in enumerate(unique_classes):
        idx = pred_cls == c
        n_l = nt[ci]
        n_p = idx.sum()
        if n_p == 0 or n_l == 0:
            continue
        fpc = (1 - tp[idx]).cumsum(0)
        tpc = tp[idx].cumsum(0)
        recall = tpc / (n_l + eps)
        r_curve[ci] = np.interp(-x, -conf[idx], recall[:, 0], left=0)
        precision = tpc / (tpc + fpc)
        p_curve[ci] = np.interp(-x, -conf[idx], precision[:, 0], left=1)
        for j in range(tp.shape[1]):
            ap[ci, j], mpre, mrec = _compute_ap(recall[:, j], precision[:, j])
            if j == 0:
                prec_values.append(np.interp(x, mrec, mpre))
    prec_values = np.array(prec_values) if prec_values else np.zeros((1, 1000))
    f1_curve = 2 * p_curve * r_curve / (p_curve + r_curve + eps)
    best = _smooth(f1_curve.mean(0), 0.1).argmax()
    p, r, f1 = p_curve[:, best], r_curve[:, best], f1_curve[:, best]
    tp_count = (r * nt).round()
    fp_count = (tp_count / (p + eps) - tp_count).round()
    return tp_count, fp_count, p, r, f1, ap, unique_classes.astype(int), p_curve, r_curve, f1_curve, x, prec_values


class Metric:
    """Container for precision/recall/AP arrays per class."""

    def __init__(self) -> None:
        """Initialize empty metric arrays."""
        self.p = []
        self.r = []
        self.f1 = []
        self.all_ap = []
        self.ap_class_index = []
        self.nc = 0

    @property
    def ap50(self):
        """AP at IoU 0.5 per class."""
        return self.all_ap[:, 0] if len(self.all_ap) else []

    @property
    def ap(self):
        """AP averaged over IoU thresholds per class."""
        return self.all_ap.mean(1) if len(self.all_ap) else []

    @property
    def mp(self) -> float:
        """Mean precision."""
        return float(self.p.mean()) if len(self.p) else 0.0

    @property
    def mr(self) -> float:
        """Mean recall."""
        return float(self.r.mean()) if len(self.r) else 0.0

    @property
    def map50(self) -> float:
        """Mean AP at IoU 0.5."""
        return float(self.all_ap[:, 0].mean()) if len(self.all_ap) else 0.0

    @property
    def map75(self) -> float:
        """Mean AP at IoU 0.75."""
        return float(self.all_ap[:, 5].mean()) if len(self.all_ap) else 0.0

    @property
    def map(self) -> float:
        """Mean AP over all IoU thresholds."""
        return float(self.all_ap.mean()) if len(self.all_ap) else 0.0

    def mean_results(self) -> list[float]:
        """Return mp, mr, mAP50, mAP50-95."""
        return [self.mp, self.mr, self.map50, self.map]

    def class_result(self, i: int):
        """Return per-class precision, recall, AP50, AP."""
        return self.p[i], self.r[i], self.ap50[i], self.ap[i]

    @property
    def maps(self) -> np.ndarray:
        """Return per-class AP mapped by class index."""
        maps = np.zeros(self.nc) + self.map
        for i, c in enumerate(self.ap_class_index):
            maps[c] = self.ap[i]
        return maps

    def fitness(self) -> float:
        """Default metric fitness."""
        return float(np.nan_to_num(np.array(self.mean_results()) * np.array([0.0, 0.0, 0.0, 1.0])).sum())

    def update(self, results: tuple) -> None:
        """Update metrics from ap_per_class results."""
        (
            self.p,
            self.r,
            self.f1,
            self.all_ap,
            self.ap_class_index,
            self.p_curve,
            self.r_curve,
            self.f1_curve,
            self.px,
            self.prec_values,
        ) = results


class DetMetrics:
    """Detection metric aggregator (polygon AP + bPQ extension)."""

    def __init__(self, names: dict | None = None) -> None:
        """Initialize detection metric state."""
        self.names = names or {}
        self.box = Metric()
        self.speed = {'preprocess': 0.0, 'inference': 0.0, 'loss': 0.0, 'postprocess': 0.0}
        self.stats = dict(tp=[], conf=[], pred_cls=[], target_cls=[], target_img=[])
        self.nt_per_class = None
        self.nt_per_image = None

    def update_stats(self, stat: dict) -> None:
        """Append one batch/image statistics."""
        for k in self.stats:
            self.stats[k].append(stat[k])

    def process(self, save_dir: Path = Path('.'), plot: bool = False, on_plot=None) -> dict:
        """Compute AP metrics from accumulated stats."""
        stats = {k: np.concatenate(v, 0) for k, v in self.stats.items()}
        if not stats or len(stats.get('target_cls', [])) == 0:
            return stats
        self.nt_per_class = np.bincount(stats['target_cls'].astype(int), minlength=len(self.names))
        self.nt_per_image = np.bincount(stats['target_img'].astype(int), minlength=len(self.names))
        results = ap_per_class(
            stats['tp'],
            stats['conf'],
            stats['pred_cls'],
            stats['target_cls'],
            plot=plot,
            save_dir=save_dir,
            names=self.names,
            on_plot=on_plot,
            prefix='Box',
        )[2:]
        self.box.nc = len(self.names)
        self.box.update(results)
        return stats

    def clear_stats(self) -> None:
        """Clear accumulated statistics."""
        for v in self.stats.values():
            v.clear()

    @property
    def keys(self) -> list[str]:
        """Return result keys."""
        return ['metrics/precision(B)', 'metrics/recall(B)', 'metrics/mAP50(B)', 'metrics/mAP50-95(B)']

    def mean_results(self) -> list[float]:
        """Return mean results."""
        return self.box.mean_results()

    def class_result(self, i: int):
        """Return per-class results."""
        return self.box.class_result(i)

    @property
    def maps(self) -> np.ndarray:
        """Return per-class mAP."""
        return self.box.maps

    @property
    def fitness(self) -> float:
        """Return metric fitness."""
        return self.box.fitness()

    @property
    def ap_class_index(self) -> list:
        """Return per-class AP index."""
        return self.box.ap_class_index

    @property
    def results_dict(self) -> dict[str, float]:
        """Return all metric results."""
        keys = [*self.keys, 'fitness']
        vals = [*self.mean_results(), self.fitness]
        return dict(zip(keys, (float(v) if hasattr(v, 'item') else v for v in vals)))

    @property
    def curves(self) -> list:
        """Return curve names."""
        return []

    @property
    def curves_results(self) -> list:
        """Return curve data."""
        return []
