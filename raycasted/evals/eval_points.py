"""Evaluate dumped point detections for the v3 backbone test.

Consumes a directory of per-tile ``.npz`` dumps. Each file must contain:
  pred_coords : (N, 2) float, pixel coordinates
  pred_logits : (N, C+1) float  or  pred_probs : (N, C+1) float
  gt_points   : (M, 2) float, pixel coordinates
  gt_classes  : (M,) int in [0, C)

Two inference modes follow the v3 plan, Section 6.1:
  released   : keep argmax < C, then apply 12 px point NMS
  argmax     : keep argmax < C, no NMS

Metrics follow promptnucseg/prompter/utils.py (get_tp, point_nms):
  binary P/R/F1, multiclass P/R/F1 (mean over C), duplicate rate.

Usage:
  uv run python -m raycasted.evals.eval_points --dump-dir <dir> \
    --mode released --output <json>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist


def get_tp(pred_points, pred_scores, gt_points, thr: float) -> int:
    """Greedy score-ordered matching. Return the number of matched GT points."""
    if len(pred_points) == 0 or len(gt_points) == 0:
        return 0
    order = np.argsort(-pred_scores)
    pred_points = pred_points[order]
    unmatched = np.ones(len(gt_points), dtype=bool)
    dis = cdist(pred_points, gt_points)
    for i in range(len(pred_points)):
        if not unmatched.any():
            break
        candidates = np.where(unmatched)[0]
        j = candidates[np.argmin(dis[i, candidates])]
        if dis[i, j] <= thr:
            unmatched[j] = False
    return int((~unmatched).sum())


def point_nms(points, scores, classes, thr: float):
    """Suppress a point when a higher-scored point is within thr."""
    keep = np.ones(len(points), dtype=bool)
    dis = cdist(points, points)
    np.fill_diagonal(dis, np.inf)
    for idx in np.argsort(-scores):
        if keep[idx]:
            keep[dis[idx] <= thr] = False
    return points[keep], scores[keep], classes[keep]


def _safe_div(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _f1(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) else 0.0


def evaluate_dump(dump_dir: Path, mode: str, num_classes: int,
                  match_dis: float, nms_thr: float):
    """Aggregate binary, multiclass and duplicate metrics over all tiles."""
    files = sorted(dump_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"no .npz files in {dump_dir}")

    det_pred = det_gt = det_tp = 0
    cls_pred = np.zeros(num_classes)
    cls_gt = np.zeros(num_classes)
    cls_tp = np.zeros(num_classes)
    dup_gt = dup_total = 0

    for path in files:
        data = np.load(path)
        coords = np.asarray(data["pred_coords"], dtype=np.float64)
        if "pred_logits" in data:
            logits = np.asarray(data["pred_logits"], dtype=np.float64)
            shift = logits.max(axis=-1, keepdims=True)
            probs = np.exp(logits - shift)
            probs /= probs.sum(axis=-1, keepdims=True)
        else:
            probs = np.asarray(data["pred_probs"], dtype=np.float64)
        gt_points = np.asarray(data["gt_points"], dtype=np.float64).reshape(-1, 2)
        gt_classes = np.asarray(data["gt_classes"], dtype=np.int64).reshape(-1)

        classes = probs.argmax(axis=-1)
        scores = probs.max(axis=-1)
        valid = classes < num_classes
        points, scores, classes = coords[valid], scores[valid], classes[valid]

        if mode == "released" and nms_thr > 0 and len(points):
            points, scores, classes = point_nms(points, scores, classes, nms_thr)

        det_pred += len(points)
        det_gt += len(gt_points)
        det_tp += get_tp(points, scores, gt_points, match_dis)

        for c in range(num_classes):
            mask = classes == c
            c_points, c_scores = points[mask], scores[mask]
            c_gt = gt_points[gt_classes == c]
            cls_pred[c] += len(c_points)
            cls_gt[c] += len(c_gt)
            cls_tp[c] += get_tp(c_points, c_scores, c_gt, match_dis)

        if len(gt_points) and len(points):
            counts = (cdist(gt_points, points) <= match_dis).sum(axis=1)
            dup_gt += int((counts >= 2).sum())
        dup_total += len(gt_points)

    det_p = _safe_div(det_tp, det_pred)
    det_r = _safe_div(det_tp, det_gt)
    cls_p = np.array([_safe_div(cls_tp[c], cls_pred[c]) for c in range(num_classes)])
    cls_r = np.array([_safe_div(cls_tp[c], cls_gt[c]) for c in range(num_classes)])

    per_class = [
        {"class": c, "precision": float(cls_p[c]), "recall": float(cls_r[c]),
         "f1": _f1(float(cls_p[c]), float(cls_r[c]))}
        for c in range(num_classes)
    ]
    return {
        "mode": mode,
        "num_tiles": len(files),
        "num_classes": num_classes,
        "binary": {"precision": det_p, "recall": det_r, "f1": _f1(det_p, det_r)},
        "multiclass": {
            "precision": float(cls_p.mean()),
            "recall": float(cls_r.mean()),
            "f1": float(np.mean([x["f1"] for x in per_class])),
        },
        "duplicate_rate": _safe_div(dup_gt, dup_total),
        "per_class": per_class,
    }


def main():
    """Parse arguments and write the metric summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump-dir", required=True)
    parser.add_argument("--mode", choices=["released", "argmax"], default="argmax")
    parser.add_argument("--num-classes", type=int, default=5)
    parser.add_argument("--match-dis", type=float, default=12.0)
    parser.add_argument("--nms-thr", type=float, default=12.0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    result = evaluate_dump(Path(args.dump_dir), args.mode, args.num_classes,
                           args.match_dis, args.nms_thr)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
