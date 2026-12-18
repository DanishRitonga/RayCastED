"""Export PanNuke parquet folds to the PromptNucSeg prompter layout.

The released prompter reads this layout:
  <out-root>/segmentor/datasets/pannuke/Images/{fold}_{i}.png
  <out-root>/segmentor/datasets/pannuke/Masks/{fold}_{i}.npy   (dict inst_map, type_map)
  <out-root>/prompter/datasets/pannuke123/{train,val,test}.json

The point rule matches segmentor/datasets/pannuke/extract_data.py:
  integer centroid of the largest contour of one instance mask.
  class = type_map value at that point.

Usage:
  uv run python scripts/export_pannuke_p2pnet.py \
    --out-root ../PromptNucSeg --data-dir raycasted/data/dataset/PanNuke/data
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["Neoplastic", "Inflammatory", "Connective", "Dead", "Epithelial"]
SPLIT_FOR_FOLD = {1: "train", 2: "val", 3: "test"}


def _decode_image(blob: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(blob)).convert("RGB"))


def _decode_mask(blob: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(blob))).astype(bool)


def _build_maps(instances, categories, height: int, width: int):
    """Return (inst_map, type_map). Later instances win on overlap."""
    inst_map = np.zeros((height, width), dtype=np.int32)
    type_map = np.zeros((height, width), dtype=np.int32)
    for idx, (inst, cat) in enumerate(zip(instances, categories)):
        blob = inst["bytes"] if isinstance(inst, dict) else inst
        mask = _decode_mask(blob)
        if mask.shape != (height, width):
            raise ValueError(f"instance mask {mask.shape} != {(height, width)}")
        inst_map[mask] = idx + 1
        type_map[mask] = int(cat) + 1
    return inst_map, type_map


def _points_from_maps(inst_map: np.ndarray, type_map: np.ndarray):
    """Apply the released contour-centroid point rule. Returns 5 class lists."""
    points = [[] for _ in CLASSES]
    height, width = inst_map.shape
    for pid in np.unique(inst_map)[1:]:
        src = ((inst_map == pid) * 255).astype(np.uint8)
        contours = cv2.findContours(src, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        moments = cv2.moments(cnt)
        if moments["m00"]:
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
        else:
            dist = cv2.distanceTransform(src, cv2.DIST_L1, 3)
            cy, cx = np.argwhere(dist == dist.max())[0]
        cx = min(max(int(cx), 0), width - 1)
        cy = min(max(int(cy), 0), height - 1)
        cls = int(type_map[cy, cx])
        if cls > 0:
            points[cls - 1].append([cx, cy])
    return points


def export_fold(parquet: Path, out_root: Path, fold: int, limit: int | None = None):
    """Export one fold to the released layout. Return (tiles, points)."""
    split = SPLIT_FOR_FOLD[fold]
    image_dir = out_root / "segmentor/datasets/pannuke/Images"
    mask_dir = out_root / "segmentor/datasets/pannuke/Masks"
    image_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(parquet)
    if limit is not None:
        frame = frame.iloc[:limit]

    data = {"classes": list(CLASSES)}
    n_points = 0
    for idx, row in enumerate(frame.itertuples(index=False)):
        image = _decode_image(row.image["bytes"])
        height, width = image.shape[:2]
        inst_map, type_map = _build_maps(row.instances, row.categories, height, width)

        stem = f"{fold}_{idx}"
        Image.fromarray(image).save(image_dir / f"{stem}.png")
        np.save(mask_dir / f"{stem}.npy", {"inst_map": inst_map, "type_map": type_map})

        points = _points_from_maps(inst_map, type_map)
        n_points += sum(len(p) for p in points)
        data[f"datasets/pannuke/Images/{stem}.png"] = points

    json_dir = out_root / "prompter/datasets/pannuke123"
    json_dir.mkdir(parents=True, exist_ok=True)
    with open(json_dir / f"{split}.json", "w", encoding="utf-8") as handle:
        json.dump(data, handle)

    return len(frame) if limit is None else len(frame), n_points


def main():
    """Parse arguments and export the requested folds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="raycasted/data/dataset/PanNuke/data")
    parser.add_argument("--out-root", default="../PromptNucSeg",
                        help="Path to the PromptNucSeg clone.")
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--limit", type=int, default=None,
                        help="Export only the first N tiles per fold (smoke test).")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_root = Path(args.out_root)
    if not (out_root / "prompter").is_dir():
        raise SystemExit(f"{out_root} does not look like the PromptNucSeg clone")

    for fold in args.folds:
        parquet = data_dir / f"fold{fold}-00000-of-00001.parquet"
        tiles, n_points = export_fold(parquet, out_root, fold, args.limit)
        print(f"fold{fold} -> {SPLIT_FOR_FOLD[fold]}: {tiles} tiles, {n_points} points")


if __name__ == "__main__":
    main()
