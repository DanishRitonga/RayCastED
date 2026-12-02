"""Build the paper figure "Per-tissue GT vs. prediction" (181 x 93 mm).

Selects, for every one of the 19 PanNuke tissues, a held-out tile that has many
nuclei and high per-image bPQ, crops a 128 x 128 window from its 256 x 256 tile,
and draws a 5 x 4 grid: 19 tissue cells plus a legend cell in slot 20.

Left panel  : H&E crop + GT outline (white) + prediction outline (class colour)
Right panel : the same H&E crop + GT outline in class colour (reference)

The figure is written as a vector PDF (outlines and text vector; H&E crop is the
only raster content) plus a 600 dpi PNG fallback.

Usage:
    uv run python scripts/make_paper_fig_tissue_grid.py \\
        --cache output/evals/cv3fold/r1_t12.npz \\
        --data-dir output/v2/transformed/test \\
        --parquet raycasted/data/dataset/PanNuke/data/fold3-00000-of-00001.parquet \\
        --out docs/paper/per-tissue-gt-vs-prediction.pdf
"""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42  # embed TrueType, not Type 3
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from raycasted.evals.eval_lsp import (  # noqa: E402
    TISSUE_NAMES,
    ParquetGT,
    _binary_pq,
    _poly_xy,
    rasterize_polys,
    roi_id_from_path,
)

MM = 1 / 25.4
FIG_W_MM, FIG_H_MM = 181.0, 93.0
MARGIN_MM = 2.0
COL_GUTTER_MM = 2.0
N_COLS, N_ROWS = 5, 4
LABEL_MM = 3.5
PANEL_MM = 16.0
PANEL_GAP_MM = 1.0
CROP = 128
TILE = 256

CLASS_NAMES = ['Neoplastic', 'Inflammatory', 'Connective', 'Dead', 'Epithelial']
CLASS_HEX = ['#E6194B', '#3CB44B', '#4363D8', '#FFD400', '#D238BE']
CLASS_STROKE_PX = [2, 2, 2, 3, 2]  # Dead is thicker (yellow on H&E)


def px_to_pt(px):
    """Convert a pixel count in a 128 px / 16 mm panel to stroke points."""
    return px * (PANEL_MM / CROP) * 72 / 25.4


def scale_window_offset(image, mask, win=CROP):
    """Return (y, x) of the window holding the most fully-contained GT masks."""
    h, w = image.shape[:2]
    areas = mask.sum(axis=(1, 2))

    def count_full(y, x):
        sub = mask[:, y : y + win, x : x + win]
        return int((sub.sum(axis=(1, 2)) == areas).sum())

    best = (-1, 0, 0)
    for y in range(0, h - win + 1, 8):
        for x in range(0, w - win + 1, 8):
            full = count_full(y, x)
            if full > best[0]:
                best = (full, y, x)
    # refine on a 1 px grid around the coarse winner
    _, y0, x0 = best
    for y in range(max(0, y0 - 8), min(h - win, y0 + 8) + 1):
        for x in range(max(0, x0 - 8), min(w - win, x0 + 8) + 1):
            full = count_full(y, x)
            if full > best[0]:
                best = (full, y, x)
    return best[1], best[2]


def mask_contours(mask, oy, ox):
    """Vector outlines of one binary mask, offset into crop coordinates."""
    m = np.pad(mask.astype(np.uint8), 1)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if len(c) < 3:
            continue
        pts = c[:, 0, :].astype(np.float64) - 1.0
        pts[:, 0] -= ox
        pts[:, 1] -= oy
        out.append(pts)
    return out


def draw_mask_outline(ax, mask, color, lw, oy, ox, halo=False):
    """Draw closed GT outlines for one instance mask."""
    for pts in mask_contours(mask, oy, ox):
        if halo:
            ax.plot(
                np.r_[pts[:, 0], pts[0, 0]],
                np.r_[pts[:, 1], pts[0, 1]],
                color='black',
                lw=lw + px_to_pt(1),
                solid_joinstyle='round',
                solid_capstyle='round',
                zorder=5,
            )
        ax.plot(
            np.r_[pts[:, 0], pts[0, 0]],
            np.r_[pts[:, 1], pts[0, 1]],
            color=color,
            lw=lw,
            solid_joinstyle='round',
            solid_capstyle='round',
            zorder=6,
        )


def _pred_visible(poly, oy, ox):
    """Keep predictions whose centroid is in the crop and whose rays are sane."""
    cx, cy = poly[0], poly[1]
    if not (0 <= cx - ox < CROP and 0 <= cy - oy < CROP):
        return False
    return float(np.max(poly[2:])) <= 64.0


def draw_poly_outline(ax, poly, color, lw, oy, ox):
    """Draw one predicted star polygon."""
    xy = _poly_xy(poly)
    x = np.r_[xy[:, 0], xy[0, 0]] - ox
    y = np.r_[xy[:, 1], xy[0, 1]] - oy
    ax.plot(x, y, color=color, lw=lw, solid_joinstyle='round', solid_capstyle='round', zorder=7)


def select_images(cache, data_dir, parquet, min_gt=18, selection='best'):
    """Pick one held-out tile per tissue: many nuclei, then best/median bPQ."""
    paths = cache['paths']
    offsets = cache['offsets']
    polygons = cache['polygons']
    labels = cache['labels']
    gt = ParquetGT(parquet)
    per_tissue = {}
    for i, name in enumerate(paths):
        roi = roi_id_from_path(str(name))
        gt_masks, gt_labels, tissue = gt.get(roi)
        n_gt = len(gt_masks)
        if n_gt < min_gt:
            continue
        lo, hi = offsets[i : i + 2]
        pred_masks, pred_labels = rasterize_polys(polygons[lo:hi], TILE, TILE, labels[lo:hi])
        pq = _binary_pq(pred_masks, gt_masks)
        if pq is None:
            continue
        per_tissue.setdefault(tissue, []).append((float(pq[2]), n_gt, i))

    chosen = {}
    for tissue, rows in per_tissue.items():
        if selection == 'median':
            target = float(np.median([row[0] for row in rows]))
            # Closest to the tissue's median bPQ; prefer more nuclei on ties.
            bpq, n_gt, idx = min(rows, key=lambda row: (abs(row[0] - target), -row[1]))
            chosen[tissue] = ((round(bpq, 4), n_gt), idx, bpq, n_gt)
        else:
            bpq, n_gt, idx = max(rows, key=lambda row: (round(row[0], 4), row[1]))
            chosen[tissue] = ((round(bpq, 4), n_gt), idx, bpq, n_gt)
    return chosen, gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, default=Path('output/evals/cv3fold/r1_t12.npz'))
    ap.add_argument('--data-dir', type=Path, default=Path('output/v2/transformed/test'))
    ap.add_argument(
        '--parquet',
        type=Path,
        default=Path('raycasted/data/dataset/PanNuke/data/fold3-00000-of-00001.parquet'),
    )
    ap.add_argument('--out', type=Path, default=Path('docs/paper/per-tissue-gt-vs-prediction.pdf'))
    ap.add_argument('--min-gt', type=int, default=18)
    ap.add_argument('--selection', choices=['best', 'median'], default='best')
    args = ap.parse_args()

    cache = np.load(args.cache)
    chosen, gt = select_images(cache, args.data_dir, args.parquet, args.min_gt, args.selection)
    print(f'Selected {len(chosen)} tissues ({args.selection})')
    for tissue, (_, idx, bpq, n_gt) in sorted(chosen.items()):
        print(f'  {TISSUE_NAMES[tissue]:<14} roi={cache["paths"][idx]:<36} bPQ={bpq:.3f} n_gt={n_gt}')

    fig_w, fig_h = FIG_W_MM * MM, FIG_H_MM * MM
    fig = plt.figure(figsize=(fig_w, fig_h))
    fig.patch.set_facecolor('white')

    grid_w = (FIG_W_MM - 2 * MARGIN_MM - 4 * COL_GUTTER_MM) / N_COLS
    row_gap = (FIG_H_MM - 2 * MARGIN_MM - N_ROWS * (LABEL_MM + PANEL_MM)) / (N_ROWS - 1)
    panel_left = (grid_w - (2 * PANEL_MM + PANEL_GAP_MM)) / 2

    for tissue in range(19):
        row, col = divmod(tissue, N_COLS)
        _, idx, _, _ = chosen[tissue]
        roi = roi_id_from_path(str(cache['paths'][idx]))
        gt_masks, gt_labels, _ = gt.get(roi)
        lo, hi = cache['offsets'][idx : idx + 2]
        pred_polys = cache['polygons'][lo:hi]
        pred_labels = cache['labels'][lo:hi]

        image = np.load(args.data_dir / str(cache['paths'][idx]))['image']
        gt_stack = np.stack(gt_masks)
        oy, ox = scale_window_offset(image, gt_stack)
        crop_img = image[oy : oy + CROP, ox : ox + CROP]
        contained = [
            bool(m[oy : oy + CROP, ox : ox + CROP].sum() == m.sum()) for m in gt_masks
        ]

        x0 = MARGIN_MM + col * (grid_w + COL_GUTTER_MM)
        y_top = FIG_H_MM - MARGIN_MM - row * (LABEL_MM + PANEL_MM + row_gap)

        # tissue label strip
        fig.text(
            (x0 + panel_left) / FIG_W_MM,
            (y_top - LABEL_MM * 0.55) / FIG_H_MM,
            TISSUE_NAMES[tissue],
            fontsize=7,
            fontweight='bold',
            ha='left',
            va='center',
        )

        y_panel = y_top - LABEL_MM - PANEL_MM

        # left: H&E + GT (white) + prediction (class colour)
        ax = fig.add_axes([x0 / FIG_W_MM, y_panel / FIG_H_MM, PANEL_MM / FIG_W_MM, PANEL_MM / FIG_H_MM])
        ax.imshow(crop_img, extent=(0, CROP, CROP, 0), interpolation='nearest', zorder=0)
        ax.set_xlim(0, CROP)
        ax.set_ylim(CROP, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.25)
            spine.set_color('#999999')
        for mask, label, inside in zip(gt_masks, gt_labels, contained):
            if inside:
                draw_mask_outline(ax, mask, 'white', px_to_pt(2), oy, ox, halo=True)
        for poly, label in zip(pred_polys, pred_labels):
            if not _pred_visible(poly, oy, ox):
                continue
            draw_poly_outline(ax, poly, CLASS_HEX[label], px_to_pt(CLASS_STROKE_PX[label]), oy, ox)

        # right: GT reference on white
        ax = fig.add_axes(
            [
                (x0 + panel_left + PANEL_MM + PANEL_GAP_MM) / FIG_W_MM,
                y_panel / FIG_H_MM,
                PANEL_MM / FIG_W_MM,
                PANEL_MM / FIG_H_MM,
            ]
        )
        ax.imshow(crop_img, extent=(0, CROP, CROP, 0), interpolation='nearest', zorder=0)
        ax.set_xlim(0, CROP)
        ax.set_ylim(CROP, 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.25)
            spine.set_color('#999999')
        for mask, label, inside in zip(gt_masks, gt_labels, contained):
            if inside:
                draw_mask_outline(ax, mask, CLASS_HEX[label], px_to_pt(CLASS_STROKE_PX[label]), oy, ox)

    # legend cell, slot 20 (bottom-right)
    x0 = MARGIN_MM + 4 * (grid_w + COL_GUTTER_MM)
    y_top = FIG_H_MM - MARGIN_MM - 3 * (LABEL_MM + PANEL_MM + row_gap)
    y_panel = y_top - LABEL_MM - PANEL_MM
    lx_mm = x0 + panel_left
    for k, (name, colour) in enumerate(zip(CLASS_NAMES, CLASS_HEX)):
        ey = y_panel + PANEL_MM - 1.6 - k * 3.2
        fig.add_artist(
            Rectangle(
                (lx_mm / FIG_W_MM, (ey - 1.5) / FIG_H_MM),
                3 / FIG_W_MM,
                3 / FIG_H_MM,
                transform=fig.transFigure,
                fill=True,
                facecolor=colour,
                edgecolor=colour,
                linewidth=0.8,
            )
        )
        fig.text((lx_mm + 4.2) / FIG_W_MM, ey / FIG_H_MM, name, fontsize=7, ha='left', va='center')

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, format='pdf', dpi=600)
    png = args.out.with_suffix('.png')
    fig.savefig(png, format='png', dpi=600)
    print(f'Wrote {args.out} and {png}')


if __name__ == '__main__':
    main()
