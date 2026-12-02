"""Paper figures F5a/F5b: the foreground-decision failure, split in two.

F5a — Suppressed nuclei (good_suppressed_bg) pooled over the three t12
      controls: best raw-query polygon IoU vs. best fg − ∅ logit margin.
      Every suppressed nucleus has IoU > 0.5 — the polygon is already good —
      yet the empty logit wins (margin ≤ 0).
F5b — good_suppressed_bg counts, control vs. ownership-margins-off
      (nomargin), per rotation: removing the margins lets 457–514 more
      well-formed polygons die in the empty column.

Data: output/cv3fold/r{1,2,3}_t12_cohort.csv (controls) and
output/cv_abl/r{1,2,3}_nomargin_cohort.json (counts).
These are the deterministic first-384-tile audits (8,917–9,208 GT/rotation).

Outputs fig_suppression_margin.pdf/.png and fig_suppression_nomargin.pdf/.png
in paper/ (single-column IEEE, 88 mm wide).
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
ROOT = Path(__file__).resolve().parent.parent.parent
ROT_COLORS = {'r1': '#4C72B0', 'r2': '#55A868', 'r3': '#C44E52'}
ROT_TEST_FOLD = {'r1': 'fold3', 'r2': 'fold1', 'r3': 'fold2'}


def load_suppressed():
    """Load per-rotation suppressed-nuclei IoUs and fg-minus-empty margins."""
    ious, margins = {}, {}
    for rot in ('r1', 'r2', 'r3'):
        path = ROOT / 'output' / 'cv3fold' / f'{rot}_t12_cohort.csv'
        i, m = [], []
        with open(path) as fh:
            for row in csv.DictReader(fh):
                if row['cohort'] != 'good_suppressed_bg':
                    continue
                i.append(float(row['best_query_iou']))
                m.append(float(row['best_fg_minus_bg_logit']))
        ious[rot] = np.asarray(i)
        margins[rot] = np.asarray(m)
    return ious, margins


def load_counts():
    """Load control vs nomargin good_suppressed_bg counts per rotation."""
    counts = {'control': {}, 'nomargin': {}}
    for rot in ('r1', 'r2', 'r3'):
        control = json.loads(
            (ROOT / 'output' / 'cv3fold' / f'{rot}_t12_cohort.json').read_text()
        )['counts']
        nomargin = json.loads(
            (ROOT / 'output' / 'cv_abl' / f'{rot}_nomargin_cohort.json').read_text()
        )['counts']
        counts['control'][rot] = control['good_suppressed_bg']
        counts['nomargin'][rot] = nomargin['good_suppressed_bg']
    return counts


def fig_margin(ious, margins):
    """Render F5a: suppressed-nuclei IoU vs decision margin."""
    fig, ax = plt.subplots(figsize=(96 * MM, 64 * MM))
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.17, top=0.87)

    all_m = np.concatenate(list(margins.values()))
    med = float(np.median(all_m))
    for rot in ('r1', 'r2', 'r3'):
        ax.scatter(
            ious[rot], margins[rot], s=4.0, alpha=0.5, linewidths=0,
            color=ROT_COLORS[rot],
        )
    ax.axhline(0.0, color='#999999', linewidth=0.9, linestyle='--')
    ax.axvline(0.5, color='#999999', linewidth=0.9, linestyle=':')
    ax.annotate(
        'all IoU > 0.5', (0.505, 0.25), fontsize=7.5, ha='left', va='bottom',
        color='#555555', zorder=6,
    )
    ax.annotate(
        'empty logit wins  →', (1.015, 0.25), fontsize=7.5, ha='right',
        va='bottom', color='#555555', zorder=6,
    )
    ax.annotate(
        f'median {med:+.1f}', (1.0, med), xytext=(-5, 0),
        textcoords='offset points', fontsize=7.5, ha='right', va='center',
        color='#333333', zorder=6,
        bbox=dict(boxstyle='round,pad=0.15', facecolor='white',
                  edgecolor='none', alpha=0.85),
    )
    ax.set_xlabel('best raw-query polygon IoU (vs. ground truth)', fontsize=9)
    ax.set_ylabel('fg − ∅ logit margin', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.set_xlim(0.49, 1.02)
    ax.set_ylim(-10.4, 1.4)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    # rotation legend outside the axes, above the panel
    ax.legend(
        handles=[
            plt.Line2D([], [], linestyle='none', marker='o', markersize=5,
                       color=ROT_COLORS[r],
                       label=f'{r} (test {ROT_TEST_FOLD[r]})')
            for r in ('r1', 'r2', 'r3')
        ],
        loc='lower left', bbox_to_anchor=(0.0, 1.04), ncol=3, fontsize=7,
        frameon=False, handletextpad=0.2, columnspacing=0.9,
        borderaxespad=0.0,
    )

    out = Path(__file__).resolve().parent.parent / 'fig_suppression_margin'
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    print(f'Wrote {out}.pdf and {out}.png')


def fig_nomargin(counts):
    """Render F5b: suppressed counts, control vs ownership margins off."""
    fig, ax = plt.subplots(figsize=(88 * MM, 52 * MM))
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.80)

    x = np.arange(3)
    width = 0.36
    control_vals = [counts['control'][r] for r in ('r1', 'r2', 'r3')]
    nomargin_vals = [counts['nomargin'][r] for r in ('r1', 'r2', 'r3')]
    ax.bar(x - width / 2, control_vals, width, color='#9A9A9A',
           label='control (margins on)')
    ax.bar(x + width / 2, nomargin_vals, width, color='#B23A48',
           label='ownership margins off')
    for xi, v in zip(x - width / 2, control_vals):
        ax.annotate(str(v), (xi, v), xytext=(0, 1.5), textcoords='offset points',
                    fontsize=7, ha='center', color='#333333')
    for xi, v in zip(x + width / 2, nomargin_vals):
        ax.annotate(str(v), (xi, v), xytext=(0, 1.5), textcoords='offset points',
                    fontsize=7, ha='center', color='#333333')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{r}\n(test {ROT_TEST_FOLD[r]})' for r in ('r1', 'r2', 'r3')],
                       fontsize=8)
    ax.set_ylabel('suppressed to ∅', fontsize=9)
    ax.set_ylim(0, max(nomargin_vals) * 1.18)
    ax.tick_params(axis='y', labelsize=8)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)
    ax.legend(loc='lower left', bbox_to_anchor=(0.0, 1.04), ncol=2, fontsize=7,
              frameon=False, handletextpad=0.4, columnspacing=1.0,
              borderaxespad=0.0)

    out = Path(__file__).resolve().parent.parent / 'fig_suppression_nomargin'
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    print(f'Wrote {out}.pdf and {out}.png')


def main():
    """Render F5a and F5b."""
    ious, margins = load_suppressed()
    counts = load_counts()
    fig_margin(ious, margins)
    fig_nomargin(counts)


if __name__ == '__main__':
    main()
