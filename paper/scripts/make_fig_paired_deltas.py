"""Paper figure F4: paired mechanism ablation deltas — bPQ and macro mPQ.

Full-text-width IEEE figure (181 mm). Per-rotation deltas against each
rotation's own t12 control, from the 3-fold CV record
(docs/runs/nulite-detr/cv3fold-and-ablation-results.md, backbone and ablation
tables); mean and sample sd (ddof=1) computed here. The computed ΔbPQ
means/sds reproduce the document's paired-delta table exactly; the Δmacro mPQ
sds are derived the same way (the document lists their means only).

The zero line is the baseline: the rotation-matched t12 control.

Outputs fig_paired_deltas.pdf + .png in paper/.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

MM = 1 / 25.4
FIG_W_MM, FIG_H_MM = 88.0, 74.0

C_BPQ = '#4C72B0'
C_MPQ = '#DD8452'

# Per-rotation ΔbPQ / Δmacro mPQ vs each rotation's own t12 control (r1, r2, r3),
# from the CV record's per-rotation tables.
ARMS = [
    ('margins off', [-0.0083, -0.0091, -0.0080], [-0.0042, -0.0066, -0.0026]),
    ('map off attn levels', [-0.0040, -0.0042, -0.0031], [-0.0080, -0.0059, -0.0031]),
    ('map supervision on', [-0.0029, -0.0034, -0.0028], [-0.0049, -0.0056, 0.0001]),
    ('score head (null)', [-0.0007, 0.0002, 0.0031], [-0.0041, -0.0029, 0.0027]),
]


def main():
    """Render F4, the paired mechanism-ablation comparison."""
    fig, ax = plt.subplots(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    fig.subplots_adjust(left=0.33, right=0.975, bottom=0.24, top=0.95)

    ys = np.arange(len(ARMS))[::-1] * 1.0
    h = 0.30
    for y, (label, dbpq, dmpq) in zip(ys, ARMS):
        dbpq = np.asarray(dbpq)
        dmpq = np.asarray(dmpq)
        bpq, bpq_sd = float(dbpq.mean()), float(dbpq.std(ddof=1))
        mpq, mpq_sd = float(dmpq.mean()), float(dmpq.std(ddof=1))

        # ΔbPQ bar with paired sd
        ax.barh(y + h / 2 + 0.03, bpq, height=h, color=C_BPQ, zorder=3)
        ax.errorbar(
            bpq, y + h / 2 + 0.03, xerr=bpq_sd, fmt='none', ecolor='#222222',
            elinewidth=1.2, capsize=2.6, capthick=1.2, zorder=4,
        )
        outer = bpq - bpq_sd if bpq < 0 else bpq + bpq_sd
        ax.annotate(
            f'{bpq:+.4f} ± {bpq_sd:.4f}', (outer, y + h / 2 + 0.03),
            xytext=(-6 if bpq < 0 else 6, 0), textcoords='offset points',
            fontsize=6, va='center', ha='right' if bpq < 0 else 'left',
            color='#222222', zorder=5,
        )
        # Δmacro mPQ bar with paired sd
        ax.barh(y - h / 2 - 0.03, mpq, height=h, color=C_MPQ, zorder=3)
        ax.errorbar(
            mpq, y - h / 2 - 0.03, xerr=mpq_sd, fmt='none', ecolor='#555555',
            elinewidth=1.0, capsize=2.2, capthick=1.0, zorder=4,
        )
        outer_m = mpq - mpq_sd if mpq < 0 else mpq + mpq_sd
        ax.annotate(
            f'{mpq:+.4f} ± {mpq_sd:.4f}', (outer_m, y - h / 2 - 0.03),
            xytext=(-6 if mpq < 0 else 6, 0), textcoords='offset points',
            fontsize=6, va='center', ha='right' if mpq < 0 else 'left',
            color='#555555', zorder=5,
        )

    ax.axvline(0.0, color='#555555', linewidth=1.0, linestyle='--', zorder=2)
    ax.annotate(
        'baseline', (0.0, len(ARMS) - 0.42), ha='left', va='top', fontsize=6.5,
        color='#555555',
    )
    ax.set_yticks(ys)
    ax.set_yticklabels([a[0] for a in ARMS], fontsize=7.5)
    ax.set_xlabel('mean Δ vs. rotation-matched control', fontsize=9)
    ax.set_xlim(-0.0140, 0.0120)
    ax.set_ylim(-0.6, len(ARMS) - 0.15)
    ax.set_xticks([-0.010, -0.005, 0.0, 0.005])
    ax.set_xticklabels(['−0.010', '−0.005', '0', '+0.005'])
    ax.tick_params(axis='x', labelsize=8)
    ax.tick_params(axis='y', length=0)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=C_BPQ, label='ΔbPQ (per-image mean)'),
        plt.Rectangle((0, 0), 1, 1, facecolor=C_MPQ, label='Δmacro mPQ (per-tissue macro)'),
    ]
    fig.legend(
        handles=handles, loc='lower left', bbox_to_anchor=(0.02, 0.01),
        ncol=2, fontsize=7, frameon=False, handletextpad=0.5, columnspacing=1.4,
    )

    out = Path(__file__).resolve().parent.parent / 'fig_paired_deltas'
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
