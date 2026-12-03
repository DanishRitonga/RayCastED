"""Paper figure: paired mechanism ablation deltas (forest dot plot).

Single-column IEEE figure (88 mm). Per-rotation deltas against each
rotation's own t12 control, from the 3-fold CV record
(docs/runs/nulite-detr/cv3fold-and-ablation-results.md); mean and sample sd
(ddof=1) computed here. Values are plotted in units of 1e-3 PQ.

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
FIG_W_MM, FIG_H_MM = 88.0, 64.0

C_BPQ = '#4C72B0'
C_MPQ = '#DD8452'

# Per-rotation (dbPQ, dmacro-mPQ) vs each rotation's own t12 control (r1, r2, r3),
# from the CV record's per-rotation tables.
# Per-rotation deltas of the PER-TISSUE MACRO metrics (macro bPQ, macro mPQ)
# against each rotation's own t12 control (r1, r2, r3), from the CV record's
# per-rotation tables.
ARMS = [
    ('ownership\nmargins off', [-0.0059, -0.0064, -0.0057], [-0.0042, -0.0066, -0.0026]),
    ('map off\nattn levels', [-0.0043, -0.0058, -0.0037], [-0.0080, -0.0059, -0.0031]),
    ('map\nsupervision on', [-0.0008, -0.0022, -0.0036], [-0.0049, -0.0056, 0.0001]),
    ('map off\nscore head', [0.0002, -0.0005, 0.0014], [-0.0041, -0.0029, 0.0027]),
]


def main():
    """Render the paired-delta forest plot."""
    fig, ax = plt.subplots(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    fig.subplots_adjust(left=0.30, right=0.985, bottom=0.20, top=0.82)

    ys = np.arange(len(ARMS))[::-1] * 1.0 + 0.5
    for y, (label, dbpq, dmpq) in zip(ys, ARMS):
        dbpq = np.asarray(dbpq)
        dmpq = np.asarray(dmpq)
        bpq, bpq_sd = float(dbpq.mean()) * 1e3, float(dbpq.std(ddof=1)) * 1e3
        mpq, mpq_sd = float(dmpq.mean()) * 1e3, float(dmpq.std(ddof=1)) * 1e3

        yb, ym = y + 0.16, y - 0.16
        # bPQ marker
        ax.errorbar(bpq, yb, xerr=bpq_sd, fmt='o', markersize=4.5,
                    color=C_BPQ, ecolor=C_BPQ, elinewidth=1.1,
                    capsize=2.2, capthick=1.0, zorder=4)
        # mPQ marker
        ax.errorbar(mpq, ym, xerr=mpq_sd, fmt='o', markersize=4.5,
                    color=C_MPQ, ecolor=C_MPQ, elinewidth=1.1,
                    capsize=2.2, capthick=1.0, zorder=4)
        # value labels on the outer side of each error bar
        if bpq < 0:
            ax.annotate(f'{bpq:+.1f} $\\pm$ {bpq_sd:.1f}',
                        (bpq - bpq_sd, yb), xytext=(-4, 0),
                        textcoords='offset points', fontsize=6,
                        va='center', ha='right', color=C_BPQ, zorder=5)
        else:
            ax.annotate(f'{bpq:+.1f} $\\pm$ {bpq_sd:.1f}',
                        (bpq + bpq_sd, yb), xytext=(4, 0),
                        textcoords='offset points', fontsize=6,
                        va='center', ha='left', color=C_BPQ, zorder=5)
        if mpq < 0:
            ax.annotate(f'{mpq:+.1f} $\\pm$ {mpq_sd:.1f}',
                        (mpq - mpq_sd, ym), xytext=(-4, 0),
                        textcoords='offset points', fontsize=6,
                        va='center', ha='right', color=C_MPQ, zorder=5)
        else:
            ax.annotate(f'{mpq:+.1f} $\\pm$ {mpq_sd:.1f}',
                        (mpq + mpq_sd, ym), xytext=(4, 0),
                        textcoords='offset points', fontsize=6,
                        va='center', ha='left', color=C_MPQ, zorder=5)

    ax.axvline(0.0, color='#555555', linewidth=1.0, linestyle='--', zorder=2)
    ax.annotate('baseline', (0.4, len(ARMS) + 0.08), ha='left', va='top',
                fontsize=6.5, color='#555555')
    ax.set_yticks(ys)
    ax.set_yticklabels([a[0] for a in ARMS], fontsize=7.5)
    ax.set_xlabel('mean $\\Delta$ vs. rotation-matched control '
                  '($\\times 10^{-3}$)', fontsize=8)
    ax.set_xlim(-12.5, 5.6)
    ax.set_ylim(0.0, len(ARMS) + 0.35)
    ax.set_xticks([-5, 0, 5])
    ax.tick_params(axis='x', labelsize=7.5)
    ax.tick_params(axis='y', length=0)
    for spine in ('top', 'right', 'left'):
        ax.spines[spine].set_visible(False)

    handles = [
        plt.Line2D([], [], linestyle='none', marker='o', markersize=4.5,
                   markerfacecolor=C_BPQ, markeredgecolor=C_BPQ,
                   label='$\\Delta$macro bPQ (per-tissue macro)'),
        plt.Line2D([], [], linestyle='none', marker='o', markersize=4.5,
                   markerfacecolor=C_MPQ, markeredgecolor=C_MPQ,
                   label='$\\Delta$macro mPQ (per-tissue macro)'),
    ]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0.0, 1.01),
              ncol=1, fontsize=6.5, frameon=False, handletextpad=0.3,
              borderaxespad=0.0)

    out = Path(__file__).resolve().parent.parent / 'fig_paired_deltas'
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
