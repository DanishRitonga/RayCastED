"""Paper figure F2: PanNuke 3-fold bPQ vs model size (efficiency frontier).

Single-column IEEE figure (88 mm wide). Comparator points are the published
same-protocol numbers (LSP-DETR Tables 3/8, arXiv:2601.03163; NuLite Table 6,
arXiv:2408.01797); our four variants come from the 3-fold CV record
(docs/runs/nulite-detr/cv3fold-and-ablation-results.md,
docs/runs/nulite-detr/backbone-variants-compute.md), connected by a line to
trace the RayCastED size/accuracy curve.

Outputs fig_efficiency_frontier.pdf (vector) + .png (600 dpi) in paper/.
"""

from pathlib import Path

import matplotlib

matplotlib.use('Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
FIG_W_MM, FIG_H_MM = 88.0, 72.0

# (name, params [M], bPQ, bPQ sd or None, style, label offset)
STYLE_COMP = dict(marker='o', facecolor='none', edgecolor='#7F7F7F', linewidth=1.2, s=34)
STYLE_LSP = dict(marker='D', facecolor='none', edgecolor='#555555', linewidth=1.2, s=30)
STYLE_OURS = dict(marker='D', s=22)

POINTS = [
    # comparators that require post-hoc instance assembly (open circles)
    ('StarDist', 32.3, 0.669, None, STYLE_COMP, (8, -10)),
    ('CPP-Net', 34.7, 0.680, None, STYLE_COMP, (8, 4)),
    ('HoVer-NeXt', 36.1, 0.656, None, STYLE_COMP, (8, -12)),
    ('LKCell', 163.8, 0.684, None, STYLE_COMP, (8, 0)),
    ('CellViT', 699.74, 0.679, None, STYLE_COMP, (8, -4)),
    # NMS-free comparators
    ('LSP-DETR', 45.0, 0.675, None, STYLE_LSP, (8, 0)),
    # lightweight U-Net line, threshold + watershed + morphology post-processing
    ('NuLite-T$^\\dagger$', 12.05, 0.670, None, STYLE_COMP, (8, 4)),
    # ours (filled, ±1 sd over rotations, connected by a line)
    (None, 6.196, 0.6340, 0.0036, STYLE_OURS, None),
    (None, 10.031, 0.6362, 0.0047, STYLE_OURS, None),
    (None, 11.951, 0.6371, 0.0054, STYLE_OURS, None),
    ('RayCastED (t8, t12, s12, sa12)', 14.058, 0.6373, 0.0028, STYLE_OURS, (11, -6)),
]
OURS_COLOR = '#B23A48'


def main() -> None:
    """Render F2, the parameter-vs-bPQ efficiency frontier."""
    fig, ax = plt.subplots(figsize=(FIG_W_MM * MM, FIG_H_MM * MM))
    fig.subplots_adjust(left=0.16, right=0.98, bottom=0.30, top=0.97)

    ours = [(p, q) for name, p, q, *_ in POINTS if name is None or name.startswith('RayCastED')]
    ax.plot(
        [p for p, _ in ours], [q for _, q in ours], color=OURS_COLOR,
        linewidth=1.0, alpha=0.7, zorder=2,
    )

    for name, params, bpq, sd, style, offset in POINTS:
        is_ours = style is STYLE_OURS
        color = OURS_COLOR if is_ours else style['edgecolor']
        face = color if is_ours else style['facecolor']
        edge = color if is_ours else style['edgecolor']
        ax.scatter(
            params, bpq, marker=style['marker'], s=style['s'],
            facecolor=face, edgecolor=edge, linewidth=1.2, zorder=3,
        )
        if sd is not None:
            ax.errorbar(
                params, bpq, yerr=sd, fmt='none', ecolor=color,
                elinewidth=1.0, capsize=2.2, zorder=2,
            )
        if name is None:
            continue
        dx, dy = offset
        ax.annotate(
            name, (params, bpq), xytext=(dx, dy), textcoords='offset points',
            fontsize=6.5, color=color if is_ours else '#333333', zorder=4,
            ha='left' if dx > 0 else 'right',
        )

    ax.set_xscale('log')
    ax.set_xlim(4.5, 1500)
    ax.set_ylim(0.624, 0.695)
    ax.set_xticks([5, 10, 30, 100, 300, 1000])
    ax.set_xticklabels(['5', '10', '30', '100', '300', '1000'])
    ax.set_xlabel('parameters (M, log scale)', fontsize=8)
    ax.set_ylabel('bPQ (3-fold PanNuke)', fontsize=8)
    ax.tick_params(labelsize=7)
    for spine in ('top', 'right'):
        ax.spines[spine].set_visible(False)

    # legend
    handles = [
        plt.Line2D([], [], linestyle='none', marker='o', markerfacecolor='none',
                   markeredgecolor='#7F7F7F', markersize=5.5,
                   label='post-hoc assembly'),
        plt.Line2D([], [], linestyle='none', marker='D', markerfacecolor='none',
                   markeredgecolor='#555555', markersize=5,
                   label='NMS-free'),
        plt.Line2D([], [], linestyle='none', marker='D', markerfacecolor=OURS_COLOR,
                   markeredgecolor=OURS_COLOR, markersize=5,
                   label='RayCastED (±1 sd)'),
    ]
    ax.legend(handles=handles, loc='upper left', bbox_to_anchor=(0.0, -0.20),
              ncol=2, fontsize=6.0, frameon=False, handletextpad=0.4,
              columnspacing=1.0, borderaxespad=0.0)

    out = Path(__file__).resolve().parent.parent / 'fig_efficiency_frontier'
    fig.savefig(out.with_suffix('.pdf'), dpi=600)
    fig.savefig(out.with_suffix('.png'), dpi=600)
    print(f'Wrote {out}.pdf and {out}.png')


if __name__ == '__main__':
    main()
