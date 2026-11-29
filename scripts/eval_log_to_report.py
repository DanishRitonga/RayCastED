#!/usr/bin/env python3
"""Convert a saved eval_lsp_deploy console log into the markdown report format.

``raycasted.evals.eval_lsp_deploy --report`` writes ``eval_<checkpoint>.md``
directly, but runs made before that flag existed (or copied off a device by
hand) only leave the plain console table behind. This script parses that text
and renders the identical markdown via the evaluator's own ``render_report``,
so hand-copied results join the same ``results/`` series on HuggingFace.

Example:
    python scripts/eval_log_to_report.py docs/r1-t8.txt --checkpoint r1-t8 \
        --packages "torch 2.8.0, tensorrt 10.3.0, onnxruntime 1.24.1" \
        --report eval_r1-t8.md --push-report
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raycasted.evals.eval_lsp_deploy import (  # noqa: E402
    EXPECTED_TILES,
    ROTATIONS,
    render_report,
)

_NUM = r'(-?\d+\.\d+)'
_TISSUE_ROW = re.compile(rf'^(\S.*?)\s{{2,}}{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}\s+{_NUM}$')
_AVERAGE = re.compile(rf'^Average\s+{_NUM}\s+{_NUM}\s+\(macro over (\d+) tissues\)')
_TOTAL = re.compile(rf'^\s+(bDQ|bSQ|bPQ|mDQ|mSQ|mPQ):\s+{_NUM}\s*$')
_F1PR = re.compile(rf'^F1:\s+{_NUM}\s+P:\s+{_NUM}\s+R:\s+{_NUM}')
_COUNTS = re.compile(r'GT instances:\s+(\d+)\s+Raw pred instances \(all non-∅\):\s+(\d+)')
_INFER = re.compile(rf'Inference:\s+{_NUM} ms/img \((\d+) images, batch (\d+)\)')


def parse_log(text: str) -> dict:
    """Parse one eval_lsp_deploy console log into report ingredients."""
    tissue_rows = []
    totals: dict[str, float] = {}
    macro = None
    f1pr = None
    counts = None
    infer = None
    for line in text.splitlines():
        row = _TISSUE_ROW.match(line.strip())
        if row and not line.strip().startswith('Average'):
            name = row.group(1).strip()
            vals = [float(v) for v in row.groups()[1:]]
            if name.lower() == 'tissue':  # header line
                continue
            tissue_rows.append((name, dict(zip(['bDQ', 'bSQ', 'bPQ', 'mPQ', 'F1', 'P', 'R'], vals))))
            continue
        avg = _AVERAGE.match(line.strip())
        if avg:
            macro = (float(avg.group(1)), float(avg.group(2)), int(avg.group(3)))
            continue
        total = _TOTAL.match(line)
        if total:
            totals[total.group(1)] = float(total.group(2))
            continue
        f1 = _F1PR.match(line.strip())
        if f1:
            f1pr = (float(f1.group(1)), float(f1.group(2)), float(f1.group(3)))
            continue
        if m := _COUNTS.search(line):
            counts = (int(m.group(1)), int(m.group(2)))
            continue
        if m := _INFER.search(line):
            infer = (float(m.group(1)), int(m.group(2)), int(m.group(3)))

    if not tissue_rows or not totals or f1pr is None:
        raise SystemExit('could not parse the log: need the per-tissue table, whole-fold totals and the F1 line')

    # The per-tissue rows in the report carry (bDQ, bSQ, bPQ, mPQ) plus (F1, P, R).
    rows = [
        (name, {k: s[k] for k in ('bDQ', 'bSQ', 'bPQ', 'mPQ')}, (s['F1'], s['P'], s['R']))
        for name, s in tissue_rows
    ]
    return {'rows': rows, 'totals': totals, 'f1pr': f1pr, 'macro': macro, 'counts': counts, 'infer': infer}


def main() -> None:
    """Build the markdown report for one log and optionally upload it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('log', help='Saved eval_lsp_deploy console log (txt/md)')
    ap.add_argument('--checkpoint', required=True, help='Ladder key, e.g. r1-t8')
    ap.add_argument('--rotation', help='Rotation (default: inferred from --checkpoint)')
    ap.add_argument('--fold', help='Held-out fold (default: inferred from --rotation)')
    ap.add_argument('--backend', default='TensorRT engine (fp16)', help='Backend label for the header')
    ap.add_argument('--gt', help='GT mode label (default: dense parquet if GT count matches, else tile annotations)')
    ap.add_argument('--device', help='Device/host note, e.g. "Jetson Orin Nano 8GB"')
    ap.add_argument('--packages', help='Runtime versions, e.g. "torch 2.8.0, tensorrt 10.3.0, onnxruntime 1.24.1"')
    ap.add_argument('--report', required=True, help='Output .md path (a trailing / auto-names it)')
    ap.add_argument('--push-report', action='store_true', help='Upload the report to the dataset repo')
    ap.add_argument('--results-repo', help='HF dataset repo for reports (default: --graph-repo)')
    ap.add_argument('--graph-repo', default='danishritonga/raycasted')
    ap.add_argument('--hf-cache-dir', default=None)
    args = ap.parse_args()

    if args.push_report is False and args.results_repo is not None:
        ap.error('--results-repo only applies with --push-report')

    parsed = parse_log(Path(args.log).read_text())

    rotation = args.rotation
    if rotation is None:
        rotation = args.checkpoint.split('-')[0]
    if rotation not in ROTATIONS:
        raise SystemExit(f'unknown rotation {rotation!r}; pass --rotation (known: {", ".join(ROTATIONS)})')
    fold = args.fold or ROTATIONS[rotation]
    if fold not in EXPECTED_TILES:
        raise SystemExit(f'unknown fold {fold!r}; expected one of {", ".join(sorted(EXPECTED_TILES))}')

    gt = args.gt
    if gt is None:
        gt_instances = parsed['counts'][0] if parsed['counts'] else None
        if gt_instances is not None and parsed['infer'] and parsed['infer'][1] == EXPECTED_TILES[fold]:
            gt = f'dense parquet ({fold}-00000-of-00001.parquet)'
        else:
            gt = 'tile annotations (NOT eval_lsp comparable)'

    context = {
        'date': str(date.today()),
        'checkpoint': args.checkpoint,
        'rotation': f'{rotation} (held-out {fold})',
        'held-out fold': fold,
        'images evaluated': str(parsed['infer'][1]) if parsed['infer'] else 'n/a',
        'GT mode': gt,
        'backend': args.backend,
    }
    if parsed['infer']:
        context['batch / ms per image'] = f'{parsed["infer"][2]} / {parsed["infer"][0]:.1f}'
    if parsed['counts']:
        context['GT instances'] = str(parsed['counts'][0])
        context['raw predictions'] = str(parsed['counts'][1])
    context['source'] = f'converted from {Path(args.log).name}'
    if args.device:
        context['device'] = args.device
    if args.packages:
        context['runtime'] = args.packages

    md = render_report(context, parsed['rows'], parsed['totals'], parsed['f1pr'], parsed['macro'])

    from raycasted.evals.eval_lsp_deploy import resolve_report_path

    out = resolve_report_path(args.report, args.checkpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md)
    print(f'Report: {out}')

    if args.push_report:
        from huggingface_hub import HfApi

        repo = args.results_repo or args.graph_repo
        api = HfApi()
        api.upload_file(
            path_or_fileobj=str(out),
            path_in_repo=f'results/{out.name}',
            repo_id=repo,
            repo_type='dataset',
        )
        print(f'Uploaded: https://huggingface.co/datasets/{repo}/blob/main/results/{out.name}')


if __name__ == '__main__':
    main()
