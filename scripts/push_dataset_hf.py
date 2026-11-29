"""Push the transformed PanNuke tiles (optionally the raw parquets) to HuggingFace.

Uploads the ETL-facing artifacts so another machine (e.g. the Jetson Orin Nano)
can evaluate without re-running the pipeline:

    fold1/ fold2/ fold3/<tile>.npz   (output/v2/transformed/{train,val,test}, 7,901 tiles, ~1.3 GB)
    data/fold{1,2,3}-00000-of-00001.parquet  (only with --with-parquet)
    onnx/<key>.onnx + <key>.meta.json         (only with --graphs-dir)

The local split directories are named by their r1 role (``train`` = fold1,
``val`` = fold2, ``test`` = fold3) but are uploaded as ``fold<N>`` so the repo
folder is the GT fold, independent of the cross-validation rotation.

Run on the training machine once:

    uv run python scripts/push_dataset_hf.py            # defaults to danishritonga/raycasted
    HF_REPO_ID=<user>/<repo> uv run python scripts/push_dataset_hf.py

Then evaluate remotely with ``eval_lsp_deploy --checkpoint <key>`` (the fold
for that rotation is downloaded) or ``--fold fold3`` for a bare graph.

The HF token is picked up from `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` or an
existing `huggingface-cli login` cache.
"""

import argparse
import os
from pathlib import Path

#: Local transformed split dir -> HF folder (the r1 rotation produced the dirs).
SPLIT_TO_FOLD = {'train': 'fold1', 'val': 'fold2', 'test': 'fold3'}


def main():
    """Upload the transformed splits (and optionally parquets) to a HF dataset repo."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--repo',
        default=os.environ.get('HF_REPO_ID') or 'danishritonga/raycasted',
        help='HF dataset repo id, e.g. <user>/<repo> '
        '(default: HF_REPO_ID, else danishritonga/raycasted)',
    )
    ap.add_argument(
        '--transformed-dir',
        default='output/v2/transformed',
        help='Root holding the transformed split directories (default: output/v2/transformed)',
    )
    ap.add_argument(
        '--splits',
        default=None,
        help='Comma-separated local split dirs to upload; they land as fold1/fold2/fold3 '
        '(default: all tiles when no other artifact is requested, else none; '
        'pass train,val,test to force the tiles too)',
    )
    ap.add_argument(
        '--with-parquet',
        action='store_true',
        help='Also upload the raw fold parquets to data/ (needed for local ETL generation)',
    )
    ap.add_argument(
        '--parquet-dir',
        default='raycasted/data/dataset/PanNuke/data',
        help='Directory holding fold*-00000-of-00001.parquet (used with --with-parquet)',
    )
    ap.add_argument('--private', action='store_true', help='Create the repo as private')
    ap.add_argument(
        '--graphs-dir',
        default=None,
        help='Also upload exported deploy graphs (<key>.onnx + <key>.meta.json) to onnx/',
    )
    ap.add_argument(
        '--results-dir',
        default=None,
        help='Also upload evaluation reports (*.md) to results/',
    )
    args = ap.parse_args()
    if not args.repo:
        ap.error('--repo or HF_REPO_ID is required')
    if args.splits is None:
        # Uploading just reports/graphs must not walk the 7,901 tiles as a no-op.
        args.splits = '' if (args.graphs_dir or args.results_dir or args.with_parquet) else 'train,val,test'

    from huggingface_hub import HfApi, create_repo

    api = HfApi()
    create_repo(args.repo, repo_type='dataset', private=args.private, exist_ok=True)

    root = Path(args.transformed_dir)
    splits = [s.strip() for s in args.splits.split(',') if s.strip()]
    if not splits and not args.graphs_dir and not args.with_parquet and not args.results_dir:
        ap.error('--splits is empty and nothing else was requested')

    for split in splits:
        split_dir = root / split
        n_tiles = len(list(split_dir.glob('*.npz')))
        if n_tiles == 0:
            raise SystemExit(f'no .npz tiles in {split_dir}')
        fold = SPLIT_TO_FOLD.get(split, split)
        print(f'Uploading {n_tiles} tiles {split_dir} -> {args.repo}:{fold}/ ...', flush=True)
        api.upload_folder(
            repo_id=args.repo,
            repo_type='dataset',
            folder_path=str(split_dir),
            path_in_repo=fold,
            commit_message=f'Add {n_tiles} transformed tiles for {fold}',
        )

    if args.with_parquet:
        for parquet in sorted(Path(args.parquet_dir).glob('fold*-00000-of-00001.parquet')):
            print(f'Uploading {parquet} -> {args.repo}:data/{parquet.name} ...', flush=True)
            api.upload_file(
                repo_id=args.repo,
                repo_type='dataset',
                path_or_fileobj=str(parquet),
                path_in_repo=f'data/{parquet.name}',
                commit_message=f'Add dense GT parquet {parquet.name}',
            )

    if args.graphs_dir:
        graphs = sorted(Path(args.graphs_dir).glob('*.onnx'))
        if not graphs:
            raise SystemExit(f'no .onnx graphs in {args.graphs_dir}')
        print(f'Uploading {len(graphs)} deploy graphs {args.graphs_dir} -> {args.repo}:onnx/ ...', flush=True)
        api.upload_folder(
            repo_id=args.repo,
            repo_type='dataset',
            folder_path=str(args.graphs_dir),
            path_in_repo='onnx',
            allow_patterns=['*.onnx', '*.meta.json'],
            commit_message=f'Add {len(graphs)} ONNX deploy graphs',
        )

    if args.results_dir:
        reports = sorted(Path(args.results_dir).glob('*.md'))
        if not reports:
            raise SystemExit(f'no *.md reports in {args.results_dir}')
        print(f'Uploading {len(reports)} reports {args.results_dir} -> {args.repo}:results/ ...', flush=True)
        api.upload_folder(
            repo_id=args.repo,
            repo_type='dataset',
            folder_path=str(args.results_dir),
            path_in_repo='results',
            allow_patterns=['*.md'],
            commit_message=f'Add {len(reports)} evaluation reports',
        )

    print(f'Done. Evaluate with: eval_lsp_deploy --checkpoint <key> --graph-repo {args.repo} ...')


if __name__ == '__main__':
    main()
