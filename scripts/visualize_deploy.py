#!/usr/bin/env python3
r"""Render input / ground-truth / prediction images for deployed graphs.

For each requested checkpoint (default: the r1 pair, ``r1-t8`` and
``r1-t12``) this selects a fixed, evenly spaced sample of the rotation's
held-out fold and writes three separate PNGs per tile into its own folder::

    <out-dir>/<checkpoint>/<tile>/
        input.png   the model input tile (stain-normalised, 256x256)
        gt.png      the same tile with the GT raycast polygons overlaid
        pred.png    the same tile with the model's raw argmax polygons

Tiles, graphs and (optionally) the upload target all come from HuggingFace,
so the script runs unchanged on x86 or on the Jetson.

USAGE
  # render 100 tiles for both r1 models into ./output/visuals
  python scripts/visualize_deploy.py

  # TensorRT forward pass instead of onnxruntime (Jetson)
  python scripts/visualize_deploy.py --trt --build-engine

  # publish the rendered folders to <repo>:visuals/<checkpoint>/
  python scripts/visualize_deploy.py --push
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from raycasted.data.etl.loader.raycast_dataset import RayCastTileDataset  # noqa: E402
from raycasted.evals.eval_lsp import collate_fn  # noqa: E402
from raycasted.evals.eval_lsp_deploy import (  # noqa: E402
    ROTATIONS,
    TrtRunner,
    decode_deploy_outputs,
    fetch_hf_graph,
    fetch_hf_testdata,
    find_trt_engine,
    make_ort_session,
    make_trt_engine,
)

CLASS_NAMES = ['Neoplastic', 'Inflammatory', 'Connective', 'Necrosis', 'Epithelial']
CLASS_COLORS = [
    (60, 220, 60),
    (60, 140, 255),
    (255, 70, 70),
    (255, 220, 60),
    (230, 80, 230),
]


def ray_points(row: np.ndarray) -> list:
    """Turn a ``[cx, cy, d_0..d_{n-1}]`` row into a closed polygon point list."""
    cx, cy = float(row[0]), float(row[1])
    rays = np.asarray(row[2:], dtype=np.float64)
    angles = 2.0 * np.pi * np.arange(len(rays)) / len(rays)
    return [(cx + float(r) * float(np.cos(a)), cy + float(r) * float(np.sin(a))) for r, a in zip(rays, angles)]


def render(base: Image.Image, rows: np.ndarray, labels: np.ndarray) -> Image.Image:
    """Overlay filled + outlined polygons for ``rows`` / ``labels`` on ``base``."""
    layer = Image.new('RGBA', base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    for row, label in zip(rows, labels):
        color = CLASS_COLORS[int(label) % len(CLASS_COLORS)]
        pts = ray_points(row)
        draw.polygon(pts, fill=(*color, 80), outline=(*color, 255))
    return Image.alpha_composite(base.convert('RGBA'), layer).convert('RGB')


def _select_indices(n_total: int, n_want: int) -> np.ndarray:
    """Deterministic evenly spaced sample (sorted, no duplicates)."""
    n_want = min(n_want, n_total)
    return np.unique(np.linspace(0, n_total - 1, n_want).round().astype(int))


def _infer_factory(onnx_path: Path, use_trt: bool, build_engine: bool, batch: int, imgsz: int):
    if use_trt:
        engine = find_trt_engine(onnx_path)
        if engine is None:
            if not build_engine:
                raise SystemExit(f'no engine next to {onnx_path}; add --build-engine or pass --trt off')
            engine = make_trt_engine(str(onnx_path), batch, imgsz)
        runner = TrtRunner(str(engine))

        def infer(blob):
            return runner.run(blob)

        return infer, f'TensorRT ({engine.name})'

    session, providers = make_ort_session(str(onnx_path), use_cuda=True)

    def infer(blob):
        polys, logits = session.run(None, {'images': blob})
        return {'dec_polygons': polys, 'dec_logits': logits}

    return infer, f'ONNX Runtime ({providers[0]})'


def main():
    """Render input/gt/pred image sets for the requested checkpoints."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', default='r1-t8,r1-t12', help='comma list or "all" (default: r1-t8,r1-t12)')
    ap.add_argument('--images', type=int, default=100, help='number of tiles to render per checkpoint (default: 100)')
    ap.add_argument(
        '--fold', choices=['fold1', 'fold2', 'fold3'], help='override the fold (default: from the r1 rotation)'
    )
    ap.add_argument('--hf-dataset', default='danishritonga/raycasted', help='dataset repo with fold<N>/ tiles')
    ap.add_argument('--graphs-dir', default=str(Path.home() / '.cache' / 'raycasted-deploy'))
    ap.add_argument('--hf-cache-dir', default=None, help='custom HF cache dir for the tile download')
    ap.add_argument('--out-dir', default='output/visuals', help='output root (default: output/visuals)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--trt', action='store_true', help='run the TensorRT engine instead of onnxruntime')
    ap.add_argument('--build-engine', action='store_true', help='build the engine if it is not cached yet')
    ap.add_argument('--push', action='store_true', help='upload the rendered folders to the dataset repo')
    ap.add_argument('--repo', default=None, help='dataset repo for --push (default: --hf-dataset)')
    args = ap.parse_args()

    keys = (
        sorted({f'r{r}-t{s}' for r in (1, 2, 3) for s in (8, 12)})
        if args.checkpoints.strip() == 'all'
        else [k.strip() for k in args.checkpoints.split(',') if k.strip()]
    )
    out_root = Path(args.out_dir)
    repo = args.repo or args.hf_dataset

    from raycasted.data.etl.utils import constants as _const

    _const.configure_rays(64)

    tiles_by_fold: dict[str, tuple[Path, list]] = {}
    for key in keys:
        rotation = key.split('-')[0]
        if rotation not in ROTATIONS:
            raise SystemExit(f'unknown checkpoint {key!r}; expected keys like r1-t8')
        fold = args.fold or ROTATIONS[rotation]

        if fold not in tiles_by_fold:
            fold_dir, _ = fetch_hf_testdata(args.hf_dataset, args.hf_cache_dir, fold=fold)
            tiles_by_fold[fold] = (fold_dir, sorted(fold_dir.glob('*.npz')))
        fold_dir, tile_paths = tiles_by_fold[fold]

        onnx_path, meta_path = fetch_hf_graph(repo, key, Path(args.graphs_dir))
        with open(meta_path) as f:
            crop = int(json.load(f).get('crop_size', 256))

        idx = _select_indices(len(tile_paths), args.images)
        infer, backend = _infer_factory(onnx_path, args.trt, args.build_engine, args.batch, crop)
        print(f'=== {key} · {backend} · fold {fold} · {len(idx)} tiles ===', file=sys.stderr, flush=True)

        ds = RayCastTileDataset(str(fold_dir), crop_size=crop, augment=False)
        dl = torch.utils.data.DataLoader(
            Subset(ds, idx.tolist()),
            batch_size=args.batch,
            shuffle=False,
            num_workers=args.workers,
            collate_fn=collate_fn,
        )

        imported = 0
        for batch in dl:
            images = batch['img']
            outputs = infer(images.numpy())
            decoded = decode_deploy_outputs(outputs['dec_polygons'], outputs['dec_logits'], crop)
            for res in decoded:
                path = tile_paths[int(idx[imported])]
                imported += 1
                stem = path.stem
                tile_dir = out_root / key / stem
                tile_dir.mkdir(parents=True, exist_ok=True)

                with np.load(path) as data:
                    image = np.asarray(data['image'], dtype=np.uint8)
                    anns = np.asarray(data['annotations'], dtype=np.float64)
                base = Image.fromarray(image).convert('RGB')
                base.save(tile_dir / 'input.png')

                anns = anns[anns[:, 0] != 255] if anns.size else anns
                gt_rows = anns[:, 1:] if len(anns) else np.zeros((0, 66))
                gt_labels = anns[:, 0].astype(int) if len(anns) else np.zeros((0,), dtype=int)
                render(base, gt_rows, gt_labels).save(tile_dir / 'gt.png')

                pred_rows = np.asarray(res['polys'], dtype=np.float64).reshape(-1, 66)
                pred_labels = np.asarray(res['labels'], dtype=int)
                render(base, pred_rows, pred_labels).save(tile_dir / 'pred.png')
            if imported % 20 == 0 or imported == len(idx):
                print(f'  {imported}/{len(idx)} rendered', file=sys.stderr, flush=True)

        if args.push:
            from huggingface_hub import HfApi

            HfApi().upload_folder(
                repo_id=repo,
                repo_type='dataset',
                folder_path=str(out_root / key),
                path_in_repo=f'visuals/{key}',
                allow_patterns=['*.png'],
                commit_message=f'visuals: {key} (input/gt/pred sets)',
            )
            print(f'  pushed {out_root / key} -> {repo}:visuals/{key}', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
