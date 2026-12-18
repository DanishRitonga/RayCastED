"""Evaluate a P2PNet checkpoint on a held-out tile split.

Runs the point validator on the split and prints the readout table from the v3
plan: binary P/R/F1, multiclass P/R/F1, and duplicate rate under both the
argmax-only contract and the released 12 px NMS protocol.

Usage:
  uv run python -m raycasted.evals.eval_p2pnet_test \
    --weights output/v3/p2pnet-fastvit/weights/best.pt \
    --split-dir output/v3/transformed/test --which ema
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

from raycasted.data.etl.loader.raycast_dataset import RayCastTileDataset
from raycasted.data.etl.utils import constants as _const
from raycasted.training.point_validator import PointValidator
from raycasted.training.trainer import _raycast_collate_fn


def parse_device(value: str) -> torch.device:
    """Accept cpu, cuda, or a GPU index."""
    if value in ('cpu', 'cuda'):
        return torch.device(value)
    return torch.device(f'cuda:{value}')


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--split-dir', default='output/v3/transformed/test')
    parser.add_argument('--which', choices=['ema', 'model'], default='ema')
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--imgsz', type=int, default=256)
    parser.add_argument('--n-rays', type=int, default=64)
    parser.add_argument('--limit', type=int, default=None,
                        help='Evaluate only the first N tiles (smoke test).')
    parser.add_argument('--output', default=None)
    return parser.parse_args()


def main():
    """Load the checkpoint, run the validator, and write the readout table."""
    args = parse_args()
    device = parse_device(args.device)
    _const.configure_rays(args.n_rays)

    checkpoint = torch.load(args.weights, map_location='cpu', weights_only=False)
    model = checkpoint.get(args.which)
    if model is None:
        model = checkpoint['model']
        args.which = 'model'
    model = model.float().to(device).eval()

    dataset = RayCastTileDataset(
        data_dir=args.split_dir,
        crop_size=args.imgsz,
        augment=False,
        num_classes=int(getattr(model, 'nc', 5)),
    )
    if args.limit is not None:
        dataset.tile_paths = dataset.tile_paths[:args.limit]

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=_raycast_collate_fn,
    )
    fake_trainer = SimpleNamespace(
        ema=None,
        model=model,
        device=device,
        args=SimpleNamespace(imgsz=args.imgsz),
        val_loader=loader,
    )
    metrics = PointValidator(loader, args=fake_trainer.args)(trainer=fake_trainer)

    rows = [
        ('argmax', '', False),
        ('released', '_nms', True),
    ]
    print(f'weights: {args.weights} ({args.which})')
    print(f'split:   {args.split_dir} ({len(dataset)} tiles)')
    print()
    print('| mode | binary P | binary R | binary F1 | multiclass P | multiclass R | multiclass F1 | duplicate |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|')
    summary = {}
    for name, suffix, _ in rows:
        row = {
            'binary': {
                'precision': metrics[f'metrics/detPrecision{suffix}'],
                'recall': metrics[f'metrics/detRecall{suffix}'],
                'f1': metrics[f'metrics/detF1{suffix}'],
            },
            'multiclass': {
                'precision': metrics[f'metrics/clsPrecision{suffix}'],
                'recall': metrics[f'metrics/clsRecall{suffix}'],
                'f1': metrics[f'metrics/clsF1{suffix}'],
            },
            'duplicate_rate': metrics[f'metrics/duplicate{suffix}'],
        }
        summary[name] = row
        b, m = row['binary'], row['multiclass']
        print(f"| {name} | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} | "
              f"{m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | "
              f"{row['duplicate_rate']:.3f} |")

    result = {
        'weights': str(args.weights),
        'which': args.which,
        'split_dir': str(args.split_dir),
        'num_tiles': len(dataset),
        'epoch': checkpoint.get('epoch'),
        'best_fitness': checkpoint.get('best_fitness'),
        'modes': summary,
        'metrics': metrics,
    }
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
        print(f'\nwrote {args.output}')


if __name__ == '__main__':
    main()
