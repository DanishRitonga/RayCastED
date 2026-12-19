"""Focused tests for the pass-2 point-prompted polygon head."""

from types import SimpleNamespace

import numpy as np
import torch

from raycasted.evals import eval_lsp
from raycasted.model.p2pnet_model import build_p2pnet
from raycasted.model.polygon_head import sample_patches
from raycasted.training.point_validator import PointValidator
from raycasted.training.terminal import COLUMN_SPECS, FITNESS_METRIC_KEYS
from raycasted.training.trainer import RayCastTrainer


def _pass2_model():
    return build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
            'p2pnet_pass2': True,
            'p2pnet_n_rays': 64,
            'p2pnet_poly_hidden': 64,
            'p2pnet_ray_loss_coef': 0.05,
            'p2pnet_piou_loss_coef': 0.05,
        },
        nc=2,
        imgsz=64,
    )


def _batch():
    rays = torch.full((2, 64), 0.4)
    bboxes = torch.cat([torch.tensor([[0.5, 0.5], [0.2, 0.3]]), rays], dim=1)
    return {
        'img': torch.randn(1, 3, 64, 64),
        'batch_idx': torch.tensor([0., 0.]),
        'cls': torch.tensor([0., 1.]),
        'bboxes': bboxes,
    }


def test_sample_patches_shapes():
    """Patches keep the requested window per scale."""
    feats = [torch.randn(1, 8, 32, 32), torch.randn(1, 16, 16, 16), torch.randn(1, 16, 8, 8)]
    points = torch.tensor([[20.0, 20.0], [10.0, 30.0]])
    patches = sample_patches(points, feats, strides=(2, 4, 8), windows=(8, 4, 2))
    assert [tuple(p.shape) for p in patches] == [(2, 8, 8, 8), (2, 16, 4, 4), (2, 16, 2, 2)]


def test_pass2_loss_and_inference():
    """Ray and pIoU losses flow, and inference returns 66-d polygons."""
    model = _pass2_model()
    batch = _batch()
    model.eval()
    out = model(batch['img'], return_features=True)
    assert 'p1' in out and 'roi_flat' in out and 'feats' in out
    loss, items = model.loss(batch)
    assert items.shape == (4,)
    assert torch.isfinite(loss)
    assert items[2] > 0 and items[3] > 0
    loss.backward()
    assert model.polygon_head.mlp[0].weight.grad is not None
    results = model.predict_polygons(batch['img'])
    assert len(results) == 1
    polys = results[0]['polys']
    assert polys.ndim == 2 and polys.shape[1] == 66
    labels = results[0]['labels']
    assert int(labels.min()) >= 0 and int(labels.max()) < 2


def test_pass2_only_freezes_point_stage():
    """pass2_only trains only p1_conv and polygon_head."""
    model = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
            'p2pnet_pass2': True,
            'p2pnet_pass2_only': True,
            'p2pnet_n_rays': 64,
            'p2pnet_poly_hidden': 64,
        },
        nc=2,
        imgsz=64,
    )
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    frozen = [name for name, p in model.named_parameters() if not p.requires_grad]
    assert trainable and all(
        name.startswith(('p1_conv.', 'polygon_head.')) for name in trainable
    )
    assert any(name.startswith('backbone.') for name in frozen)
    assert any(name.startswith('cls_head.') for name in frozen)
    model.eval()
    loss, _ = model.loss(_batch())
    loss.backward()
    assert model.polygon_head.mlp[0].weight.grad is not None
    assert model.p1_conv.weight.grad is not None
    assert next(model.cls_head.parameters()).grad is None
    assert next(model.backbone.parameters()).grad is None


def test_pass2_loss_names():
    """Pass 2 adds ray and pIoU loss columns."""
    trainer = RayCastTrainer.__new__(RayCastTrainer)
    trainer.training_config = {'architecture': 'p2pnet', 'p2pnet_pass2': True}
    assert trainer._make_loss_names() == ('cls_loss', 'reg_loss', 'ray_loss', 'piou_loss')


def test_pass2_warm_start_from_point_checkpoint():
    """A pass-1 checkpoint loads with only the pass-2 keys missing."""
    point_model = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
        },
        nc=2,
        imgsz=64,
    )
    pass2_model = _pass2_model()
    missing, _ = pass2_model.load_state_dict(point_model.state_dict(), strict=False)
    assert all('p1_conv' in key or 'polygon_head' in key for key in missing)


class _StubPass2Model(torch.nn.Module):
    pass2 = True
    nc = 1

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, images, return_features=False):
        batch = images.shape[0]
        coords = torch.tensor([[128.0, 128.0]]).expand(batch, -1, -1)
        logits = torch.tensor([[[2.0, 0.0]]]).expand(batch, -1, -1)
        return {'pred_coords': coords, 'pred_logits': logits}

    def predict_polygons_from_outputs(self, out):
        batch = out['pred_coords'].shape[0]
        polys = torch.cat(
            [torch.tensor([[128.0, 128.0]]), torch.full((1, 8), 28.0)], dim=1
        )
        return [
            {
                'polys': polys,
                'labels': torch.zeros(1, dtype=torch.long),
                'scores': torch.ones(1),
            }
            for _ in range(batch)
        ]


class _FakeGT:
    def __init__(self, path):
        mask = np.zeros((256, 256), dtype=bool)
        mask[100:156, 100:156] = True
        self._sample = ([mask], np.asarray([0], dtype=int), 0)

    def __len__(self):
        return 2

    def get(self, roi_id):
        return self._sample


def test_terminal_has_pq_columns():
    """The terminal exposes the mPQ column and fitness key."""
    assert COLUMN_SPECS['mPQ'][0] == 'metrics/mPQ'
    assert FITNESS_METRIC_KEYS['mPQ'] == 'metrics/mPQ'


def test_validator_reports_bpq_and_mpq(tmp_path, monkeypatch):
    """A pass-2 validation epoch returns per-image bPQ and mPQ."""
    tiles = []
    for index in range(2):
        tile = tmp_path / f'tile_roi_{index}.npz'
        tile.write_bytes(b'')
        tiles.append(tile)
    parquet = tmp_path / 'val.parquet'
    parquet.write_bytes(b'')
    monkeypatch.setattr(eval_lsp, 'ParquetGT', _FakeGT)

    class _Loader:
        def __init__(self):
            self.dataset = type('Dataset', (), {'tile_paths': tiles})()
            self._batch = {
                'img': torch.zeros(2, 3, 256, 256),
                'batch_idx': torch.tensor([0.0, 1.0]),
                'cls': torch.tensor([0.0, 0.0]),
                'bboxes': torch.zeros(2, 66),
            }

        def __len__(self):
            return 1

        def __iter__(self):
            yield self._batch

    validator = PointValidator(_Loader(), val_parquet=str(parquet))
    metrics = validator(model=_StubPass2Model())
    assert metrics['metrics/bPQ'] > 0.5
    assert metrics['metrics/mPQ'] > 0.5
    assert metrics['metrics/bPQ'] == metrics['metrics/mPQ']


def test_pq_cadence():
    """PQ validation runs on epoch 1, every N epochs, and the final epoch."""
    validator = PointValidator(pq_every=5)
    assert validator._pq_due(None) is True
    assert validator._pq_due(SimpleNamespace(epoch=0, epochs=200, end_epoch=None)) is True
    assert validator._pq_due(SimpleNamespace(epoch=1, epochs=200, end_epoch=None)) is False
    assert validator._pq_due(SimpleNamespace(epoch=4, epochs=200, end_epoch=None)) is True
    assert validator._pq_due(SimpleNamespace(epoch=5, epochs=200, end_epoch=None)) is False
    assert validator._pq_due(SimpleNamespace(epoch=199, epochs=200, end_epoch=None)) is True
    assert validator._pq_due(SimpleNamespace(epoch=9, epochs=200, end_epoch=10)) is True


def test_validator_skips_pq_between_cadence_epochs(tmp_path, monkeypatch):
    """A non-cadence epoch omits PQ keys so best.pt is not selected on them."""
    tiles = []
    for index in range(2):
        tile = tmp_path / f'tile_roi_{index}.npz'
        tile.write_bytes(b'')
        tiles.append(tile)
    parquet = tmp_path / 'val.parquet'
    parquet.write_bytes(b'')
    monkeypatch.setattr(eval_lsp, 'ParquetGT', _FakeGT)

    class _Loader:
        def __init__(self):
            self.dataset = type('Dataset', (), {'tile_paths': tiles})()
            self._batch = {
                'img': torch.zeros(2, 3, 256, 256),
                'batch_idx': torch.tensor([0.0, 1.0]),
                'cls': torch.tensor([0.0, 0.0]),
                'bboxes': torch.zeros(2, 66),
            }

        def __len__(self):
            return 1

        def __iter__(self):
            yield self._batch

    trainer = SimpleNamespace(
        ema=None,
        model=_StubPass2Model(),
        device=torch.device('cpu'),
        args=SimpleNamespace(imgsz=256),
        val_loader=None,
        epoch=1,
        epochs=200,
        end_epoch=None,
    )
    validator = PointValidator(_Loader(), val_parquet=str(parquet), pq_every=5)
    skipped = validator(trainer=trainer)
    assert 'metrics/bPQ' not in skipped and 'metrics/mPQ' not in skipped
    trainer.epoch = 4
    measured = validator(trainer=trainer)
    assert measured['metrics/bPQ'] > 0.5
    assert measured['metrics/mPQ'] > 0.5
