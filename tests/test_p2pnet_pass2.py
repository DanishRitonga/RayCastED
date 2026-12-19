"""Focused tests for the pass-2 point-prompted polygon head."""

import torch

from raycasted.model.p2pnet_model import build_p2pnet
from raycasted.model.polygon_head import sample_patches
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
