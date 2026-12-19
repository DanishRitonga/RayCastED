"""Focused tests for the P2PNet point model, loss and point metrics."""

from types import SimpleNamespace

import pytest
import torch

from raycasted.model.p2pnet_model import (
    P2PNetModel,
    build_p2pnet,
    hungarian_point_match,
    one_to_many_assign,
)
from raycasted.training.point_validator import PointValidator


def test_hungarian_point_match_identity():
    """Two well-separated, class-correct predictions match their GT points."""
    logits = torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    coords = torch.tensor([[0.0, 0.0], [100.0, 0.0]])
    gt_points = torch.tensor([[0.0, 0.0], [100.0, 0.0]])
    gt_classes = torch.tensor([0, 1])

    rows, cols = hungarian_point_match(logits, coords, gt_points, gt_classes)

    assert rows.tolist() == [0, 1]
    assert cols.tolist() == [0, 1]


def test_hungarian_point_match_prefers_class():
    """A class-correct prediction wins over a nearer wrong-class prediction."""
    # GT class 0 at (0, 0). The near point has p0 ~ 0.58, the far point p0 ~ 0.99.
    # point_cost 0.1 at 2 px is 0.2, so the far point has the lower cost.
    logits = torch.tensor([[1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    coords = torch.tensor([[0.0, 0.0], [2.0, 0.0]])
    gt_points = torch.tensor([[0.0, 0.0]])
    gt_classes = torch.tensor([0])

    rows, cols = hungarian_point_match(logits, coords, gt_points, gt_classes, point_cost=0.1)

    assert rows.tolist() == [1]
    assert cols.tolist() == [0]


def test_hungarian_point_match_empty_gt():
    """No GT gives an empty assignment."""
    rows, cols = hungarian_point_match(
        torch.zeros(2, 3), torch.zeros(2, 2),
        torch.empty(0, 2), torch.empty(0, dtype=torch.long),
    )
    assert rows.numel() == 0
    assert cols.numel() == 0


def _tiny_model():
    """Small P2PNet on a 64 px input, no pretrained download."""
    return P2PNetModel(
        nc=2,
        backbone='convnext_small',
        in_channels=(96, 192, 384, 768),
        pretrained=False,
        imgsz=64,
    ).eval()


def test_class_loss_is_batch_mean():
    """Duplicating the batch must not double the class term."""
    torch.manual_seed(0)
    model = _tiny_model()
    image = torch.randn(1, 3, 64, 64)

    base = {
        'img': image,
        'batch_idx': torch.tensor([0.0, 0.0]),
        'cls': torch.tensor([0, 1]),
        'bboxes': torch.tensor([[0.5, 0.5], [0.2, 0.3]]),
    }
    duplicated = {
        'img': torch.cat([image, image]),
        'batch_idx': torch.tensor([0.0, 0.0, 1.0, 1.0]),
        'cls': torch.tensor([0, 1, 0, 1]),
        'bboxes': torch.tensor([[0.5, 0.5], [0.2, 0.3], [0.5, 0.5], [0.2, 0.3]]),
    }

    with torch.no_grad():
        _, items_one = model.loss(base)
        _, items_two = model.loss(duplicated)

    torch.testing.assert_close(items_one[0], items_two[0], atol=1e-5, rtol=0)
    torch.testing.assert_close(items_one[1], items_two[1], atol=1e-5, rtol=0)


class _StubPointModel(torch.nn.Module):
    """Return fixed points and logits, ignoring the image."""

    def __init__(self, coords, logits):
        super().__init__()
        self.nc = 2
        self.coords = coords
        self.logits = logits

    def forward(self, images):
        return {
            'pred_coords': self.coords.unsqueeze(0),
            'pred_logits': self.logits.unsqueeze(0),
        }


def _single_gt_batch():
    return {
        'img': torch.zeros(1, 3, 8, 8),
        'batch_idx': torch.tensor([0.0]),
        'cls': torch.tensor([0]),
        'bboxes': torch.tensor([[10.0 / 256.0, 10.0 / 256.0]]),
    }


def _validate(model):
    loader = [_single_gt_batch()]
    fake = SimpleNamespace(
        ema=None,
        model=model,
        device=torch.device('cpu'),
        args=SimpleNamespace(imgsz=256),
        val_loader=loader,
    )
    return PointValidator(loader, args=fake.args)(trainer=fake)


def test_point_validator_single_match():
    """One correct point gives perfect binary F1; the empty class halves the mean."""
    model = _StubPointModel(torch.tensor([[10.0, 10.0]]), torch.tensor([[5.0, 0.0, 0.0]]))
    metrics = _validate(model)

    assert metrics['metrics/detF1'] == pytest.approx(1.0)
    # Class 1 has no GT and no prediction, so the two-class mean is 0.5.
    assert metrics['metrics/clsF1'] == pytest.approx(0.5)
    assert metrics['metrics/duplicate'] == pytest.approx(0.0)


def test_point_validator_duplicate_and_nms():
    """NMS removes the duplicate; argmax keeps it and counts it."""
    model = _StubPointModel(
        torch.tensor([[10.0, 10.0], [10.0, 10.0]]),
        torch.tensor([[5.0, 0.0, 0.0], [0.0, 5.0, 0.0]]),
    )
    metrics = _validate(model)

    assert metrics['metrics/detF1'] == pytest.approx(2.0 / 3.0)
    assert metrics['metrics/clsF1'] == pytest.approx(0.5)
    assert metrics['metrics/duplicate'] == pytest.approx(1.0)
    assert metrics['metrics/detF1_nms'] == pytest.approx(1.0)
    assert metrics['metrics/duplicate_nms'] == pytest.approx(0.0)


def test_build_p2pnet_normalization_and_forward():
    """Config normalization reaches the buffers. TinyNeXt runs a forward."""
    model = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
            'p2pnet_mean': [0.5, 0.5, 0.5],
            'p2pnet_std': [0.01, 0.01, 0.01],
        },
        nc=2,
        imgsz=64,
    )
    torch.testing.assert_close(model.mean.flatten(), torch.tensor([0.5, 0.5, 0.5]))
    torch.testing.assert_close(model.std.flatten(), torch.tensor([0.01, 0.01, 0.01]))
    out = model.eval()(torch.randn(1, 3, 64, 64))
    assert out['pred_coords'].shape == (1, 64, 2)
    assert out['pred_logits'].shape == (1, 64, 3)


def test_one_to_many_assign():
    """Each GT claims its topk nearest anchors."""
    anchors = torch.tensor([[0., 0.], [10., 0.], [0., 10.], [10., 10.]])
    gt_points = torch.tensor([[1., 1.], [9., 9.]])
    gt_classes = torch.tensor([0, 1])
    target, valid, owner = one_to_many_assign(anchors, gt_points, gt_classes, topk=1, nc=3)
    assert target.tolist() == [0, 3, 3, 1]
    assert owner[valid].tolist() == [0, 1]


def test_one_to_many_conflict_keeps_nearest_gt():
    """The nearest GT wins an anchor conflict."""
    anchors = torch.zeros(1, 2)
    gt_points = torch.tensor([[1., 1.], [2., 2.]])
    gt_classes = torch.tensor([0, 1])
    target, valid, _ = one_to_many_assign(anchors, gt_points, gt_classes, topk=1, nc=3)
    assert target.tolist() == [0]
    assert valid.tolist() == [True]


def test_aux_one_to_many_loss():
    """Aux heads add two loss terms and leave forward outputs unchanged."""
    model = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
            'p2pnet_aux_one_to_many': True,
            'p2pnet_aux_topk': 4,
            'p2pnet_aux_weight': 0.5,
        },
        nc=2,
        imgsz=64,
    )
    assert model.aux_cls_head is not None
    batch = {
        'img': torch.randn(1, 3, 64, 64),
        'batch_idx': torch.tensor([0., 0.]),
        'cls': torch.tensor([0., 1.]),
        'bboxes': torch.tensor([[0.5, 0.5], [0.2, 0.3]]),
    }
    model.eval()
    out = model(batch['img'])
    assert 'aux_logits' not in out
    loss, items = model.loss(batch)
    assert items.shape == (4,)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.aux_cls_head[0].weight.grad is not None

    plain = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
        },
        nc=2,
        imgsz=64,
    )
    assert plain.aux_cls_head is None
    plain.eval()
    _, plain_items = plain.loss(batch)
    assert plain_items.shape == (2,)


def test_progloss_schedule_and_aux_norm():
    """ProgLoss shifts weight from o2m to o2o and normalises aux CE."""
    model = build_p2pnet(
        {
            'p2pnet_backbone': 'tinynext_s',
            'p2pnet_in_channels': [32, 64, 96, 192],
            'p2pnet_pretrained': False,
            'p2pnet_aux_one_to_many': True,
            'p2pnet_aux_topk': 4,
            'p2pnet_aux_weight': 1.0,
            'p2pnet_progloss': True,
            'p2pnet_progloss_o2o': [0.2, 0.9],
            'p2pnet_progloss_o2m': [0.8, 0.1],
        },
        nc=2,
        imgsz=64,
    )
    assert model.progloss is True
    batch = {
        'img': torch.randn(1, 3, 64, 64),
        'batch_idx': torch.tensor([0., 0.]),
        'cls': torch.tensor([0., 1.]),
        'bboxes': torch.tensor([[0.5, 0.5], [0.2, 0.3]]),
    }
    model.eval()
    model.progloss = False
    _, raw = model.loss(batch)
    model.progloss = True
    model.set_progress(0, 200)
    _, early = model.loss(batch)
    model.set_progress(199, 200)
    _, late = model.loss(batch)
    torch.testing.assert_close(early[0], 0.2 * raw[0])
    torch.testing.assert_close(early[1], 0.2 * raw[1])
    torch.testing.assert_close(early[2], 0.8 * raw[2] / 4)
    torch.testing.assert_close(early[3], 0.8 * raw[3])
    torch.testing.assert_close(late[0], 0.9 * raw[0])
    torch.testing.assert_close(late[2], 0.1 * raw[2] / 4)
    torch.testing.assert_close(late[3], 0.1 * raw[3])


def test_progloss_requires_aux_head():
    """ProgLoss cannot run without the auxiliary one-to-many head."""
    with pytest.raises(ValueError):
        P2PNetModel(
            nc=2,
            backbone='tinynext_s',
            in_channels=(32, 64, 96, 192),
            pretrained=False,
            imgsz=64,
            aux_one_to_many=False,
            progloss=True,
        )
