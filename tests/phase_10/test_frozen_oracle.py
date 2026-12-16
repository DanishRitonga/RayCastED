"""Phase 10 tests — frozen-oracle model structure and thaw behavior."""

import torch

from raycasted.model.nulite_detr_model import NuLiteRayCastDETRModel


def _build(**overrides):
    """Build a tiny frozen-oracle model for structural assertions."""
    kwargs = {
        'nc': 5,
        'n_rays': 64,
        'variant': 'fastvit_t12',
        'ndl': 2,
        'hd': 32,
        'd_ffn': 64,
        'grid_size': 0.05,
        'shared_layer_groups': 0,
        'seed_level': True,
        'seed_level_stride': 4,
        'recast': False,
        'verbose': False,
    }
    kwargs.update(overrides)
    return NuLiteRayCastDETRModel(**kwargs)


def test_frozen_backbone_has_oracle_and_no_detection_encoder():
    """The model owns the oracle and has no duplicate detection encoder."""
    model = _build()

    assert model.encoder_decoder is None
    assert model.seg_encoder is not None
    assert model.frozen_oracle is True
    assert model.lambda_seg == 0.0
    assert model.model[0] is model.seg_encoder
    assert model.model[-1] is model.detr


def test_frozen_oracle_stays_frozen_and_in_eval_mode():
    """Every oracle parameter is frozen and no BN statistic can drift."""
    model = _build()

    assert not any(p.requires_grad for p in model.seg_encoder.parameters())
    model.train()
    assert not any(p.requires_grad for p in model.seg_encoder.parameters())
    bn = [m for m in model.seg_encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    assert bn and not any(m.training for m in bn)


def test_frozen_detr_head_is_trainable():
    """The DETR head must keep training; only the oracle is frozen."""
    model = _build()
    model.train()

    assert sum(1 for p in model.detr.parameters() if p.requires_grad) > 0


def test_frozen_seed_map_shape_and_level():
    """The oracle emits a full-resolution binary foreground-difference map."""
    model = _build()
    model.eval()
    with torch.no_grad():
        model.predict(torch.rand(1, 3, 256, 256))

    seed = model._last_seed
    assert seed.shape == (1, 1, 256, 256)
    assert torch.isfinite(seed).all()
    assert model.detr.seed_level is True


def test_unfreeze_all_keeps_oracle_frozen():
    """``unfreeze_all`` restores training but never thaws the oracle."""
    model = _build()
    model.train()
    model.unfreeze_all()

    assert any(p.requires_grad for p in model.detr.parameters())
    assert not any(p.requires_grad for p in model.seg_encoder.parameters())


def test_freeze_oracle_clears_thaw_state():
    """``freeze_oracle`` restores the full freeze."""
    model = _build()
    model.thaw_oracle_encoder()
    model.freeze_oracle()

    assert model.oracle_encoder_thawed is False
    assert model.oracle_full_thaw is False
    assert not any(p.requires_grad for p in model.seg_encoder.parameters())


def test_thaw_oracle_encoder_exposes_unet_but_not_np_head():
    """Thawing frees the U-Net while ``np_head`` remains frozen."""
    model = _build()
    model.train()
    model.thaw_oracle_encoder()

    assert model.oracle_encoder_thawed is True
    assert all(p.requires_grad for p in model.seg_encoder.encoder_decoder.encoder.parameters())
    assert all(
        p.requires_grad
        for name, p in model.seg_encoder.encoder_decoder.named_parameters()
        if not name.startswith('encoder.')
    )
    assert all(p.requires_grad for p in model.seg_encoder.decoder0.parameters())
    assert not any(p.requires_grad for p in model.seg_encoder.np_head.parameters())


def test_thaw_survives_train_mode_transitions():
    """A later train()/eval() cycle must not silently re-freeze the encoder."""
    model = _build()
    model.thaw_oracle_encoder()
    model.train()
    assert not model.seg_encoder.np_head.training
    assert any(p.requires_grad for p in model.seg_encoder.encoder_decoder.encoder.parameters())
    model.eval()
    assert not model.seg_encoder.np_head.training
    assert any(p.requires_grad for p in model.seg_encoder.encoder_decoder.parameters())


def test_map_is_unchanged_after_thawing():
    """At step 0 the seed map is still the oracle's map."""
    model = _build()
    model.eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        model.predict(x)
        before = model._last_seed.clone()
        model.thaw_oracle_encoder()
        model.predict(x)
        after = model._last_seed.clone()
    assert torch.allclose(before, after)


def test_fusion_adapters_build_and_tap_fusion():
    """Predict consumes fuse3/fuse4/fuse5 through the fusion adapters."""
    model = _build()
    assert model.fusion_adapters is not None
    assert len(model.fusion_adapters) == 3
    model.eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        y, _ = model.predict(x)
    assert y.shape == (1, 400, 68)
    assert bool(torch.isfinite(y).all())


def test_fusion_adapter_output_strides_and_channels():
    """Adapted features land at the native strides 4/8/16 with native channels."""
    model = _build()
    model.eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        d = model.seg_encoder.encoder_decoder((x - 0.5) / 0.5, collect_fusion=True)
        a3 = model.fusion_adapters[0](d['fuse3'])
        a4 = model.fusion_adapters[1](d['fuse4'])
        a5 = model.fusion_adapters[2](d['fuse5'])
    assert a3.shape == (1, 64, 64, 64)
    assert a4.shape == (1, 128, 32, 32)
    assert a5.shape == (1, 256, 16, 16)


def test_fusion_adapters_trainable_oracle_frozen():
    """Adapters are trainable; the oracle stays frozen and in eval mode."""
    model = _build()
    model.train()
    assert all(p.requires_grad for p in model.fusion_adapters.parameters())
    assert not any(p.requires_grad for p in model.seg_encoder.parameters())
    assert not model.seg_encoder.training


def test_shared_layer_groups_round_robin():
    """2 groups over 6 steps: L4-6 share weights with L1-3; heads stay distinct."""
    from raycasted.model.blocks.nulite_detr import NuLiteDETRDecoder

    dec = NuLiteDETRDecoder(
        nc=5,
        hd=32,
        nq=100,
        ndl=6,
        ndp=4,
        n_rays=64,
        grid_size=0.1,
        shared_layer_groups=2,
    )
    ids = [id(layer) for layer in dec.decoder.layers]
    assert len(set(ids)) == 2
    assert ids[0] == ids[2] == ids[4]
    assert ids[1] == ids[3] == ids[5]
    assert ids[0] != ids[1]
    assert len({id(h) for h in dec.dec_bbox_head}) == 6
