"""Checkpoint loading with lazy compatibility for legacy Ultralytics pickles."""

from __future__ import annotations

import sys
import types
from contextlib import contextmanager

import torch

from raycasted.model.blocks._vendor.decoder import RTDETRDecoder
from raycasted.model.blocks._vendor.transformer import (
    MLP,
    DeformableTransformerDecoder,
    DeformableTransformerDecoderLayer,
    MSDeformAttn,
)
from raycasted.training.musgd import MuSGD, muon_update, zeropower_via_newtonschulz5


def _compat_classes():
    return {
        'ultralytics.nn.modules.transformer': {
            'MLP': MLP,
            'MSDeformAttn': MSDeformAttn,
            'DeformableTransformerDecoderLayer': DeformableTransformerDecoderLayer,
            'DeformableTransformerDecoder': DeformableTransformerDecoder,
        },
        'ultralytics.nn.modules.head': {'RTDETRDecoder': RTDETRDecoder},
        'ultralytics.optim': {'MuSGD': MuSGD},
        'ultralytics.optim.muon': {
            'MuSGD': MuSGD,
            'muon_update': muon_update,
            'zeropower_via_newtonschulz5': zeropower_via_newtonschulz5,
        },
    }


@contextmanager
def _ultralytics_compat_modules():
    """Temporarily expose vendored classes under old Ultralytics pickle paths."""
    own_names = {'ultralytics'}
    saved = {name: sys.modules.get(name) for name in own_names}
    created = []
    try:
        # Build the package hierarchy.
        pkg = types.ModuleType('ultralytics')
        pkg.__path__ = []
        sys.modules['ultralytics'] = pkg
        created.append('ultralytics')
        parts = [('nn', None), ('nn.modules', None), ('nn.modules.transformer', None),
                 ('nn.modules.head', None), ('optim', None), ('optim.muon', None)]
        for rel, _ in parts:
            full = 'ultralytics.' + rel
            mod = types.ModuleType(full)
            mod.__path__ = []
            sys.modules[full] = mod
            created.append(full)
            parent_name, _, leaf = full.rpartition('.')
            if parent_name in sys.modules:
                setattr(sys.modules[parent_name], leaf, mod)
        for mod_name, attrs in _compat_classes().items():
            mod = sys.modules[mod_name]
            for name, value in attrs.items():
                setattr(mod, name, value)
        yield
    finally:
        for full in created:
            sys.modules.pop(full, None)
        for name, old in saved.items():
            if old is not None:
                sys.modules[name] = old


def load_checkpoint(path, map_location='cpu', **kwargs):
    """Load a checkpoint, lazily supporting legacy Ultralytics class paths.

    Normal checkpoints load directly. Old full-object checkpoints that embed
    ``ultralytics.*`` module paths try a lazy import of Ultralytics if present,
    then fall back to mapping those class paths to vendored classes.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False, **kwargs)
    except ModuleNotFoundError as exc:
        if 'ultralytics' not in str(exc):
            raise
    try:
        import ultralytics  # noqa: F401

        return torch.load(path, map_location=map_location, weights_only=False, **kwargs)
    except ModuleNotFoundError:
        with _ultralytics_compat_modules():
            return torch.load(path, map_location=map_location, weights_only=False, **kwargs)
