"""Compatibility facade for the standalone training stack.

The implementation lives in ``raycasted.training.trainer``. Existing callers
and scripts can continue importing ``RayCastTrainer`` from this module.
"""

from raycasted.training.trainer import (
    EarlyStopping,
    ModelEMA,
    RayCastTrainer,
    _raycast_collate_fn,
    train,
)

__all__ = ['EarlyStopping', 'ModelEMA', 'RayCastTrainer', '_raycast_collate_fn', 'train']
