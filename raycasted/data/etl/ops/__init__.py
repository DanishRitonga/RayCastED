"""RayCastED — Operations Module.

Single source of truth for all polygon/raycast geometry logic.
This module is imported by:
    - raycasted/data/etl/ingestors/*.py (NumPy, offline ETL)
    - raycasted/data/etl/transform/*.py (NumPy, offline ETL)
    - raycasted/data/etl/loader/raycast_dataset.py (NumPy, online DataLoader)
    - ultralytics/utils/loss.py (PyTorch, training)
    - ultralytics/utils/tal.py (PyTorch, assignment)
    - ultralytics/models/yolo/detect/predict.py (PyTorch, inference)

PyTorch functions use LAZY IMPORTS (import torch inside function body)
so this module can be imported in ETL environments without PyTorch installed.

Every public name is resolved lazily (PEP 562) so that importing one
submodule — e.g. ``ops.augment`` from the online DataLoader — does not pull in
the rest of the package or its third-party dependencies (shapely in
``convert``).

Module Structure:
    - convert:    Polygon ↔ raycast conversion
    - filter:     Annotation filtering and clipping
    - iou:        Polar-IoU computation (NumPy + PyTorch)
    - loss:       Angular smoothness regularization (PyTorch)
    - augment:    Geometric augmentations
    - utils:      Validation and quality monitoring
"""

from __future__ import annotations

import importlib

_EXPORTS = {
    # convert
    'polygon_to_raycast': '.convert',
    'raycast_to_annotation': '.convert',
    'raycast_to_polygon': '.convert',
    'decode_to_vertices': '.convert',
    # filter
    'filter_and_clip_annotations': '.filter',
    # iou
    'polar_iou': '.iou',
    'polar_iou_pairwise_flat': '.iou',
    'polar_iou_torch': '.iou',
    'polar_iou_pairwise_flat_torch': '.iou',
    # loss
    'angular_smoothness_loss_torch': '.loss',
    'curvature_smoothness_loss_torch': '.loss',
    # augment
    'flip_horizontal': '.augment',
    'flip_vertical': '.augment',
    'rotate_90': '.augment',
    # utils
    'count_zero_rays': '.utils',
    'validate_annotation_format': '.utils',
}

__all__ = [
    # Convert
    'polygon_to_raycast',
    'raycast_to_annotation',
    'raycast_to_polygon',
    'decode_to_vertices',
    # Filter
    'filter_and_clip_annotations',
    # IoU
    'polar_iou',
    'polar_iou_pairwise_flat',
    'polar_iou_torch',
    'polar_iou_pairwise_flat_torch',
    # Loss
    'angular_smoothness_loss_torch',
    'curvature_smoothness_loss_torch',
    # Augment
    'flip_horizontal',
    'flip_vertical',
    'rotate_90',
    # Utils
    'count_zero_rays',
    'validate_annotation_format',
]


def __getattr__(name: str):
    """Import the submodule that defines ``name`` on first access."""
    try:
        submodule = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}') from None
    value = getattr(importlib.import_module(submodule, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazily resolved names in ``dir()``."""
    return sorted(set(globals()) | set(__all__))
