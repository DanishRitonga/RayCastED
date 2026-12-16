"""RayCastED — Model package.

Active exports cover the NuLite-DETR model, trainer, validator, annotator,
and prediction-path helpers. Legacy FCN modules are archived under
``archive/fcn/``.
"""

from .annotate import RayCastAnnotator
from .nulite_detr_model import NuLiteRayCastDETRModel
from .train import RayCastTrainer
from .val import RayCastValidator

__all__ = [
    'NuLiteRayCastDETRModel',
    'RayCastAnnotator',
    'RayCastTrainer',
    'RayCastValidator',
]
