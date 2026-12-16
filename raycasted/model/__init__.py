"""RayCastED — Model package (lazy exports)."""

__all__ = [
    'NuLiteRayCastDETRModel',
    'RayCastAnnotator',
    'RayCastTrainer',
    'RayCastValidator',
]


def __getattr__(name):
    """Lazily import package exports to avoid circular imports."""
    if name == 'NuLiteRayCastDETRModel':
        from .nulite_detr_model import NuLiteRayCastDETRModel

        return NuLiteRayCastDETRModel
    if name == 'RayCastAnnotator':
        from .annotate import RayCastAnnotator

        return RayCastAnnotator
    if name == 'RayCastTrainer':
        from .train import RayCastTrainer

        return RayCastTrainer
    if name == 'RayCastValidator':
        from .val import RayCastValidator

        return RayCastValidator
    raise AttributeError(name)
