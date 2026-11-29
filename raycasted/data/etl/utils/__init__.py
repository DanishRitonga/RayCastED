"""ETL utilities: ray/annotation constants and the yaml-driven ETL config.

``ETLConfig`` is resolved lazily so importing the constants (heavyweight-free,
NumPy only) does not drag in yaml/pydantic on deploy devices.
"""

from .constants import (
    CLASS_IDX,
    CX_IDX,
    CY_IDX,
    FLIP_H_IDX,
    FLIP_V_IDX,
    N_RAYS,
    POLAR_IOU_EPS,
    RAY_ANGLES,
    RAY_COS,
    RAY_END_IDX,
    RAY_SIN,
    RAY_START_IDX,
    ROT_90_IDX,
    ROT_180_IDX,
    ROT_270_IDX,
    ROT_INDICES,
)

__all__ = [
    'ETLConfig',
    'N_RAYS',
    'RAY_ANGLES',
    'RAY_COS',
    'RAY_SIN',
    'CX_IDX',
    'CY_IDX',
    'RAY_START_IDX',
    'RAY_END_IDX',
    'CLASS_IDX',
    'FLIP_H_IDX',
    'FLIP_V_IDX',
    'ROT_90_IDX',
    'ROT_180_IDX',
    'ROT_270_IDX',
    'ROT_INDICES',
    'POLAR_IOU_EPS',
]


def __getattr__(name: str):
    """Lazily import ``ETLConfig`` (pulls yaml + pydantic) on first access."""
    if name == 'ETLConfig':
        from .config import ETLConfig

        globals()['ETLConfig'] = ETLConfig
        return ETLConfig
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


def __dir__() -> list[str]:
    """Include the lazily resolved name in ``dir()``."""
    return sorted(set(globals()) | set(__all__))
