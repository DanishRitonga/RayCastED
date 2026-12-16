"""Custom building blocks for RayCastED models.

Active NuLite-DETR blocks live in ``nulite`` and ``nulite_detr``. Legacy FCN
blocks are archived under ``archive/fcn/``.
"""

from raycasted.model.blocks.nulite import NuLiteEncoderDecoder, NuLiteSegOracle, _ConvBlock
from raycasted.model.blocks.nulite_detr import NuLiteDETRDecoder, SegmentationQueryRecast

__all__ = [
    'NuLiteDETRDecoder',
    'NuLiteEncoderDecoder',
    'NuLiteSegOracle',
    'SegmentationQueryRecast',
    '_ConvBlock',
]
