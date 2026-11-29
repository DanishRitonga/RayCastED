"""RayCastED ETL package — ingest + transform entry points.

The ingestor classes and ``ETLConfig`` are resolved lazily: importing anything
under ``raycasted.data.etl`` (e.g. the online DataLoader or the ray constants)
does not pull in opencv/polars/yaml/pydantic that only the offline ETL needs.
"""

from __future__ import annotations

import importlib

_INGESTOR_EXPORTS = {
    'PARSER_REGISTRY': '.ingestors',
    'CSVPolygonIngestor': '.ingestors',
    'GeoJSONIngestor': '.ingestors',
    'IngestionOrchestrator': '.ingestors',
    'MatInstanceIngestor': '.ingestors',
    'ParquetIngestor': '.ingestors',
}
_UTILS_EXPORTS = {'ETLConfig': '.utils'}

__all__ = [
    'ETLConfig',
    'ParquetIngestor',
    'GeoJSONIngestor',
    'CSVPolygonIngestor',
    'MatInstanceIngestor',
    'IngestionOrchestrator',
    'PARSER_REGISTRY',
]


def __getattr__(name: str):
    """Resolve ingestor classes and ``ETLConfig`` on first access."""
    if name in _INGESTOR_EXPORTS:
        module = importlib.import_module(_INGESTOR_EXPORTS[name], __name__)
    elif name in _UTILS_EXPORTS:
        module = importlib.import_module(_UTILS_EXPORTS[name], __name__)
    else:
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Include the lazily resolved names in ``dir()``."""
    return sorted(set(globals()) | set(__all__))
