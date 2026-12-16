"""Minimal detector base replacing the Ultralytics DetectionModel base."""

from __future__ import annotations

import torch
import torch.nn as nn


class BaseDetector(nn.Module):
    """Lightweight module metadata container for RayCastED detectors."""

    def __init__(self, nc: int = 5, names: dict | None = None):
        """Initialize base detector attributes."""
        super().__init__()
        self.nc = int(nc)
        self.names = names or {i: str(i) for i in range(self.nc)}
        self.yaml = {'nc': self.nc, 'architecture': 'nulite_detr'}
        self.model = []
        self.save = []
        self.stride = torch.tensor([4.0, 8.0, 16.0])
        self.args = None
        self.training_args = {}

    def forward(self, x, *args, **kwargs):
        """Dispatch batch dicts to loss and tensors to predict."""
        if isinstance(x, dict):
            return self.loss(x, *args, **kwargs)
        return self.predict(x, *args, **kwargs)

    def fuse(self, verbose: bool = True):
        """No-op for compatibility; the DETR decoder has no fuseable Conv-BN pairs."""
        return self

    def info(self, verbose: bool = True):
        """Return basic parameter summary."""
        n = sum(p.numel() for p in self.parameters())
        if verbose:
            print(f'{self.__class__.__name__}: {n / 1e6:.2f}M params')
        return n, n, 0
