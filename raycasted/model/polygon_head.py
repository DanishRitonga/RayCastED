"""Point-prompted star-convex polygon head for v3 pass 2."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_patches(points, features, strides, windows):
    """Sample a square patch at each point from each feature map.

    points: (M, 2) pixel coordinates.
    features: list of (1, C, H, W) feature maps.
    strides: stride of each feature map in input pixels.
    windows: patch side in feature cells.
    Returns a list of (M, C, K, K) tensors.
    """
    if len(points) == 0:
        return [feat.new_zeros((0, feat.shape[1], window, window))
                for feat, window in zip(features, windows)]
    patches = []
    device = points.device
    for feat, stride, window in zip(features, strides, windows):
        _, _, height, width = feat.shape
        offsets = torch.arange(window, device=device, dtype=points.dtype) - (window - 1) / 2
        base_x = points[:, 0] / stride
        base_y = points[:, 1] / stride
        grid_x = 2.0 * (base_x[:, None] + offsets[None, :]) / max(width - 1, 1) - 1.0
        grid_y = 2.0 * (base_y[:, None] + offsets[None, :]) / max(height - 1, 1) - 1.0
        grid_x = grid_x[:, None, :].expand(len(points), window, window)
        grid_y = grid_y[:, :, None].expand(len(points), window, window)
        grid = torch.stack([grid_x, grid_y], dim=-1)
        sampled = F.grid_sample(
            feat.expand(len(points), -1, -1, -1), grid,
            mode='bilinear', padding_mode='zeros', align_corners=True,
        )
        patches.append(sampled.contiguous())
    return patches


class PolygonHead(nn.Module):
    """Encode point-centered patches, the MSD ROI vector and the point."""

    def __init__(self, roi_dim, scale_channels, patch_channels=64, out_rays=64,
                 point_dim=64, mlp_hidden=256, dropout=0.1):
        super().__init__()
        self.encoders = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, patch_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(patch_channels, patch_channels, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(patch_channels, patch_channels, 3, padding=1),
                nn.ReLU(inplace=True),
            )
            for in_channels in scale_channels
        ])
        self.point_embed = nn.Sequential(
            nn.Linear(2, point_dim),
            nn.ReLU(inplace=True),
            nn.Linear(point_dim, point_dim),
            nn.ReLU(inplace=True),
        )
        in_dim = 4 * patch_channels * len(scale_channels) + roi_dim + point_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, mlp_hidden),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_hidden, out_rays),
        )
        nn.init.constant_(self.mlp[-1].bias, -3.0)

    def forward(self, patches, roi, points, imgsz):
        """Return positive normalized rays (M, out_rays)."""
        feats = []
        for encoder, patch in zip(self.encoders, patches):
            feat = encoder(patch)
            feat = F.adaptive_avg_pool2d(feat, 2).flatten(1)
            feats.append(feat)
        point_emb = self.point_embed(points / float(imgsz))
        x = torch.cat(feats + [roi, point_emb], dim=1)
        return F.softplus(self.mlp(x))
