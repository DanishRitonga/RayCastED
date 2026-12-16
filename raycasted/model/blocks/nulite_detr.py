"""NuLite DETR decoder: fixed grid queries over the NuLite foreground prior.

Subclasses the vendored ``RTDETRDecoder`` for the deformable transformer
machinery and inlines the ray-polygon parts:

- polygon regression heads (``2 + n_rays``), xy in sigmoid space, rays in exp
- 2-dim centroid reference points
- fixed regular grid query initialization (LSP-DETR construction)
- optional foreground map as a fourth deformable cross-attention level and/or
  raw scalar concatenated to the score heads
- optional inter-layer query-content recast after a chosen decoder layer
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from raycasted.data.etl.utils import constants as _const
from raycasted.model.blocks._vendor.decoder import RTDETRDecoder
from raycasted.model.blocks._vendor.transformer import MLP


class SegmentationQueryRecast(nn.Module):
    """Local content correction; nine samples per query, no dense query/pixel map."""

    def __init__(self, channels: int, radius_px: float = 4.0):
        super().__init__()
        if radius_px < 0:
            raise ValueError('recast radius must be nonnegative')
        self.radius_px = radius_px
        self.gate = nn.Sequential(nn.LayerNorm(channels + 2), nn.Linear(channels + 2, 1))
        self.projection = nn.Linear(channels, channels, bias=False)
        nn.init.zeros_(self.projection.weight)
        offsets = torch.tensor([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)], dtype=torch.float32)
        self.register_buffer('offsets', offsets, persistent=False)

    def forward(self, queries, positions, scores, features, seed_map):
        """Correct content using detached spatial/objectness routing evidence."""
        h, w = seed_map.shape[-2:]
        scale = positions.new_tensor([w, h])
        grid = positions.detach().unsqueeze(2) + self.offsets.to(positions) * self.radius_px / scale
        grid = grid * 2 - 1
        local = F.grid_sample(features, grid, align_corners=False, padding_mode='border')
        fg = F.grid_sample(seed_map.detach().sigmoid(), grid, align_corners=False, padding_mode='border')
        descriptor = (local * fg).sum(-1) / fg.sum(-1).clamp_min(1e-6)
        descriptor = descriptor.transpose(1, 2)
        evidence = fg.mean(-1).transpose(1, 2)
        bg = scores.detach()[..., -1:].sigmoid()
        gate = torch.sigmoid(self.gate(torch.cat((queries, bg, evidence), -1)))
        gate = gate * bg * evidence
        return queries + gate * self.projection(descriptor)


def encode_polygon(polygon: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Encode normalized polygon (cx, cy, rays) into logit space."""
    xy = polygon[..., :2].clamp(eps, 1.0 - eps)
    rays = polygon[..., 2:].clamp_min(eps)
    return torch.cat([xy.log() - (1.0 - xy).log(), rays.log()], dim=-1)


def decode_polygon(logits: torch.Tensor, max_ray: float = 1.0) -> torch.Tensor:
    """Decode logits into normalized (cx, cy in [0,1], rays in [0,max_ray])."""
    xy = logits[..., :2].sigmoid()
    rays = logits[..., 2:].exp().clamp(max=max_ray)
    return torch.cat([xy, rays], dim=-1)


class NuLiteDETRDecoder(RTDETRDecoder):
    """DETR decoder with fixed grid queries and ray-polygon outputs."""

    def __init__(
        self,
        nc: int = 5,
        ch: tuple = (64, 128, 256),
        hd: int = 192,
        nq: int = 300,
        ndp: int = 4,
        nh: int = 8,
        ndl: int = 5,
        d_ffn: int = 512,
        dropout: float = 0.0,
        act: nn.Module = nn.ReLU(),
        eval_idx: int = -1,
        nd: int = 0,
        label_noise_ratio: float = 0.5,
        box_noise_scale: float = 1.0,
        learnt_init_query: bool = False,
        n_rays: int | None = None,
        grid_size: float = 0.05,
        seed_in_content: bool = True,
        shared_layer_groups: int = 0,
        seed_level: bool = True,
        seed_level_stride: int = 4,
        recast: bool = True,
        recast_after_layer: int = 3,
        recast_radius_px: float = 4.0,
    ):
        self.n_rays = n_rays or _const.N_RAYS
        self.raycast_dim = 2 + self.n_rays
        self.seed_level = seed_level
        self.seed_level_stride = int(seed_level_stride)
        self.grid_size = grid_size
        self.seed_in_content = seed_in_content

        base_ch = tuple(ch)
        super_ch = base_ch + (1,) if seed_level else base_ch
        super().__init__(
            nc=nc,
            ch=super_ch,
            hd=hd,
            nq=nq,
            ndp=ndp,
            nh=nh,
            ndl=ndl,
            d_ffn=d_ffn,
            dropout=dropout,
            act=act,
            eval_idx=eval_idx,
            nd=nd,
            label_noise_ratio=label_noise_ratio,
            box_noise_scale=box_noise_scale,
            learnt_init_query=learnt_init_query,
        )
        if recast and not 1 <= recast_after_layer < ndl:
            raise ValueError('recast requires an insertion layer before the final layer')
        if recast and recast_after_layer > self.decoder.eval_idx:
            raise ValueError('recast must precede the evaluation output layer')
        self.recast_after_layer = recast_after_layer
        self.recast_module = SegmentationQueryRecast(hd, recast_radius_px) if recast else None

        if shared_layer_groups > 1:
            if shared_layer_groups >= self.decoder.num_layers:
                raise ValueError('shared_layer_groups must be < number of decoder layers')
            bases = list(self.decoder.layers[:shared_layer_groups])
            self.decoder.layers = nn.ModuleList(
                [bases[i % shared_layer_groups] for i in range(self.decoder.num_layers)]
            )

        if self.seed_level:
            seed_proj = nn.Sequential(
                nn.Conv2d(1, hd, 3, stride=self.seed_level_stride, padding=1, bias=False),
                nn.BatchNorm2d(hd),
            )
            self.input_proj[3] = seed_proj

        score_in = hd + 1 if seed_in_content else hd
        self.enc_score_head = nn.Linear(score_in, nc + 1)
        self.dec_score_head = nn.ModuleList([nn.Linear(score_in, nc + 1) for _ in range(ndl)])
        b = -math.log(99.0) / 80.0 * nc
        nn.init.constant_(self.enc_score_head.bias, b)
        for h in self.dec_score_head:
            nn.init.constant_(h.bias, b)

        self.enc_bbox_head = MLP(hd, hd, self.raycast_dim, num_layers=3)
        self.dec_bbox_head = nn.ModuleList([MLP(hd, hd, self.raycast_dim, num_layers=3) for _ in range(ndl)])
        self.query_pos_head = MLP(2, 2 * hd, hd, num_layers=2)
        self._reset_raycast_params()

        if self.seed_level:
            self.stride = torch.tensor([4.0, 8.0, 16.0, float(self.seed_level_stride)])
        else:
            self.stride = torch.tensor([4.0, 8.0, 16.0])

    def _reset_raycast_params(self):
        """Zero-init bbox head outputs; xavier query_pos (scratch-stable)."""
        constant_(self.enc_bbox_head.layers[-1].weight, 0.0)
        constant_(self.enc_bbox_head.layers[-1].bias, 0.0)
        for reg_ in self.dec_bbox_head:
            constant_(reg_.layers[-1].weight, 0.0)
            constant_(reg_.layers[-1].bias, 0.0)
        xavier_uniform_(self.query_pos_head.layers[0].weight)
        xavier_uniform_(self.query_pos_head.layers[1].weight)

    def _get_encoder_input(self, x, seed_map=None):
        """Project multi-scale features to hd and flatten for cross-attention."""
        if self.seed_level:
            if seed_map is None:
                b = x[0].shape[0]
                seed_map = x[0].new_zeros((b, 1, x[0].shape[-2] * 4, x[0].shape[-1] * 4))
            x = list(x) + [seed_map]
        proj = [self.input_proj[i](feat) for i, feat in enumerate(x)]
        shapes = [f.shape[-2:] for f in proj]
        feats = torch.cat([f.flatten(2).transpose(1, 2) for f in proj], 1)
        return feats, shapes, proj

    def forward(self, x, batch=None, seed_map=None, seed_level_map=None):
        """Run encoder projection, grid query initialization, and decoder."""
        attended_seed = seed_map if seed_level_map is None else seed_level_map
        feats, shapes, proj2d = self._get_encoder_input(x, seed_map=attended_seed)

        embed, refer_centroids, refer_polygon_logits, enc_polygons, enc_scores, p0 = self._grid_decoder_input(
            feats, proj2d, seed_map=seed_map
        )
        confine_s = (1.0 / max(1, round(1.0 / self.grid_size))) / 2.0
        seed_q = self._seed_columns(seed_map, p0) if self.seed_in_content and seed_map is not None else None

        dec_polygons, dec_scores = self._raycast_decoder(
            embed,
            refer_centroids,
            refer_polygon_logits,
            feats,
            shapes,
            p0=p0,
            confine_s=confine_s,
            seed_q=seed_q,
            enc_scores=enc_scores,
            recast_features=proj2d[0],
            recast_seed=seed_map,
        )

        out = dec_polygons, dec_scores, enc_polygons, enc_scores
        if self.training:
            return out
        y = torch.cat((dec_polygons[-1], dec_scores[-1].sigmoid()), -1)
        return y if self.export else (y, out)

    @staticmethod
    def _sample_seed_at(seed_map, positions):
        """Bilinearly sample raw seed logits at normalized query positions."""
        grid = positions * 2 - 1
        s = F.grid_sample(seed_map, grid.unsqueeze(1), mode='bilinear', align_corners=False, padding_mode='border')
        return s.squeeze(2).transpose(1, 2)

    def _seed_columns(self, seed_map, positions):
        """Seed-head input column sampled at the query positions, or None."""
        if seed_map is None or not self.seed_in_content:
            return None
        return self._sample_seed_at(seed_map, positions)

    def _grid_decoder_input(self, feats, proj2d, seed_map=None):
        """Initialize fixed grid queries (one query per grid cell)."""
        bs = feats.shape[0]
        device, dtype = feats.device, feats.dtype
        crop_px = proj2d[0].shape[-2] * 4
        n_side = max(1, round(1.0 / self.grid_size))
        cell_px = crop_px / n_side
        cell = cell_px / crop_px
        self.num_queries = n_side * n_side

        coords_px = (torch.arange(n_side, device=device, dtype=dtype) + 0.5) * cell_px
        gy, gx = torch.meshgrid(coords_px, coords_px, indexing='ij')
        p0 = torch.stack([gx.reshape(-1), gy.reshape(-1)], -1).unsqueeze(0).repeat(bs, 1, 1)
        p0 = p0 / crop_px

        grid = p0 * 2 - 1
        content = F.grid_sample(
            proj2d[0],
            grid.unsqueeze(1),
            mode='bilinear',
            align_corners=False,
            padding_mode='border',
        )
        content = content.squeeze(2).transpose(1, 2)
        content = self.enc_output(content)

        radius = cell / 2.0
        rays = torch.full((bs, self.num_queries, self.n_rays), radius, device=device, dtype=dtype)
        anchors = encode_polygon(torch.cat([p0, rays], -1))

        refer_polygon_logits = self.enc_bbox_head(content) + anchors
        enc_polygons = decode_polygon(refer_polygon_logits)
        refer_centroids = enc_polygons[..., :2]
        enc_scores = self._score(
            self.enc_score_head,
            content,
            self._seed_columns(seed_map, p0),
        )
        embeddings = content

        if self.training:
            refer_polygon_logits = refer_polygon_logits.detach()
            refer_centroids = refer_centroids.detach()
            embeddings = embeddings.detach()

        return embeddings, refer_centroids, refer_polygon_logits, enc_polygons, enc_scores, p0

    @staticmethod
    def _score(head, feats, seed_q):
        """Apply a score head, optionally concat the seed logit column."""
        if seed_q is not None:
            feats = torch.cat([feats, seed_q], -1)
        return head(feats)

    def _raycast_decoder(
        self,
        embed,
        refer_centroids,
        refer_polygon_logits,
        feats,
        shapes,
        p0=None,
        confine_s=None,
        seed_q=None,
        enc_scores=None,
        recast_features=None,
        recast_seed=None,
    ):
        """Iterative-refinement decoder over the deformable transformer layers."""
        recast_module = getattr(self, 'recast_module', None)
        if recast_module is not None and (recast_seed is None or recast_features is None):
            raise ValueError('recast requires segmentation logits and projected local features')
        output = embed
        dec_polygons = []
        dec_cls = []
        last_refined_logits = None
        refer_centroids_2d = refer_centroids

        for i, layer in enumerate(self.decoder.layers):
            query_pos = self.query_pos_head(refer_centroids_2d)
            output = layer(output, refer_centroids_2d, feats, shapes, None, None, query_pos)

            polygon_logits = self.dec_bbox_head[i](output)
            if last_refined_logits is not None:
                refined_logits = polygon_logits + last_refined_logits
            else:
                refined_logits = polygon_logits + refer_polygon_logits
            refined = decode_polygon(refined_logits)

            if p0 is not None and confine_s is not None:
                refined = refined.clone()
                refined[..., :2] = p0 + confine_s * torch.tanh((refined[..., :2] - p0) / confine_s)

            layer_seed_q = seed_q
            if self.seed_in_content and recast_seed is not None:
                layer_seed_q = self._seed_columns(recast_seed, refined[..., :2].detach())
            scores_i = self._score(self.dec_score_head[i], output, layer_seed_q)
            if self.training or i == self.decoder.eval_idx:
                dec_cls.append(scores_i)
                dec_polygons.append(refined)
            if not self.training and i == self.decoder.eval_idx:
                break

            if recast_module is not None and i + 1 == self.recast_after_layer:
                output = recast_module(output, refined[..., :2], scores_i, recast_features, recast_seed)

            if self.training:
                refer_polygon_logits = refined_logits.detach()
                refer_centroids_2d = refined[..., :2].detach()
            else:
                refer_polygon_logits = refined_logits
                refer_centroids_2d = refined[..., :2]
            last_refined_logits = refined_logits

        return torch.stack(dec_polygons), torch.stack(dec_cls)
