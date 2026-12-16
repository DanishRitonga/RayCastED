"""NuLite DETR model: frozen NuLite U-Net prior + query-based polygon decoder.

The model loads a NuLite foreground-background oracle checkpoint as a frozen
prior, applies depthwise-pointwise fusion adapters to its skip fusion tensors,
and feeds b3/b4/b5 plus the foreground map to the DETR decoder. The decoder
predicts one star-convex polygon and ``nc+1`` class logits (last column =
empty) for each fixed grid query. At epoch 50 the oracle U-Net is thawed except
its prediction head.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from ultralytics.nn.tasks import DetectionModel

from raycasted.model.blocks.nulite import NuLiteSegOracle
from raycasted.model.blocks.nulite_detr import NuLiteDETRDecoder
from raycasted.model.nulite_detr_loss import NuLiteDETRLoss


class FusionAdapter(nn.Module):
    """DW 3x3 -> BN -> GELU -> PW 1x1 -> ConvT 2x2 upsampling adapter.

    Sits between the frozen oracle U-Net's raw fusion concats and the DETR
    input projections, restoring the native stride of the target level.
    """

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False)
        self.bn = nn.BatchNorm2d(in_ch)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=True)
        self.up = nn.ConvTranspose2d(out_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project a fusion concat to the target level's native channels/stride."""
        return self.up(self.pw(F.gelu(self.bn(self.dw(x)))))


class NuLiteRayCastDETRModel(DetectionModel):
    """Single-head DETR detector on a frozen NuLite segmentation prior."""

    def __init__(
        self,
        nc: int = 5,
        n_rays: int = 64,
        variant: str = 'fastvit_t12',
        lambda_seg: float = 1.0,
        seed_map_loss: bool = False,
        ndl: int = 5,
        hd: int = 192,
        d_ffn: int = 512,
        grid_size: float = 0.05,
        shared_layer_groups: int = 3,
        seed_level: bool = True,
        seed_level_stride: int = 4,
        seed_in_content: bool = True,
        no_object_weight: float = 2.0,
        cls_weight: float = 2.0,
        piou_weight: float = 3.0,
        xy_weight: float = 500.0,
        recast: bool = True,
        recast_after_layer: int = 3,
        recast_radius_px: float = 4.0,
        seg_fg_margin_weight: float = 0.5,
        seg_fg_margin: float = 1.0,
        seg_fg_radius_px: float = 4.0,
        viable_owner_fg_weight: float = 0.5,
        viable_owner_iou: float = 0.5,
        viable_owner_margin: float = 1.0,
        verbose: bool = True,
    ):
        super(DetectionModel, self).__init__()
        self.nc = nc
        self.n_rays = n_rays
        self.no_object = True
        self.no_object_weight = no_object_weight
        self.cls_weight = cls_weight
        self.piou_weight = piou_weight
        self.xy_weight = xy_weight
        self.seed_level = seed_level
        self.seed_level_stride = seed_level_stride
        self.seed_map_loss = bool(seed_map_loss)
        self.oracle_kind = 'binary'
        self.seg_fg_margin_weight = seg_fg_margin_weight
        self.seg_fg_margin = seg_fg_margin
        self.seg_fg_radius_px = seg_fg_radius_px
        self.viable_owner_fg_weight = float(viable_owner_fg_weight)
        self.viable_owner_iou = float(viable_owner_iou)
        self.viable_owner_margin = float(viable_owner_margin)
        if self.viable_owner_fg_weight < 0 or not 0 < self.viable_owner_iou < 1 or self.viable_owner_margin < 0:
            raise ValueError('viable owner loss requires nonnegative weight/margin and IoU in (0, 1)')
        self.names = {i: str(i) for i in range(nc)}
        self.yaml = {'nc': nc, 'n_rays': n_rays, 'architecture': 'nulite_detr', 'variant': variant}

        self.seg_encoder = NuLiteSegOracle(variant=variant, separable_decoder=True)
        self.encoder_decoder = None
        self.decoder0 = None
        self.np_head = None
        self.lambda_seg = float(lambda_seg) if self.seed_map_loss else 0.0
        self.seg_encoder.requires_grad_(False)
        self.seg_encoder.eval()
        self.frozen_oracle = True

        dims = self.seg_encoder.encoder_decoder.embed_dims
        e3, e2, e1, e0 = dims
        self.fusion_adapters = nn.ModuleList(
            [
                FusionAdapter(2 * e2, e3),
                FusionAdapter(2 * e1, e2),
                FusionAdapter(e0, e1),
            ]
        )
        self.detr = NuLiteDETRDecoder(
            nc=nc,
            ch=(dims[0], dims[1], dims[2]),
            hd=hd,
            nq=300,
            ndl=ndl,
            d_ffn=d_ffn,
            nd=0,
            n_rays=n_rays,
            grid_size=grid_size,
            seed_in_content=seed_in_content,
            shared_layer_groups=shared_layer_groups,
            seed_level=seed_level,
            seed_level_stride=seed_level_stride,
            recast=recast,
            recast_after_layer=recast_after_layer,
            recast_radius_px=recast_radius_px,
        )
        stride = getattr(self.detr, 'stride', None)
        if stride is None:
            stride = torch.tensor([4.0, 8.0, 16.0])
        self.detr.stride = stride
        self.stride = stride
        self.model = [self.seg_encoder, self.detr]
        self.save = []
        self.oracle_encoder_thawed = False
        self.oracle_full_thaw = False
        if verbose:
            n_params = sum(p.numel() for p in self.parameters())
            print(f'NuLiteRayCastDETRModel: {n_params / 1e6:.2f}M params')

    def train(self, mode: bool = True):
        """Set train/eval mode while keeping the unthawed oracle in eval mode."""
        super().train(mode)
        if not getattr(self, 'oracle_encoder_thawed', False):
            self.seg_encoder.eval()
            self.seg_encoder.requires_grad_(False)
        else:
            self.seg_encoder.np_head.eval()
            self.seg_encoder.np_head.requires_grad_(False)
            enc = self.seg_encoder.encoder_decoder.encoder
            enc.train(mode)
            enc.requires_grad_(True)
            if getattr(self, 'oracle_full_thaw', False):
                rest = self.seg_encoder.encoder_decoder
                rest.requires_grad_(True)
                for n, p in rest.named_parameters():
                    if not n.startswith('encoder.'):
                        p.requires_grad = True
                rest.train(mode)
                self.seg_encoder.decoder0.requires_grad_(True)
                self.seg_encoder.decoder0.train(mode)
        return self

    @staticmethod
    def _compact_no_object_scores(scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert sigmoid DETR scores to compact confidence and real-class id."""
        p_no_obj = scores[..., -1:]
        is_bg = scores.argmax(-1, keepdim=True) == scores.shape[-1] - 1
        conf = (1.0 - p_no_obj).clamp(min=0.0).masked_fill(is_bg, 0.0)
        cls = scores[..., :-1].argmax(-1, keepdim=True)
        return conf, cls

    def predict(self, x, profile=False, visualize=False, batch=None, augment=False, embed=None, *args, **kwargs):
        """Run the frozen oracle and DETR decoder.

        Training: returns (dec_polygons, dec_scores, enc_polygons, enc_scores).
        Eval: returns (y, out) with y = (B, nq, raycast_dim + 2).
        """
        seg_x = (x - 0.5) / 0.5
        d = self.seg_encoder.encoder_decoder(seg_x, collect_fusion=True)
        seed_logits = self.seg_encoder(seg_x)
        d = {
            'b3': self.fusion_adapters[0](d['fuse3']),
            'b4': self.fusion_adapters[1](d['fuse4']),
            'b5': self.fusion_adapters[2](d['fuse5']),
        }
        seed = seed_logits[:, 1:2] - seed_logits[:, 0:1]
        self._last_seed = seed
        self._last_centroid_seed = seed

        out = self.detr(
            [d['b3'], d['b4'], d['b5']],
            batch,
            seed_map=seed,
            seed_level_map=seed,
        )
        if self.training:
            return out

        y, out = out
        poly = y[..., : self.detr.raycast_dim]
        scores = y[..., self.detr.raycast_dim :]
        conf, cls = self._compact_no_object_scores(scores)
        imgsz = x.shape[-1]
        poly = poly.clone()
        poly[..., :2] = poly[..., :2] * imgsz
        poly[..., 2:] = poly[..., 2:] * imgsz
        y_detect = torch.cat([poly, conf, cls], -1)
        return y_detect, out

    def init_criterion(self):
        """Build the one-to-one Hungarian DETR criterion."""
        return NuLiteDETRLoss(
            nc=self.nc,
            loss_gain={
                'class': self.cls_weight,
                'xy': self.xy_weight,
                'l1': 14.0,
                'piou': self.piou_weight,
                'no_object': self.no_object_weight,
            },
            n_rays=self.n_rays,
        )

    def _segmentation_foreground_margin(self, dec_polygons, dec_scores, targets, gt_groups, seed):
        """Apply the evidence-gated true-class margin at the final layer."""
        zero = dec_scores.sum() * 0.0
        layer_polygons = dec_polygons[-1]
        layer_scores = dec_scores[-1]
        match_indices = self.criterion.matcher(
            layer_polygons, layer_scores, targets['bboxes'], targets['cls'], gt_groups
        )
        seed_prob = seed.detach().sigmoid()
        seed_h, seed_w = seed_prob.shape[-2:]
        offsets = dec_polygons.new_tensor([(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        scale = dec_polygons.new_tensor([seed_w, seed_h])
        margin_terms = []
        for batch_i, (query_idx, target_idx) in enumerate(match_indices):
            if len(query_idx) == 0:
                continue
            query_idx = query_idx.to(layer_polygons.device)
            target_idx = target_idx.to(layer_polygons.device)
            positions = layer_polygons[batch_i, query_idx, :2].detach()
            grid = positions[:, None, :] + offsets[None] * self.seg_fg_radius_px / scale
            evidence = (
                F.grid_sample(
                    seed_prob[batch_i : batch_i + 1],
                    (grid * 2 - 1).unsqueeze(0),
                    mode='bilinear',
                    align_corners=False,
                    padding_mode='border',
                )
                .squeeze(0)
                .squeeze(0)
                .mean(-1)
            )
            true_cls = targets['cls'][target_idx]
            logits = layer_scores[batch_i, query_idx]
            hinge = F.relu(self.seg_fg_margin + logits[:, -1] - logits.gather(1, true_cls[:, None]).squeeze(1))
            margin_terms.append(evidence * hinge)
        return torch.cat(margin_terms).mean() if margin_terms else zero

    @staticmethod
    def _paired_star_iou_sampled(pred, target, samples=20):
        """Detached, local-grid polygon IoU for matched star polygons only."""
        if len(pred) == 0:
            return pred.new_zeros((0,))
        polygons = torch.stack((pred, target), dim=1).detach().float()
        centers, rays = polygons[..., :2], polygons[..., 2:]
        extent = rays.amax(-1)
        lo = (centers - extent[..., None]).amin(1).clamp(0, 1)
        hi = (centers + extent[..., None]).amax(1).clamp(0, 1)
        unit = (torch.arange(samples, device=pred.device, dtype=polygons.dtype) + 0.5) / samples
        xx = lo[:, None, None, 0] + (hi[:, None, None, 0] - lo[:, None, None, 0]) * unit[None, None, :]
        yy = lo[:, None, None, 1] + (hi[:, None, None, 1] - lo[:, None, None, 1]) * unit[None, :, None]
        points = torch.stack(torch.broadcast_tensors(xx, yy), dim=-1)
        delta = points[:, None] - centers[:, :, None, None]
        distance = delta.square().sum(-1).sqrt()
        ray_count = rays.shape[-1]
        position = torch.remainder(torch.atan2(delta[..., 1], delta[..., 0]), 2 * torch.pi)
        position = position * (ray_count / (2 * torch.pi))
        lower = position.floor().long() % ray_count
        fraction = position - position.floor()
        expanded_rays = rays[:, :, None, None].expand(-1, -1, samples, samples, -1)
        lower_ray = expanded_rays.gather(-1, lower[..., None]).squeeze(-1)
        upper_ray = expanded_rays.gather(-1, ((lower + 1) % ray_count)[..., None]).squeeze(-1)
        inside = distance <= lower_ray * (1 - fraction) + upper_ray * fraction
        intersection = (inside[:, 0] & inside[:, 1]).sum((1, 2))
        union = (inside[:, 0] | inside[:, 1]).sum((1, 2))
        return intersection.float() / union.clamp_min(1)

    def _viable_owner_foreground_loss(self, polygons, scores, targets, gt_groups):
        """Reinforce only geometrically viable one-to-one owners against empty."""
        zero = scores.sum() * 0.0
        with torch.no_grad():
            owners = self.criterion.matcher(polygons, scores, targets['bboxes'], targets['cls'], gt_groups)
        terms = []
        for batch_i, (query_idx, target_idx) in enumerate(owners):
            if len(query_idx) == 0:
                continue
            query_idx = query_idx.to(polygons.device)
            target_idx = target_idx.to(polygons.device)
            with torch.no_grad():
                quality = self._paired_star_iou_sampled(
                    polygons[batch_i, query_idx], targets['bboxes'][target_idx]
                )
                viable = quality >= self.viable_owner_iou
            if not viable.any():
                continue
            logits = scores[batch_i, query_idx[viable]]
            true_class = targets['cls'][target_idx[viable]]
            gap = logits[:, -1] - logits.gather(1, true_class[:, None]).squeeze(1)
            terms.append(F.softplus(self.viable_owner_margin + gap))
        return torch.cat(terms).mean() if terms else zero

    def loss(self, batch, preds=None):
        """DETR loss plus optional seed-map loss and ownership margins."""
        if getattr(self, 'criterion', None) is None:
            self.criterion = self.init_criterion()

        img = batch['img']
        device = img.device
        bs = img.shape[0]
        batch_idx = batch['batch_idx'].to(device, torch.long).view(-1)
        gt_groups = [(batch_idx == i).sum().item() for i in range(bs)]
        targets = {
            'cls': batch['cls'].to(device, torch.long).view(-1),
            'bboxes': batch['bboxes'].to(device),
            'batch_idx': batch_idx,
            'gt_groups': gt_groups,
            'imgsz': img.shape[-1],
        }

        if preds is None:
            preds = self.predict(img, batch=targets)
        else:
            preds = preds[1] if isinstance(preds, tuple) and len(preds) == 2 else preds

        dec_polygons, dec_scores, enc_polygons, enc_scores = preds
        dec_polygons = torch.cat([enc_polygons.unsqueeze(0), dec_polygons], dim=0)
        dec_scores = torch.cat([enc_scores.unsqueeze(0), dec_scores], dim=0)

        loss = self.criterion((dec_polygons, dec_scores), targets)
        total = sum(loss.values())

        seed = getattr(self, '_last_seed', None)
        if seed is not None and self.lambda_seg > 0 and 'seed_map' in batch:
            seg_gt = batch['seed_map'].to(device)
            if seg_gt.shape[-2:] != seed.shape[-2:]:
                seg_gt = F.interpolate(seg_gt, size=seed.shape[-2:], mode='bilinear', align_corners=False)
            total = total + self.lambda_seg * F.l1_loss(seed, seg_gt)

        seg_fg_margin = torch.zeros((), device=device)
        if seed is not None and self.seg_fg_margin_weight > 0:
            seg_fg_margin = self._segmentation_foreground_margin(dec_polygons, dec_scores, targets, gt_groups, seed)
            total = total + self.seg_fg_margin_weight * seg_fg_margin

        viable_owner_fg = torch.zeros((), device=device)
        if self.viable_owner_fg_weight > 0:
            viable_owner_fg = self._viable_owner_foreground_loss(
                dec_polygons[-1], dec_scores[-1], targets, gt_groups
            )
            total = total + self.viable_owner_fg_weight * viable_owner_fg

        loss_items = torch.as_tensor(
            [
                (loss['loss_class'] + loss.get('loss_class_aux', 0.0)).detach(),
                (loss['loss_xy'] + loss.get('loss_xy_aux', 0.0)).detach(),
                (loss['loss_l1'] + loss.get('loss_l1_aux', 0.0)).detach(),
                (loss['loss_piou'] + loss.get('loss_piou_aux', 0.0)).detach(),
                (loss['loss_smooth'] + loss.get('loss_smooth_aux', 0.0)).detach(),
            ],
            device=device,
        )
        if self.seg_fg_margin_weight > 0:
            loss_items = torch.cat([loss_items, seg_fg_margin.detach().reshape(1)])
        if self.viable_owner_fg_weight > 0:
            loss_items = torch.cat([loss_items, viable_owner_fg.detach().reshape(1)])
        return total, loss_items

    def fuse(self, verbose=True):
        """No-op (DETR decoder has no Conv-BN pairs to fold)."""
        return self

    def load_nulite_ckpt(self, ckpt_path):
        """Load the frozen NuLite-T oracle checkpoint into the prior stream."""
        self.seg_encoder.load_ckpt(ckpt_path)

    def freeze_oracle(self):
        """Freeze the whole oracle prior and keep it in eval mode."""
        self.seg_encoder.requires_grad_(False)
        self.seg_encoder.eval()
        self.oracle_encoder_thawed = False
        self.oracle_full_thaw = False

    def unfreeze_all(self):
        """Unfreeze trainable detector parameters while preserving frozen state."""
        self.requires_grad_(True)
        if not getattr(self, 'oracle_encoder_thawed', False):
            self.seg_encoder.requires_grad_(False)
            self.seg_encoder.eval()

    def thaw_oracle_encoder(self, full_unet: bool = True):
        """Thaw the oracle U-Net except ``np_head`` after the warm-up window."""
        enc = self.seg_encoder.encoder_decoder.encoder
        enc.requires_grad_(True)
        enc.train(self.training)
        if full_unet:
            self.oracle_full_thaw = True
            rest = self.seg_encoder.encoder_decoder
            for n, p in rest.named_parameters():
                if not n.startswith('encoder.'):
                    p.requires_grad = True
            rest.train(self.training)
            self.seg_encoder.decoder0.requires_grad_(True)
            self.seg_encoder.decoder0.train(self.training)
            self.seg_encoder.np_head.requires_grad_(False)
            self.seg_encoder.np_head.eval()
        self.oracle_encoder_thawed = True
        return self
