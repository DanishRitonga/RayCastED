"""RayCastED — Training Pipeline.

Wires the NuLite-DETR model into the Ultralytics training loop:
  - NuLiteRayCastDETRModel (frozen NuLite oracle + query decoder)
  - NuLiteDETRLoss (Hungarian 1:1 matching, focal empty column, ray losses)
  - RayCastTileDataset (custom .npz data loading)
  - RayCastValidator (polygon mAP and bPQ)

Usage:
    from raycasted.model.train import RayCastTrainer

    trainer = RayCastTrainer(overrides={
        'model': 'yolo26s.yaml',
        'data': 'configs/dataset.yaml',
        'epochs': 100,
        'batch': 16,
        'imgsz': 640,
    })
    trainer.train()
"""

import copy
import re
from functools import partial

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from ultralytics.data.build import InfiniteDataLoader
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.optim import MuSGD
from ultralytics.utils import DEFAULT_CFG, LOGGER, colorstr
from ultralytics.utils.torch_utils import unwrap_model

from raycasted.data.etl.loader.raycast_dataset import RayCastTileDataset
from raycasted.data.etl.utils import constants as _const
from raycasted.model.nulite_detr_model import NuLiteRayCastDETRModel
from raycasted.model.oracle_provenance import ALLOW_LEAK_KEY, check_oracle_fold_binding
from raycasted.model.val import RayCastValidator


def _raycast_collate_fn(batch: list) -> dict:
    """Collate (image, labels) tuples into a batch dict for training.

    Produces the batch dict format expected by the DETR loss:
        'img':        [B, 3, H, W] float32
        'batch_idx':  [sum_M] float32
        'cls':        [sum_M] float32 (class id)
        'bboxes':     [sum_M, raycast_dim] float32 (cx, cy, d_1..d_n)

    Args:
        batch: List of (image_tensor, labels_array) tuples from RayCastTileDataset.

    Returns:
        Dict with img, batch_idx, cls, bboxes tensors.
    """
    images = torch.stack([item[0] for item in batch])

    # Unpack items — handle both 2-tuple and 3-tuple formats
    labels_list = [item[1] for item in batch]

    target_list = []
    for batch_idx, labels in enumerate(labels_list):
        if labels.shape[0] == 0:
            continue
        batch_col = np.full((labels.shape[0], 1), batch_idx, dtype=np.float32)
        target_list.append(np.concatenate([batch_col, labels], axis=1))

    if target_list:
        targets = torch.from_numpy(np.concatenate(target_list, axis=0))
    else:
        # Empty batch — shape must match 2 + n_rays (cx, cy, d_1..d_n) for bboxes
        from raycasted.data.etl.utils.constants import N_RAYS as _n_rays  # noqa: N811

        targets = torch.zeros((0, 4 + _n_rays), dtype=torch.float32)

    # Metadata required by validator (ori_shape, ratio_pad, im_file)
    ori_shapes = []
    ratio_pads = []
    im_files = []
    for item_idx in range(len(batch)):
        img = images[item_idx]
        h, w = img.shape[1:]  # CHW format
        ori_shapes.append(torch.tensor([h, w]))
        ratio_pads.append((torch.ones(1, 1), torch.zeros(1, 2)))  # identity transform
        im_files.append(f'tile_{item_idx:04d}.npz')

    # InstanSeg-style seed-map target for the optional direct seed loss: rasterize
    # each polygon instance, normalize per-instance distance-to-boundary, then map
    # to (edt - 0.5) * 15.
    seed_maps = []
    for labels in labels_list:
        h = w = images.shape[-1]
        mask = np.zeros((h, w), dtype=np.uint8)
        inst = np.zeros((h, w), dtype=np.int32)
        if labels.shape[0] > 0:
            n_rays = labels.shape[1] - 3
            angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
            cos_a = np.cos(angles)
            sin_a = np.sin(angles)
            for idx, ann in enumerate(labels):
                cx = float(ann[1]) * w
                cy = float(ann[2]) * h
                rays = ann[3:] * w
                xs = cx + rays * cos_a
                ys = cy + rays * sin_a
                polygon = np.stack([xs, ys], axis=1).astype(np.int32)
                cv2.fillPoly(mask, [polygon], 1)
                cv2.fillPoly(inst, [polygon], idx + 1)
        dist = cv2.distanceTransform((mask * 255).astype(np.uint8), cv2.DIST_L2, 3)
        seed = np.zeros_like(dist)
        for label in range(1, int(inst.max()) + 1):
            m = inst == label
            if m.sum() == 0:
                continue
            dmax = float(dist[m].max())
            if dmax > 0:
                seed[m] = dist[m] / dmax
        seed_maps.append(torch.from_numpy(((seed - 0.5) * 15.0)[None]))

    return {
        'img': images,
        'batch_idx': targets[:, 0],
        'cls': targets[:, 1],
        'bboxes': targets[:, 2:],  # [N, 2+n_rays] = cx, cy, d_1..d_n
        'seed_map': torch.stack(seed_maps),  # (B, 1, H, W) normalized distance-to-boundary
        'ori_shape': torch.stack(ori_shapes),
        'ratio_pad': ratio_pads,
        'im_file': im_files,
    }


def _best_epoch_callback(trainer):
    """Print best-epoch marker after each validation epoch.

    Compares current fitness to best_fitness and logs whether this epoch
    is the new best, or reminds what the best epoch was.
    """
    import logging

    logger = logging.getLogger('raycasted.train')
    epoch = trainer.epoch + 1  # 1-based
    fitness = trainer.fitness
    best = trainer.best_fitness

    if best is None or fitness is None:
        return

    if fitness >= best:
        logger.info(f'  ⭐ Epoch {epoch} — new best (fitness={fitness:.4f})')
    else:
        logger.info(f'  Best so far: fitness={best:.4f}')


def _lr_log_callback(trainer):
    """Log per-param-group learning rates at each epoch boundary.

    Critical for MuSGD which maintains separate LR schedules per param group
    (backbone, head, cls_head, aux_xy). Without this, LR divergence between
    groups is invisible and hard to debug.
    """
    from ultralytics.utils import LOGGER

    pg_lrs = [pg['lr'] for pg in trainer.optimizer.param_groups]
    pg_names = [pg.get('name', f'pg{i}') for i, pg in enumerate(trainer.optimizer.param_groups)]
    lr_str = ', '.join(f'{n}={lr:.2e}' for n, lr in zip(pg_names, pg_lrs))
    LOGGER.info(f'Epoch {trainer.epoch + 1} LR: {lr_str}')


def _end_epoch_callback(trainer):
    """Stop cleanly after a requested 1-based epoch without changing the LR schedule."""
    end_epoch = getattr(trainer, 'end_epoch', None)
    if end_epoch is not None and trainer.epoch + 1 >= end_epoch:
        LOGGER.info(
            f'Reached requested end epoch {end_epoch}; stopping after validation and checkpoint save '
            f'(scheduler remains configured for {trainer.args.epochs} epochs).'
        )
        trainer.stop = True


class RayCastTrainer(DetectionTrainer):
    """Training pipeline for RayCastED polygon detection model.

    Subclasses DetectionTrainer to build the NuLite-DETR model, use
    RayCastTileDataset for data loading, and RayCastValidator for evaluation.

    Key overrides:
        get_model()          — Head replacement + loss wiring
        get_validator()      — RayCastValidator with polygon metrics
        build_dataset()      — RayCastTileDataset from .npz tiles
        get_dataloader()     — Custom collate function
        set_model_attributes — Training metadata for inference/export
    """

    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, training_config=None, end_epoch=None):
        """Initialise RayCastTrainer with mosaic/mixup forced off.

        Args:
            cfg: Default configuration.
            overrides: Dict of parameter overrides.
            _callbacks: Callback functions.
            training_config: Dict of training settings from YAML (or None for legacy defaults).
            end_epoch: Optional 1-based epoch to stop after, without changing ``args.epochs``.
        """
        overrides = overrides or {}
        super().__init__(cfg, overrides, _callbacks)
        # Force mosaic/mixup off — they corrupt polygon targets (GAP-06)
        self.args.mosaic = 0.0
        self.args.mixup = 0.0
        self.training_config = training_config  # dict or None
        self.end_epoch = int(end_epoch) if end_epoch is not None else None
        if self.end_epoch is not None:
            if self.end_epoch < 1:
                raise ValueError('end_epoch must be at least 1')
            if self.end_epoch > int(self.args.epochs):
                raise ValueError(f'end_epoch ({self.end_epoch}) cannot exceed epochs ({self.args.epochs})')
            # Keep the custom control outside Ultralytics' args namespace so
            # checkpoints remain resumable by its strict config validator.

        self.add_callback('on_fit_epoch_end', _best_epoch_callback)
        self.add_callback('on_fit_epoch_end', _lr_log_callback)
        self.add_callback('on_train_epoch_end', _end_epoch_callback)
        self.add_callback('on_train_epoch_start', self._staged_frozen_thaw)

    def plot_training_labels(self):
        """Skip standard bbox label plotting — incompatible with raycast polygon data."""

    def plot_training_samples(self, batch, ni):
        """Skip training-batch mosaic plotting — raycast polygons (66-dim) break xywh2xyxy."""

    def build_optimizer(self, model, name='auto', lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        """Build optimizer with a MuSGD routing fix for 3D params.

        Ultralytics routes every `param.ndim >= 2` tensor to the Muon group, but
        `muon_update` only reshapes 4D conv filters to 2D before
        `zeropower_via_newtonschulz5` (which asserts `len(G.shape) == 2`). FastViT's
        `layer_scale.gamma` tensors are (C, 1, 1) 3D, so they crash MuSGD. Route
        3D params to the no-decay group (semantically correct for per-channel
        scale factors) and keep only 2D/4D tensors in the Muon group.
        """
        g = [{}, {}, {}, {}]  # optimizer parameter groups
        bn = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)  # normalization layers
        if name == 'auto':
            LOGGER.info(
                f"{colorstr('optimizer:')} 'optimizer=auto' found, "
                f"ignoring 'lr0={self.args.lr0}' and 'momentum={self.args.momentum}' and "
                f"determining best 'optimizer', 'lr0' and 'momentum' automatically... "
            )
            nc = self.data.get('nc', 10)
            lr_fit = round(0.002 * 5 / (4 + nc), 6)
            name, lr, momentum = ('MuSGD', 0.01, 0.9) if iterations > 10000 else ('AdamW', lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0

        use_muon = name == 'MuSGD'
        for module_name, module in unwrap_model(model).named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                fullname = f'{module_name}.{param_name}' if module_name else param_name
                if use_muon and param.ndim in (2, 4):
                    g[3][fullname] = param  # muon params (2D matrices / 4D conv filters)
                elif 'bias' in fullname:  # bias (no decay)
                    g[2][fullname] = param
                elif isinstance(module, bn) or 'logit_scale' in fullname or param.ndim == 3:
                    g[1][fullname] = param  # norm weight / layer_scale (no decay)
                else:  # weight (with decay)
                    g[0][fullname] = param
        if not use_muon:
            g = [x.values() for x in g[:3]]

        optimizers = {'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam', 'RMSProp', 'SGD', 'MuSGD', 'auto'}
        name = {x.lower(): x for x in optimizers}.get(name.lower())
        if name in {'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam'}:
            optim_args = dict(lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
        elif name == 'RMSProp':
            optim_args = dict(lr=lr, momentum=momentum)
        elif name == 'SGD' or name == 'MuSGD':
            optim_args = dict(lr=lr, momentum=momentum, nesterov=True)
        else:
            raise NotImplementedError(
                f"Optimizer '{name}' not found in list of available optimizers {optimizers}. "
                'Request support for addition optimizers at https://github.com/ultralytics/ultralytics.'
            )

        num_params = [len(g[0]), len(g[1]), len(g[2])]
        g[2] = {'params': g[2], **optim_args, 'param_group': 'bias'}
        g[0] = {'params': g[0], **optim_args, 'weight_decay': decay, 'param_group': 'weight'}
        g[1] = {'params': g[1], **optim_args, 'weight_decay': 0.0, 'param_group': 'bn'}
        muon, sgd = (0.2, 1.0)

        backbone_lr_scale = float((self.training_config or {}).get('backbone_lr_scale', 0.1))
        decoder_lr_scale = float((self.training_config or {}).get('decoder_lr_scale', 0.1))
        seg_enc_pre = 'seg_encoder.encoder_decoder.encoder.'
        seg_dec_pre = 'seg_encoder.encoder_decoder.'
        seg_dec0_pre = 'seg_encoder.decoder0.'

        if use_muon:
            num_params[0] = len(g[3])
            g[3] = {'params': g[3], **optim_args, 'weight_decay': decay, 'use_muon': True, 'param_group': 'muon'}
            pattern = re.compile(r'(?=.*23)(?=.*cv3)|proto\.semseg')
            g_ = []
            for x in g:
                p = x.pop('params')

                def _region(k):
                    if k.startswith(seg_enc_pre):
                        return 'enc'
                    if k.startswith(seg_dec_pre) or k.startswith(seg_dec0_pre):
                        return 'dec'
                    return 'other'

                subs = {}
                for k, v in p.items():
                    key = (bool(pattern.search(k)), _region(k))
                    subs.setdefault(key, []).append(v)
                if not subs:
                    subs[(False, 'other')] = []
                for (boosted, region), params in sorted(
                    subs.items(), key=lambda kv: (not kv[0][0], {'enc': 0, 'dec': 1, 'other': 2}[kv[0][1]])
                ):
                    mult = 3.0 if boosted else 1.0
                    if region == 'enc':
                        mult *= backbone_lr_scale
                    elif region == 'dec':
                        mult *= decoder_lr_scale
                    g_.append({'params': params, **x, 'lr': lr * mult})
            g = g_
        optimizer = getattr(optim, name, partial(MuSGD, muon=muon, sgd=sgd))(params=g)

        # Keep the oracle prior frozen until the warm-up window ends.
        seg = getattr(model, 'seg_encoder', None)
        if seg is not None:
            n_seg = sum(1 for p in seg.parameters() if p.requires_grad)
            if n_seg:
                seg.requires_grad_(False)
                LOGGER.info(f'Seg-stream freeze: {n_seg} frozen FG/BG prior params (whole run)')
        warmup = int((self.training_config or {}).get('detr_frozen_thaw_warmup_epochs', 0) or 0)
        if warmup > 0:
            self._frozen_thaw_pending = warmup
            LOGGER.info(f'Frozen-oracle staged thaw: U-Net frozen for the first {warmup} epochs')
        else:
            model.thaw_oracle_encoder()
            n = sum(1 for p in model.seg_encoder.parameters() if p.requires_grad)
            LOGGER.info(f'Frozen-oracle thaw (full U-Net, np_head frozen): {n} params trainable')

        LOGGER.info(
            f'{colorstr("optimizer:")} {type(optimizer).__name__}(lr={lr}, momentum={momentum}) with parameter groups '
            f'{num_params[1]} weight(decay=0.0), {num_params[0]} weight(decay={decay}), {num_params[2]} bias(decay=0.0)'
        )
        return optimizer

    def validate(self):
        """Mask fitness during the early warmup window (fluke-spike guard).

        DETR-style runs have bimodal early metrics: a lucky epoch where the
        conf distribution shifts past inference_conf produces a fitness spike
        (e.g. ep2 bPQ 0.235 with recall 0.03) that poisons best-epoch tracking
        and starts the EarlyStopping patience clock. Before
        ``fitness_warmup_epochs`` we run the validator directly (NOT through
        ``super().validate()``, which updates ``best_fitness`` with the real
        fitness before we could mask it) and return -inf fitness, keeping
        best_fitness/best.pt honest.
        """
        warmup = (self.training_config or {}).get('fitness_warmup_epochs', 0)
        if warmup and self.epoch < warmup:
            metrics = self.validator(self)
            if metrics is None:
                return None, None
            # Drop 'fitness' so the CSV header/rows stay consistent: the parent
            # validate() also pops it, and re-adding it here (the old behaviour)
            # made the warmup rows carry an extra column -> column misalignment.
            metrics.pop('fitness', None)
            return metrics, float('-inf')
        return super().validate()

    def optimizer_step(self):
        """Override gradient clipping to use configurable max_norm (LSP-DETR uses 0.1).

        Base class hardcodes max_norm=10.0 which is too loose for piou loss
        gradients that can explode to ~10^7 in early training (AGENTS.md #23).
        """
        self.scaler.unscale_(self.optimizer)
        tcfg = self.training_config or {}
        max_norm = tcfg.get('clip_grad', 10.0)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=max_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def _staged_frozen_thaw(self, trainer=None):
        """Thaw the frozen oracle U-Net after the warm-up window ends.

        Fires on 'on_train_epoch_start' so resumes past the boundary thaw
        immediately. ``trainer`` is ignored (ultralytics passes it to callbacks).
        """
        warmup = getattr(self, '_frozen_thaw_pending', None)
        if not warmup or self.epoch < warmup:
            return
        model = self.model
        model.thaw_oracle_encoder()
        self._frozen_thaw_pending = None
        n = sum(1 for p in model.seg_encoder.parameters() if p.requires_grad)
        LOGGER.info(f'Epoch {self.epoch + 1}: frozen-oracle thaw (full U-Net, np_head frozen): {n} params')

    def _get_nulite_detr_model(self, nc=None, weights=None, verbose=True):
        """Build the NuLite-DETR model from the training recipe."""
        tcfg = self.training_config or {}
        nc = nc if nc is not None else 5
        is_resume = weights is not None and isinstance(weights, torch.nn.Module)

        model = NuLiteRayCastDETRModel(
            nc=nc,
            n_rays=_const.N_RAYS,
            variant=tcfg.get('nulite_variant', 'fastvit_t12'),
            lambda_seg=float(tcfg.get('lambda_seg', 1.0)),
            seed_map_loss=bool(tcfg.get('detr_seed_map_loss', False)),
            ndl=int(tcfg.get('detr_ndl', 5)),
            hd=int(tcfg.get('detr_hd', 192)),
            d_ffn=int(tcfg.get('detr_d_ffn', 512)),
            grid_size=float(tcfg.get('detr_grid_size', 0.05)),
            shared_layer_groups=int(tcfg.get('detr_shared_layer_groups', 3)),
            seed_level=bool(tcfg.get('detr_seed_level', True)),
            seed_level_stride=int(tcfg.get('detr_seed_level_stride', 4)),
            seed_in_content=bool(tcfg.get('detr_seed_in_content', True)),
            no_object_weight=float(tcfg.get('detr_no_object_weight', 2.0)),
            cls_weight=float(tcfg.get('detr_cls_weight', 2.0)),
            piou_weight=float(tcfg.get('detr_piou_weight', 3.0)),
            xy_weight=float(tcfg.get('detr_xy_weight', 500.0)),
            recast=bool(tcfg.get('detr_recast', True)),
            recast_after_layer=int(tcfg.get('detr_recast_after_layer', 3)),
            recast_radius_px=float(tcfg.get('detr_recast_radius_px', 4.0)),
            seg_fg_margin_weight=float(tcfg.get('detr_seg_fg_margin_weight', 0.5)),
            seg_fg_margin=float(tcfg.get('detr_seg_fg_margin', 1.0)),
            seg_fg_radius_px=float(tcfg.get('detr_seg_fg_radius_px', 4.0)),
            viable_owner_fg_weight=float(tcfg.get('detr_viable_owner_fg_weight', 0.5)),
            viable_owner_iou=float(tcfg.get('detr_viable_owner_iou', 0.5)),
            viable_owner_margin=float(tcfg.get('detr_viable_owner_margin', 1.0)),
            verbose=verbose,
        )

        # On resume, restore full checkpoint weights.
        if is_resume:
            model.load_state_dict(weights.state_dict())

        nulite_ckpt = tcfg.get('nulite_ckpt')
        if nulite_ckpt:
            model.load_nulite_ckpt(nulite_ckpt)
            check_oracle_fold_binding(
                nulite_ckpt,
                data_yaml=getattr(self.args, 'data', None),
                allow_leak=bool(tcfg.get(ALLOW_LEAK_KEY, False)),
            )

        return model

    def get_model(self, cfg=None, weights=None, verbose=True):
        """Create the NuLite-DETR model from the training recipe."""
        tcfg = self.training_config or {}
        if tcfg.get('architecture') != 'nulite_detr':
            raise ValueError(
                f"Unsupported architecture {tcfg.get('architecture')!r}; only 'nulite_detr' is supported."
            )
        nc = self.data.get('nc') if hasattr(self, 'data') and self.data else None
        _const.configure_rays(tcfg.get('n_rays', 64))
        return self._get_nulite_detr_model(nc=nc, weights=weights, verbose=verbose)

    def get_validator(self):
        """Return RayCastValidator for polygon mAP and bPQ evaluation."""
        tcfg = self.training_config or {}
        self.loss_names = ('cls_loss', 'xy_loss', 'l1_loss', 'piou_loss', 'smooth_loss')
        if float(tcfg.get('detr_seg_fg_margin_weight', 0.0)) > 0:
            self.loss_names += ('seg_fg_margin_loss',)
        if float(tcfg.get('detr_viable_owner_fg_weight', 0.0)) > 0:
            self.loss_names += ('viable_owner_fg_loss',)
        args_copy = copy.copy(self.args)
        if 'inference_conf' in tcfg:
            args_copy.conf = tcfg['inference_conf']
        return RayCastValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=args_copy,
            _callbacks=self.callbacks,
        )

    def build_dataset(self, img_path, mode='train', batch=None):  # noqa: ARG002
        """Build RayCastTileDataset from .npz tile files.

        Args:
            img_path: Path to directory containing .npz tiles.
            mode: 'train' or 'val'.
            batch: Unused (for API compat).

        Returns:
            RayCastTileDataset instance.
        """
        # Build augmentation config for the dataset
        augment_config = {}
        if mode == 'train' and self.training_config:
            augment_config = {
                k: v
                for k, v in self.training_config.items()
                if k
                in (
                    'stain_jitter',
                    'stain_hsv_h',
                    'stain_hsv_s',
                    'stain_hsv_v',
                    'stain_blur_prob',
                    'stain_blur_sigma',
                    'scale_augment',
                    'scale_range',
                    'translate_augment',
                    'translate_range',
                )
            }

        num_classes = None
        if hasattr(self, 'model') and hasattr(self.model, 'model'):
            head = self.model.model[-1]
            if hasattr(head, 'nc'):
                num_classes = head.nc

        return RayCastTileDataset(
            data_dir=img_path,
            crop_size=self.args.imgsz,
            augment=(mode == 'train'),
            augment_config=augment_config if augment_config else None,
            num_classes=num_classes,
        )

    def get_dataloader(self, dataset_path, batch_size=16, rank=0, mode='train'):
        """Create DataLoader with raycast collate function.

        Args:
            dataset_path: Path to .npz tile directory.
            batch_size: Images per batch.
            rank: DDP process rank.
            mode: 'train' or 'val'.

        Returns:
            PyTorch DataLoader.
        """
        assert mode in {'train', 'val'}, f"Mode must be 'train' or 'val', not {mode}"
        dataset = self.build_dataset(dataset_path, mode, batch_size)

        # Validate data/model ray count match
        head = self.model.model[-1] if hasattr(self, 'model') and hasattr(self.model, 'model') else None
        if (
            head is not None
            and hasattr(head, 'n_rays')
            and hasattr(dataset, 'n_rays')
            and dataset.n_rays != head.n_rays
        ):
            raise ValueError(
                f'Data/model ray count mismatch: tiles have {dataset.n_rays} rays '
                f'but model head expects {head.n_rays}. '
                f'Re-ingest with --n-rays {head.n_rays} or train with --n-rays {dataset.n_rays}.'
            )
        return InfiniteDataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(mode == 'train'),
            num_workers=self.args.workers,
            collate_fn=_raycast_collate_fn,
            drop_last=self.args.compile and mode == 'train',
            multiprocessing_context='forkserver' if self.args.workers > 0 else None,
        )

    def preprocess_batch(self, batch):
        """Move batch tensors to device.

        Images are already float32 normalised by RayCastTileDataset,
        so no /255 division is needed.
        """
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type == 'cuda')
        return batch

    def set_model_attributes(self):
        """Set model attributes and training metadata.

        Replicates core logic from parent (nc, names, args) without
        calling set_head_attr which doesn't exist. Adds training_args
        dict needed by RayCastPredictor and ONNX export.
        """
        head = self.model.model[-1]
        self.model.nc = self.data.get('nc', getattr(self.model, 'nc', head.nc))
        assert head.nc == self.model.nc, (
            f'Head nc ({head.nc}) != data nc ({self.model.nc}). '
            f'Model YAML likely has wrong nc. Fix the YAML or pass nc to get_model().'
        )
        self.model.names = self.data.get('names', getattr(self.model, 'names', {}))
        self.model.args = self.args

        # Training metadata for inference and export
        n_rays = head.n_rays if hasattr(head, 'n_rays') else _const.N_RAYS
        strides = head.stride.tolist() if hasattr(head, 'stride') and head.stride.sum() > 0 else [4, 8, 16]
        self.model.training_args = {
            'crop_size': self.args.imgsz,
            'imgsz': self.args.imgsz,
            'nc': head.nc,
            'n_rays': n_rays,
            'strides': strides,
        }


def train(**kwargs):
    """Train a RayCastED polygon detection model.

    Convenience function that creates a RayCastTrainer and runs training.

    Args:
        **kwargs: Override arguments passed to RayCastTrainer.
            Key args: model, data, epochs, batch, imgsz.

    Returns:
        RayCastTrainer instance after training completes.
    """
    overrides = {
        'mosaic': 0.0,
        'mixup': 0.0,
        **kwargs,
    }
    trainer = RayCastTrainer(overrides=overrides)
    trainer.train()
    return trainer


if __name__ == '__main__':
    train()
