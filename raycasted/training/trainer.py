"""Standalone PyTorch trainer for NuLite-DETR (no Ultralytics dependency)."""

from __future__ import annotations

import copy
import csv
import logging
import math
import random
import re
import time
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from raycasted.data.etl.loader.raycast_dataset import RayCastTileDataset
from raycasted.data.etl.utils import constants as _const
from raycasted.model.nulite_detr_model import NuLiteRayCastDETRModel
from raycasted.model.oracle_provenance import ALLOW_LEAK_KEY, check_oracle_fold_binding
from raycasted.model.p2pnet_model import build_p2pnet
from raycasted.model.val import RayCastValidator
from raycasted.training.checkpoint import load_checkpoint
from raycasted.training.musgd import MuSGD
from raycasted.training.point_validator import PointValidator
from raycasted.training.terminal import FITNESS_METRIC_KEYS, TerminalDisplay

logger = logging.getLogger('raycasted.train')

if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format='%(message)s')


def _raycast_collate_fn(batch: list) -> dict:
    """Collate (image, labels) tuples into a batch dict for NuLite-DETR training."""
    images = torch.stack([item[0] for item in batch])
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
        targets = torch.zeros((0, 4 + _const.N_RAYS), dtype=torch.float32)

    ori_shapes, ratio_pads, im_files = [], [], []
    for item_idx in range(len(batch)):
        h, w = images[item_idx].shape[1:]
        ori_shapes.append(torch.tensor([h, w]))
        ratio_pads.append((torch.ones(1, 1), torch.zeros(1, 2)))
        im_files.append(f'tile_{item_idx:04d}.npz')

    seed_maps = []
    for labels in labels_list:
        h = w = images.shape[-1]
        mask = np.zeros((h, w), dtype=np.uint8)
        inst = np.zeros((h, w), dtype=np.int32)
        if labels.shape[0] > 0:
            n_rays = labels.shape[1] - 3
            angles = np.linspace(0, 2 * np.pi, n_rays, endpoint=False)
            cos_a, sin_a = np.cos(angles), np.sin(angles)
            for idx, ann in enumerate(labels):
                cx = float(ann[1]) * w
                cy = float(ann[2]) * h
                rays = ann[3:] * w
                polygon = np.stack([cx + rays * cos_a, cy + rays * sin_a], axis=1).astype(np.int32)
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
        'bboxes': targets[:, 2:],
        'seed_map': torch.stack(seed_maps),
        'ori_shape': torch.stack(ori_shapes),
        'ratio_pad': ratio_pads,
        'im_file': im_files,
    }


class ModelEMA:
    """Exponential moving average of model state."""

    def __init__(self, model, decay: float = 0.9999, tau: float = 2000.0, updates: int = 0):
        """Create an EMA copy of the model."""
        self.ema = copy.deepcopy(model).eval()
        self.updates = updates
        self.decay = (lambda x: decay) if tau <= 0 else (lambda x: decay * (1 - math.exp(-x / tau)))
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.enabled = True

    def update(self, model):
        """Update EMA weights from model."""
        if not self.enabled:
            return
        self.updates += 1
        d = self.decay(self.updates)
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point and k in msd:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)

    def update_attr(self, model, include=(), exclude=('process_group', 'reducer')):
        """Copy attributes from model to the EMA model."""
        if not self.enabled:
            return
        for k in include:
            if k not in exclude and hasattr(model, k):
                setattr(self.ema, k, getattr(model, k))


class EarlyStopping:
    """Simple patience-based early stopping on fitness."""

    def __init__(self, patience: int = 100):
        """Initialize stopper."""
        self.patience = patience
        self.best_fitness = None
        self.counter = 0

    def __call__(self, epoch: int, fitness) -> bool:
        """Return True when training should stop."""
        if fitness is None or not np.isfinite(float(fitness)):
            return False
        fitness = float(fitness)
        if self.best_fitness is None or fitness > self.best_fitness:
            self.best_fitness = fitness
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class RayCastTrainer:
    """Standalone NuLite-DETR trainer preserving the prior public constructor."""

    def __init__(self, cfg=None, overrides=None, _callbacks=None, training_config=None, end_epoch=None):
        """Initialize trainer arguments and output directories."""
        self.training_config = dict(training_config or {})
        self.end_epoch = int(end_epoch) if end_epoch is not None else None
        overrides = dict(overrides or {})

        defaults = dict(
            model=None,
            data=None,
            epochs=100,
            batch=16,
            imgsz=640,
            workers=8,
            device='cpu',
            amp=False,
            val=True,
            plots=False,
            save=True,
            project='runs/train',
            name='train',
            exist_ok=False,
            verbose=True,
            optimizer='auto',
            lr0=0.01,
            lrf=0.01,
            momentum=0.937,
            decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            nbs=64,
            cos_lr=False,
            patience=100,
            pretrained=True,
            resume=False,
            seed=0,
            deterministic=True,
            single_cls=False,
            conf=0.001,
            iou=0.7,
            max_det=300,
            half=False,
            rect=False,
            compile=False,
            save_period=-1,
            close_mosaic=0,
            freeze=None,
            time=None,
            cache=False,
            task='detect',
            split='val',
        )
        for key in ('epochs', 'batch', 'imgsz', 'workers', 'device', 'optimizer', 'lr0',
                    'decay', 'nbs', 'momentum', 'warmup_epochs', 'cos_lr', 'patience',
                    'seed', 'amp'):
            if key in self.training_config:
                defaults[key] = self.training_config[key]
        defaults.update(overrides)
        self.args = SimpleNamespace(**defaults)
        self.args.epochs = int(self.args.epochs)
        self.epochs = self.args.epochs
        if self.end_epoch is not None:
            if self.end_epoch < 1:
                raise ValueError('end_epoch must be at least 1')
            if self.end_epoch > self.epochs:
                raise ValueError(f'end_epoch ({self.end_epoch}) cannot exceed epochs ({self.epochs})')
        self.batch_size = int(self.args.batch)

        self.model = None
        self.data = None
        self.val_loader = None
        self.train_loader = None
        self.optimizer = None
        self.scheduler = None
        self.ema = None
        self.scaler = None
        self.validator = None
        self.start_epoch = 0
        self.epoch = 0
        self.stop = False
        self.best_fitness = None
        self.fitness = None
        self.metrics = {}
        self.lr = {}
        self.loss_items = None
        self.loss = torch.tensor(0.0)
        self.tloss = None
        self.amp = False
        self.device = torch.device('cpu')
        self.callbacks = {}
        for name, fn in (_callbacks or {}).items() if isinstance(_callbacks, dict) else []:
            self.callbacks.setdefault(name, []).append(fn)
        self._frozen_thaw_pending = None
        self._results_header = None
        self._start_time = time.time()
        self._epoch_time = 0.0
        self._val_time = 0.0
        self.terminal = None
        self._new_best = False
        self._train_loss_sum = 0.0
        self._train_batches = 0
        self.train_loss = 0.0
        arch = self.training_config.get('architecture', 'nulite_detr')
        default_fitness = {'detF1': 0.5, 'clsF1': 0.5} if arch == 'p2pnet' else {'mAP50': 0.3, 'bPQ': 0.7}
        self.fitness_weights = dict(self.training_config.get('fitness_weights') or default_fitness)
        unknown_weights = [k for k in self.fitness_weights if k not in FITNESS_METRIC_KEYS]
        if unknown_weights:
            raise ValueError(f"Unknown fitness metric(s): {', '.join(unknown_weights)}")
        if not any(float(v) != 0 for v in self.fitness_weights.values()):
            raise ValueError('fitness_weights must contain at least one non-zero weight')

        self.loss_names = self._make_loss_names()
        self.save_dir = self._resolve_save_dir()
        self.wdir = self.save_dir / 'weights'
        self.wdir.mkdir(parents=True, exist_ok=True)

    def _make_loss_names(self):
        """Build loss column names matching model.loss item ordering."""
        if self.training_config.get('architecture') == 'p2pnet':
            names = ['cls_loss', 'reg_loss']
            if self.training_config.get('p2pnet_aux_one_to_many'):
                names += ['aux_cls_loss', 'aux_reg_loss']
            if self.training_config.get('p2pnet_pass2'):
                names += ['ray_loss', 'piou_loss']
            return tuple(names)
        names = ('cls_loss', 'xy_loss', 'l1_loss', 'piou_loss', 'smooth_loss')
        if float(self.training_config.get('detr_seg_fg_margin_weight', 0.0)) > 0:
            names += ('seg_fg_margin_loss',)
        if float(self.training_config.get('detr_viable_owner_fg_weight', 0.0)) > 0:
            names += ('viable_owner_fg_loss',)
        return names

    def _resolve_save_dir(self) -> Path:
        """Resolve the output directory, reusing the resumed checkpoint's run."""
        if self.args.resume and isinstance(self.args.model, (str, Path)) and str(self.args.model).endswith('.pt'):
            ckpt_path = Path(self.args.model).resolve()
            run_dir = ckpt_path.parent.parent if ckpt_path.parent.name == 'weights' else ckpt_path.parent
            if run_dir.exists():
                return run_dir
        root = Path(self.args.project)
        name = self.args.name or 'train'
        if self.args.exist_ok:
            return root / name
        candidate = root / name
        if not candidate.exists():
            return candidate
        i = 2
        while (root / f'{name}{i}').exists():
            i += 1
        return root / f'{name}{i}'

    def add_callback(self, event: str, fn):
        """Register a callback."""
        self.callbacks.setdefault(event, []).append(fn)

    def _run_callbacks(self, event: str):
        """Run registered callbacks."""
        for fn in self.callbacks.get(event, []):
            fn(self)

    def _resolve_device(self):
        """Resolve the requested device string to a torch.device."""
        raw = self.args.device
        if raw in (None, '', 'cpu'):
            return torch.device('cpu')
        if isinstance(raw, torch.device):
            return raw
        if isinstance(raw, int):
            return torch.device('cuda', raw)
        text = str(raw)
        if text.startswith('cuda'):
            return torch.device(text if ':' in text else f'cuda:{text.split(":")[-1] or 0}')
        if ',' in text:
            text = text.split(',')[0]
        if text.isdigit():
            return torch.device('cuda', int(text))
        return torch.device(text)

    def _load_data(self):
        """Load data.yaml and resolve train/val split directories."""
        import yaml

        path = Path(self.args.data)
        data = yaml.safe_load(path.read_text())
        if not isinstance(data, dict):
            raise ValueError(f'Invalid data YAML: {path}')
        base = path.parent
        for key in ('train', 'val'):
            value = data.get(key)
            if value is None:
                continue
            p = Path(value)
            if not p.is_absolute():
                candidate = base / p
                if candidate.exists():
                    value = str(candidate)
            data[key] = value
        data.setdefault('nc', len(data.get('names', {})))
        data.setdefault('names', {i: str(i) for i in range(int(data['nc']))})
        data.setdefault('channels', 3)
        self.data = data
        return data

    def get_model(self, cfg=None, weights=None, verbose: bool = True):
        """Create the NuLite-DETR model from the training recipe."""
        tcfg = self.training_config
        arch = tcfg.get('architecture')
        nc = self.data.get('nc') if self.data else None
        _const.configure_rays(int(tcfg.get('n_rays', 64)))
        if arch == 'p2pnet':
            return self._get_p2pnet_model(nc=nc, weights=weights)
        if arch != 'nulite_detr':
            raise ValueError(
                f"Unsupported architecture {arch!r}; use 'nulite_detr' or 'p2pnet'."
            )
        return self._get_nulite_detr_model(nc=nc, weights=weights, verbose=verbose)

    def _get_p2pnet_model(self, nc=None, weights=None):
        """Build the DPA-P2PNet point model."""
        model = build_p2pnet(self.training_config, nc=nc if nc is not None else 5,
                             imgsz=int(self.args.imgsz))
        if isinstance(weights, torch.nn.Module):
            state = weights.state_dict()
            try:
                model.load_state_dict(state)
            except RuntimeError:
                model.load_state_dict(state, strict=False)
        return model

    def _get_nulite_detr_model(self, nc=None, weights=None, verbose: bool = True):
        """Build the NuLite-DETR model and load optional weights/oracle."""
        tcfg = self.training_config
        nc = nc if nc is not None else 5
        is_resume = isinstance(weights, torch.nn.Module)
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

    def set_model_attributes(self):
        """Attach dataset metadata and training args to model."""
        if self.training_config.get('architecture') == 'p2pnet':
            self.model.nc = self.data.get('nc', getattr(self.model, 'nc', 5))
            self.model.names = self.data.get('names', getattr(self.model, 'names', {}))
            self.model.args = self.args
            self.model.training_args = {
                'crop_size': self.args.imgsz,
                'imgsz': self.args.imgsz,
                'nc': self.model.nc,
                'n_rays': _const.N_RAYS,
                'strides': [4, 8, 16],
            }
            return
        head = self.model.model[-1]
        self.model.nc = self.data.get('nc', getattr(self.model, 'nc', head.nc))
        assert head.nc == self.model.nc, (
            f'Head nc ({head.nc}) != data nc ({self.model.nc}). '
            'Model YAML likely has wrong nc. Fix the YAML or pass nc to get_model().'
        )
        self.model.names = self.data.get('names', getattr(self.model, 'names', {}))
        self.model.args = self.args
        n_rays = head.n_rays if hasattr(head, 'n_rays') else _const.N_RAYS
        strides = head.stride.tolist() if hasattr(head, 'stride') and head.stride.sum() > 0 else [4, 8, 16]
        self.model.training_args = {
            'crop_size': self.args.imgsz,
            'imgsz': self.args.imgsz,
            'nc': head.nc,
            'n_rays': n_rays,
            'strides': strides,
        }

    def build_dataset(self, img_path, mode: str = 'train', batch=None):
        """Build RayCastTileDataset from .npz tiles."""
        augment_config = {}
        if mode == 'train' and self.training_config:
            allowed = (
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
            augment_config = {k: v for k, v in self.training_config.items() if k in allowed}
        num_classes = getattr(self.model, 'nc', None) if self.model is not None else None
        if num_classes is None and self.model is not None and hasattr(self.model, 'model') and len(self.model.model):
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
        """Build a finite PyTorch DataLoader with raycast collate."""
        assert mode in {'train', 'val'}, f"Mode must be 'train' or 'val', not {mode}"
        dataset = self.build_dataset(dataset_path, mode, batch_size)
        if self.model is not None and hasattr(self.model, 'model') and len(self.model.model):
            head = self.model.model[-1]
            if (
                head is not None
                and hasattr(head, 'n_rays')
                and hasattr(dataset, 'n_rays')
                and dataset.n_rays != head.n_rays
            ):
                raise ValueError(
                    f'Data/model ray count mismatch: tiles have {dataset.n_rays} rays '
                    f'but model head expects {head.n_rays}.'
                )
        return DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=(mode == 'train'),
            num_workers=int(self.args.workers),
            collate_fn=_raycast_collate_fn,
            drop_last=bool(self.args.compile and mode == 'train'),
            multiprocessing_context='forkserver' if int(self.args.workers) > 0 else None,
        )

    def preprocess_batch(self, batch):
        """Move batch tensors to the training device."""
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(self.device, non_blocking=self.device.type == 'cuda')
        return batch

    def build_optimizer(self, model, name='auto', lr=0.01, momentum=0.9, decay=0.0005, iterations=1e5):
        """Build optimizer with MuSGD parameter-group routing and LR scaling."""
        g = [{}, {}, {}, {}]
        bn = tuple(v for k, v in nn.__dict__.items() if 'Norm' in k)
        if name == 'auto':
            nc = self.data.get('nc', 10)
            lr_fit = round(0.002 * 5 / (4 + nc), 6)
            name, lr, momentum = ('MuSGD', 0.01, 0.9) if iterations > 10000 else ('AdamW', lr_fit, 0.9)
            self.args.warmup_bias_lr = 0.0
        use_muon = name == 'MuSGD'
        skip_frozen = self.training_config.get('architecture') == 'p2pnet'
        for module_name, module in model.named_modules():
            for param_name, param in module.named_parameters(recurse=False):
                if skip_frozen and not param.requires_grad:
                    continue
                fullname = f'{module_name}.{param_name}' if module_name else param_name
                if use_muon and param.ndim in (2, 4):
                    g[3][fullname] = param
                elif 'bias' in fullname:
                    g[2][fullname] = param
                elif isinstance(module, bn) or 'logit_scale' in fullname or param.ndim == 3:
                    g[1][fullname] = param
                else:
                    g[0][fullname] = param
        if not use_muon:
            g = [list(x.values()) for x in g[:3]]

        canonical = {x.lower(): x for x in ['Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam', 'RMSProp', 'SGD', 'MuSGD']}
        name = canonical.get(str(name).lower())
        if name is None:
            raise NotImplementedError(f"Optimizer '{name}' not supported")
        if name in {'Adam', 'Adamax', 'AdamW', 'NAdam', 'RAdam'}:
            optim_args = dict(lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
        elif name == 'RMSProp':
            optim_args = dict(lr=lr, momentum=momentum)
        else:
            optim_args = dict(lr=lr, momentum=momentum, nesterov=True)

        num_params = [len(g[0]), len(g[1]), len(g[2])]
        g[2] = {'params': g[2], **optim_args, 'param_group': 'bias'}
        g[0] = {'params': g[0], **optim_args, 'weight_decay': decay, 'param_group': 'weight'}
        g[1] = {'params': g[1], **optim_args, 'weight_decay': 0.0, 'param_group': 'bn'}
        muon, sgd = (0.2, 1.0)
        if use_muon:
            num_params[0] = len(g[3])
            g[3] = {'params': g[3], **optim_args, 'weight_decay': decay, 'use_muon': True, 'param_group': 'muon'}
            pattern = re.compile(r'(?=.*23)(?=.*cv3)|proto\.semseg')
            g_ = []
            for x in g:
                p = x.pop('params')
                def _region(k):
                    if k.startswith('seg_encoder.encoder_decoder.encoder.'):
                        return 'enc'
                    if k.startswith('seg_encoder.encoder_decoder.') or k.startswith('seg_encoder.decoder0.'):
                        return 'dec'
                    return 'other'
                subs = {}
                for k, v in p.items():
                    subs.setdefault((bool(pattern.search(k)), _region(k)), []).append(v)
                if not subs:
                    subs[(False, 'other')] = []
                for (boosted, region), params in sorted(
                    subs.items(), key=lambda kv: (not kv[0][0], {'enc': 0, 'dec': 1, 'other': 2}[kv[0][1]])
                ):
                    mult = 3.0 if boosted else 1.0
                    if region == 'enc':
                        mult *= float(self.training_config.get('backbone_lr_scale', 0.1))
                    elif region == 'dec':
                        mult *= float(self.training_config.get('decoder_lr_scale', 0.1))
                    g_.append({'params': params, **x, 'lr': lr * mult})
            g = g_
        optimizer = MuSGD(params=g, muon=muon, sgd=sgd) if name == 'MuSGD' else getattr(optim, name)(params=g)

        seg = getattr(model, 'seg_encoder', None)
        if seg is not None and any(p.requires_grad for p in seg.parameters()):
            seg.requires_grad_(False)
        warmup = int(self.training_config.get('detr_frozen_thaw_warmup_epochs', 0) or 0)
        if hasattr(model, 'thaw_oracle_encoder'):
            if warmup > 0:
                self._frozen_thaw_pending = warmup
            else:
                model.thaw_oracle_encoder()
        logger.info(
            '%s(lr=%s, momentum=%s) groups: %s weight(0), %s weight(%s), %s bias(0)',
            type(optimizer).__name__, lr, momentum, num_params[1], num_params[0], decay, num_params[2],
        )
        return optimizer

    def _setup_scheduler(self):
        """Create the LR schedule for the configured architecture."""
        if self.training_config.get('architecture') == 'p2pnet':
            milestones = list(self.training_config.get('p2pnet_milestones', [100]))
            gamma = float(self.training_config.get('p2pnet_gamma', 0.1))
            self.scheduler = optim.lr_scheduler.MultiStepLR(
                self.optimizer, milestones=milestones, gamma=gamma
            )
            self.lf = lambda x: 1.0
            return
        lrf = float(self.args.lrf)
        if self.args.cos_lr:
            self.lf = lambda x: max((1 - math.cos(x * math.pi / self.epochs)) / 2, 0) * (lrf - 1) + 1
        else:
            self.lf = lambda x: max(1 - x / self.epochs, 0) * (1 - lrf) + lrf
        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=self.lf)

    def get_validator(self):
        """Build the validator for the configured architecture."""
        if self.training_config.get('architecture') == 'p2pnet':
            return PointValidator(
                self.val_loader,
                save_dir=self.save_dir,
                args=self.args,
                val_parquet=self.training_config.get('p2pnet_val_parquet'),
                pq_every=int(self.training_config.get('p2pnet_pq_every', 1) or 1),
            )
        args_copy = copy.copy(self.args)
        if 'inference_conf' in self.training_config:
            args_copy.conf = self.training_config['inference_conf']
        args_copy.plots = False
        args_copy.half = False
        return RayCastValidator(
            self.val_loader,
            save_dir=self.save_dir,
            args=args_copy,
        )

    def _setup_train(self):
        """Build model, loaders, optimizer, scheduler, EMA, validator, resume state."""
        self._load_data()
        self.device = self._resolve_device()
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but not available')
        ckpt = None
        if isinstance(self.model, torch.nn.Module):
            pass
        elif self.args.resume and self.args.model:
            ckpt = load_checkpoint(self.args.model, map_location='cpu')
            weights = ckpt.get('ema') or ckpt.get('model')
            self.model = self.get_model(weights=weights, verbose=self.args.verbose)
        elif isinstance(self.args.model, str) and self.args.model.endswith('.pt') and self.args.model != 'nulite_detr':
            ckpt = load_checkpoint(self.args.model, map_location='cpu')
            weights = ckpt.get('ema') or ckpt.get('model') if isinstance(ckpt, dict) else ckpt
            self.model = self.get_model(weights=weights, verbose=self.args.verbose)
        else:
            self.model = self.get_model(weights=None, verbose=self.args.verbose)
        self.model = self.model.to(self.device)
        self.set_model_attributes()

        self.train_loader = self.get_dataloader(
            self.data['train'], batch_size=self.batch_size, mode='train'
        )
        self.val_loader = self.get_dataloader(
            self.data['val'], batch_size=self.batch_size * 2, mode='val'
        )
        self.accumulate = max(round(int(self.args.nbs) / max(self.batch_size, 1)), 1)
        weight_decay = float(self.args.decay) * self.batch_size * self.accumulate / max(int(self.args.nbs), 1)
        iterations = math.ceil(
            len(self.train_loader.dataset) / max(self.batch_size, int(self.args.nbs))
        ) * int(self.args.epochs)
        self.optimizer = self.build_optimizer(
            self.model,
            name=self.args.optimizer,
            lr=float(self.args.lr0),
            momentum=float(self.args.momentum),
            decay=weight_decay,
            iterations=iterations,
        )
        self._setup_scheduler()
        arch = self.training_config.get('architecture', 'nulite_detr')
        ema_decay = float(self.training_config.get(
            'p2pnet_ema_decay', self.training_config.get('ema_decay', 0.9999)
        ))
        ema_tau = 0.0 if arch == 'p2pnet' else float(self.training_config.get('ema_tau', 2000.0))
        self.ema = ModelEMA(self.model, decay=ema_decay, tau=ema_tau)
        self.validator = self.get_validator()
        self.amp = bool(self.args.amp) and self.device.type == 'cuda'
        self.scaler = torch.amp.GradScaler('cuda', enabled=self.amp)
        self.stopper = EarlyStopping(patience=int(self.args.patience))
        if ckpt is not None and self.args.resume:
            state = ckpt.get('optimizer')
            if state is not None:
                try:
                    self.optimizer.load_state_dict(state)
                except Exception as exc:
                    logger.warning('Could not load optimizer state on resume: %s', exc)
            self.start_epoch = int(ckpt.get('epoch', -1)) + 1
            self.best_fitness = ckpt.get('best_fitness')
            if self.ema is not None and ckpt.get('ema') is not None:
                try:
                    self.ema.ema.load_state_dict(ckpt['ema'].state_dict())
                    self.ema.updates = int(ckpt.get('updates', 0))
                except Exception:
                    pass
        self.scheduler.last_epoch = self.start_epoch - 1
        self.accumulate = max(1, round(int(self.args.nbs) / max(self.batch_size, 1)))
        self.loss_items = torch.zeros(len(self.loss_names), device=self.device)
        self.loss = torch.zeros_like(self.loss_items)
        self.model.train()
        if self.args.seed is not None:
            random.seed(int(self.args.seed))
            np.random.seed(int(self.args.seed))
            torch.manual_seed(int(self.args.seed))

    def _staged_frozen_thaw(self):
        """Thaw oracle U-Net after the configured warmup epochs."""
        if not hasattr(self.model, 'thaw_oracle_encoder'):
            return
        warmup = self._frozen_thaw_pending
        if not warmup or self.epoch < warmup:
            return
        self.model.thaw_oracle_encoder()
        self.model.train()
        self._frozen_thaw_pending = None
        n = sum(1 for p in self.model.seg_encoder.parameters() if p.requires_grad)
        logger.info('Epoch %d: frozen-oracle thaw (full U-Net, np_head frozen): %d params', self.epoch + 1, n)

    def label_loss_items(self, loss_items, prefix: str = 'train'):
        """Format loss items as metric dict."""
        if loss_items is None:
            return {}
        vals = loss_items.detach().cpu().tolist() if isinstance(loss_items, torch.Tensor) else list(loss_items)
        if not isinstance(vals, list):
            vals = [vals]
        return {f'{prefix}/{name}': float(val) for name, val in zip(self.loss_names, vals)}

    def optimizer_step(self):
        """Apply one optimizer step with clipping and EMA update."""
        if self.amp:
            self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=float(self.training_config.get('clip_grad', 10.0))
        )
        if self.amp:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def _validation_progress(self, done: int, total: int):
        """Forward validation progress to the terminal display."""
        if self.terminal is not None:
            self.terminal.update_validation(done, total)

    def _compute_fitness(self, metrics: dict) -> float:
        """Compute fitness from configured metric weights."""
        total = 0.0
        present = False
        for name, weight in self.fitness_weights.items():
            key = FITNESS_METRIC_KEYS[name]
            value = metrics.get(key)
            if value is not None:
                total += float(weight) * float(value)
                present = True
        return total if present else float('-inf')

    def validate(self):
        """Run validation and update best_fitness unless in warmup guard window."""
        metrics = self.validator(self, progress=self._validation_progress)
        if metrics is None:
            return None, None
        metrics.pop('fitness', None)
        self._new_best = False
        warmup = float(self.training_config.get('fitness_warmup_epochs', 0) or 0)
        if warmup and self.epoch < warmup:
            return metrics, float('-inf')
        fitness = self._compute_fitness(metrics)
        if math.isfinite(fitness) and (self.best_fitness is None or self.best_fitness < fitness):
            self.best_fitness = fitness
            self._new_best = True
        return metrics, fitness

    def _read_results_csv(self):
        """Read existing results.csv rows."""
        path = self.save_dir / 'results.csv'
        if not path.exists():
            return {}
        with path.open() as f:
            return {row.get('epoch', ''): row for row in csv.DictReader(f)}

    def save_metrics(self, metrics: dict):
        """Append one row to results.csv."""
        path = self.save_dir / 'results.csv'
        fitness = self.fitness if self.fitness is not None and math.isfinite(float(self.fitness)) else ''
        best = self.best_fitness if self.best_fitness is not None and math.isfinite(float(self.best_fitness)) else ''
        row = {
            'epoch': self.epoch + 1,
            'time': round(self._epoch_time, 4),
            'train_time': round(self._epoch_time, 4),
            'val_time': round(self._val_time, 4),
            'total_time': round(self._epoch_time + self._val_time, 4),
            'train_loss': round(float(self.train_loss), 6),
            'fitness': fitness,
            'best_fitness': best,
            **self.label_loss_items(self.tloss, prefix='train'),
            **metrics,
            **{f'lr/pg{i}': pg['lr'] for i, pg in enumerate(self.optimizer.param_groups)},
        }
        if not path.exists():
            self._results_header = list(row.keys())
            with path.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self._results_header)
                writer.writeheader()
                writer.writerow(row)
        else:
            if self._results_header is None:
                with path.open() as f:
                    self._results_header = next(csv.reader(f))
            for key in self._results_header:
                row.setdefault(key, '')
            with path.open('a', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=self._results_header, extrasaction='ignore')
                writer.writerow(row)

    def save_model(self):
        """Save last.pt, best.pt, and optional periodic checkpoint."""
        self.wdir.mkdir(parents=True, exist_ok=True)
        payload = {
            'epoch': self.epoch,
            'best_fitness': self.best_fitness,
            'model': copy.deepcopy(self.model).half(),
            'ema': copy.deepcopy(self.ema.ema).half() if self.ema else None,
            'updates': self.ema.updates if self.ema else 0,
            'optimizer': self.optimizer.state_dict(),
            'scaler': self.scaler.state_dict(),
            'train_args': vars(self.args),
            'training_config': self.training_config,
            'train_metrics': {**self.metrics, 'fitness': self.fitness} if isinstance(self.metrics, dict) else {},
            'date': datetime.now().isoformat(),
            'version': self.training_config.get('architecture', 'nulite-detr'),
        }
        last = self.wdir / 'last.pt'
        torch.save(payload, last)
        if (
            self.fitness is not None
            and self.best_fitness is not None
            and self.fitness == self.best_fitness
            and self.fitness > float('-inf')
        ):
            torch.save(payload, self.wdir / 'best.pt')
        period = int(self.args.save_period)
        if period > 0 and self.epoch % period == 0:
            torch.save(payload, self.wdir / f'last_ep{self.epoch}.pt')

    def train(self):
        """Run the training loop."""
        self._setup_train()
        params = sum(p.numel() for p in self.model.parameters())
        arch = self.training_config.get('architecture', 'nulite_detr')
        print(
            f'{arch} | {self.device} | {params / 1e6:.2f}M params | '
            f'train {len(self.train_loader.dataset)} | val {len(self.val_loader.dataset)} | '
            f'epochs {self.start_epoch + 1}-{self.epochs}',
            flush=True,
        )
        self.terminal = TerminalDisplay(
            self.save_dir / 'results.csv',
            self.training_config,
            self.epochs,
            start_epoch=self.start_epoch,
        )
        nb = max(len(self.train_loader), 1)
        nw = max(round(float(self.args.warmup_epochs) * nb), 100) if float(self.args.warmup_epochs) > 0 else -1
        self.optimizer.zero_grad()
        epoch = self.start_epoch
        last_opt_step = -1
        self._start_time = time.time()
        logger.info('Starting training for %d epochs...', self.epochs)
        while True:
            self.epoch = epoch
            epoch_start = time.time()
            self._run_callbacks('on_train_epoch_start')
            self._staged_frozen_thaw()
            with warnings.catch_warnings(), torch.no_grad():
                warnings.simplefilter('ignore')
                self.scheduler.step()
            self.model.train()
            if hasattr(self.model, 'set_progress'):
                self.model.set_progress(epoch, self.epochs)
            self.tloss = None
            self._train_loss_sum = 0.0
            self._train_batches = 0
            self.terminal.begin_epoch(epoch + 1, self.epochs)
            for i, batch in enumerate(self.train_loader):
                self._run_callbacks('on_train_batch_start')
                ni = i + nb * epoch
                if ni <= nw:
                    xi = [0, nw]
                    target_accumulate = int(self.args.nbs) / max(self.batch_size, 1)
                    self.accumulate = max(1, int(np.interp(ni, xi, [1, target_accumulate]).round()))
                    for pg in self.optimizer.param_groups:
                        pg['lr'] = float(np.interp(
                            ni,
                            xi,
                            [
                                float(self.args.warmup_bias_lr) if pg.get('param_group') == 'bias' else 0.0,
                                pg['initial_lr'] * self.lf(epoch),
                            ],
                        ))
                        if 'momentum' in pg:
                            pg['momentum'] = float(np.interp(
                                ni, xi, [float(self.args.warmup_momentum), float(self.args.momentum)]
                            ))
                batch = self.preprocess_batch(batch)
                if self.amp:
                    with torch.autocast('cuda', dtype=torch.float16):
                        loss, self.loss_items = self.model.loss(batch)
                else:
                    loss, self.loss_items = self.model.loss(batch)
                self.loss = loss.sum()
                self._train_loss_sum += float(self.loss.detach())
                self._train_batches += 1
                self.train_loss = self._train_loss_sum / max(self._train_batches, 1)
                self.terminal.update_train(epoch + 1, i + 1, nb, self.train_loss, epoch_start)
                self.tloss = (
                    self.loss_items.detach()
                    if self.tloss is None
                    else (self.tloss * i + self.loss_items.detach()) / (i + 1)
                )
                if self.amp:
                    self.scaler.scale(self.loss).backward()
                else:
                    self.loss.backward()
                if ni - last_opt_step >= self.accumulate:
                    self.optimizer_step()
                    last_opt_step = ni
                self._run_callbacks('on_train_batch_end')
                if self.stop:
                    break
            self._epoch_time = time.time() - epoch_start
            self.lr = {f'lr/pg{i}': pg['lr'] for i, pg in enumerate(self.optimizer.param_groups)}
            self._run_callbacks('on_train_epoch_end')
            if self.ema:
                self.ema.update_attr(self.model, include=['yaml', 'nc', 'args', 'names', 'stride'])
            final_epoch = epoch + 1 >= self.epochs
            requested_stop = self.end_epoch is not None and epoch + 1 >= self.end_epoch
            self.metrics = {}
            self.fitness = None
            self._new_best = False
            self._val_time = 0.0
            if self.args.val or final_epoch or requested_stop or self.stop:
                val_start = time.time()
                self.metrics, self.fitness = self.validate()
                self._val_time = time.time() - val_start
            row_values = self.terminal.values_from_metrics(
                self.metrics,
                self.train_loss,
                self._epoch_time,
                self.best_fitness if self.best_fitness is not None and math.isfinite(float(self.best_fitness)) else '',
                val_time=self._val_time,
                total_time=self._epoch_time + self._val_time,
                lr=self.optimizer.param_groups[0]['lr'],
            )
            self.terminal.complete_epoch(epoch + 1, row_values, star=self._new_best)
            self.save_metrics(self.metrics)
            self.stop |= self.stopper(epoch + 1, self.fitness) or final_epoch or requested_stop
            if self.args.save or final_epoch:
                self.save_model()
            self._run_callbacks('on_fit_epoch_end')
            if requested_stop:
                logger.info(
                    'Reached requested end epoch %d; stopping after validation and checkpoint save '
                    '(scheduler remains configured for %d epochs).', self.end_epoch, self.epochs,
                )
            if self.stop:
                break
            epoch += 1
        self.terminal.close()
        logger.info('Training complete after %d epochs in %.2fs', self.epoch + 1, time.time() - self._start_time)
        return self


def train(**kwargs):
    """Create a trainer from keyword overrides and run training."""
    training_config = kwargs.pop('training_config', None)
    end_epoch = kwargs.pop('end_epoch', None)
    overrides = {'mosaic': 0.0, 'mixup': 0.0, **kwargs}
    trainer = RayCastTrainer(overrides=overrides, training_config=training_config, end_epoch=end_epoch)
    trainer.train()
    return trainer
