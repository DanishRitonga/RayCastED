"""NuLite encoder-decoder + auxiliary segmentation modules.

FastViT (timm) encoder with a NuLite-style ConvTranspose2d decoder that
exposes multi-scale detection features (strides 4/8/16) plus a full-resolution
segmentation feature. The NP (nuclei presence) head produces a binary mask used
as a SAM-style self-prompt conditioning detection features.

NuLite reference: Tommasino et al., Biomedical Signal Processing and Control
(2026). The decoder uses the NuLite convention (Conv2d->BN->ReLU), not the YOLO
SiLU convention, for pretrained-weight compatibility.
"""

import torch
import torch.nn as nn


class _ConvBlock(nn.Module):
    """Conv2d (bias) -> BN -> ReLU -> Dropout, mirroring NuLite's Conv2DBlock.

    NuLite reference (models/utils.py:4): Conv2d(bias=True, k=3, stride=1,
    padding=1) -> BatchNorm2d -> ReLU(inplace) -> Dropout(drop_rate). The
    state-dict layout (``self.block = Sequential(conv, bn, relu, dropout)``)
    must be kept identical so NuLite-pretrained decoder weights load.

    When ``separable=True`` the conv is replaced by a depthwise-separable
    factorization (MobileNet-style): 3x3 depthwise (groups=in) -> BN -> ReLU
    -> 1x1 pointwise -> BN -> ReLU -> Dropout. This preserves per-channel 3x3
    spatial mixing while cutting params from ``in*out*9`` to ``9*in + in*out``.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        dropout: float = 0.0,
        separable: bool = False,
    ):
        super().__init__()
        self.separable = separable
        if separable:
            self.block = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size,
                    stride=1,
                    padding=(kernel_size - 1) // 2,
                    groups=in_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(in_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(in_channels, out_channels, 1, stride=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
        else:
            self.block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=(kernel_size - 1) // 2),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply conv-BN-ReLU-dropout."""
        return self.block(x)


def _resolve_timm_name(variant: str) -> str:
    """Return a full timm checkpoint name for an encoder variant.

    Bare FastViT-style variants (``fastvit_t8``) expand to their Apple
    pretrained checkpoint. Any name that already carries a tag
    (``edgenext_xx_small.in1k``) is passed through untouched.
    """
    return variant if '.' in variant else f'{variant}.apple_in1k'


class NuLiteEncoderDecoder(nn.Module):
    """FastViT encoder + NuLite 5-block upsample decoder.

    Exposes:
        b3 (stride 4, 64ch)  — P2 detection feature source
        b4 (stride 8, 128ch) — P3 detection feature source
        b5 (stride 16, 256ch) — P4 detection feature source
        b1 (stride 1, 64ch)  — full-resolution segmentation feature
    """

    def __init__(
        self,
        variant: str = 'fastvit_s12',
        pretrained: bool = True,
        separable_decoder: bool = False,
    ):
        import timm

        super().__init__()
        self.separable_decoder = separable_decoder
        self.encoder = timm.create_model(_resolve_timm_name(variant), features_only=True, pretrained=pretrained)
        dims = list(self.encoder.feature_info.channels())  # [64, 128, 256, 512] for s12
        self.embed_dims = dims
        # dims order: stride4 -> stride32; decoder consumes reversed (coarse -> fine)
        e3, e2, e1, e0 = dims  # 64, 128, 256, 512

        # NuLite create_upsampling_branch (models/nulite.py:188-264), exact channels.
        self.bottleneck_upsampler = nn.Sequential(
            _ConvBlock(e0, e1, separable=separable_decoder),
            nn.ConvTranspose2d(e1, e1, kernel_size=2, stride=2),
        )
        self.decoder4_upsampler = nn.Sequential(
            _ConvBlock(2 * e1, e1, separable=separable_decoder),
            _ConvBlock(e1, e2, separable=separable_decoder),
            nn.ConvTranspose2d(e2, e2, kernel_size=2, stride=2),
        )
        self.decoder3_upsampler = nn.Sequential(
            _ConvBlock(2 * e2, e2, separable=separable_decoder),
            _ConvBlock(e2, e3, separable=separable_decoder),
            nn.ConvTranspose2d(e3, e3, kernel_size=2, stride=2),
        )
        self.decoder2_upsampler = nn.Sequential(
            _ConvBlock(2 * e3, e3, separable=separable_decoder),
            nn.ConvTranspose2d(e3, e3, kernel_size=2, stride=2),
        )
        self.decoder1_upsampler = nn.Sequential(
            _ConvBlock(e3, e3, separable=separable_decoder),
            nn.ConvTranspose2d(e3, e3, kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor, collect_fusion: bool = False) -> dict:
        """Encode and upsample, returning the multi-scale features.

        With ``collect_fusion=True`` the dict additionally carries the raw
        fusion tensors tapped for detection adapters (pre-ConvBlock):
        ``fuse5`` = z4, ``fuse4`` = cat([z3, b5]), ``fuse3`` = cat([z2, b4]).
        """
        feats = list(self.encoder(x))  # [st4, st8, st16, st32]
        z4, z3, z2, z1 = feats[::-1]
        fuse5 = z4
        b5 = self.bottleneck_upsampler(z4)
        fuse4 = torch.cat([z3, b5], dim=1)
        b4 = self.decoder4_upsampler(fuse4)
        fuse3 = torch.cat([z2, b4], dim=1)
        b3 = self.decoder3_upsampler(fuse3)
        b2 = self.decoder2_upsampler(torch.cat([z1, b3], dim=1))
        b1 = self.decoder1_upsampler(b2)
        out = {'b3': b3, 'b4': b4, 'b5': b5, 'b1': b1, 'top': feats[3]}
        if collect_fusion:
            out.update({'fuse3': fuse3, 'fuse4': fuse4, 'fuse5': fuse5})
        return out

    def freeze_encoder(self) -> None:
        """Freeze the FastViT encoder parameters."""
        self.encoder.requires_grad_(False)

class NuLiteSegOracle(nn.Module):
    """Frozen NuLite-T binary foreground/background oracle.

    Replicates the trained NuLite-T U-Net (encoder + decoder0 + upsample
    decoder + np_head) so a fold-specific oracle checkpoint loads key-for-key.
    The two output channels are foreground and background logits.
    """

    def __init__(self, variant: str = 'fastvit_s12', separable_decoder: bool = True):
        super().__init__()
        self.output_channels = 2
        self.oracle_kind = 'binary'
        self.encoder_decoder = NuLiteEncoderDecoder(
            variant=variant, pretrained=False, separable_decoder=separable_decoder
        )
        emb0 = self.encoder_decoder.embed_dims[0]
        self.decoder0 = _ConvBlock(3, emb0, 3, separable=False)
        self.np_head = nn.Sequential(
            _ConvBlock(2 * emb0, emb0),
            nn.Conv2d(emb0, self.output_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the full U-Net and return binary or centroid-potential logits."""
        d = self.encoder_decoder(x)
        x0 = self.decoder0(x)
        xt = torch.cat([x0, d['b1']], dim=1)
        return self.np_head(xt)

    def load_ckpt(self, ckpt_path: str) -> None:
        """Load a NuLite-T oracle checkpoint into all four submodules.

        Remaps our key layout onto the NuLite-T state-dict: ``encoder_decoder.
        encoder.*`` -> ``encoder.fast_vit.*``, ``encoder_decoder.<branch>.*`` ->
        ``decoder.<branch>.*``, ``decoder0.block.*`` -> ``decoder0.0.block.*``
        (oracle decoder0 is a Sequential of one block). ``np_head.*`` matches
        exactly and needs no remap.
        """
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        config = ckpt.get('config', {}) if isinstance(ckpt, dict) else {}
        checkpoint_kind = config.get('oracle_kind')
        if checkpoint_kind is not None and checkpoint_kind != 'binary':
            raise ValueError(f'oracle checkpoint kind is {checkpoint_kind!r}, but this model expects binary')
        state = ckpt.get('model_state_dict', ckpt.get('state_dict', ckpt))
        own = self.state_dict()
        remapped = {}
        for k, v in own.items():
            ck = k
            if k.startswith('encoder_decoder.encoder.'):
                ck = 'encoder.fast_vit.' + k[len('encoder_decoder.encoder.') :]
            elif k.startswith('encoder_decoder.'):
                ck = 'decoder.' + k[len('encoder_decoder.') :]
            elif k.startswith('decoder0.'):
                ck = 'decoder0.0.' + k[len('decoder0.') :]
            if ck in state and state[ck].shape == v.shape:
                remapped[k] = state[ck]
        missing = [k for k in own if k not in remapped]
        print(
            f'NuLite seg-oracle load: {len(remapped)}/{len(own)} keys matched'
            + (f' (missing {len(missing)}, e.g. {missing[:4]})' if missing else '')
        )
        if missing:
            raise ValueError(
                f'oracle checkpoint is incompatible: {len(missing)} parameters were not loaded; '
                f'first keys: {missing[:4]}'
            )
        self.load_state_dict(remapped, strict=False)
