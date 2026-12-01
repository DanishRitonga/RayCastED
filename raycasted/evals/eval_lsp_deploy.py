r"""LSP-protocol evaluation on deployed runtimes (ONNX Runtime / TensorRT).

This is the Jetson-facing counterpart of ``raycasted.evals.eval_lsp``. The
metric machinery, GT loading, tile ordering, and the raw ``nc+1`` argmax
decode are imported directly from ``eval_lsp`` so the numbers are the same
protocol: original dense parquet masks, PIL rasterization, greatest-Euclidean-
interior-distance overlap ownership, no NMS and no confidence threshold. Only
the forward pass is swapped: the PyTorch model is replaced by an ONNX graph
(x86 validation) or a TensorRT engine (Jetson).

The ONNX graph contains the raw decoder outputs (see
``raycasted.export.export_nulite_detr``):
    dec_polygons [B, nq, 66] normalized polygons
    dec_logits   [B, nq, nc+1] raw logits, last column = no-object

Usage (Jetson, two modes):

    # 1) fetch a published graph and build its engine on this device
    python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12 --build-engine

    # 2) evaluate any published graph (onnx) or a local engine
    python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12
    python -m raycasted.evals.eval_lsp_deploy --engine ~/.cache/raycasted-deploy/onnx/r2-t12.engine

``--checkpoint`` resolves the rotation from the key (``r1``/``r2``/``r3``) and
picks the genuinely held-out fold: r1 -> fold3, r2 -> fold1, r3 -> fold2.
``--list-checkpoints`` prints the manifest.

Evaluation data always comes from HuggingFace. The transformed tiles are
downloaded from ``--hf-dataset`` (default: danishritonga/raycasted, one
directory per fold: ``fold1/``, ``fold2/``, ``fold3/``). By default GT is
rendered from those tile annotations, so no parquet is downloaded. Pass
``--dense-gt`` to score against the dense parquet instead (the ``eval_lsp``
literature protocol); it is taken from the tile repo when it ships the
matching fold, otherwise downloaded from ``--parquet-repo`` (default:
RationAI/PanNuke).
"""

import argparse
import contextlib
import sys
import time
from pathlib import Path

import numpy as np
import torch

from raycasted.data.etl.loader.raycast_dataset import RayCastTileDataset
from raycasted.evals.eval_lsp import (
    TISSUE_NAMES,
    ParquetGT,
    TissueStats,
    collate_fn,
    rasterize_polys,
    roi_id_from_path,
)

#: Raw fold3 parquet filename as published in RationAI/PanNuke (``data/<name>``).
PARQUET_NAME = 'fold3-00000-of-00001.parquet'

#: Rotation -> genuinely held-out fold. The HF repo stores one directory per
#: fold (``fold1/``, ``fold2/``, ``fold3/``), so the folder name is the GT fold.
ROTATIONS = {
    'r1': 'fold3',
    'r2': 'fold1',
    'r3': 'fold2',
}

#: Per-fold tile counts, used as a sanity check against the GT row count.
EXPECTED_TILES = {'fold1': 2656, 'fold2': 2523, 'fold3': 2722}


def rotation_of(key: str) -> str:
    """Return the rotation prefix (``r1``/``r2``/``r3``) of a checkpoint key."""
    rotation = key.split('-', 1)[0]
    if rotation not in ROTATIONS:
        raise SystemExit(f'checkpoint key {key!r} does not start with one of {sorted(ROTATIONS)}')
    return rotation


def load_checkpoint_manifest(path: str) -> dict[str, str]:
    """Parse the ``<key>: <weights path>`` manifest (comments and blanks skipped).

    yaml-free so the deploy path needs no PyYAML: the file only uses ``key: path``
    lines.
    """
    manifest = {}
    for raw in Path(path).read_text().splitlines():
        line = raw.split('#', 1)[0].strip()
        if not line or ':' not in line:
            continue
        key, value = line.split(':', 1)
        if key.strip() and value.strip():
            manifest[key.strip()] = value.strip()
    return manifest


def decode_deploy_outputs(polys, logits, crop_size):
    """Decode raw decoder outputs exactly like eval_lsp.run_inference_raw.

    polys: (B, nq, raycast_dim) normalized; logits: (B, nq, nc+1).
    Returns a list of per-image dicts {polys(px), labels, scores}.
    """
    logits = np.asarray(logits)
    polys = np.asarray(polys)
    keep = logits.argmax(-1) != (logits.shape[-1] - 1)
    scores = 1.0 - (1.0 / (1.0 + np.exp(-logits[..., -1])))
    results = []
    for si in range(polys.shape[0]):
        k = keep[si]
        poly_n = polys[si][k]
        labels = logits[si][k].argmax(-1)
        results.append(
            {
                'polys': poly_n * crop_size,
                'labels': labels.astype(int),
                'scores': scores[si][k],
            }
        )
    return results


# ---------------------------------------------------------------------------
# HuggingFace test-data fetch
# ---------------------------------------------------------------------------


def fetch_hf_testdata(
    repo_id: str,
    cache_dir: str | None = None,
    fold: str = 'fold3',
    parquet_name: str | None = None,
) -> tuple[Path, Path | None]:
    """Download one fold's tiles from a HF dataset repo (and its parquet, if any).

    Expected layout: ``<fold>/<roi>_<tile>.npz`` plus an optional ``*.parquet``
    at the repo root or under ``data/``. Tile-only repos are fine (GT then comes
    from the annotations). Only the requested fold is downloaded. Repeated
    calls are cache hits.
    """
    from huggingface_hub import snapshot_download

    local = Path(
        snapshot_download(
            repo_id=repo_id,
            repo_type='dataset',
            cache_dir=cache_dir,
            allow_patterns=[f'{fold}/*', '*.parquet', 'data/*.parquet'],
        )
    )
    fold_dir = local / fold
    if not fold_dir.is_dir():
        raise SystemExit(f'{repo_id}: no {fold}/ directory with .npz tiles at {local}')
    parquets = sorted(local.glob('*.parquet')) or sorted((local / 'data').glob('*.parquet'))
    if not parquets:
        return fold_dir, None
    if parquet_name is not None:
        matching = [p for p in parquets if p.name == parquet_name]
        if matching:
            return fold_dir, matching[0]
        return fold_dir, None
    if len(parquets) > 1:
        print(f'{repo_id}: multiple parquets, using {parquets[0].name}', file=sys.stderr)
    return fold_dir, parquets[0]


def fetch_hf_graph(repo_id: str, key: str, graphs_dir: Path) -> tuple[Path, Path]:
    """Download ``onnx/<key>.onnx`` (+ ``.meta.json``) into ``<graphs_dir>/onnx``.

    Returns (onnx_path, meta_path). Repeated calls are cheap (HF cache reuses
    the blob and re-links it into ``graphs_dir``).
    """
    from huggingface_hub import hf_hub_download

    graphs_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name in (f'{key}.onnx', f'{key}.meta.json'):
        paths.append(
            Path(
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type='dataset',
                    filename=f'onnx/{name}',
                    local_dir=str(graphs_dir),
                )
            )
        )
    return paths[0], paths[1]


def fetch_hf_parquet(repo_id: str, filename: str, cache_dir: str | None = None) -> Path:
    """Download one raw fold parquet (``data/<filename>``) from a HF dataset repo."""
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo_id,
            repo_type='dataset',
            filename=f'data/{filename}',
            cache_dir=cache_dir,
        )
    )


# ---------------------------------------------------------------------------
# GT from tile annotations (default; --dense-gt switches to the parquet)
# ---------------------------------------------------------------------------


def tile_gt_from_npz(path: Path, crop: int) -> tuple[list, np.ndarray, int]:
    """Render GT for one tile from its .npz raycast annotations.

    The annotation rows are ``[class_id, cx, cy, d_1..d_n]`` (class 255 =
    ignore). Polygons are rasterized with ``rasterize_polys`` — the same PIL
    fill + greatest-Euclidean-distance overlap ownership the evaluator uses
    for predictions — so the GT masks follow the same construction rule.

    Returns (gt_masks, gt_labels, tissue) like ``ParquetGT.get``.
    """
    with np.load(path) as data:
        anns = np.asarray(data['annotations'], dtype=np.float64)
        tissue = int(data['tissue'])
    if anns.size == 0:
        return [], np.zeros((0,), dtype=int), tissue
    anns = anns[anns[:, 0] != 255]
    if len(anns) == 0:
        return [], np.zeros((0,), dtype=int), tissue
    masks, labels = rasterize_polys(anns[:, 1:], crop, crop, anns[:, 0].astype(int))
    return masks, labels, tissue



# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------


def make_ort_session(onnx_path: str, use_cuda: bool, device_id: int = 0):
    """ONNX Runtime session; CUDA EP when available, else CPU."""
    import onnxruntime as ort

    providers = ['CPUExecutionProvider']
    if use_cuda:
        avail = ort.get_available_providers()
        if 'CUDAExecutionProvider' in avail:
            providers = [('CUDAExecutionProvider', {'device_id': device_id}), 'CPUExecutionProvider']
        else:
            print('onnxruntime built without CUDAExecutionProvider; running on CPU', file=sys.stderr)
    return ort.InferenceSession(onnx_path, providers=providers), providers


def load_trt_engine(engine_path: str):
    """Deserialize a TRT engine and inspect its I/O tensors (no pycuda needed)."""
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    runtime = trt.Runtime(logger)
    with open(engine_path, 'rb') as f:
        engine = runtime.deserialize_cuda_engine(f.read())
    if engine is None:
        raise SystemExit(f'failed to deserialize TensorRT engine: {engine_path}')
    context = engine.create_execution_context()
    if context is None:
        raise SystemExit(f'failed to create execution context for: {engine_path}')

    input_name = None
    outputs = []
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            input_name = name
        else:
            outputs.append((name, engine.get_tensor_dtype(name)))
    trt_dtype = {
        trt.DataType.FLOAT: np.float32,
        trt.DataType.HALF: np.float16,
    }
    return engine, context, input_name, outputs, trt_dtype


class TrtRunner:
    """Runs the engine with per-call batch shape using torch CUDA buffers.

    Device memory, stream handle, and host copies all go through torch, so the
    runner works on Jetson without pycuda (which needs nvcc to build).
    """

    def __init__(self, engine_path: str):
        import torch

        self.torch = torch
        if not torch.cuda.is_available():
            raise SystemExit('torch reports no CUDA device; TensorRT needs a GPU')
        (
            self.engine,
            self.context,
            self.input_name,
            self.outputs,
            trt_dtype,
        ) = load_trt_engine(engine_path)
        self.trt_dtype_map = trt_dtype
        self.out_names = [name for name, _ in self.outputs]

        # Buffers sized from the (max) profile so any batch <= max works.
        profile = 0
        max_shape = tuple(int(v) for v in self.engine.get_tensor_profile_shape(self.input_name, profile)[-1])
        self.max_batch = max_shape[0]
        self.max_in_elems = int(np.prod(max_shape))
        in_dtype = self.trt_dtype_map.get(self.engine.get_tensor_dtype(self.input_name), np.float32)
        self.in_dtype = in_dtype
        self.dev_in = torch.empty(
            self.max_in_elems,
            dtype=torch.float16 if in_dtype is np.float16 else torch.float32,
            device='cuda',
        )
        self.context.set_tensor_address(self.input_name, self.dev_in.data_ptr())

        self.dev_out = {}
        self.out_shapes = {}
        self.out_dtypes = {}
        for name, dtype in self.outputs:
            # Output profiles cannot be queried by name; only the batch axis is
            # dynamic in this graph, so substitute the max batch for -1.
            shape = [int(v) for v in self.engine.get_tensor_shape(name)]
            if shape[0] == -1:
                shape[0] = self.max_batch
            np_dtype = self.trt_dtype_map[dtype]
            self.dev_out[name] = torch.empty(
                int(np.prod(shape)),
                dtype=torch.float16 if np_dtype is np.float16 else torch.float32,
                device='cuda',
            )
            self.out_shapes[name] = shape
            self.out_dtypes[name] = np_dtype
            self.context.set_tensor_address(name, self.dev_out[name].data_ptr())
        self.ctx_shapes = None

    def run(self, blob: np.ndarray) -> dict:
        """blob: (B, 3, H, W) float32. Returns {name: (B, ...) float32}."""
        torch = self.torch
        b = int(blob.shape[0])
        shape = tuple(int(v) for v in blob.shape)
        if self.ctx_shapes != shape:
            self.context.set_input_shape(self.input_name, shape)
            with contextlib.suppress(Exception):
                self.context.infer_shapes()
            self.ctx_shapes = shape

        if self.in_dtype is np.float16:
            host = torch.from_numpy(np.ascontiguousarray(blob.reshape(-1).astype(np.float16)))
        else:
            host = torch.from_numpy(np.ascontiguousarray(blob.reshape(-1), dtype=np.float32))
        self.dev_in[: host.numel()].copy_(host, non_blocking=True)

        stream = torch.cuda.current_stream()
        self.context.execute_async_v3(stream.cuda_stream)
        stream.synchronize()

        out = {}
        for name in self.out_names:
            full = [int(v) for v in self.context.get_tensor_shape(name)]
            if full[0] == -1:
                full = list(self.out_shapes[name])
                full[0] = b
            n = int(np.prod(full))
            out[name] = self.dev_out[name][:n].cpu().numpy().reshape(full).astype(np.float32)
        return out


def find_trt_engine(onnx_path: str | Path) -> Path | None:
    """Return an existing engine for ``onnx_path`` (``<key>.engine`` or ``<key>.fp16.engine``)."""
    onnx_path = Path(onnx_path)
    for candidate in (
        onnx_path.with_suffix('.engine'),
        Path(f'{onnx_path.with_suffix("")}.fp16.engine'),
    ):
        if candidate.is_file():
            return candidate
    return None


def make_trt_engine(onnx_path: str, batch: int, imgsz: int = 256):
    """Build a TensorRT engine on-device with trtexec and return its path."""
    import shutil
    import subprocess

    trtexec = shutil.which('trtexec')
    if trtexec is None:
        raise SystemExit('trtexec not found; build the engine manually (see scripts/build_trt_engine.sh)')
    out = str(Path(onnx_path).with_suffix('.engine'))
    cmd = [
        trtexec,
        f'--onnx={onnx_path}',
        f'--saveEngine={out}',
        '--fp16',
        f'--minShapes=images:1x3x{imgsz}x{imgsz}',
        f'--optShapes=images:{batch}x3x{imgsz}x{imgsz}',
        f'--maxShapes=images:{max(batch, 8)}x3x{imgsz}x{imgsz}',
    ]
    print('Building TensorRT engine:', ' '.join(cmd))
    subprocess.run(cmd, check=True)
    return out


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def env_summary() -> dict[str, str]:
    """Best-effort host and runtime versions for the report header."""
    import platform

    info = {'host': platform.node(), 'platform': platform.platform()}
    try:
        import torch

        info['torch'] = f'{torch.__version__} (cuda {torch.version.cuda})'
        if torch.cuda.is_available():
            info['gpu'] = torch.cuda.get_device_name(0)
    except Exception:  # pragma: no cover - reporting must never fail a run
        info['torch'] = 'n/a'
    for name in ('tensorrt', 'onnxruntime'):
        try:
            info[name] = __import__(name).__version__
        except Exception:  # pragma: no cover
            info[name] = 'n/a'
    return info


def render_report(
    context: dict[str, str],
    tissue_rows: list[tuple[str, dict[str, float], tuple[float, float, float]]],
    totals: dict[str, float],
    f1pr: tuple[float, float, float],
    macro: tuple[float, float, int] | None,
) -> str:
    """Render one evaluation run as a markdown document."""
    lines = [f'# RayCastED evaluation — {context.get("checkpoint", "artifact")}', '']
    lines.append('| field | value |')
    lines.append('|---|---|')
    lines.extend(f'| {k} | {v} |' for k, v in context.items())
    lines.append('')
    f1, p, r = f1pr
    lines.append('## Whole fold')
    lines.append('')
    lines.append('| bPQ | bDQ | bSQ | mPQ | mDQ | mSQ | F1 | P | R |')
    lines.append('|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
    lines.append(
        f'| {totals["bPQ"]:.4f} | {totals["bDQ"]:.4f} | {totals["bSQ"]:.4f} '
        f'| {totals["mPQ"]:.4f} | {totals["mDQ"]:.4f} | {totals["mSQ"]:.4f} '
        f'| {f1:.4f} | {p:.4f} | {r:.4f} |'
    )
    lines.append('')
    if macro is not None:
        mbpq, mmpq, n_tissue = macro
        lines.append(f'Macro over {n_tissue} tissues: bPQ {mbpq:.4f}, mPQ {mmpq:.4f}.')
        lines.append('')
    lines.append('## Per tissue')
    lines.append('')
    lines.append('| tissue | bDQ | bSQ | bPQ | mPQ | F1 | P | R |')
    lines.append('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name, s, (tf1, tp, tr) in tissue_rows:
        lines.append(
            f'| {name} | {s["bDQ"]:.4f} | {s["bSQ"]:.4f} | {s["bPQ"]:.4f} | {s["mPQ"]:.4f} '
            f'| {tf1:.4f} | {tp:.4f} | {tr:.4f} |'
        )
    lines.append('')
    return '\n'.join(lines)


def resolve_report_path(target: str, stem: str) -> Path:
    """Return the report file path, auto-naming when a directory is given."""
    path = Path(target).expanduser()
    if target.endswith('/') or path.is_dir():
        path = path / f'eval_{stem}.md'
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    """Run the LSP protocol with an ONNX/TensorRT forward pass."""
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--onnx', help='Path to the exported .onnx graph')
    group.add_argument('--engine', help='Path to a TensorRT .engine built on this device')
    group.add_argument(
        '--checkpoint',
        help='Checkpoint key from --checkpoints-yaml (e.g. r2-t12); the matching '
        'onnx graph is downloaded from --graph-repo into --graphs-dir',
    )
    ap.add_argument(
        '--checkpoints-yaml',
        default='docs/jetson-checkpoints.yaml',
        help='Manifest of checkpoint keys -> weights (default: docs/jetson-checkpoints.yaml)',
    )
    ap.add_argument(
        '--list-checkpoints',
        action='store_true',
        help='Print the manifest with rotation, held-out fold, expected tiles, then exit',
    )
    ap.add_argument(
        '--graph-repo',
        default='danishritonga/raycasted',
        help='HF dataset repo holding onnx/<key>.onnx (default: danishritonga/raycasted)',
    )
    ap.add_argument(
        '--graphs-dir',
        default=str(Path.home() / '.cache' / 'raycasted-deploy'),
        help='Local cache for downloaded graphs and built engines '
        '(default: ~/.cache/raycasted-deploy)',
    )
    ap.add_argument(
        '--meta',
        help='Companion .meta.json from the export (default: auto-locate the '
        'single *.meta.json next to --onnx/--engine)',
    )
    ap.add_argument(
        '--hf-dataset',
        default='danishritonga/raycasted',
        help='HF dataset repo holding the transformed tiles '
        '(default: danishritonga/raycasted)',
    )
    ap.add_argument(
        '--fold',
        default=None,
        choices=sorted(EXPECTED_TILES),
        help='Held-out fold to evaluate (default: derived from the checkpoint '
        'rotation; fold3 for a bare --onnx/--engine)',
    )
    ap.add_argument('--hf-cache-dir', default=None, help='Custom HF download cache dir (default: HF default)')
    ap.add_argument(
        '--dense-gt',
        action='store_true',
        help='Score against dense parquet masks (the eval_lsp literature protocol) '
        'instead of the .npz raycast annotations. Uses the held-out fold parquet '
        'from --parquet-repo when the tile repo has none.',
    )
    ap.add_argument(
        '--parquet-repo',
        default='RationAI/PanNuke',
        help='HF dataset repo to fetch the raw fold3 dense-GT parquet from when '
        '--dense-gt is set (default: RationAI/PanNuke)',
    )
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--device', default='0', help='CUDA device id for ORT (ignored on CPU/CPU EP)')
    ap.add_argument('--cpu', action='store_true', help='Force ONNX Runtime CPU EP')
    ap.add_argument('--max-images', type=int, help='Evaluate the first N sorted tiles (diagnostic)')
    ap.add_argument('--save-predictions', type=Path, help='Save raw predictions (eval_lsp npz format)')
    ap.add_argument(
        '--report',
        help='Write a markdown report to this path (an existing directory or a '
        'trailing slash gets an auto filename eval_<checkpoint>.md)',
    )
    ap.add_argument(
        '--push-report',
        action='store_true',
        help='Upload the report to <results-repo>/results/ after writing it',
    )
    ap.add_argument(
        '--results-repo',
        help='HF dataset repo for --push-report (default: same as --graph-repo)',
    )
    ap.add_argument('--build-engine', action='store_true', help='Build a TRT engine from --onnx via trtexec first')
    args = ap.parse_args()

    if args.list_checkpoints:
        manifest = load_checkpoint_manifest(args.checkpoints_yaml)
        if not manifest:
            raise SystemExit(f'no checkpoints in {args.checkpoints_yaml}')
        print(f'{"key":<8}{"rotation":<10}{"fold":<8}expected_tiles')
        for key in sorted(manifest):
            rotation = rotation_of(key)
            fold = ROTATIONS[rotation]
            print(f'{key:<8}{rotation:<10}{fold:<8}{EXPECTED_TILES[fold]}')
        return

    if not any((args.onnx, args.engine, args.checkpoint)):
        ap.error('one of --onnx, --engine or --checkpoint is required')

    import json

    fold = args.fold
    rotation = None
    if args.checkpoint is not None:
        rotation = rotation_of(args.checkpoint)
        fold = fold or ROTATIONS[rotation]
        graphs_dir = Path(args.graphs_dir).expanduser()
        onnx_path = graphs_dir / 'onnx' / f'{args.checkpoint}.onnx'
        meta_path = onnx_path.with_suffix('.meta.json')
        engine_path = find_trt_engine(onnx_path)
        if args.build_engine and engine_path is not None:
            print(f'Using cached engine: {engine_path}', file=sys.stderr)
            args.engine = str(engine_path)
            if args.meta is None and meta_path.is_file():
                args.meta = str(meta_path)
        else:
            if not (onnx_path.is_file() and meta_path.is_file()):
                print(
                    f'Downloading {args.checkpoint} graph from {args.graph_repo} ...',
                    file=sys.stderr,
                    flush=True,
                )
                onnx_path, meta_path = fetch_hf_graph(args.graph_repo, args.checkpoint, graphs_dir)
            args.onnx = str(onnx_path)
            if args.meta is None:
                args.meta = str(meta_path)
        print(
            f'Checkpoint {args.checkpoint}: rotation {rotation}, held-out fold {fold}',
            file=sys.stderr,
        )
    if args.save_predictions is not None and args.engine is not None:
        ap.error('--save-predictions is only supported with the ONNX backend')
    if args.push_report and args.report is None:
        ap.error('--push-report requires --report')

    if args.meta is None:
        artifact = args.onnx or args.engine
        metas = sorted(Path(artifact).parent.glob('*.meta.json'))
        if len(metas) == 1:
            args.meta = str(metas[0])
        else:
            ap.error(f'--meta required: found {len(metas)} *.meta.json next to {artifact}')

    with open(args.meta) as f:
        meta = json.load(f)
    crop = int(meta.get('crop_size', 256))
    if meta.get('arch') != 'nulite-detr':
        raise SystemExit(f'meta is for arch={meta.get("arch")!r}; expected nulite-detr')
    if int(meta.get('n_rays', 64)) != 64:
        raise SystemExit(f"meta n_rays={meta.get('n_rays')} but eval_lsp protocol assumes 64")

    from raycasted.data.etl.utils import constants as _const

    _const.configure_rays(64)

    fold = fold or 'fold3'
    parquet_name = f'{fold}-00000-of-00001.parquet' if args.dense_gt else None
    print(
        f'Fetching {fold} tiles from HuggingFace: {args.hf_dataset} ...',
        file=sys.stderr,
        flush=True,
    )
    tiles_dir, hf_parquet = fetch_hf_testdata(
        args.hf_dataset, args.hf_cache_dir, fold=fold, parquet_name=parquet_name
    )
    print(f'  tiles:   {tiles_dir}', file=sys.stderr)
    parquet_path: Path | None = None
    if not args.dense_gt:
        print(
            '  GT: tile annotations (pass --dense-gt for dense parquet GT)',
            file=sys.stderr,
        )
    elif hf_parquet is not None:
        parquet_path = hf_parquet
        print(f'  parquet: {parquet_path}', file=sys.stderr)
    else:
        wanted = parquet_name or PARQUET_NAME
        print(
            f'  parquet: none in {args.hf_dataset}; fetching {wanted} from {args.parquet_repo}',
            file=sys.stderr,
            flush=True,
        )
        parquet_path = fetch_hf_parquet(args.parquet_repo, wanted, args.hf_cache_dir)
        print(f'  parquet: {parquet_path}', file=sys.stderr)

    tile_paths = sorted(tiles_dir.glob('*.npz'))
    if len(tile_paths) != EXPECTED_TILES[fold]:
        print(
            f'WARNING: {fold} holds {len(tile_paths)} tiles but should have '
            f'{EXPECTED_TILES[fold]} — wrong fold or incomplete download?',
            file=sys.stderr,
        )
    if args.dense_gt:
        gt = ParquetGT(str(parquet_path))
        assert len(tile_paths) == len(gt), (len(tile_paths), len(gt))
    else:
        print(
            'NOTE: GT is rendered from the npz raycast annotations, not the dense '
            'parquet — not comparable to eval_lsp literature results '
            '(use --dense-gt for the literature protocol)',
            file=sys.stderr,
        )
        gt = None
    if args.max_images is not None:
        if args.max_images <= 0:
            raise ValueError('--max-images must be positive')
        tile_paths = tile_paths[: args.max_images]

    ds = RayCastTileDataset(str(tiles_dir), crop_size=crop, augment=False)
    if args.max_images is not None:
        from torch.utils.data import Subset

        ds = Subset(ds, range(len(tile_paths)))
    dl = torch.utils.data.DataLoader(
        ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, collate_fn=collate_fn
    )

    if args.build_engine:
        if args.engine is not None:
            pass  # already resolved and announced by the checkpoint branch
        elif args.onnx is None:
            ap.error('--build-engine requires --onnx or --checkpoint')
        else:
            cached = find_trt_engine(args.onnx)
            if cached is not None:
                print(f'Using cached engine: {cached}', file=sys.stderr)
                args.engine = str(cached)
            else:
                args.engine = make_trt_engine(args.onnx, args.batch, crop)
            args.onnx = None

    if args.onnx is not None:
        session, providers = make_ort_session(args.onnx, use_cuda=not args.cpu, device_id=int(args.device))
        print(f'Loaded ONNX: {args.onnx} (providers: {providers})')
        backend_label = f'ONNX Runtime ({providers[0] if isinstance(providers[0], str) else providers[0][0]})'

        def infer(images):
            blob = images.numpy()
            outputs = session.run(None, {'images': blob})
            return {'dec_polygons': outputs[0], 'dec_logits': outputs[1]}

    else:
        runner = TrtRunner(args.engine)
        print(f'Loaded TensorRT engine: {args.engine} (max_batch={runner.max_batch})')
        backend_label = 'TensorRT engine (fp16)'
        if args.batch > runner.max_batch:
            raise SystemExit(f'--batch {args.batch} exceeds engine max batch {runner.max_batch}')

        def infer(images):
            blob = images.numpy()
            return runner.run(blob)

    per_tissue = {}
    total = TissueStats()
    preds = []
    n_pred_raw_total = n_gt_total = 0
    t0 = time.perf_counter()
    n_done = 0
    for batch in dl:
        images = batch['img']
        outputs = infer(images)
        decoded = decode_deploy_outputs(outputs['dec_polygons'], outputs['dec_logits'], crop)
        preds.extend(decoded)
        n_done += images.shape[0]
        if n_done % 500 < images.shape[0]:
            print(f'  {n_done}/{len(ds)} images ({time.perf_counter() - t0:.1f}s)', file=sys.stderr, flush=True)
    infer_ms = (time.perf_counter() - t0) / max(len(ds), 1) * 1000.0

    if args.save_predictions is not None:
        args.save_predictions.parent.mkdir(parents=True, exist_ok=True)
        offsets = np.r_[0, np.cumsum([len(result['polys']) for result in preds])]
        np.savez_compressed(
            args.save_predictions,
            paths=np.asarray([path.name for path in tile_paths]),
            offsets=offsets,
            polygons=np.concatenate([result['polys'] for result in preds], axis=0),
            labels=np.concatenate([result['labels'] for result in preds], axis=0),
        )

    for path, res in zip(tile_paths, preds):
        if gt is None:
            gt_masks, gt_labels, tissue = tile_gt_from_npz(path, crop)
        else:
            gt_masks, gt_labels, tissue = gt.get(roi_id_from_path(path))
        pred_polys = res['polys']
        pred_labels = res['labels']
        n_pred_raw_total += len(pred_polys)
        if len(pred_polys) == 0:
            pm, pl = [], np.zeros((0,), dtype=int)
        else:
            pm, pl = rasterize_polys(pred_polys, crop, crop, pred_labels)
        n_gt_total += len(gt_masks)
        ts = per_tissue.setdefault(tissue, TissueStats())
        ts.update(pm, pl, gt_masks, gt_labels)
        ts.update_f1(pm, gt_masks)
        total.update(pm, pl, gt_masks, gt_labels)
        total.update_f1(pm, gt_masks)

    print(f'GT instances: {n_gt_total}   Raw pred instances (all non-∅): {n_pred_raw_total}')
    print(f'Inference: {infer_ms:.1f} ms/img ({len(ds)} images, batch {args.batch})')
    print()
    print(f'{"tissue":<15}{"bDQ":>8}{"bSQ":>8}{"bPQ":>8}{"mPQ":>8}{"F1":>8}{"P":>8}{"R":>8}')
    bpq_list, mpq_list = [], []
    tissue_rows = []
    for t in sorted(per_tissue):
        ts = per_tissue[t]
        s = ts.summary()
        f1, p, r = ts.f1()
        bpq_list.append(s['bPQ'])
        mpq_list.append(s['mPQ'])
        name = TISSUE_NAMES[t] if t < len(TISSUE_NAMES) else str(t)
        tissue_rows.append((name, s, (f1, p, r)))
        print(f'{name:<15}{s["bDQ"]:>8.4f}{s["bSQ"]:>8.4f}{s["bPQ"]:>8.4f}{s["mPQ"]:>8.4f}{f1:>8.4f}{p:>8.4f}{r:>8.4f}')
    if bpq_list:
        print(
            f'{"Average":<15}{"":>8}{"":>8}{np.mean(bpq_list):>8.4f}'
            f'{np.mean(mpq_list):>8.4f}   (macro over {len(bpq_list)} tissues)'
        )
    print()
    st = total.summary()
    f1, p, r = total.f1()
    print('Whole-fold totals:')
    for k in ['bDQ', 'bSQ', 'bPQ', 'mDQ', 'mSQ', 'mPQ']:
        print(f'  {k}: {st[k]:.4f}')
    print(f'  F1: {f1:.4f}  P: {p:.4f}  R: {r:.4f}  (centroid, r=12, global)')

    if args.report is not None:
        from datetime import datetime

        stem = args.checkpoint or Path(args.engine or args.onnx).stem
        report_path = resolve_report_path(args.report, stem)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        macro = (float(np.mean(bpq_list)), float(np.mean(mpq_list)), len(bpq_list)) if bpq_list else None
        context = {
            'date': datetime.now().isoformat(timespec='seconds'),
            'checkpoint': args.checkpoint or '-',
            'rotation': rotation or '-',
            'held-out fold': fold,
            'images evaluated': str(len(ds)),
            'GT mode': (
                'dense parquet (PIL rasterization, EDT ownership)'
                if args.dense_gt
                else 'tile annotations (NOT eval_lsp comparable)'
            ),
            'GT parquet': str(parquet_path) if parquet_path else '-',
            'backend': backend_label,
            'artifact': str(args.engine or args.onnx),
            'batch': str(args.batch),
            'inference': f'{infer_ms:.1f} ms/img',
            'GT instances': str(n_gt_total),
            'raw predictions': str(n_pred_raw_total),
        }
        context.update(env_summary())
        report_path.write_text(render_report(context, tissue_rows, st, (f1, p, r), macro))
        print(f'Report: {report_path}')
        if args.push_report:
            from huggingface_hub import HfApi

            repo = args.results_repo or args.graph_repo
            HfApi().upload_file(
                path_or_fileobj=str(report_path),
                path_in_repo=f'results/{report_path.name}',
                repo_id=repo,
                repo_type='dataset',
                commit_message=f'eval report {stem}',
            )
            print(f'Uploaded: https://huggingface.co/datasets/{repo}/blob/main/results/{report_path.name}')


if __name__ == '__main__':
    main()
