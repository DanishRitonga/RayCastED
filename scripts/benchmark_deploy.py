#!/usr/bin/env python3
"""Benchmark exported NuLite-DETR graphs on ONNX Runtime or TensorRT.

Two modes, chosen by the artifact you pass:

    --onnx PATH          ONNX Runtime (CUDA EP when available, CPU otherwise)
    --engine PATH        TensorRT engine built on this device by trtexec
    --checkpoint KEY     fetch ``onnx/<KEY>.onnx`` from the HF dataset repo and
                         benchmark it (repeatable via ``a,b,c`` or ``all``)

The script loads the same graph the evaluator uses and times synthetic
256x256 inputs, so numbers describe the network only (tile decoding and
metric computation are excluded). Reported per run:

    latency      mean / median / p95 / p99 per forward, per-image time, FPS
    memory       peak device memory used during the timed loop
    params/FLOPs read from the export ``.meta.json`` when present

Usage:
    python scripts/benchmark_deploy.py --onnx output/jetson-graphs/r1-t8.onnx --batch 8

    # on the Jetson, against the engine the evaluator cached
    python scripts/benchmark_deploy.py \
        --engine ~/.cache/raycasted-deploy/onnx/r1-t8.engine --batch 8 --tegrastats

    # the whole checkpoint ladder, ONNX and TensorRT, in one sweep
    python scripts/benchmark_deploy.py --checkpoint all --backends both --batch 8 --tegrastats
"""

import argparse
import contextlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from raycasted.evals.eval_lsp_deploy import (  # noqa: E402
    ROTATIONS,
    TrtRunner,
    fetch_hf_graph,
    find_trt_engine,
    load_checkpoint_manifest,
    make_ort_session,
    make_trt_engine,
)

#: Repo holding ``onnx/<key>.onnx`` + metas (same default as the evaluator).
DEFAULT_GRAPH_REPO = 'danishritonga/raycasted'

#: Where downloaded graphs and built engines are cached.
DEFAULT_GRAPHS_DIR = Path.home() / '.cache' / 'raycasted-deploy'


def _cuda_sync():
    """Synchronise the CUDA device when one is present."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device_used_mb():
    """Device-wide used memory in MB (captures ORT/TRT buffers, not just torch)."""
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info()
    return (total - free) / (1 << 20)


def _build_infer(artifact, args, kind):
    """Return (infer_fn, label, max_batch) for one artifact and backend."""
    if kind == 'onnx':
        session, providers = make_ort_session(artifact, use_cuda=not args.cpu, device_id=int(args.device))
        provider = providers[0] if isinstance(providers[0], str) else providers[0][0]
        label = f'ONNX Runtime ({provider})'
        if provider == 'CPUExecutionProvider' and not args.cpu:
            print(
                '  note: onnxruntime has no CUDA EP on this build (aarch64 wheels are CPU-only); '
                'use TensorRT for GPU numbers',
                flush=True,
            )

        def infer(blob):
            return session.run(None, {'images': blob})

        return infer, label, None

    runner = TrtRunner(str(artifact))
    return runner.run, 'TensorRT engine', runner.max_batch


def _percentile(values, q):
    """Linear-interpolated percentile of a list of floats."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


def _start_tegrastats():
    """Spawn tegrastats into a temp file; return (process, path) or (None, None)."""
    exe = shutil.which('tegrastats')
    if exe is None:
        print('tegrastats not found; skipping board-level memory sampling', file=sys.stderr)
        return None, None
    log_path = Path(tempfile.gettempdir()) / f'tegrastats-{os.getpid()}.log'
    with open(log_path, 'w') as stream:
        proc = subprocess.Popen([exe, '--interval', '100'], stdout=stream, stderr=subprocess.DEVNULL)
    return proc, log_path


def _stop_tegrastats(proc, path):
    """Terminate tegrastats and parse the peak RAM use and GR3D utilisation."""
    if proc is None or path is None:
        return None
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    ram_peak = 0.0
    gr3d_peak = 0.0
    for line in path.read_text().splitlines():
        for token in line.split():
            if token.startswith('RAM') and '/' in token:
                with contextlib.suppress(ValueError):
                    ram_peak = max(ram_peak, float(token.split('/')[0].rstrip('MB')))
            if token.startswith('GR3D_FREQ'):
                with contextlib.suppress(ValueError, IndexError):
                    gr3d_peak = max(gr3d_peak, float(token.split()[0].rstrip('%')))
    path.unlink(missing_ok=True)
    return {'ram_peak_mb': round(ram_peak, 1), 'gr3d_peak_pct': round(gr3d_peak, 1)}


def _load_cost(artifact, meta_path):
    """Read params/FLOPs recorded by the export script, if available."""
    path = Path(meta_path) if meta_path else None
    if path is None:
        candidates = sorted(Path(artifact).parent.glob('*.meta.json'))
        path = candidates[0] if len(candidates) == 1 else None
    if path is None or not path.is_file():
        return {}
    meta = json.loads(path.read_text())
    return {
        key: meta[key]
        for key in ('checkpoint', 'params_m', 'flops_gflops', 'flops_note')
        if key in meta
    }


def _benchmark(artifact, meta, args, kind):
    """Time one artifact and return its result dict."""
    infer, backend, max_batch = _build_infer(artifact, args, kind)
    if max_batch is not None and args.batch > max_batch:
        raise SystemExit(f'--batch {args.batch} exceeds engine max batch {max_batch}')

    rng = np.random.default_rng(0)
    blob = rng.random((args.batch, 3, args.imgsz, args.imgsz), dtype=np.float32)

    use_cuda = torch.cuda.is_available() and (kind == 'trt' or (not args.cpu and 'CUDA' in backend))
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    used_base = _device_used_mb() if use_cuda else None

    for _ in range(args.warmup):
        infer(blob)
    _cuda_sync()

    proc, tegra_path = _start_tegrastats() if args.tegrastats else (None, None)
    times = []
    used_peak = used_base or 0.0
    for _ in range(args.iters):
        _cuda_sync()
        t0 = time.perf_counter()
        infer(blob)
        _cuda_sync()
        times.append((time.perf_counter() - t0) * 1000.0)
        used = _device_used_mb() if use_cuda else None
        if used is not None:
            used_peak = max(used_peak, used)
    board = _stop_tegrastats(proc, tegra_path)

    latency = {
        'mean': statistics.fmean(times),
        'median': statistics.median(times),
        'p95': _percentile(times, 95),
        'p99': _percentile(times, 99),
        'min': min(times),
        'max': max(times),
        'std': statistics.pstdev(times) if len(times) > 1 else 0.0,
    }
    result = {
        'artifact': str(artifact),
        'backend': backend,
        'checkpoint': None,
        'batch': args.batch,
        'imgsz': args.imgsz,
        'iters': args.iters,
        'warmup': args.warmup,
        'latency_ms': {k: round(v, 3) for k, v in latency.items()},
        'per_image_ms': round(latency['mean'] / args.batch, 3),
        'fps': round(1000.0 * args.batch / latency['mean'], 1),
        'memory': None,
        'board': board,
        'cost': _load_cost(artifact, meta),
        'date': time.strftime('%Y-%m-%d'),
    }
    if use_cuda and used_base is not None:
        result['memory'] = {
            'used_base_mb': round(used_base, 1),
            'used_peak_mb': round(used_peak, 1),
            'torch_peak_mb': round(torch.cuda.max_memory_allocated() / (1 << 20), 1),
        }
    result['checkpoint'] = result['cost'].get('checkpoint')
    return result


def _print_report(result):
    """Print the benchmark result as aligned tables."""
    print(f'Artifact      {result["artifact"]}')
    print(f'Backend       {result["backend"]}')
    print(f'Batch         {result["batch"]}   {result["imgsz"]}x{result["imgsz"]}   iters {result["iters"]}')
    print()
    lat = result['latency_ms']
    print(f'{"metric":<18}{"ms":>10}')
    for key, label in (
        ('mean', 'mean'),
        ('median', 'median'),
        ('p95', 'p95'),
        ('p99', 'p99'),
        ('min', 'min'),
    ):
        print(f'{label:<18}{lat[key]:>10.3f}')
    print(f'{"per image":<18}{result["per_image_ms"]:>10.3f}')
    print(f'{"throughput":<18}{result["fps"]:>10.1f} img/s')
    print()
    mem = result.get('memory') or {}
    if mem:
        print(
            f'{"device used":<18}{mem["used_peak_mb"]:>10.1f} MB peak'
            f'  (model resident {mem["used_base_mb"]:.1f})'
        )
        if 'torch_peak_mb' in mem and mem['torch_peak_mb'] > 1.0:
            print(f'{"torch allocator":<18}{mem["torch_peak_mb"]:>10.1f} MB peak')
    board = result.get('board')
    if board:
        print(f'{"board RAM":<18}{board["ram_peak_mb"]:>10.1f} MB peak')
        print(f'{"GR3D":<18}{board["gr3d_peak_pct"]:>10.0f} %')
    cost = result.get('cost') or {}
    if cost.get('params_m') is not None:
        print(f'{"params":<18}{cost["params_m"]:>10.2f} M')
    if cost.get('flops_gflops') is not None:
        note = cost.get('flops_note', '')
        print(f'{"FLOPs":<18}{cost["flops_gflops"]:>10.2f} G{("  (" + note + ")") if note else ""}')


def _backend_short(result):
    """Short backend tag used in the sweep summary table."""
    backend = result['backend']
    if 'TensorRT' in backend:
        return 'trt'
    return 'ort-cpu' if 'CPUExecutionProvider' in backend else 'ort-cuda'


def _print_sweep(results):
    """Print one row per run so a whole ladder can be compared at a glance."""
    header = f'{"checkpoint":<12}{"backend":<8}{"mean ms":>9}{"p95 ms":>9}{"ms/img":>9}{"img/s":>9}'
    if any(r.get('memory') for r in results):
        header += f'{"mem MB":>9}'
    if any(r.get('board') for r in results):
        header += f'{"RAM MB":>9}{"GR3D":>7}'
    if any((r.get('cost') or {}).get('params_m') for r in results):
        header += f'{"params M":>10}{"GFLOPs":>9}'
    print(header)
    for r in results:
        name = r.get('checkpoint') or Path(r['artifact']).stem
        lat = r['latency_ms']
        line = f'{name:<12}{_backend_short(r):<8}{lat["mean"]:>9.2f}{lat["p95"]:>9.2f}'
        line += f'{r["per_image_ms"]:>9.2f}{r["fps"]:>9.1f}'
        if any(x.get('memory') for x in results):
            mem = r.get('memory')
            line += f'{mem["used_peak_mb"]:>9.1f}' if mem else f'{"-":>9}'
        if any(x.get('board') for x in results):
            board = r.get('board')
            if board:
                line += f'{board["ram_peak_mb"]:>9.1f}{board["gr3d_peak_pct"]:>7.0f}'
            else:
                line += f'{"-":>9}{"-":>7}'
        if any((x.get('cost') or {}).get('params_m') for x in results):
            cost = r.get('cost') or {}
            params = f'{cost["params_m"]:.2f}' if cost.get('params_m') is not None else '-'
            flops = f'{cost["flops_gflops"]:.2f}' if cost.get('flops_gflops') is not None else '-'
            line += f'{params:>10}{flops:>9}'
        print(line)


def _render_markdown(result):
    """Render one run as a small markdown table."""
    lat = result['latency_ms']
    rows = [
        ('backend', result['backend']),
        ('artifact', result['artifact']),
        ('batch', result['batch']),
        ('input', f'{result["imgsz"]}x{result["imgsz"]}'),
        ('iters', result['iters']),
        ('latency mean', f'{lat["mean"]:.3f} ms'),
        ('latency median', f'{lat["median"]:.3f} ms'),
        ('latency p95', f'{lat["p95"]:.3f} ms'),
        ('latency p99', f'{lat["p99"]:.3f} ms'),
        ('per image', f'{result["per_image_ms"]:.3f} ms'),
        ('throughput', f'{result["fps"]:.1f} img/s'),
    ]
    mem = result.get('memory') or {}
    if mem:
        rows.append(('device memory peak', f'{mem["used_peak_mb"]:.1f} MB'))
    board = result.get('board') or {}
    if board:
        rows.append(('board RAM peak', f'{board["ram_peak_mb"]:.1f} MB'))
        rows.append(('GR3D peak', f'{board["gr3d_peak_pct"]:.0f} %'))
    cost = result.get('cost') or {}
    if cost.get('params_m') is not None:
        rows.append(('params', f'{cost["params_m"]:.2f} M'))
    if cost.get('flops_gflops') is not None:
        rows.append(('FLOPs', f'{cost["flops_gflops"]:.2f} G (conv+matmul lower bound)'))
    title = result.get('checkpoint') or Path(result['artifact']).stem
    lines = [f'# Deploy benchmark — {title}', '', '| field | value |', '|---|---|']
    lines += [f'| {key} | {value} |' for key, value in rows]
    return '\n'.join(lines) + '\n'


def _render_sweep_markdown(results, args):
    """Render the ladder as one comparison table."""
    has_mem = any(r.get('memory') for r in results)
    has_board = any(r.get('board') for r in results)
    has_cost = any((r.get('cost') or {}).get('params_m') for r in results)
    kept = ['checkpoint', 'backend', 'rotation']
    if has_cost:
        kept += ['params M', 'GFLOPs']
    kept += ['mean ms', 'median ms', 'p95 ms', 'p99 ms', 'ms/img', 'img/s']
    if has_mem:
        kept.append('mem MB')
    if has_board:
        kept += ['RAM MB', 'GR3D %']
    lines = [
        f'# Deploy benchmark sweep — {time.strftime("%Y-%m-%d")}',
        '',
        f'batch {args.batch}, {args.imgsz}x{args.imgsz}, {args.iters} timed iterations (`{_device_label()}`)',
        '',
        '| ' + ' | '.join(kept) + ' |',
        '|' + '---|' * len(kept),
    ]
    for r in results:
        lat = r['latency_ms']
        cost = r.get('cost') or {}
        mem = r.get('memory') or {}
        board = r.get('board') or {}
        name = r.get('checkpoint') or Path(r['artifact']).stem
        rotation = ROTATIONS.get(name.split('-')[0], '') if name.startswith('r') else ''
        values = {
            'checkpoint': name,
            'backend': _backend_short(r),
            'rotation': rotation,
            'params M': f'{cost["params_m"]:.2f}' if cost.get('params_m') is not None else '-',
            'GFLOPs': f'{cost["flops_gflops"]:.2f}' if cost.get('flops_gflops') is not None else '-',
            'mean ms': f'{lat["mean"]:.2f}',
            'median ms': f'{lat["median"]:.2f}',
            'p95 ms': f'{lat["p95"]:.2f}',
            'p99 ms': f'{lat["p99"]:.2f}',
            'ms/img': f'{r["per_image_ms"]:.2f}',
            'img/s': f'{r["fps"]:.1f}',
            'mem MB': f'{mem["used_peak_mb"]:.1f}' if mem else '-',
            'RAM MB': f'{board["ram_peak_mb"]:.1f}' if board else '-',
            'GR3D %': f'{board["gr3d_peak_pct"]:.0f}' if board else '-',
        }
        lines.append('| ' + ' | '.join(values[key] for key in kept) + ' |')
    lines += ['', 'FLOPs are the conv+matmul lower bound recorded at export (batch 1, 256x256).']
    if any(_backend_short(r) == 'ort-cpu' for r in results):
        lines.append(
            '`ort-cpu` rows ran on the ONNX Runtime CPU backend: the aarch64 wheels ship no '
            'CUDAExecutionProvider, so TensorRT is the GPU path on Jetson.'
        )
    return '\n'.join(lines) + '\n'


def _device_label():
    """Human-readable compute device for report headers."""
    if torch.cuda.is_available():
        with contextlib.suppress(Exception):
            return torch.cuda.get_device_name(0)
    return 'CPU'


def _resolve_sweep(args):
    """Expand --checkpoint into [(key, onnx_path, meta_path)] via the HF repo."""
    manifest = load_checkpoint_manifest(args.checkpoints_yaml)
    if args.checkpoint.strip() == 'all':
        keys = sorted(manifest)
    else:
        keys = [k.strip() for k in args.checkpoint.split(',') if k.strip()]
    unknown = [k for k in keys if k not in manifest]
    if unknown:
        raise SystemExit(f'unknown checkpoint key(s) {unknown}; manifest has {sorted(manifest)}')
    targets = []
    for key in keys:
        onnx_path, meta_path = fetch_hf_graph(args.graph_repo, key, args.graphs_dir)
        targets.append((key, onnx_path, meta_path))
    return targets


def _kinds(args):
    """Backends to run for one checkpoint: 'onnx', 'trt' or both."""
    if args.backends == 'both':
        return ['onnx', 'trt']
    return [args.backends]


def _run_sweep(args, targets):
    """Benchmark every checkpoint/backend pair, returning the result dicts."""
    results = []
    for key, onnx_path, meta_path in targets:
        for kind in _kinds(args):
            if kind == 'onnx':
                print(f'\n=== {key} · ONNX Runtime ===', flush=True)
                results.append(_benchmark(onnx_path, meta_path, args, 'onnx'))
                continue
            engine = find_trt_engine(onnx_path)
            if engine is None:
                if args.no_build_engine:
                    raise SystemExit(
                        f'{key}: no engine at {onnx_path.with_suffix(".engine")}; '
                        'drop --no-build-engine to build it'
                    )
                if shutil.which('trtexec') is None:
                    raise SystemExit('trtexec not found; add /usr/src/tensorrt/bin to PATH')
                print(f'\n=== {key} · building TensorRT engine ===', flush=True)
                engine = Path(make_trt_engine(str(onnx_path), args.batch, args.imgsz))
            else:
                print(f'\n=== {key} · reusing engine {engine.name} ===', flush=True)
            print(f'\n=== {key} · TensorRT engine ===', flush=True)
            results.append(_benchmark(engine, meta_path, args, 'trt'))
    return results


def main():
    """Run the latency/memory benchmark for one artifact or the whole ladder."""
    ap = argparse.ArgumentParser()
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--onnx', help='Exported .onnx graph (ONNX Runtime mode)')
    group.add_argument('--engine', help='TensorRT .engine (TensorRT mode)')
    group.add_argument(
        '--checkpoint',
        help="Ladder key(s) to fetch from HF and benchmark: 'all', or e.g. 'r1-t8,r2-t12'",
    )
    ap.add_argument(
        '--backends',
        choices=('onnx', 'trt', 'both'),
        default='both',
        help='Backends to run with --checkpoint (default: both)',
    )
    ap.add_argument(
        '--graph-repo',
        default=DEFAULT_GRAPH_REPO,
        help=f'HF repo with onnx/ (default: {DEFAULT_GRAPH_REPO})',
    )
    ap.add_argument(
        '--graphs-dir',
        type=Path,
        default=DEFAULT_GRAPHS_DIR,
        help=f'Cache for downloaded graphs and built engines (default: {DEFAULT_GRAPHS_DIR})',
    )
    ap.add_argument(
        '--checkpoints-yaml',
        default='docs/jetson-checkpoints.yaml',
        help='Manifest of ladder keys (default: docs/jetson-checkpoints.yaml)',
    )
    ap.add_argument('--no-build-engine', action='store_true', help='Fail instead of building a missing engine')
    ap.add_argument('--meta', help='Companion .meta.json (default: the single one next to the artifact)')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--imgsz', type=int, default=256)
    ap.add_argument('--warmup', type=int, default=10, help='Untimed iterations before the loop')
    ap.add_argument('--iters', type=int, default=100, help='Timed iterations')
    ap.add_argument('--device', default='0', help='CUDA device id for the ORT CUDA EP')
    ap.add_argument('--cpu', action='store_true', help='Force ONNX Runtime CPU EP')
    ap.add_argument('--tegrastats', action='store_true', help='Sample board RAM/GR3D with tegrastats (Jetson)')
    ap.add_argument('--json', type=Path, help='Write the raw result dict(s) as JSON')
    ap.add_argument('--md', type=Path, help='Write a markdown summary')
    args = ap.parse_args()

    if args.iters <= 0:
        ap.error('--iters must be positive')
    if args.backends != 'both' and args.checkpoint is None:
        ap.error('--backends applies to --checkpoint sweeps only')

    if args.checkpoint is not None:
        results = _run_sweep(args, _resolve_sweep(args))
        print()
        _print_sweep(results)
        payload = {'date': time.strftime('%Y-%m-%d'), 'batch': args.batch, 'imgsz': args.imgsz, 'runs': results}
        markdown = _render_sweep_markdown(results, args)
    else:
        kind = 'onnx' if args.onnx is not None else 'trt'
        artifact = args.onnx or args.engine
        result = _benchmark(artifact, args.meta, args, kind)
        _print_report(result)
        results = [result]
        payload = result
        markdown = _render_markdown(result)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=2) + '\n')
        print(f'\nJSON: {args.json}')
    if args.md is not None:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(markdown)
        print(f'Markdown: {args.md}')


if __name__ == '__main__':
    main()
