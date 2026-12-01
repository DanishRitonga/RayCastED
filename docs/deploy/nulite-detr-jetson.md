# NuLite-DETR deployment — ONNX / TensorRT on Jetson Orin Nano

Target: the six cross-validation checkpoints in `docs/jetson-checkpoints.yaml`
(thin T8 and FastViT-T12 for the three fold rotations).

| key | model | held-out fold | held-out bPQ / mPQ |
|---|---|---|---:|---:|
| `r1-t8` | T8, train fold1 | `fold3/` | 0.6337 / 0.4546 |
| `r1-t12` | T12, train fold1 | `fold3/` | 0.6372 / 0.4561 |
| `r2-t8` | T8, train fold2 | `fold1/` | 0.6377 / 0.4621 |
| `r2-t12` | T12, train fold2 | `fold1/` | 0.6403 / 0.4678 |
| `r3-t8` | T8, train fold3 | `fold2/` | 0.6306 / 0.4525 |
| `r3-t12` | T12, train fold3 | `fold2/` | 0.6311 / 0.4532 |

The HF repo stores one directory per fold (`fold1/`, `fold2/`, `fold3/`), so the
directory name is the GT fold for every rotation. `--list-checkpoints` prints
this mapping, and the evaluator derives it from the key automatically. Dense GT
is the parquet of the same fold (`fold<N>-00000-of-00001.parquet`).

The NMS-free inference contract is preserved in deployment: the ONNX graph
contains only the raw decoder outputs, and the host script reproduces the
exact `eval_lsp` decode — argmax over `nc+1` with the no-object column
dropped, no confidence threshold, no NMS. The polygon-overlap ownership
resolution is evaluator-side (CPU/NumPy), as in the literature-facing
protocol.

## What was produced

| artifact | path |
|---|---|
| export script (single + batch) | `raycasted/export/export_nulite_detr.py` |
| deploy evaluator | `raycasted/evals/eval_lsp_deploy.py` |
| checkpoint manifest | `docs/jetson-checkpoints.yaml` |
| HF upload helper | `scripts/push_dataset_hf.py` |
| TRT build script | `scripts/build_trt_engine.sh` |
| exported graphs | `output/jetson-graphs/<key>.onnx` + `<key>.meta.json` |
| HF graphs | `danishritonga/raycasted:onnx/<key>.onnx` |

Graph contract (`dynamic batch`, fixed 256x256, opset 17):

- input `images`: `(B, 3, 256, 256)` float32, `[0,1]` (exactly what
  `RayCastTileDataset(augment=False)` emits — no extra normalization)
- output `dec_polygons`: `(B, 400, 66)` normalized polygons
- output `dec_logits`: `(B, 400, 6)` raw logits; column 5 = no-object

Validation against the PyTorch eval path: max abs diff 6.6e-7 (polygons) /
4.0e-5 (logits). 64-tile parity run vs `eval_lsp.py` (torch GPU) on ORT CPU:
identical bPQ 0.6415, bDQ 0.7922, mPQ 0.5061, F1 0.7874 (mSQ differs 0.0001 —
fp32 logit noise on one tie-boundary pixel).

The historical `raycasted/export/onnx_export.py` + `raycasted/evals/eval_onnx.py`
target the old YOLO26-FCN RayCastED and are untouched.

## The two modes

The evaluator has a single entry point with two modes:

1. **Fetch + build** — `--checkpoint <key> --build-engine` downloads
   `onnx/<key>.onnx` from `--graph-repo` into `--graphs-dir` and builds a
   TensorRT engine on the device with `trtexec` (fp16, dynamic batch
   1..8). The engine is cached next to the graph and reused on later runs.
2. **Evaluate** — `--checkpoint <key>` runs the graph on ONNX Runtime, and
   `--engine <path>` runs a TensorRT engine. Both use the same decode and
   metrics, so the two backends are directly comparable.

## Workflow on the training machine (once)

1. Export every checkpoint in the manifest (each writes `<key>.onnx` +
   `<key>.meta.json`):

   ```bash
   uv run python -m raycasted.export.export_nulite_detr \
       --checkpoints-yaml docs/jetson-checkpoints.yaml \
       --output-dir output/jetson-graphs --validate
   ```

   A single checkpoint still works:
   `--weights <ckpt>/weights/last.pt --validate`.

2. Push the transformed tiles (7,901, uploaded as `fold1/fold2/fold3`) and the
   graphs to HuggingFace:

   ```bash
   HF_REPO_ID=danishritonga/raycasted uv run python scripts/push_dataset_hf.py \
       --splits '' --graphs-dir output/jetson-graphs
   ```

   The local dirs `train`/`val`/`test` are the r1 roles and are mapped to
   `fold1`/`fold2`/`fold3` on upload, so the repo folder always names the GT
   fold. Drop `--splits ''` to re-upload all three. The raw fold parquets are
   never needed by the evaluator (GT comes from the tile annotations, or from
   `RationAI/PanNuke` with `--dense-gt`).

## Workflow on the Jetson (Orin Nano)

Pull the repo; no `.pt` checkpoint is needed on the device. Dependencies:
`pip install numpy scipy pillow huggingface_hub onnxruntime` (TensorRT mode
additionally: `tensorrt` and `torch` — no `pycuda`; device buffers are torch
CUDA tensors). `opencv-python-headless` + `polars` + `pyarrow` are only needed
for `--dense-gt`.

```bash
# 1) fetch a graph and build its engine on-device (engines are device-specific)
python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12 --build-engine --batch 8

# 2) evaluate with TensorRT
python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12 --build-engine --batch 8

# 2') or evaluate the same graph on ONNX Runtime
python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12 --batch 8 --workers 2 --cpu

# 3) full run that also writes and publishes a markdown report
python -m raycasted.evals.eval_lsp_deploy --checkpoint r2-t12 --build-engine \
  --dense-gt --batch 8 --workers 2 \
  --report ~/reports/ --push-report

# inspect the ladder
python -m raycasted.evals.eval_lsp_deploy --list-checkpoints
```

Reports go to `results/<name>.md` in the dataset repo when `--push-report` is
given, and `--report DIR/` auto-names the file `eval_<checkpoint>.md`. Each
report records the checkpoint, rotation, fold, GT mode, backend, batch,
latency, instance counts and the full per-tissue + whole-fold metric tables.
To bulk-upload reports written elsewhere:
`scripts/push_dataset_hf.py --results-dir <dir>`.

Notes:

- `--checkpoint r2-*` evaluates `fold1/`, `r3-*` evaluates `fold2/`, `r1-*`
  evaluates `fold3/`. Only the needed fold is downloaded; a tile-count
  mismatch prints a warning. A bare `--onnx`/`--engine` defaults to `fold3`;
  override with `--fold fold1|fold2|fold3`.
- GT is rendered from the tile annotations by default, so no parquet is
  downloaded. Pass `--dense-gt` for the literature-comparable dense-mask GT;
  the matching fold parquet is then downloaded from `RationAI/PanNuke`
  (`data/fold<N>-00000-of-00001.parquet`).
- `--max-images N` runs the first N sorted tiles for a quick smoke test;
  `--cpu` forces the ORT CPU EP; `--graphs-dir` overrides the
  `~/.cache/raycasted-deploy` cache.
- `--save-predictions` is ORT-only (it feeds `audit_lsp_cohorts.py`).
- Expected latency: read the `Inference: X ms/img` line; post-processing (PIL
  rasterization + EDT overlap) runs on CPU and dominates wall time on a full
  fold.
- Numbers are literature-comparable ONLY against the `eval_lsp` protocol on
  the genuinely held-out fold of that rotation (see the table above).

## Benchmarking the exported graphs

`scripts/benchmark_deploy.py` times the network alone, outside the evaluator,
and works on either exported artifact:

```bash
# ONNX Runtime mode (CUDA EP when available, else CPU)
python scripts/benchmark_deploy.py --onnx output/jetson-graphs/r1-t8.onnx --batch 8

# TensorRT mode against the engine the evaluator cached
python scripts/benchmark_deploy.py \
  --engine ~/.cache/raycasted-deploy/onnx/r1-t8.engine \
  --batch 8 --iters 200 --tegrastats \
  --md ~/reports/bench_r1-t8.md --json ~/reports/bench_r1-t8.json
```

To sweep the whole ladder without local graphs, pass checkpoint keys instead of
an artifact; the graphs are pulled from `onnx/` in the dataset repo and missing
engines are built on the spot (cached next to the graph):

```bash
# all six checkpoints, ONNX and TensorRT, one comparison table
python scripts/benchmark_deploy.py --checkpoint all --backends both \
  --batch 8 --iters 200 --tegrastats \
  --md ~/reports/bench_ladder.md --json ~/reports/bench_ladder.json

# a subset, TensorRT only
python scripts/benchmark_deploy.py --checkpoint r1-t8,r1-t12 --backends trt --batch 8
```

It reports mean/median/p95/p99 latency per forward, per-image time and
throughput, peak device memory during the timed loop (device-wide, so ORT and
TensorRT buffers are both included), and — with `--tegrastats` on a Jetson —
board RAM peak and GR3D utilisation. Parameters and FLOPs are read from the
export `.meta.json`; FLOPs come from `torch.utils.flop_counter` on the eval
graph, so they cover conv/matmul only and exclude deformable-attention grid
sampling (a lower bound, batch 1 at 256x256).

The ONNX Runtime rows on Jetson are CPU rows: the aarch64 `onnxruntime` wheels
ship no `CUDAExecutionProvider` (and `onnxruntime-gpu` has no aarch64 build), so
they are labelled `ort-cpu`. TensorRT is the GPU path and the only meaningful
throughput number for the device.

Timing notes: every iteration is synchronised, so numbers include TRT/ORT
launch overhead; `--warmup` iterations are untimed; `--batch` sets the input
shape, and for TensorRT it must not exceed the engine's max profile shape
(built as `max(--batch, 8)` by `--build-engine`).

## Visual samples

`scripts/visualize_deploy.py` renders three separate PNGs per tile — the model
input, the GT polygon overlay, and the raw argmax prediction overlay — each in
its own folder:

```
<out-dir>/<checkpoint>/<tile>/input.png   gt.png   pred.png
```

```bash
# 100 evenly spaced held-out tiles for both r1 models
python scripts/visualize_deploy.py --images 100 --out-dir output/visuals

# publish them to <repo>:visuals/<checkpoint>/
python scripts/visualize_deploy.py --images 100 --push

# Jetson: run the TensorRT engine instead of onnxruntime
python scripts/visualize_deploy.py --trt --build-engine --images 100
```

The tile sample is deterministic (evenly spaced over the sorted fold listing),
so re-running produces the same folders. Overlays use one colour per nucleus
class for both GT and predictions, with a light fill and a full-opacity outline;
predictions shown are the raw no-threshold `nc+1` argmax, matching the
evaluation protocol.
