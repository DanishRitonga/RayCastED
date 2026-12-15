# NuLite-DETR deployment — ONNX and TensorRT on Jetson Orin Nano

Target: the six cross-validation checkpoints in `docs/jetson-checkpoints.yaml` (thin T8 and FastViT-T12 for the three fold rotations).

| key | model | held-out fold | held-out bPQ / mPQ |
|---|---|---|---:|
| `r1-t8` | T8, train fold1 | `fold3/` | 0.6337 / 0.4546 |
| `r1-t12` | T12, train fold1 | `fold3/` | 0.6372 / 0.4561 |
| `r2-t8` | T8, train fold2 | `fold1/` | 0.6377 / 0.4621 |
| `r2-t12` | T12, train fold2 | `fold1/` | 0.6403 / 0.4678 |
| `r3-t8` | T8, train fold3 | `fold2/` | 0.6306 / 0.4525 |
| `r3-t12` | T12, train fold3 | `fold2/` | 0.6311 / 0.4532 |

The HF repo stores one directory per fold (`fold1/`, `fold2/`, and `fold3/`). The directory name is therefore the GT fold for every rotation. `--list-checkpoints` prints each key with its rotation and fold, and the evaluator derives the fold from the key automatically. Dense GT is the parquet of the same fold (`fold<N>-00000-of-00001.parquet`).

Deployment preserves the NMS-free inference contract. The ONNX graph contains only the raw decoder outputs. The host script reproduces the exact `eval_lsp` decode: argmax over `nc+1` with the no-object column dropped, no confidence threshold, and no NMS. Polygon overlap ownership resolution is evaluator-side (CPU and NumPy), as in the literature-facing protocol.

## What was produced

| artifact | path |
|---|---|
| export script (single and batch) | `raycasted/export/export_nulite_detr.py` |
| deploy evaluator | `raycasted/evals/eval_lsp_deploy.py` |
| checkpoint manifest | `docs/jetson-checkpoints.yaml` |
| HF upload helper | `scripts/push_dataset_hf.py` |
| TRT build script | `scripts/build_trt_engine.sh` |
| exported graphs | `output/jetson-graphs/<key>.onnx` and `<key>.meta.json` |
| HF graphs | `danishritonga/raycasted:onnx/<key>.onnx` |

Graph contract (dynamic batch, fixed 256x256, opset 17):

- input `images`: `(B, 3, 256, 256)` float32 in [0,1]. This is exactly what `RayCastTileDataset(augment=False)` emits, with no extra normalization.
- output `dec_polygons`: `(B, 400, 66)` normalized polygons.
- output `dec_logits`: `(B, 400, 6)` raw logits. Column 5 is no-object.

Validation against the PyTorch eval path: maximum absolute difference 6.6e-7 for polygons and 4.0e-5 for logits. A 64-tile parity run against `eval_lsp.py` (torch GPU) on ORT CPU gave identical bPQ 0.6415, bDQ 0.7922, mPQ 0.5061, and F1 0.7874. mSQ differs by 0.0001 because of fp32 logit noise on one tie-boundary pixel.

The historical `raycasted/export/onnx_export.py` and `raycasted/evals/eval_onnx.py` target the old YOLO26-FCN RayCastED. They are untouched.

## The two modes

The evaluator has one entry point with two modes:

1. **Fetch and build.** `--checkpoint <key> --build-engine` downloads `onnx/<key>.onnx` from `--graph-repo` into `--graphs-dir`. It then builds a TensorRT engine on the device with `trtexec` (fp16, dynamic batch 1..8). The engine is cached next to the graph and reused on later runs.
2. **Evaluate.** `--checkpoint <key>` runs the graph on ONNX Runtime. `--engine <path>` runs a TensorRT engine. Both modes use the same decode and metrics, so the two backends are directly comparable.

## Workflow on the training machine (once)

1. Export every checkpoint in the manifest. Each export writes `<key>.onnx` and `<key>.meta.json`:

   ```bash
   uv run python -m raycasted.export.export_nulite_detr \
       --checkpoints-yaml docs/jetson-checkpoints.yaml \
       --output-dir output/jetson-graphs --validate
   ```

   A single checkpoint still works: `--weights <ckpt>/weights/last.pt --validate`.

2. Push the transformed tiles and the graphs to HuggingFace. The tile count is 7,901, uploaded as `fold1/`, `fold2/`, and `fold3/`:

   ```bash
   HF_REPO_ID=danishritonga/raycasted uv run python scripts/push_dataset_hf.py \
       --splits '' --graphs-dir output/jetson-graphs
   ```

   The local directories `train`, `val`, and `test` are the r1 roles. The upload maps them to `fold1`, `fold2`, and `fold3`, so the repo folder always names the GT fold. The command above uploads graphs only. To upload all three tile splits again, pass `--splits train,val,test`. The raw fold parquets are never necessary for the evaluator: GT comes from the tile annotations, or from `RationAI/PanNuke` with `--dense-gt`.

## Workflow on the Jetson (Orin Nano)

Pull the repository. No `.pt` checkpoint is necessary on the device.

Dependencies: `pip install numpy scipy pillow huggingface_hub onnxruntime`. TensorRT mode also needs `tensorrt` and `torch`. It does not need `pycuda`, because device buffers are torch CUDA tensors. `opencv-python-headless`, `polars`, and `pyarrow` are necessary only for `--dense-gt`.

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

With `--push-report`, reports go to `results/<name>.md` in the dataset repo. `--report DIR/` names the file `eval_<checkpoint>.md` automatically. Each report records the checkpoint, rotation, fold, GT mode, backend, batch, latency, instance counts, and the full per-tissue and whole-fold metric tables. To bulk-upload reports written elsewhere, use `scripts/push_dataset_hf.py --results-dir <dir>`.

Notes:

- `--checkpoint r2-*` evaluates `fold1/`, `r3-*` evaluates `fold2/`, and `r1-*` evaluates `fold3/`. Only the necessary fold is downloaded. A tile-count mismatch prints a warning. A bare `--onnx` or `--engine` defaults to fold3; use `--fold fold1|fold2|fold3` to override.
- GT is rendered from the tile annotations by default, so no parquet is downloaded. Pass `--dense-gt` for the literature-comparable dense-mask GT. The matching fold parquet is then downloaded from `RationAI/PanNuke` (`data/fold<N>-00000-of-00001.parquet`).
- `--max-images N` runs the first N sorted tiles for a quick smoke test. `--cpu` forces the ORT CPU execution provider. `--graphs-dir` overrides the `~/.cache/raycasted-deploy` cache.
- `--save-predictions` works on the ORT path only. It feeds `audit_lsp_cohorts.py`.
- Expected latency: read the `Inference: X ms/img` line. Post-processing (PIL rasterization and EDT overlap) runs on the CPU and dominates wall time on a full fold.
- Numbers are literature-comparable **only** against the `eval_lsp` protocol on the genuinely held-out fold of that rotation. See the table above.

## Benchmarking the exported graphs

`scripts/benchmark_deploy.py` times the network alone, outside the evaluator, and works on either exported artifact:

```bash
# ONNX Runtime mode (CUDA EP when available, else CPU)
python scripts/benchmark_deploy.py --onnx output/jetson-graphs/r1-t8.onnx --batch 8

# TensorRT mode against the engine the evaluator cached
python scripts/benchmark_deploy.py \
  --engine ~/.cache/raycasted-deploy/onnx/r1-t8.engine \
  --batch 8 --iters 200 --tegrastats \
  --md ~/reports/bench_r1-t8.md --json ~/reports/bench_r1-t8.json
```

To sweep the whole ladder without local graphs, pass checkpoint keys instead of an artifact. The graphs are pulled from `onnx/` in the dataset repo, and missing engines are built on the spot and cached next to the graph:

```bash
# all six checkpoints, ONNX and TensorRT, one comparison table
python scripts/benchmark_deploy.py --checkpoint all --backends both \
  --batch 8 --iters 200 --tegrastats \
  --md ~/reports/bench_ladder.md --json ~/reports/bench_ladder.json

# a subset, TensorRT only
python scripts/benchmark_deploy.py --checkpoint r1-t8,r1-t12 --backends trt --batch 8
```

The benchmark reports mean, median, p95, and p99 latency per forward pass. It also reports per-image time, throughput, and peak device memory during the timed loop. Device memory is device-wide, so ORT and TensorRT buffers are both included. With `--tegrastats` on a Jetson, it also reports board RAM peak and GR3D utilization. Parameters and FLOPs are read from the export `.meta.json`. FLOPs come from `torch.utils.flop_counter` on the eval graph, so they cover convolution and matrix multiplication only and exclude deformable-attention grid sampling. They are a lower bound at batch 1 and 256x256.

The ONNX Runtime rows on Jetson are CPU rows. The aarch64 `onnxruntime` wheels ship no `CUDAExecutionProvider`, and `onnxruntime-gpu` has no aarch64 build, so those rows are labelled `ort-cpu`. TensorRT is the GPU path and the only meaningful throughput number for the device.

Timing notes: every iteration is synchronized, so the numbers include TRT or ORT launch overhead. `--warmup` iterations are untimed. `--batch` sets the input shape. For TensorRT, `--batch` must not exceed the engine's maximum profile shape, which `--build-engine` sets to `max(--batch, 8)`.

## Visual samples

`scripts/visualize_deploy.py` renders three separate PNG files per tile: the model input, the GT polygon overlay, and the raw argmax prediction overlay. Each file is in its own folder:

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

The tile sample is deterministic: it uses evenly spaced tiles over the sorted fold listing, so a re-run produces the same folders. Overlays use one colour per nucleus class for both GT and predictions, with a light fill and a full-opacity outline. The predictions shown are the raw no-threshold `nc+1` argmax, which matches the evaluation protocol.
