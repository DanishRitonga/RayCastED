# RayCastED

**RayCast-based End-to-end Detection**. The name also describes the method: the model casts rays from a centroid.

RayCastED detects and segments nuclei in H&E histopathology images. Each detection is a centroid and 64 radial distances. The output is therefore a star-convex polygon, not an axis-aligned box. The model produces the polygons in one forward pass. It does not use NMS, clustering, watershed, a confidence threshold, or deduplication.

The current model is **NuLite-DETR**. A NuLite U-Net (FastViT-T8 or FastViT-T12) supplies a foreground map and pyramid features to a DETR decoder. The decoder uses 400 fixed grid queries. It uses class-aware one-to-one Hungarian matching. It predicts independent sigmoid logits for five nucleus classes and one explicit empty column. At inference, the model keeps a query only when a real class has a higher logit than the empty column.

## Pipeline

```
Raw datasets (Parquet / GeoJSON / CSV)
        ↓  ingest            (IngestorOrchestrator → .npz, image + raycast annotations)
.npz files                      [pixel space]
        ↓  transform         (SpatialChunker + NormalizerAndPadder)
.npz tiles                      [content_h, content_w preserved]
        ↓  seg oracle        (train_nulite_seg.py → NuLite-T U-Net + foreground map)
oracle checkpoint               [frozen backbone, thawed from epoch 50]
        ↓  detector train    (RayCastTrainer → NuLite-DETR)
trained weights
        ↓  eval / export     (eval_lsp.py → bPQ/mPQ; export_nulite_detr.py → ONNX)
```

The pipeline uses one array format from start to end. No conversion occurs between the ETL stage and the model:

```
[class_id, cx, cy, d_1..d_R]    shape (N, 2+R+1), float32, pixel space
```

The collated batch adds a `batch_idx` column at the front. `RayCastTileDataset._normalise()` is the only place that divides coordinates by `crop_size`.

## Repository layout

| path | contents |
|---|---|
| `raycasted/data/etl/` | ingest, transform, ops (single source of truth for geometry), loaders |
| `raycasted/model/nulite_detr_model.py` | the model, loss composition, frozen oracle, auxiliary objectives |
| `raycasted/model/nulite_detr_loss.py` | Hungarian matcher and polygon loss |
| `raycasted/model/blocks/nulite_detr.py` | query decoder and recasting |
| `raycasted/model/blocks/nulite.py` | NuLite encoder-decoder and oracle |
| `raycasted/model/train.py` | config wiring, data collation, validator labels |
| `raycasted/model/train_nulite_seg.py` | standalone oracle trainer |
| `raycasted/evals/eval_lsp.py` | the only literature-facing evaluator |
| `raycasted/evals/eval_lsp_deploy.py` | the same protocol through ONNX Runtime / TensorRT |
| `main/*.yaml` | retained recipes. `main/pannuke-thin-t12.yaml` is the baseline. `main/pannuke-thin-t8.yaml` is the smaller variant. |
| `scripts/` | oracle, thin-model, CV and ablation runners |
| `archive/fcn/` | archived legacy YOLO26/FCN code, configs, and tests |
| `archive/experiments/` | archived closed-mechanism configs, runners, and tests |

## Commands

```bash
# Install (uv + Python 3.11)
uv sync

# Lint + format (both, before committing)
uv run ruff check . && uv run ruff format .

# Tests
uv run python -m pytest tests/phase_10/ -x -q

# Pipeline stages
uv run python -m raycasted.pipeline --config main/dataset.yaml --output output/ --stage ingest --dataset PanNuke
uv run python -m raycasted.pipeline --config main/dataset.yaml --output output/ --stage transform
uv run python -m raycasted.pipeline --config main/pannuke-thin-t12.yaml --output output/v2 \
  --stage train --epochs 600 --end 332 --batch 16 --device 0

# Held-out evaluation and cohort audit
uv run python -m raycasted.evals.eval_lsp \
  --weights output/v2/train52_fastvit-t12/weights/last.pt \
  --data-dir output/v2/transformed/test \
  --parquet raycasted/data/dataset/PanNuke/data/fold3-00000-of-00001.parquet \
  --batch 8 --workers 0 --device 0 --save-predictions
uv run python -m raycasted.evals.audit_lsp_cohorts --cache <predictions.npz> --parquet <parquet> --output-prefix <prefix>

# Jetson export
uv run python -m raycasted.export.export_nulite_detr --weights <last.pt> --validate
```

`bash clean_cache.sh` clears caches after tests.

**Do not launch training.** The user starts training. Prepare a recipe in `main/` and give the command to the user.

## Evaluation contract

`raycasted/evals/eval_lsp.py` is the only evaluator that supports a literature claim. It scores the original dense PanNuke masks from the fold parquet. It keeps the raw `nc+1` all-class argmax with no threshold and no NMS. It rasterises polygons with PIL. It resolves overlap pixels by greatest Euclidean interior distance, which is LSP-DETR's test-time ownership rule. Report per-image bPQ/mPQ means and per-tissue macro values. Use `last.pt`.

Do not compare these numbers with results from `eval_pannuke.py`, from confidence-thresholded inference, from polygon ground truth, or from a training fold used as a test fold. The evaluator correction of 2026-10-25 is in `docs/diag/lsp-evaluator-correction-2026-10-25.md`.

## Data

| dataset | format | notes |
|---|---|---|
| PanNuke | Parquet (dense masks) | 3 folds (2,656 / 2,523 / 2,722 tiles), 5 classes, 19 tissues |
| MoNuSAC | Parquet (instance masks) | multi-organ |
| PUMA | GeoJSON (polygon vertices) | multi-organ |
| PanopTILs | CSV (polygon coordinates) | TILs |

## Documentation

- [`HANDOVER.md`](HANDOVER.md) — current state, 3-fold results, closed levers.
- [`docs/runs/nulite-detr/cv3fold-and-ablation-results.md`](docs/runs/nulite-detr/cv3fold-and-ablation-results.md) — the citable 3-fold numbers.
- [`docs/runs/nulite-detr/diagnostics-and-closed-ablations.md`](docs/runs/nulite-detr/diagnostics-and-closed-ablations.md) — the failure analysis and the reason for each closed lever.
- [`docs/runs/nulite-detr/run-records-and-ablation-plans.md`](docs/runs/nulite-detr/run-records-and-ablation-plans.md) — older run records and ablation plans.
- [`docs/deploy/nulite-detr-jetson.md`](docs/deploy/nulite-detr-jetson.md) — ONNX/TensorRT deployment.
- [`docs/archive/pre-detr-2026/`](docs/archive/pre-detr-2026/) — historical YOLO26/FCN material. Do not use its architecture, protocol, or numbers.

## Deployment

The target device is an NVIDIA Jetson (Orin Nano). The export path is ONNX, then TensorRT. Each rotation needs its own export because the frozen oracle is part of the graph. Build FP16 engines on the device. The six checkpoints for the T8/T12 ladder are in [`docs/jetson-checkpoints.yaml`](docs/jetson-checkpoints.yaml).

## Code style

Ruff settings: line length 120, single quotes, Google-style docstrings, and isort with `raycasted` as a first-party package.

## Gotchas

- Parallel work uses `multiprocessing.get_context('spawn')`. The `fork` start method deadlocks with OpenMP backends.
- Cast to `.float()` before `torch.cdist` and IoU math under AMP.
- The validator must skip the `/255` step in `preprocess_batch`. The tiles arrive as float32 values in the range [0,1].
- Use the Ultralytics `InfiniteDataLoader`, not a plain `DataLoader`. Ultralytics calls `train_loader.reset()`.
- `n_rays` is mutable through `constants.configure_rays(n)`. The pipeline calls it at startup. Tests must also call it.
- A `results.csv` column exists only while its loss weight is greater than zero. Read bPQ by the `metrics/bPQ` header. Never read bPQ by field index.
- Validator bPQ is a training diagnostic. It has repeatedly disagreed with the held-out ranking.
