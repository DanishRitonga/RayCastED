# RayCastED

**RayCast-based End-to-end Detection** — *ray-cast* it.

A query-based polygon detector for nuclei in H&E histopathology. Each detection is
a centroid plus 64 radial distances, so the output is a star-convex polygon rather
than an axis-aligned box, and the polygons are produced end-to-end: no NMS, no
clustering, no watershed, no confidence threshold.

The current model is **NuLite-DETR**: a frozen-then-thawed NuLite-T8 U-Net supplies
the foreground map and pyramid features to a DETR-style decoder with 400 fixed grid
queries, class-aware one-to-one Hungarian matching, and independent sigmoid logits
over five nucleus classes plus an explicit no-object column. Inference keeps a query
only when a real class beats the empty column.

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

One array format is used end to end, with no conversion between ETL and model:

```
[class_id, cx, cy, d_1..d_R]    shape (N, 2+R+1), float32, pixel space
```

The collated batch adds a leading `batch_idx`; normalisation by `crop_size` happens
only in `RayCastTileDataset._normalise()`.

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
| `main/*.yaml` | recipes (`main/pannuke-thin-t12.yaml` is the baseline; `-thin-t8` is the smaller variant) |
| `scripts/` | oracle, thin-model, CV and ablation runners |

## Commands

```bash
# Install (uv + Python 3.11)
uv sync

# Lint + format (both, before committing)
uv run ruff check . && uv run ruff format .

# Tests
uv run python -m pytest tests/phase_6/ -x -q
uv run python -m pytest tests/phase_6/test_loss.py::test_constructor -xvs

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

**Do not launch training.** The user starts it. Prepare a recipe in `main/` and hand
over the command.

## Evaluation contract

`raycasted/evals/eval_lsp.py` is the only evaluator that supports a literature claim.
It scores the original dense PanNuke masks from the fold parquet, keeps the raw
`nc+1` all-class argmax with no threshold and no NMS, rasterises polygons with PIL,
and resolves overlap pixels by greatest Euclidean interior distance (LSP-DETR's
test-time ownership). Report per-image bPQ/mPQ means plus per-tissue macro values,
using `last.pt`.

Anything from `eval_pannuke.py`, from confidence-thresholded inference, from polygon
ground truth, or from a training fold used as a test fold is not comparable. The
evaluator correction on 2026-10-25 is documented in
`docs/diag/lsp-evaluator-correction-2026-10-25.md`.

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
- [`docs/runs/nulite-detr/diagnostics-and-closed-ablations.md`](docs/runs/nulite-detr/diagnostics-and-closed-ablations.md) — what the failure is and why each closed lever was closed.
- [`docs/runs/nulite-detr/run-records-and-ablation-plans.md`](docs/runs/nulite-detr/run-records-and-ablation-plans.md) — older run records and ablation plans.
- [`docs/deploy/nulite-detr-jetson.md`](docs/deploy/nulite-detr-jetson.md) — ONNX/TensorRT deployment.
- [`docs/archive/pre-detr-2026/`](docs/archive/pre-detr-2026/) — historical YOLO26/FCN material. Do not use its architecture, protocol or numbers.

## Deployment

Target NVIDIA Jetson (Orin Nano) via ONNX → TensorRT. Each rotation needs its own
export because the frozen oracle is baked into the graph; FP16 engines are built
on-device. The six checkpoints for the t8/t12 ladder are listed in
[`docs/jetson-checkpoints.yaml`](docs/jetson-checkpoints.yaml).

## Code style

Ruff: line length 120, single quotes, Google-style docstrings, isort with `raycasted`
first-party.

## Gotchas

- Parallel work uses `multiprocessing.get_context('spawn')`; `fork` deadlocks with OpenMP backends.
- Cast to `.float()` before `torch.cdist` and IoU math under AMP.
- The validator must skip the `/255` in `preprocess_batch`: tiles arrive as float32 in [0,1].
- Use Ultralytics' `InfiniteDataLoader`, not plain `DataLoader` — Ultralytics calls `train_loader.reset()`.
- `n_rays` is mutable through `constants.configure_rays(n)`; the pipeline calls it at startup and tests must too.
- A `results.csv` column exists only while its loss weight is `> 0`, so read bPQ by the `metrics/bPQ` header, never by field index.
- Validator bPQ is a training diagnostic; it has repeatedly disagreed with held-out rank.
