# PanNuke Evaluation Protocol (literature-comparable)

This is the **only** evaluation that can be compared with published PanNuke numbers (LSP-DETR, LKCell, CellViT, and others). Read this document before you report a metric.

## Summary

- Use `raycasted/evals/eval_lsp.py` on a **genuinely held-out fold**. Use **no confidence threshold** and decode with the `argmax != no-object` rule.
- Report **per-tissue macro bPQ and mPQ** (the `Average` row). Also report whole-fold per-image means for detail.
- Report the **final** checkpoint (`last.pt`). See "Checkpoint choice" below.
- Every other source is **not** comparable to the literature. This includes `eval_pannuke.py`, the validator's fitness, and historical numbers in `docs/runs/*`.

## Why other numbers do not count

| source | protocol | comparable to literature? |
|---|---|---|
| `evals/eval_lsp.py` | dense parquet GT, no confidence threshold, per-image PQ, per-tissue macro | **YES** |
| `evals/eval_pannuke.py` | older global-PQ protocol, `conf=0.20`, polygon GT | no |
| validator `fitness` (default 0.3·mAP50 + 0.7·bPQ; override with `training.fitness_weights`) | polar same-center IoU proxy at `conf=0.20`, on the **val** fold | no. It is used only for checkpoint selection. |
| `docs/archive/pre-detr-2026/*` (historical) | YOLO26/FCN era, `conf≈0.5`, polygon GT, training-fold contamination | no. Do not cite it. |

Contamination rule: evaluate a model only on a fold that it did **not** use for training or validation. Historical `train18..36` "test" numbers were measured on their training fold. They are therefore invalid for comparison.

## Data

- Folds (HF `RationAI/PanNuke`): **fold1 = 2656**, **fold2 = 2523**, and **fold3 = 2722** tiles. Each tile is 256×256 at 0.25 mpp.
- Ground truth: dense instance masks in the fold parquet (`raycasted/data/dataset/PanNuke/data/fold<N>-00000-of-00001.parquet`). Categories `0..4` are Neoplastic, Inflammatory, Connective, Dead, and Epithelial. The per-tissue macro uses **19 tissues**.
- Tile-to-GT matching: tile names have the form `*_roi_<id>.npz`. The ROI id indexes the parquet row. The ids are unique, and the tile `tissue` field matches its parquet row.
- Current rotation-1 tile tree: `output/v2/transformed/`. `train/` is fold1, `val/` is fold2, and `test/` is fold3. The historical `output/f1-train/transformed/` tree uses the same rotation.

## Decoding (must match training)

1. Run inference on each held-out tile without augmentation.
2. Use the `nc + 1` logits. The last column is no-object (∅). **Keep** a query if and only if `argmax(logits) != last column`.
3. The class label is the `argmax` over the real columns. Do **not** apply a confidence threshold. The argmax decision alone keeps a query.
4. Convert predicted polygons from normalized coordinates to pixels with `× crop_size` (256).
5. Fill each polygon with PIL. Assign each overlapping pixel to the mask with the greatest Euclidean interior distance, as in LSP-DETR. Remove predictions that this assignment leaves empty. Do not use NMS or another duplicate filter. The previous largest-area-first resolver is available only through `--compare-legacy-overlap` for a labelled diagnostic.

## Metrics

- **bPQ / bDQ / bSQ**: per-image binary PQ, then mean over images. For each image, compute the IoU matrix (predictions × targets). Run Hungarian matching on `−IoU` and keep matches with `IoU > 0.5`. Then `tp = #kept`, `dq = tp / (0.5·P + 0.5·M)`, `sq = Σ matched IoU / tp`, and `pq = dq·sq`. Skip images with empty ground truth.
- **mPQ / mDQ / mSQ**: per-image mean over classes that are present in the ground truth, then mean over images. This metric captures classification and type errors that bPQ hides.
- **bMPQ / mMPQ**: masked variants. The evaluator first zeroes prediction pixels that overlap any ground-truth mask. These variants isolate false positives on background.
- **F1 / P / R**: centroid-distance Hungarian matching with a **radius of 12 px**. The sums of tp, fp, and fn are global.
- The **`Average` row is the per-tissue macro** over the 19 tissue means. Report this value as the headline number.

## Command

```bash
uv run python -m raycasted.evals.eval_lsp \
  --weights output/<rotation>/<run>/weights/last.pt \
  --data-dir output/<rotation>/transformed/test \
  --parquet raycasted/data/dataset/PanNuke/data/fold3-00000-of-00001.parquet \
  --batch 16 --device 0
# optional: --workers 4 ; --compare-legacy-overlap (historical comparison)
```

The evaluator writes progress and results to the terminal. Redirect the output to a log file when you need a record.

## Checkpoint choice

- Report the **final** checkpoint (`last.pt`).
- **Caution:** the validator selects `best.pt` by its proxy fitness, not by `eval_lsp`. The proxy uses polar same-center IoU with `conf=0.20` on the val fold. The default fitness is `0.3 * mAP50 + 0.7 * bPQ`. Change it with `training.fitness_weights`. The proxy can mis-rank runs: the measured bias is +0.003 to +0.030, and it has reversed orderings against the real metric. A paired sweep over the 12 CV runs found that `best.pt` is 0.0014 bPQ **worse** than `last.pt` on the held-out fold and better in only 2 of 12 runs. Report `eval_lsp` on `last.pt`, or report both.
- `raycasted/evals/eval_lsp.py` uses `ckpt['model']` when the checkpoint contains it. It uses `ckpt['ema']` only when `model` is absent. Old checkpoints store only `model` (`ema = None`), so evaluation uses the stored model weights. New checkpoints from the standalone trainer store both `model` and `ema`.

## 3-fold cross-validation

1. Select a rotation. `split_map` in the recipe assigns the train, val, and test folds. Rotation-1 uses train=fold1, val=fold2, and test=fold3.
2. Train one model for each rotation with a **fresh `--output` directory**.
3. Evaluate the held-out test fold with `eval_lsp.py`.
4. Report the **mean ± standard deviation of the per-tissue macro bPQ and mPQ over the 3 test folds**, using the final checkpoint.

```bash
uv run python -m raycasted.pipeline --config main/pannuke.yaml \
  --output output/<run> --stage train --epochs 600 --batch 16 --device 0
```

## Reference (per-tissue macro, 3-fold CV, final checkpoint)

| model | bPQ | mPQ |
|---|---|---|
| LSP-DETR | 0.675 | 0.482 |
| LKCell | 0.684 | 0.503 |
| CellViT | 0.679 | 0.498 |

The following historical held-out fold3 results are for orientation only. All models were trained on fold1, and the scores predate the overlap correction. Use the corrected evaluator for any new comparison.

| run | macro bPQ | macro mPQ | note |
|---|---|---|---|
| train23 | **0.6393** | 0.4369 | best bPQ (grid + seed as 4th level) |
| train18 | 0.6385 | 0.4369 | capacity head |
| train19 | 0.6362 | **0.4417** | best mPQ (round-robin schedule) |
| train26 | 0.6289 | 0.4367 | best bDQ 0.7572 |

## Gotchas

- Never evaluate on the training fold or the validation fold.
- Do not compare validator `fitness` or validator bPQ across runs. The protocol differs, and the value is noisy and biased.
- `eval_pannuke.py` numbers are historical and not comparable. Keep them for internal deltas only.
- The PQ mean skips empty-GT images in both protocols. The denominator is therefore the number of non-empty images.
- Evaluations recorded before the 2026-10-25 overlap correction used the largest-first rule. See `docs/diag/lsp-evaluator-correction-2026-10-25.md`.
