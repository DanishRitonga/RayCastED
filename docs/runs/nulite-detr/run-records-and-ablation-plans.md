# Consolidated notes: run records, ablation plans, protocols

This file consolidates 12 smaller documents that are subsumed by it or by a
results document in this directory. The originals are kept for provenance;
where they disagree, the measurements in
`docs/runs/nulite-detr/cv3fold-and-ablation-results.md` and
`docs/runs/nulite-detr/diagnostics-and-closed-ablations.md` win.

Consolidated from: `v2-train50-thin-t8.md`, `v2-train30-appearance.md`,
`v2-train31-appearance-presence.md`, `v2-train32-appearance-imitation.md`,
`docs/diag/train33.md`, `empty-column-cost-plan.md`,
`empty-column-cost-conditional-plan.md`, `soft-inside-gate-plan.md`,
`t12-decoder-grid-plan.md`, `cv-lsp-protocol.md`, `query-recast-experiment.md`,
and the deleted raw dump `docs/r1-t8.txt`.

## 1. Run records and model variants

### 1.1 Train50 — thin FastViT-T8 (smaller variant; was the single-fold baseline)

`main/pannuke-thin-t8.yaml`, derived from the Train44 control (`main/pannuke-frozen-thaw-full.yaml`). Inherited unchanged: frozen NuLite encoder-decoder (`detr_backbone: frozen`), depthwise-pointwise fusion adapters on the U-Net skip concats (`detr_frozen_adapter: true`), and staged thaw at epoch 50 (`detr_frozen_oracle_unfreeze_decoder: true`, `detr_frozen_thaw_warmup_epochs: 50`). The score head is not shared; `detr_shared_layer_groups: 3` covers transformer layers only.

| setting | Train44 | Train50 |
|---|---|---|
| `nulite_variant` / `det_variant` | `fastvit_t12` | `fastvit_t8` |
| `nulite_ckpt` | `nuLiteT-fold1-sep-t12.pt` | `nuLiteT-fold1-sep-t8.pt` |
| `detr_ndl` / `detr_hd` / `detr_d_ffn` | 6 / 256 / 1024 | 5 / 192 / 512 |
| `detr_shared_layer_groups` | 0 | 3 |

Params: 6.20M unique (was 15.27M); frozen oracle 3.640M (T8 loaded from disk, 554/554 keys matched) vs 7.206M; detection head 2.519M vs 8.066M. `detr_nq: 300` is inert in grid mode — `_grid_decoder_input` derives `round(1/grid_size)**2` = 400 at `grid_size: 0.05`. Cut justifications: Train45 T12 2-group sharing cost −0.0017 bPQ for −2.1M params; Train44 truncation-probe centroid F1 L1 0.7602, L2 0.7945, L3 0.8048, L4 0.8051, L5 0.8064, L6 0.8310; transformer layers were 53.6% of Train44 params (6.123M of 15.27M).

Held-out Fold3, `eval_lsp.py`, 2,722 images / 66,654 GT, raw `nc+1` argmax, no NMS:

| checkpoint | params | bPQ | bDQ | bSQ | mPQ | macro bPQ | macro mPQ | P | R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **train50 last** | **6.20M** | 0.6337 | 0.7755 | 0.8025 | **0.4546** | 0.6532 | 0.4609 | 0.8222 | 0.7717 |
| train50 best | 6.20M | 0.6314 | 0.7758 | 0.8001 | 0.4547 | 0.6488 | 0.4580 | 0.8111 | 0.7758 |
| train44 last | 15.27M | 0.6374 | 0.7795 | 0.8044 | 0.4544 | 0.6578 | 0.4617 | 0.8440 | 0.7616 |
| train34 control | 24.7M | 0.6325 | 0.7759 | 0.8009 | 0.4476 | 0.6521 | 0.4578 | 0.8467 | 0.7583 |
| train36 reference | 24.7M | 0.6274 | 0.7690 | 0.8007 | 0.4445 | 0.6458 | 0.4498 | 0.8555 | 0.7463 |

Cohorts (Train50 / Train44): matched 51,066 / 50,438 (+628); `good_suppressed_bg` **8,782 / 9,731 (−949)**; `no_good_polygon` 6,403 / 6,255 (+148); `wrong_type` 7,729 / 7,945 (−216); `unmatched_predictions` **11,491 / 9,711 (+1,780)**; `duplicate_like_raw` 40 / 50; `raw_predictions` 62,590 / 60,158. Thinning buys suppression recovery and pays −0.022 precision for +0.010 recall.

Validator peaked ep251 (bPQ 0.6574), 0.6522 at ep332; `last.pt` kept per protocol (best vs last 0.0023 apart held-out); the last-20 validator window under-rated the run by −0.0089 bPQ vs a −0.0037 held-out gap. Repro: `SKIP_SEG=1 DET_NAME=train50_thin-t8-aggressive scripts/train_thin_t8.sh` (agents must not launch); weights `output/v2/train50_thin-t8-aggressive/weights/last.pt`. Single fold — 3-fold CV still required before comparison with LSP-DETR (macro bPQ 0.675 / mPQ 0.482) or LKCell.

### 1.2 Train30 / 31 / 32 — supervised query appearance series

`output/v2/trainNN/weights/last.pt`, stop epoch 332 of the unchanged 600-epoch cosine schedule. Train36 stopped at 246 — provisional, unmatched reference (in the Train50 doc it reads bPQ 0.6274 / macro 0.6458). Values rescored 2026-10-25 with PIL fill + LSP-DETR distance-based ownership.

| Metric | Train30 | Train31 | Train32 | Train36 |
|---|---:|---:|---:|---:|
| Whole bPQ | 0.6273 | 0.6266 | 0.6272 | 0.6269 |
| Whole bDQ | 0.7663 | 0.7670 | 0.7666 | 0.7685 |
| Whole bSQ | 0.8025 | 0.8009 | 0.8013 | 0.8006 |
| Whole mPQ | 0.4405 | 0.4432 | 0.4435 | 0.4443 |
| Macro bPQ | 0.6461 | 0.6442 | 0.6468 | 0.6449 |
| Macro mPQ | 0.4445 | 0.4454 | 0.4478 | 0.4493 |
| Precision | 0.8550 | 0.8582 | 0.8609 | 0.8554 |
| Recall | 0.7443 | 0.7439 | 0.7387 | 0.7463 |
| Raw predictions | 58,021 | 57,784 | 57,195 | — |

Mechanisms — **Train30**: 32-ch stride-2 appearance map from det-stream `b1`/`b3`, sampled at center + 8 interior + 8 exterior radial points, zero-init residual injection after layer-3 recasting, BCE+Dice weight 0.25, polygon/oracle masked attention disabled, `detr_presence_weight: 0.0`. **Train31**: adds a training-only balanced query-presence BCE (weight 0.1; positive = center in GT and GT center in predicted polygon; ≥4 px outside all GTs with no GT centroid = negative; ambiguous ignored; production head stays strict one-to-one). **Train32**: Train30 with presence off plus training-only cosine-softmax exemplar imitation (students = Hungarian owners with GT area ≤200 px²; detached larger same-type correctly-fired owners as exemplars; duplicate-negative prototype from unmatched mutual-center queries; weight 0.1, temperature 0.1). Train32 is explicitly outside the three-run appearance plan.

Verdicts: appearance gave a small bSQ gain, no detection gain; presence was within noise (slight precision and whole-mPQ gain, no bPQ or recall gain) and did not resolve foreground suppression; imitation moved the operating point +0.006 P / −0.006 R vs Train30. No fourth controlled variant. Matched-stop protocol: launch with `--epochs 600 --end 332`, never `--epochs 332`.

### 1.3 Train33 — generalization diagnosis (read-only)

`output/f1-train/train33/weights/best.pt` ("recast experiment", fold1, 600 ep). train=fold1 (2656), val=fold2 (2523), test=fold3 (2722); 384 unaugmented tiles per split, eval mode. `contrib = head.weight[:,-1]*head_input[-1]`; `feature_margin = (z − contrib)[gt_cls] − (z − contrib)[∅]`.

| split | n | BG/∅ error | feature margin | seed margin |
|---|---|---|---|---|
| train (fold1) | 8,491 | **7.3%** | +7.46 | +0.020 |
| val (fold2) | 9,107 | **25.4%** | +2.85 | +0.018 |
| test (fold3) | 9,171 | **25.7%** | +3.25 | +0.019 |

BG error by size (px², train/val/test): <100 → 58.7/58.6/69.9; 100–249 → 5.4/39.5/45.1; 250–499 → 0.5/17.7/18.6; ≥500 → 0.2/9.4/9.2. Tiny nuclei fail even on train (resolution/shape); the generalization gap sits in 100–249 px². Ruled out: seed cue (25.4→25.5%), frozen FG prior (Dice 0.850 vs 0.825/0.827), composition reweighting (7.5 vs 24.1%), BN statistics (no gain; per-split recalibration 80% even on train), head miscalibration (ridge probe val 80.3 / test 81.5 ≈ model head 81.1/82.7). Nearest-centroid cosine 0.674 → ~0.41; b5 std 0.420 → 0.330/0.328; input R/G drift 1.512 → 1.551. Diagnosis: transfer limitation of the sparsely supervised query features, not the classifier. Proposed: dense auxiliary supervision on b3/b4/b5, stain normalization/augmentation, less sparse-head overfit. Validation diagnostics, not literature PQ.

## 2. Ablation plans whose results live elsewhere

### 2.1 Soft inside gate — `main/pannuke-thin-t12-soft-inside.yaml`

- **Question:** the constant `9999.0` veto on out-of-polygon queries forces GTs onto worse inside queries; 41.8% of 1,234 held-out GTs have a nearby outside query beating every nearby inside query.
- **Flags:** `detr_matcher_soft_inside: true`, `detr_matcher_soft_inside_w` (20), `detr_matcher_soft_inside_p` (2); cost `min(w*excess**p, 9999)` with `excess = clamp(dist/d_phi − 1, 0)`, helper `_points_inside_star_excess`, clamp kept for fp16 AMP. Calibration frozen pre-eval (outside excess median 0.495, p90 0.848); off-path byte-identical. Biased probe: 27% of GT slots change query at w=20; flip rate 28.6/26.6/25.6/25.4% at w=2/20/200/1000.
- **Rule:** adopt iff bPQ *and* macro bPQ both beat the control (0.6372 / 0.6566) by > 0.002; reject if bPQ drops > 0.002; always report `good_suppressed_bg` and `unmatched_predictions`.
- **Verdict:** rejected — `train56_soft-inside`, bPQ **0.6345 (−0.0027)**. Geometry lever closed.

### 2.2 Additive empty-column cost — `main/pannuke-thin-t12-empty-cost.yaml`

- **Question:** class-vs-class distance is signal-free (`p(correct) − p(best_wrong)` median 0.000, range −0.007..0.000, 1,241 GTs) while `p(correct) − p(empty)` has median 0.269 (min 0.113); 71.6% of GTs have a nearby query with `p(empty) > 0.5`. Only the empty column is worth costing.
- **Flag:** `detr_matcher_empty_cost: true`; `cost_class += lambda * −log(1 − p_empty + 1e-8)`, `lambda = 1.0` frozen a priori. Row-constant across GT columns, so it cannot reorder an assignment — only change which rows stay unused. Skipped when `no_object` is off; flag-off byte-identical.
- **Rule:** as 2.1 (control 0.6372 / 0.6566). Out of scope: leaving GTs unmatched, a λ sweep, wrong-class separation, the dead `detr_cost_inside` key.
- **Verdict:** `train57_empty-cost` bPQ **0.6391 (+0.0019)** / macro 0.6578 — below the +0.002 bar. λ=2 gave 0.6360 (−0.0012), rejected; sweep closed (non-monotone, consistent with row-constancy). Cohort move +118 `good_suppressed_bg`.

### 2.3 Conditional empty-column cost — `main/pannuke-thin-t12-empty-cost-cond.yaml`

- **Question:** the remaining non-row-constant shape — renormalise the focal input over {true class, no-object}: `p_cond = p_class/(p_class + p_empty + 1e-8)`, `cost_class = focal(p_cond)` (alpha 0.25, gamma 2.0). λ unused; strength set by the focal params and the head's empty mass. No geometry, so `cost_xy` and `cost_radial` are untouched.
- **Flag:** `detr_matcher_empty_cost_mode: additive -> conditional` (one key vs the λ=1 arm; two keys vs control, adding `detr_matcher_empty_cost: true`). Surface: `RayCastHungarianMatcher.__init__` validates `additive|conditional`, loss forwards via `getattr` so old checkpoints load, `train.py` reads it, `config.py` schema key, `tests/phase_10/test_matcher_empty_cost_conditional.py` (7 tests).
- **Rule:** as 2.1; also compare against the additive arm — does the cohort move further than +118?
- **Verdict:** none recorded — run `train59_empty-cond`, `scripts/train_empty_cond.sh`, ~6.6 h, batch 16, fold1 train / fold2 val / fold3 held out.

### 2.4 T12 decoder grid — `scripts/train_ablation_t12.sh`

- **Question:** is the Train50 head thinning load-bearing at T12 too (symmetric to the finished T8 grid)? If T12 rewards `ndl6`/`hd256`, the thinning claim is backbone-specific and must be reported as such.
- **Six one-key variants** (`ETLConfig`-verified against `main/pannuke-thin-t12.yaml`): `ndl6` 5→6, `ndl4` 5→4, `g2` 3→2, `g0` 3→0, `hd128` 192→128, `hd256` 192→256. Names `train55_ablation-t12-<v>`, `--epochs 600 --end 332`, batch 16; skips variants whose `last.pt` exists.
- **Rule:** compare to the T12 base (`train52_fastvit-t12`, bPQ 0.6372, macro 0.6465) and the T8 winner (`hd128`, bPQ 0.6333, 5.77M); a config counts only if **both** whole-fold bPQ and macro bPQ rise by more than the ~0.002 noise. `g2` losing again confirms layer sharing reliably hurts.
- **Cost:** T12 base 70.9 s/epoch; ~39–40 h total; ~2.5 min per eval. **Verdict:** none — status "plan, not launched".

## 3. Protocol notes — `eval_lsp.py` (cv-lsp-protocol.md, 2026-09-07)

All pre-Train36 "test-set" numbers were measured on fold3 tiles that were the *training* fold (contamination found when rotation-1 of the 3-fold CV was built), so the LSP-DETR protocol is replicated exactly: dense parquet GT (not 64-ray polygons); no confidence threshold (any query whose argmax is a real class is kept, ∅ dropped); per-image binary PQ (IoU>0.5, Hungarian) then mean over images, same for per-class mPQ over GT-present classes; bMPQ/mMPQ variants; centroid F1 at r=12 px globally; per-tissue accumulation with macro mean over 19 tissues; no polygon NMS. **Correction 2026-10-25:** the original evaluator used OpenCV filling and largest-area-first ownership; LSP-DETR uses PIL filling and per-pixel interior-distance ownership. Numbers in that doc predate the fix.

| rotation-1 locked t12-sep (`output/f1-train/train/weights/best.pt`, 7.85M, fastvit_t12, hd128, 400 grid queries, ∅ class) | whole-fold | macro 19 |
|---|---:|---:|
| bPQ | 0.5969 | 0.6202 |
| mPQ | 0.4190 | 0.4293 |
| bDQ / bSQ | 0.7369 / 0.7919 | — |
| bMPQ / mMPQ | 0.6082 / 0.4261 | — |
| F1 (r=12) | 0.7736 (P 0.8873 / R 0.6857) | — |

66,654 GT / 51,506 predictions; bPQ Colon 0.4948 (worst) → Kidney 0.6661 (best); mPQ Colon 0.3535 → Bladder 0.5126. Comparator `train19` (s12 OLD pre-parity decoder, fold3→fold2, `output/nulite/train19/weights/best.pt`, 15.46M, era-correct code at b7444b6): bPQ 0.5973 / macro 0.6148, mPQ 0.4200 / 0.4223, bDQ 0.7349, bSQ 0.7938, F1 0.7778 (P 0.8905 / R 0.6904); 59,872 GT / 46,415 predictions. Reference LSP-DETR macro (3-fold, final ckpt) **bPQ 67.5 / mPQ 48.2** (LKCell 68.4/50.3, CellViT 67.9/49.8); the gap is dominated by recall. Next steps named: rotations 2–3, ∅-prob/threshold sweep (∅ weight currently 2.0), architecture levers (old vs parity decoder ~wash, 0.620 vs 0.615).

## 4. Query recast experiment (`query-recast-experiment.md`, 2026-09-19)

Frozen FG oracle + trainable FastViT-T12 det stream, 400 grid queries, six width-256 decoder layers, respawn disabled. One content correction after layer 3: a 3×3 stencil (±4 input px) at each predicted center samples the finest det feature map and the sigmoid FG map; foreground-weighted pooling gives a 256-d descriptor z; `q' = q + g·Wz`, with the gate a learned sigmoid of LayerNorm([q, P(BG), mean local FG]) scaled by P(BG)·mean local FG. P(BG) is a routing heuristic only — the focal classification loss and the inference decision are unchanged. Positions and probability cues detached; W zero-init (exact identity at start). 66,311 new params at width 256; ~56 MiB of stored activations at batch 16 FP32 (not a total-memory figure). No top-K, peak extraction, relocation, second decoder pass, extra prediction layer, or residual matching loss.

Config: `detr_recast: true`, `detr_recast_after_layer: 3` (one-based, must precede the final/eval layer), `detr_recast_radius_px: 4.0`, `detr_respawn: false`. Baseline = identical recipe with `detr_recast: false`, fresh initialization and output dir, same fold split and seed; do not resume the broken respawn checkpoint. Doc status: implemented, training not launched, no quality results; GPU profiling was unavailable (driver unreachable).

## 5. Raw eval dump — `docs/r1-t8.txt`

Unformatted console capture of an `eval_lsp.py` run (rotation-1, T8) on Fold3: progress lines, 2,722 images at batch 8, **21.8 ms/img**. GT instances 66,654; raw non-∅ predictions **64,862**; no checkpoint path recorded. Body is a per-tissue table of bDQ/bSQ/bPQ/mPQ/F1/P/R over all 19 tissues.

Headline: macro over 19 tissues bPQ **0.6515**, mPQ **0.4591**. Whole-fold bPQ **0.6320**, mPQ **0.4528**, bDQ **0.7735**, bSQ **0.8008**, mDQ 0.5549, mSQ 0.6575, F1 **0.7949** (P 0.8218 / R 0.7698, centroid r=12, global). Best bPQ: Liver 0.7030, Stomach 0.6978, Bladder 0.6894; worst: Colon 0.5417, Skin 0.6113, Uterus 0.6262. mPQ range Skin 0.3685 → Bladder 0.5519.

## 6. Stale or contradictory statements

| doc | statement | conflict |
|---|---|---|
| `soft-inside-gate-plan.md` | "implemented and unit-tested; **not yet trained**" | `empty-column-cost-conditional-plan.md` records the result: bPQ 0.6345 (−0.0027), rejected, "the inside gate is settled negative". |
| `empty-column-cost-plan.md` | plan only, no verdict; control macro bPQ 0.6566 | Result exists (`train57_empty-cost` 0.6391 / 0.6578, below bar); the doc was never updated past the plan. |
| `empty-column-cost-conditional-plan.md` | "implemented, not yet trained" | No verdict in any of the 12 docs; unverified whether `train59_empty-cond` has since finished. |
| `t12-decoder-grid-plan.md` | T12 base "bPQ 0.6372, macro bPQ **0.6465**" | Every other doc uses macro **0.6566** for `train52_fastvit-t12`; 0.6465 also equals Train36's macro bPQ in the Train50 doc — likely a copy error. |
| `t12-decoder-grid-plan.md` | "plan — **not launched**"; grid "never ran" | Possibly stale: later T12 matcher arms (`train56`, `train57`) did train on the same base. Grid status itself unverified here. |
| `t12-decoder-grid-plan.md` | "FastViT sweep … T12 wins whole-fold bPQ (0.6395)" | Differs from the 0.6372 used elsewhere as the T12 base; probably a different sweep member, undocumented. |
| `t12-decoder-grid-plan.md` | T8 grid "finished … evaluated" | No T8-grid results doc among these 12; the hd128 winner (0.6333, 5.77M) is only quoted second-hand. |
| `query-recast-experiment.md` | "training not launched. No quality results yet." | `docs/diag/train33.md` evaluates `output/f1-train/train33/weights/best.pt` as the "(recast experiment; trained fold1, 600 ep)" — the run exists. |
| re-scoring drift | Train30 0.6274, Train31 0.6269, Train36 0.6274 (own docs) | Train32's table reads 0.6273 / 0.6266 / 0.6269 and Train36 macro bPQ 0.6449 vs 0.6458. ~0.0005–0.0009 apart: re-eval noise, not a mechanism effect. |
| `cv-lsp-protocol.md` | bPQ 0.5969 / macro 0.6202 rotation-1 | Pre-2026-10-25 evaluator (OpenCV fill, largest-area ownership); stale by its own note, superseded by `docs/diag/lsp-evaluator-correction-2026-10-25.md`. |
| `v2-train30-appearance.md` | macro mPQ 0.4444 > whole mPQ 0.4404 | Legitimate (macro over tissues), but Train32's version of the same run reads 0.4445 / 0.4405. |
