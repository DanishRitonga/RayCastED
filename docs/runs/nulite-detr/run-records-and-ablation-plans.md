# Consolidated notes: run records, ablation plans, protocols

This file consolidates 12 smaller documents that it or a results document in this directory subsumes. The originals are kept for provenance. Where they disagree, the measurements in `docs/runs/nulite-detr/cv3fold-and-ablation-results.md` and `docs/runs/nulite-detr/diagnostics-and-closed-ablations.md` win.

Consolidated from: `v2-train50-thin-t8.md`, `v2-train30-appearance.md`, `v2-train31-appearance-presence.md`, `v2-train32-appearance-imitation.md`, `docs/diag/train33.md`, `empty-column-cost-plan.md`, `empty-column-cost-conditional-plan.md`, `soft-inside-gate-plan.md`, `t12-decoder-grid-plan.md`, `cv-lsp-protocol.md`, `query-recast-experiment.md`, and the deleted raw dump `docs/r1-t8.txt`.

## 1. Run records and model variants

### 1.1 Train50 — thin FastViT-T8 (smaller variant; formerly the single-fold baseline)

The recipe is `main/pannuke-thin-t8.yaml`, derived from the Train44 control (`main/pannuke-frozen-thaw-full.yaml`). These settings are inherited unchanged. The model keeps the frozen NuLite encoder-decoder (`detr_backbone: frozen`). It keeps the depthwise-pointwise fusion adapters on the U-Net skip concatenations (`detr_frozen_adapter: true`). It also keeps the staged thaw at epoch 50 (`detr_frozen_oracle_unfreeze_decoder: true`, `detr_frozen_thaw_warmup_epochs: 50`). The score head is not shared. `detr_shared_layer_groups: 3` covers transformer layers only.

| setting | Train44 | Train50 |
|---|---|---|
| `nulite_variant` / `det_variant` | `fastvit_t12` | `fastvit_t8` |
| `nulite_ckpt` | `nuLiteT-fold1-sep-t12.pt` | `nuLiteT-fold1-sep-t8.pt` |
| `detr_ndl` / `detr_hd` / `detr_d_ffn` | 6 / 256 / 1024 | 5 / 192 / 512 |
| `detr_shared_layer_groups` | 0 | 3 |

Parameters: 6.20M unique (was 15.27M). The frozen oracle has 3.640M parameters (T8 loaded from disk, 554/554 keys matched) against 7.206M. The detection head has 2.519M against 8.066M. `detr_nq: 300` is inert in grid mode. `_grid_decoder_input` derives `round(1/grid_size)**2` = 400 at `grid_size: 0.05`. The cuts have these justifications. Train45 T12 with 2-group sharing cost −0.0017 bPQ for −2.1M parameters. The Train44 truncation probe gave centroid F1 values of L1 0.7602, L2 0.7945, L3 0.8048, L4 0.8051, L5 0.8064, and L6 0.8310. Transformer layers were 53.6% of Train44 parameters (6.123M of 15.27M).

Held-out fold3, `eval_lsp.py`, 2,722 images and 66,654 GT nuclei, raw `nc+1` argmax, no NMS:

| checkpoint | params | bPQ | bDQ | bSQ | mPQ | macro bPQ | macro mPQ | P | R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **train50 last** | **6.20M** | 0.6337 | 0.7755 | 0.8025 | **0.4546** | 0.6532 | 0.4609 | 0.8222 | 0.7717 |
| train50 best | 6.20M | 0.6314 | 0.7758 | 0.8001 | 0.4547 | 0.6488 | 0.4580 | 0.8111 | 0.7758 |
| train44 last | 15.27M | 0.6374 | 0.7795 | 0.8044 | 0.4544 | 0.6578 | 0.4617 | 0.8440 | 0.7616 |
| train34 control | 24.7M | 0.6325 | 0.7759 | 0.8009 | 0.4476 | 0.6521 | 0.4578 | 0.8467 | 0.7583 |
| train36 reference | 24.7M | 0.6274 | 0.7690 | 0.8007 | 0.4445 | 0.6458 | 0.4498 | 0.8555 | 0.7463 |

Cohorts for Train50 and Train44: matched 51,066 and 50,438 (+628). `good_suppressed_bg` is **8,782 and 9,731 (−949)**. `no_good_polygon` is 6,403 and 6,255 (+148). `wrong_type` is 7,729 and 7,945 (−216). `unmatched_predictions` is **11,491 and 9,711 (+1,780)**. `duplicate_like_raw` is 40 and 50. `raw_predictions` is 62,590 and 60,158. Thinning recovers suppressed nuclei and pays −0.022 precision for +0.010 recall.

The validator peaked at epoch 251 (bPQ 0.6574) and gave 0.6522 at epoch 332. `last.pt` was kept by protocol: best and last are 0.0023 apart on the held-out fold. The last-20 validator window under-rated the run by −0.0089 bPQ, against a −0.0037 held-out gap. Reproduction: `SKIP_SEG=1 DET_NAME=train50_thin-t8-aggressive scripts/train_thin_t8.sh` (agents must not launch it). Weights: `output/v2/train50_thin-t8-aggressive/weights/last.pt`. This is a single fold. A 3-fold CV is still necessary before comparison with LSP-DETR (macro bPQ 0.675 and mPQ 0.482) or LKCell.

### 1.2 Train30 / 31 / 32 — supervised query appearance series

The weights are `output/v2/trainNN/weights/last.pt`, stopped at epoch 332 of the unchanged 600-epoch cosine schedule. Train36 stopped at 246. It is a provisional, unmatched reference. In the Train50 document it reads bPQ 0.6274 and macro 0.6458. The values were rescored on 2026-10-25 with PIL fill and LSP-DETR distance-based ownership.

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

Mechanisms. **Train30**: a 32-channel stride-2 appearance map from the det-stream `b1` and `b3`. The map is sampled at the centre, at 8 interior radial points, and at 8 exterior radial points. The model adds a zero-initialized residual injection after layer-3 recasting. The BCE+Dice weight is 0.25. Polygon and oracle masked attention are disabled, and `detr_presence_weight` is 0.0. **Train31**: adds a training-only balanced query-presence BCE with weight 0.1. A positive has its centre in the GT and the GT centre in the predicted polygon. A negative is at least 4 px outside all GTs and has no GT centroid. Ambiguous cases are ignored. The production head stays strictly one-to-one. **Train32**: Train30 with presence off, plus training-only cosine-softmax exemplar imitation. The students are Hungarian owners with GT area ≤200 px². The exemplars are detached, larger, same-type, correctly fired owners. The duplicate-negative prototype comes from unmatched mutual-centre queries. The weight is 0.1 and the temperature is 0.1. Train32 is explicitly outside the three-run appearance plan.

Verdicts: appearance gave a small bSQ gain and no detection gain. Presence was within noise: a slight precision and whole-mPQ gain, no bPQ or recall gain, and no resolution of foreground suppression. Imitation moved the operating point by +0.006 P and −0.006 R against Train30. There was no fourth controlled variant. Matched-stop protocol: launch with `--epochs 600 --end 332`, never `--epochs 332`.

### 1.3 Train33 — generalization diagnosis (read-only)

The checkpoint is `output/f1-train/train33/weights/best.pt` (the "recast experiment", fold1, 600 epochs). train=fold1 (2656), val=fold2 (2523), and test=fold3 (2722). The study used 384 unaugmented tiles per split in eval mode. `contrib = head.weight[:,-1]*head_input[-1]` and `feature_margin = (z − contrib)[gt_cls] − (z − contrib)[∅]`.

| split | n | BG/∅ error | feature margin | seed margin |
|---|---|---|---|---|
| train (fold1) | 8,491 | **7.3%** | +7.46 | +0.020 |
| val (fold2) | 9,107 | **25.4%** | +2.85 | +0.018 |
| test (fold3) | 9,171 | **25.7%** | +3.25 | +0.019 |

BG error by size in px². Area <100: train 58.7, val 58.6, test 69.9. Area 100–249: 5.4, 39.5, 45.1. Area 250–499: 0.5, 17.7, 18.6. Area ≥500: 0.2, 9.4, 9.2. Tiny nuclei fail even on train, because of resolution or shape. The generalization gap is in the 100–249 px² range. These explanations were ruled out:

- seed cue: 25.4 → 25.5%
- frozen FG prior: Dice 0.850 against 0.825/0.827
- composition reweighting: 7.5 against 24.1%
- BN statistics: no gain. Per-split recalibration was 80% even on train.
- head miscalibration: ridge probe val 80.3 and test 81.5, approximately equal to the model head 81.1/82.7 Nearest-centroid cosine was 0.674 → approximately 0.41, b5 std 0.420 → 0.330/0.328, and input R/G drift 1.512 → 1.551. The diagnosis is a transfer limitation of the sparsely supervised query features, not the classifier. Proposed remedies: dense auxiliary supervision on b3/b4/b5, stain normalization or augmentation, and less sparse-head overfit. These are validation diagnostics, not literature PQ.

## 2. Ablation plans whose results live elsewhere

### 2.1 Soft inside gate — `main/pannuke-thin-t12-soft-inside.yaml`

- **Question:** the constant `9999.0` veto on out-of-polygon queries forces GTs onto worse inside queries. Of 1,234 held-out GTs, 41.8% have a nearby outside query that beats every nearby inside query.
- **Flags:** `detr_matcher_soft_inside: true`, `detr_matcher_soft_inside_w` (20), and `detr_matcher_soft_inside_p` (2). The cost is `min(w*excess**p, 9999)`, with `excess = clamp(dist/d_phi − 1, 0)`. The helper is `_points_inside_star_excess`. The clamp is kept for fp16 AMP. Calibration was frozen before evaluation (outside excess median 0.495, p90 0.848). The off-path is byte-identical. A biased probe found that 27% of GT slots change query at w=20. The flip rate was 28.6/26.6/25.6/25.4% at w=2/20/200/1000.
- **Rule:** adopt only if bPQ **and** macro bPQ both beat the control (0.6372 / 0.6566) by more than 0.002. Reject if bPQ drops by more than 0.002. Always report `good_suppressed_bg` and `unmatched_predictions`.
- **Verdict:** rejected. `train56_soft-inside` gave bPQ **0.6345 (−0.0027)**. The geometry lever is closed.

### 2.2 Additive empty-column cost — `main/pannuke-thin-t12-empty-cost.yaml`

- **Question:** class-versus-class distance is signal-free: `p(correct) − p(best_wrong)` has median 0.000 and range −0.007..0.000 over 1,241 GTs. `p(correct) − p(empty)` has median 0.269 (minimum 0.113). Also, 71.6% of GTs have a nearby query with `p(empty) > 0.5`. Only the empty column is worth costing.
- **Flag:** `detr_matcher_empty_cost: true`. The cost is `cost_class += lambda * −log(1 − p_empty + 1e-8)`, with `lambda = 1.0` frozen a priori. The term is row-constant across GT columns, so it cannot reorder an assignment. It can change only which rows stay unused. It is skipped when `no_object` is off. The flag-off path is byte-identical.
- **Rule:** as in 2.1, with control 0.6372 / 0.6566. Out of scope: leaving GTs unmatched, a λ sweep, wrong-class separation, and the dead `detr_cost_inside` key.
- **Verdict:** `train57_empty-cost` gave bPQ **0.6391 (+0.0019)** and macro 0.6578, below the +0.002 bar. λ=2 gave 0.6360 (−0.0012) and was rejected. The sweep is closed: the response is non-monotone, which is consistent with row constancy. The cohort move was +118 `good_suppressed_bg`.

### 2.3 Conditional empty-column cost — `main/pannuke-thin-t12-empty-cost-cond.yaml`

- **Question:** the remaining non-row-constant shape renormalizes the focal input over {true class, no-object}: `p_cond = p_class/(p_class + p_empty + 1e-8)` and `cost_class = focal(p_cond)` with alpha 0.25 and gamma 2.0. λ is unused. Strength comes from the focal parameters and the head's empty mass. There is no geometry, so `cost_xy` and `cost_radial` are untouched.
- **Flag:** `detr_matcher_empty_cost_mode: additive -> conditional`. This is one key against the λ=1 arm and two keys against the control, which also adds `detr_matcher_empty_cost: true`. Surface: `RayCastHungarianMatcher.__init__` validates `additive|conditional`, the loss forwards through `getattr` so old checkpoints load, `train.py` reads the key, `config.py` has the schema key, and `tests/phase_10/test_matcher_empty_cost_conditional.py` has 7 tests.
- **Rule:** as in 2.1. Also compare with the additive arm: does the cohort move further than +118?
- **Verdict:** none recorded. The run is `train59_empty-cond` through `scripts/train_empty_cond.sh`, approximately 6.6 h at batch 16, with fold1 train, fold2 val, and fold3 held out.

### 2.4 T12 decoder grid — `scripts/train_ablation_t12.sh`

- **Question:** is the Train50 head thinning necessary at T12 too, symmetrically to the finished T8 grid? If T12 rewards `ndl6` or `hd256`, the thinning claim is backbone-specific and must be reported as such.
- **Six one-key variants** (`ETLConfig`-verified against `main/pannuke-thin-t12.yaml`): `ndl6` 5→6, `ndl4` 5→4, `g2` 3→2, `g0` 3→0, `hd128` 192→128, and `hd256` 192→256. Names are `train55_ablation-t12-<v>`, with `--epochs 600 --end 332` and batch 16. The script skips variants whose `last.pt` exists.
- **Rule:** compare with the T12 base (`train52_fastvit-t12`, bPQ 0.6372, macro bPQ 0.6566) and the T8 winner (`hd128`, bPQ 0.6333, 5.77M). A configuration counts only if **both** whole-fold bPQ and macro bPQ rise by more than the approximately 0.002 noise. If `g2` loses again, layer sharing reliably hurts.
- **Cost:** the T12 base takes 70.9 s/epoch, approximately 39–40 h total, and approximately 2.5 min per evaluation. **Verdict:** none. The status is "plan, not launched".

## 3. Protocol notes — `eval_lsp.py` (cv-lsp-protocol.md, 2026-09-07)

All pre-Train36 "test-set" numbers were measured on fold3 tiles that were the *training* fold. The contamination was found when rotation-1 of the 3-fold CV was built. The LSP-DETR protocol is therefore replicated exactly. It uses dense parquet GT, not 64-ray polygons. It uses no confidence threshold: any query whose argmax is a real class is kept, and ∅ is dropped. It computes per-image binary PQ (IoU>0.5, Hungarian) and then the mean over images. It does the same for per-class mPQ over GT-present classes, plus the bMPQ and mMPQ variants. It uses centroid F1 at r=12 px globally. It accumulates per tissue and takes the macro mean over 19 tissues. It uses no polygon NMS. **Correction 2026-10-25:** the original evaluator used OpenCV filling and largest-area-first ownership. LSP-DETR uses PIL filling and per-pixel interior-distance ownership. Numbers in the original document predate the fix.

| rotation-1 locked t12-sep (`output/f1-train/train/weights/best.pt`, 7.85M, fastvit_t12, hd128, 400 grid queries, ∅ class) | whole-fold | macro 19 |
|---|---:|---:|
| bPQ | 0.5969 | 0.6202 |
| mPQ | 0.4190 | 0.4293 |
| bDQ / bSQ | 0.7369 / 0.7919 | — |
| bMPQ / mMPQ | 0.6082 / 0.4261 | — |
| F1 (r=12) | 0.7736 (P 0.8873 / R 0.6857) | — |

The run produced 66,654 GT nuclei and 51,506 predictions. bPQ ranged from Colon 0.4948 (worst) to Kidney 0.6661 (best). mPQ ranged from Colon 0.3535 to Bladder 0.5126. Comparator `train19` is an s12 with the old pre-parity decoder, evaluated fold3→fold2 at `output/nulite/train19/weights/best.pt`, 15.46M parameters, with era-correct code at commit b7444b6. It gave bPQ 0.5973 and macro 0.6148. It gave mPQ 0.4200 and 0.4223. bDQ was 0.7349, bSQ was 0.7938, and F1 was 0.7778 (P 0.8905 / R 0.6904). The run had 59,872 GT nuclei and 46,415 predictions. The reference LSP-DETR macro values (3-fold, final checkpoint) are **bPQ 67.5 and mPQ 48.2**. LKCell gives 68.4/50.3 and CellViT gives 67.9/49.8. The gap is dominated by recall. The next steps were rotations 2–3, an ∅-probability threshold sweep (the ∅ weight was 2.0), and architecture levers. The old decoder against the parity decoder was approximately a wash: 0.620 against 0.615.

## 4. Query recast experiment (`query-recast-experiment.md`, 2026-09-19)

The setup used a frozen FG oracle and a trainable FastViT-T12 det stream, 400 grid queries, six width-256 decoder layers, and respawn disabled. The model makes one content correction after layer 3. A 3×3 stencil (±4 input px) at each predicted centre samples the finest det feature map and the sigmoid FG map. Foreground-weighted pooling gives a 256-d descriptor z. Then `q' = q + g·Wz`, where the gate is a learned sigmoid of `LayerNorm([q, P(BG), mean local FG])`, scaled by `P(BG)·mean local FG`. `P(BG)` is a routing heuristic only. The focal classification loss and the inference decision are unchanged. Positions and probability cues are detached. W is zero-initialized, so the module is an exact identity at start. The module adds 66,311 parameters at width 256. It stores approximately 56 MiB of activations at batch 16 in FP32. This is not a total-memory figure. The design has no top-K, peak extraction, relocation, second decoder pass, extra prediction layer, or residual matching loss.

Config: `detr_recast: true`, `detr_recast_after_layer: 3` (one-based, must precede the final/eval layer), `detr_recast_radius_px: 4.0`, and `detr_respawn: false`. The baseline is the identical recipe with `detr_recast: false`, fresh initialization and output directory, the same fold split, and the same seed. Do not resume the broken respawn checkpoint. Document status: implemented, training not launched, no quality results. GPU profiling was unavailable because the driver was unreachable.

## 5. Raw eval dump — `docs/r1-t8.txt`

This is an unformatted console capture of an `eval_lsp.py` run for rotation-1 T8 on fold3. It has progress lines, 2,722 images at batch 8, and **21.8 ms/img**. There were 66,654 GT instances and **64,862** raw non-∅ predictions. The capture does not record a checkpoint path. The body is a per-tissue table of bDQ, bSQ, bPQ, mPQ, F1, P, and R over all 19 tissues.

Headline values: macro over 19 tissues bPQ **0.6515** and mPQ **0.4591**. Whole-fold bPQ **0.6320**, mPQ **0.4528**, bDQ **0.7735**, bSQ **0.8008**, mDQ 0.5549, mSQ 0.6575, and F1 **0.7949** (P 0.8218 / R 0.7698, centroid r=12, global). Best bPQ: Liver 0.7030, Stomach 0.6978, and Bladder 0.6894. Worst: Colon 0.5417, Skin 0.6113, and Uterus 0.6262. mPQ ranges from Skin 0.3685 to Bladder 0.5519.

## 6. Stale or contradictory statements

| doc | statement | conflict |
|---|---|---|
| `soft-inside-gate-plan.md` | "implemented and unit-tested; **not yet trained**" | `empty-column-cost-conditional-plan.md` records the result: bPQ 0.6345 (−0.0027), rejected, "the inside gate is settled negative". |
| `empty-column-cost-plan.md` | plan only, no verdict; control macro bPQ 0.6566 | The result exists (`train57_empty-cost` 0.6391 / 0.6578, below bar). The document was never updated past the plan. |
| `empty-column-cost-conditional-plan.md` | "implemented, not yet trained" | No verdict exists in any of the 12 documents. It is unverified whether `train59_empty-cond` has since finished. |
| `t12-decoder-grid-plan.md` | T12 base "bPQ 0.6372, macro bPQ **0.6465**" | Every other document uses macro **0.6566** for `train52_fastvit-t12`. The value 0.6465 also equals Train36's macro bPQ in the Train50 document, so it is probably a copy error. |
| `t12-decoder-grid-plan.md` | "plan — **not launched**"; grid "never ran" | Possibly stale: later T12 matcher arms (`train56`, `train57`) did train on the same base. The grid status itself is unverified here. |
| `t12-decoder-grid-plan.md` | "FastViT sweep … T12 wins whole-fold bPQ (0.6395)" | This differs from the 0.6372 used elsewhere as the T12 base. It is probably a different sweep member, undocumented. |
| `t12-decoder-grid-plan.md` | T8 grid "finished … evaluated" | There is no T8-grid results document among these 12. The hd128 winner (0.6333, 5.77M) is quoted only second-hand. |
| `query-recast-experiment.md` | "training not launched. No quality results yet." | `docs/diag/train33.md` evaluates `output/f1-train/train33/weights/best.pt` as the "(recast experiment; trained fold1, 600 ep)". The run exists. |
| re-scoring drift | Train30 0.6274, Train31 0.6269, and Train36 0.6274 in their own documents | Train32's table reads 0.6273 / 0.6266 / 0.6269 and Train36 macro bPQ 0.6449 against 0.6458. The values are approximately 0.0005–0.0009 apart. This is re-evaluation noise, not a mechanism effect. |
| `cv-lsp-protocol.md` | bPQ 0.5969 and macro 0.6202 for rotation-1 | This is the pre-2026-10-25 evaluator (OpenCV fill, largest-area ownership). It is stale by its own note and superseded by `docs/diag/lsp-evaluator-correction-2026-10-25.md`. |
| `v2-train30-appearance.md` | macro mPQ 0.4444 > whole mPQ 0.4404 | This is legitimate because macro is over tissues. Train32's version of the same run reads 0.4445 / 0.4405. |
