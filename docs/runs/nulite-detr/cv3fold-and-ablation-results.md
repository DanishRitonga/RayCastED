# 3-fold cross-validation: backbone sweep and mechanism ablations

Date: 2026-11-27.

Tool: `raycasted/evals/eval_lsp.py`, the sole literature-facing evaluator.

Weights: `last.pt` for every run. See the `best.pt` control in section 3.

Artefacts: `output/evals/cv3fold/` for the backbone sweep and `output/evals/cv_abl/` for the mechanism ablations. Each directory has `<tag>.log`, `<tag>.npz`, and `<tag>_cohort.json`.

## Protocol

- Use the held-out fold only and dense PanNuke ground truth from the fold parquet. Do not use the 64-ray polygons.
- Use the raw `nc+1` all-class argmax. A query is kept only when a real class beats the empty column. Do not use a confidence threshold, NMS, clustering, or deduplication.
- Report per-image bPQ and mPQ (IoU 0.5, Hungarian), then the mean over images. The "macro" columns are the mean over the 19 tissue types. F1 is centroid F1 with radius 12 and global tp, fp, and fn sums.
- `macro mPQ` is the second column of the evaluator's `Average` line, which is the mean over tissues. It is **not** `mMPQ` from the `Whole-fold totals` block, which is the per-class mean.

## Rotations

| rotation | train | val | test (held out) | output dir | oracle |
|---|---|---|---|---|---|
| r1 | fold1 (2,656) | fold2 (2,523) | fold3 (2,722) | `output/v2` | `nuLiteT-fold1-sep-t12.pt` |
| r2 | fold2 (2,523) | fold3 (2,722) | fold1 (2,656) | `output/v2-r2` | `nuLiteT-fold2-sep-t12.pt` |
| r3 | fold3 (2,722) | fold1 (2,656) | fold2 (2,523) | `output/v2-r3` | `nuLiteT-fold3-sep-t12.pt` |

Each rotation has its own frozen NuLite-T oracle. The oracle is trained only on that rotation's training fold, so no rotation sees its test fold. The checkpoint records the fold binding. `raycasted/model/oracle_provenance.py` re-checks it at load time, and every run logs `[oracle-provenance] ok: … holds out fold<N>`.

All runs use 332 epochs (`--epochs 600 --end 332`), batch 16, and an identical schedule.

## 1. Backbone sweep

The sweep compares four FastViT variants. Everything else is byte-identical: same decoder, same loss, same 400 grid queries, and `nulite_variant` equal to `det_variant`.

| rotation | backbone | test fold | bPQ | bDQ | bSQ | mPQ | macro bPQ | macro mPQ | F1 | P | R |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | t8 | fold3 | 0.6337 | 0.7755 | 0.8025 | 0.4546 | 0.6532 | 0.4609 | 0.7962 | 0.8222 | 0.7717 |
| r1 | t12 | fold3 | 0.6372 | 0.7798 | 0.8032 | 0.4561 | 0.6566 | 0.4618 | 0.7987 | 0.8270 | 0.7724 |
| r1 | s12 | fold3 | 0.6395 | 0.7828 | 0.8044 | 0.4539 | 0.6562 | 0.4546 | 0.8016 | 0.8240 | 0.7804 |
| r1 | sa12 | fold3 | 0.6368 | 0.7783 | 0.8037 | 0.4538 | 0.6546 | 0.4554 | 0.7988 | 0.8292 | 0.7704 |
| r2 | t8 | fold1 | 0.6377 | 0.7829 | 0.8056 | 0.4621 | 0.6530 | 0.4705 | 0.7964 | 0.8157 | 0.7780 |
| r2 | t12 | fold1 | 0.6403 | 0.7845 | 0.8089 | 0.4678 | 0.6556 | 0.4735 | 0.7996 | 0.8229 | 0.7776 |
| r2 | s12 | fold1 | 0.6409 | 0.7845 | 0.8089 | 0.4641 | 0.6567 | 0.4732 | 0.7966 | 0.8279 | 0.7676 |
| r2 | sa12 | fold1 | 0.6403 | 0.7854 | 0.8060 | 0.4646 | 0.6537 | 0.4681 | 0.8002 | 0.8225 | 0.7791 |
| r3 | t8 | fold2 | 0.6306 | 0.7750 | 0.8014 | 0.4525 | 0.6422 | 0.4503 | 0.7946 | 0.8227 | 0.7683 |
| r3 | t12 | fold2 | 0.6311 | 0.7745 | 0.8029 | 0.4532 | 0.6455 | 0.4495 | 0.7956 | 0.8263 | 0.7672 |
| r3 | s12 | fold2 | 0.6309 | 0.7753 | 0.8014 | 0.4545 | 0.6438 | 0.4503 | 0.7974 | 0.8341 | 0.7637 |
| r3 | sa12 | fold2 | 0.6348 | 0.7789 | 0.8044 | 0.4588 | 0.6469 | 0.4591 | 0.7982 | 0.8266 | 0.7716 |

Mean ± sd over the three rotations. The sd is fold variance, not seed noise.

| backbone | bPQ | mPQ | macro bPQ | macro mPQ | mean F1 |
|---|---|---|---|---|---|
| `fastvit_t8` | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 | 0.7957 |
| `fastvit_t12` | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 | 0.7980 |
| `fastvit_s12` | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 | 0.7985 |
| `fastvit_sa12` | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 | 0.7991 |

Reading: the four backbones span 0.0033 mean bPQ and 0.0022 macro mPQ. A single fold moves a fixed backbone by up to 0.010. The rotations, not the backbones, dominate: r2 0.6398 > r1 0.6368 > r3 0.6319 mean bPQ. The best single-fold ranking (s12 > t12 > t8 on r1) does not survive rotation. No backbone ranking is therefore claimed. sa12 has the best mean bPQ and the tightest spread, but it is only +0.0033 over t8, well inside one fold sd.

Matcher note: `detr_matcher_lsp: true` entered `main/pannuke-thin-t12.yaml` on 2026-11-03. The r1 backbone runs (2026-10-31 to 11-02) therefore used the legacy matching cost. The r2/r3 runs and every mechanism arm used the LSP cost. The paired deltas replicate across both costs. The r1 row is kept pending a post-review re-run.

Fold2 is the hard test fold. It has the lowest bPQ and mPQ on every backbone and the largest `good_suppressed_bg` cohort: 1,308–1,419 versus 1,062–1,180 on r1/r2. SQ is flat across all 12 runs (0.8014–0.8089). Polygon quality is therefore saturated, and the remaining variance is detection or ownership.

## 2. Mechanism ablations (t12)

The sweep removes one mechanism per arm and holds everything else fixed. The shared control is the r1/r2/r3 `fastvit_t12` runs from the table above. T12 is the baseline backbone because its export and parity path is the validated one.

| arm | change vs control |
|---|---|
| `noseedlevel` | `detr_seed_level: false`. The frozen oracle map stops being the fourth cross-attention level. |
| `nocontent` | `detr_seed_in_content: false`. The map stops feeding the content and score path. |
| `nomargin` | `detr_seg_fg_margin_weight` and `detr_viable_owner_fg_weight` both change from `0.5` to `0.0`. |
| `seedloss` | `detr_seed_map_loss: true`. This is additive: it switches on a direct L1(seed_map, InstaSeg EDT) loss. |

| rotation | arm | test fold | bPQ | bDQ | bSQ | mPQ | macro bPQ | macro mPQ | F1 | P | R |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | `control` | fold3 | 0.6372 | 0.7798 | 0.8032 | 0.4561 | 0.6566 | 0.4618 | 0.7987 | 0.8270 | 0.7724 |
| r1 | `noseedlevel` | fold3 | 0.6332 | 0.7755 | 0.8027 | 0.4504 | 0.6523 | 0.4538 | 0.7969 | 0.8299 | 0.7664 |
| r1 | `nocontent` | fold3 | 0.6365 | 0.7780 | 0.8052 | 0.4561 | 0.6568 | 0.4577 | 0.7999 | 0.8265 | 0.7749 |
| r1 | `nomargin` | fold3 | 0.6289 | 0.7647 | 0.8068 | 0.4524 | 0.6507 | 0.4576 | 0.7945 | 0.8756 | 0.7271 |
| r1 | `seedloss` | fold3 | 0.6343 | 0.7754 | 0.8031 | 0.4519 | 0.6558 | 0.4569 | 0.7964 | 0.8395 | 0.7574 |
| r2 | `control` | fold1 | 0.6403 | 0.7845 | 0.8089 | 0.4678 | 0.6556 | 0.4735 | 0.7996 | 0.8229 | 0.7776 |
| r2 | `noseedlevel` | fold1 | 0.6361 | 0.7833 | 0.8041 | 0.4646 | 0.6498 | 0.4676 | 0.7986 | 0.8255 | 0.7735 |
| r2 | `nocontent` | fold1 | 0.6405 | 0.7842 | 0.8094 | 0.4658 | 0.6551 | 0.4706 | 0.7984 | 0.8194 | 0.7784 |
| r2 | `nomargin` | fold1 | 0.6312 | 0.7691 | 0.8110 | 0.4562 | 0.6492 | 0.4669 | 0.7954 | 0.8754 | 0.7288 |
| r2 | `seedloss` | fold1 | 0.6369 | 0.7818 | 0.8076 | 0.4627 | 0.6534 | 0.4679 | 0.7972 | 0.8355 | 0.7622 |
| r3 | `control` | fold2 | 0.6311 | 0.7745 | 0.8029 | 0.4532 | 0.6455 | 0.4495 | 0.7956 | 0.8263 | 0.7672 |
| r3 | `noseedlevel` | fold2 | 0.6280 | 0.7743 | 0.7979 | 0.4512 | 0.6418 | 0.4464 | 0.7956 | 0.8276 | 0.7660 |
| r3 | `nocontent` | fold2 | 0.6342 | 0.7780 | 0.8038 | 0.4561 | 0.6469 | 0.4522 | 0.7978 | 0.8247 | 0.7725 |
| r3 | `nomargin` | fold2 | 0.6231 | 0.7609 | 0.8042 | 0.4476 | 0.6398 | 0.4469 | 0.7912 | 0.8746 | 0.7223 |
| r3 | `seedloss` | fold2 | 0.6283 | 0.7707 | 0.8022 | 0.4506 | 0.6419 | 0.4496 | 0.7956 | 0.8391 | 0.7565 |

Paired deltas against each rotation's own control:

| arm | ΔbPQ fold3 (r1) | ΔbPQ fold1 (r2) | ΔbPQ fold2 (r3) | mean ΔbPQ | Δmacro bPQ | Δmacro mPQ | ΔbDQ | ΔbSQ | ΔF1 | ΔP | ΔR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `noseedlevel` | -0.0040 | -0.0042 | -0.0031 | **-0.0038 ± 0.0006** | -0.0046 | -0.0057 | -0.0019 | -0.0034 | -0.0009 | +0.0023 | -0.0038 |
| `nocontent` | -0.0007 | +0.0002 | +0.0031 | **+0.0009 ± 0.0020** | +0.0004 | -0.0014 | +0.0005 | +0.0011 | +0.0007 | -0.0019 | +0.0029 |
| `nomargin` | -0.0083 | -0.0091 | -0.0080 | **-0.0085 ± 0.0006** | -0.0060 | -0.0045 | -0.0147 | +0.0023 | -0.0043 | +0.0498 | -0.0463 |
| `seedloss` | -0.0029 | -0.0034 | -0.0028 | **-0.0030 ± 0.0003** | -0.0022 | -0.0035 | -0.0036 | -0.0007 | -0.0016 | +0.0126 | -0.0137 |

Cohort counts (`*_cohort.json` → `counts`) for r1 / r2 / r3, plus the mean change against the control:

| arm | matched | good_suppressed_bg | unmatched_predictions | Δmatched | Δsuppressed | Δunmatched |
|---|---:|---:|---:|---:|---:|---:|
| `noseedlevel` | 6845 / 6874 / 6749 | 1217 / 1161 / 1369 | 1266 / 1660 / 1422 | -30 | +25 | -1 |
| `nocontent` | 6917 / 6958 / 6757 | 1184 / 1089 / 1341 | 1314 / 1634 / 1487 | +24 | -19 | +28 |
| `nomargin` | 6477 / 6446 / 6295 | 1620 / 1645 / 1854 | 860 / 1051 / 994 | -447 | +482 | -482 |
| `seedloss` | 6808 / 6782 / 6600 | 1278 / 1231 / 1486 | 1132 / 1532 / 1339 | -123 | +108 | -116 |

### What each arm shows

- **`nomargin`: the largest and most consistent effect, −0.0085 ± 0.0006 bPQ.** The delta is negative in all three rotations, with a spread of 0.0011 (approximately 14 times the paired sd). Shapes become slightly better without the margins (ΔbSQ +0.0023), but detection becomes much worse (ΔbDQ −0.0147, ΔR −0.046, ΔP +0.050). The cohort shift explains the result: −447 matched, +482 `good_suppressed_bg`, and −482 unmatched predictions. The margin pair does not add raw recall. It prevents the one-to-one head from letting already-good polygons die in the empty column.
- **`noseedlevel`: −0.0038 ± 0.0006 bPQ.** The result is consistent across folds. Precision and recall barely move (ΔP +0.002, ΔR −0.004, ΔF1 −0.0009). The `matched` cohort is almost unchanged (−30). The polygon metrics drop, and SQ drops most (ΔbSQ −0.0034). The frozen foreground map used as the fourth cross-attention level buys polygon shape fidelity. It therefore acts on geometry.
- **`nocontent`: +0.0009 ± 0.0020, with the sign flipping across folds. This is a null.** Together with the arm above, this result localizes the mechanism. The map's contribution comes through the cross-attention geometry path, not through the content or score path.
- **`seedloss`: −0.0030 ± 0.0003 bPQ, a clean negative.** It fails the pre-registered adoption rule (+0.002 on both bPQ and macro bPQ) in every rotation. It is the only arm that trades recall for precision (ΔP +0.013, ΔR −0.014, −123 matched, +108 suppressed, −116 unmatched). It has no shape gain (ΔbSQ −0.0007). Direct supervision of the map with an EDT L1 loss makes the model more conservative. It does not improve the polygons that the model can already convert.

### Why the paired design makes these numbers usable

For a consistent arm, the sd of the paired delta is 0.0003–0.0006 bPQ. This value is 7 to 14 times smaller than the 0.0036–0.0054 cross-fold sd of a single run. Every arm is evaluated on the same three held-out folds as its control, so effects of approximately 0.003 bPQ are resolvable. Only `nocontent` genuinely sits inside the noise. This is the justification for reporting three-fold deltas rather than single-fold deltas.

## 3. Checkpoint-selection control

Every number above uses `last.pt`. A paired `best.pt` sweep over the 12 backbone runs (`output/evals/cv3fold_best/`) gives mean ΔbPQ **−0.0014** (better in 2/12), Δmacro bPQ −0.0019, and Δmacro mPQ −0.0017 (better in 0/12). Selection on validator bPQ at a plateau therefore costs accuracy on the held-out fold. `last.pt` is the protocol, not just a convention.

## 4. Notes and caveats

- All validator (`results.csv`) numbers are trajectory diagnostics only. The tables above come from `eval_lsp.py`. Validator deltas changed sign across rotations for `noseedlevel` and `nocontent`, while the held-out deltas did not.
- The `results.csv` column count depends on which loss weights are active (`nomargin` has 29 columns and the others have 33). Locate bPQ by the `metrics/bPQ` header, never by field index.
- The r1 control was re-evaluated with the rest of the ablation sweep. It reproduced the previously published `r1_t12` numbers exactly (bPQ 0.6372, mPQ 0.4561, macro bPQ 0.6566, macro mPQ 0.4618, F1 0.7987, cohorts 6,929 / 1,163 / 1,262). The evaluator is therefore deterministic.
- Seed noise has never been measured. No configuration has been trained twice with different seeds. The reported sd is fold variance.
- These are single-seed, single-architecture results. The mechanism arms are T12-only by design, because the backbone sweep shows no resolvable backbone difference with which a mechanism could interact.
