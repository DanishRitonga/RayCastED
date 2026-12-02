# RayCastED handover — 2026-12-01

## Objective

Beat or approach LSP-DETR on PanNuke under its own evaluation protocol while keeping
end-to-end, NMS-free inference. LSP-DETR's published 3-fold macro reference is
**bPQ 0.675 / mPQ 0.482**. Our current 3-fold mean is **bPQ 0.6362 / mPQ 0.4590**
(t12), so the gap is about 0.039 bPQ and is not yet closed.

NuLite-DETR is the current query-based version of RayCastED. It keeps the RayCastED
radial polygon representation and replaces the dense FCN head with a Hungarian
one-to-one query decoder. It is not a separate project.

## The model

RayCastED is a query-based instance segmentation model for nuclei with a single,
end-to-end output stage. Each query answers one question — *is there a nucleus
here, of which class, and what is its outline* — and the answer it produces is
simultaneously the detection and the mask. There is no mask head, no watershed,
no pixel clustering, no confidence threshold and no NMS anywhere in inference:
the forward pass returns polygons.

**Object representation.** Every instance is a star-convex polygon: a centroid,
64 radial distances sampled uniformly in angle, and a class. The polygon is the
mask. This keeps the output fixed-size — a 66-dimensional polygon per query
(`cx, cy, d0…d63`) plus a separate `nc+1` column of class logits — regardless of
nucleus size, and makes segmentation quality measurable per instance without
rasterising during training.

**Frozen prior instead of a backbone-FPN.** A DETR model normally builds its
multi-scale features from a generic backbone followed by a feature pyramid. Here
that entire stage is replaced by a modified NuLite U-Net, which is first trained
on its own, before any detector exists, as a **foreground–background separation
oracle** on the same training fold. The modifications are three. NuLite's
instance-assembly pathway — the dense nucleus-prediction map followed by
clustering/watershed — is removed; its U-Net is kept purely as a feature and map
source. Its prediction head (`NPHead`) is retained but retrained against a
foreground-versus-background target, so it emits a single **foreground map**
rather than instance-specific outputs. And depthwise–pointwise fusion adapters
(DW 3x3 → BN → GELU → PW 1x1 → transposed conv) tap the U-Net's raw fusion
concatenations *before* its upsampling stages, restoring native strides and
projecting them to the decoder's hidden width — so `b3`/`b4`/`b5` come from
inside the U-Net rather than from its final outputs.

Inside the detector the oracle serves two roles: those three skip feature levels,
and the foreground map, which the detection head consumes both as a fourth
deformable cross-attention level and as a scalar in the classification head.
During detector training the oracle starts frozen and is thawed at epoch 50, with
its prediction head kept frozen throughout, so the detector adapts the prior's
features without letting the prior itself drift. Its contribution is that of a
strong geometric prior rather than a foreground gate: removing it from the
cross-attention levels costs 0.0038 bPQ, while removing it from the score head
changes nothing measurable.

**Query set.** The queries mimic LSP-DETR's construction: the number and spacing
of anchors follow from the minimum nucleus size, so that every nucleus of at
least minimum extent contains a query anchor inside it. Concretely, 400 queries
sit on a fixed 20x20 grid over the 256 px tile, one cell ≈ 3.5 µm at 0.25 mpp.
Each query is initialised with content sampled at its anchor plus a learned
embedding, and each predicted centroid is confined to its own cell. The queries
therefore *partition* the image: two queries cannot claim the same nucleus, so
duplicate detections are excluded by construction rather than removed
afterwards.

**Decoder.** Five deformable attention layers share three distinct parameter
groups (hidden 192, FFN 512), cross-attending to `b3`/`b4`/`b5` plus the
foreground map as an additional level. Between layers the predicted polygon is
re-encoded and fed back as the next query state (centroid and log-radii), so
refinement is iterative in polygon space rather than a single regression. Every
layer is supervised, but only the last one is used at inference.

**Supervision.** Queries are assigned by class-aware Hungarian matching with the
LSP-DETR cost (shipped via `detr_matcher_lsp`): focal class cost, centroid L1,
log-space radial distance measured from the predicted centroid, and a 9999 hard
veto when the predicted centroid falls outside the ground-truth polygon. There
is no IoU term in the matching cost — the `−log pIoU` term is a loss on matched
pairs — and the empty column does not participate in matching; it is learned
only through the classification loss and the margins. (`detr_cost_inside: 10.0`
belongs to the unused legacy matcher branch.) The loss has five parts:
focal over `nc+1` with an explicit learned *empty* column, Huber centroid,
log-space ray L1, `-log pIoU`, and two ownership-margin terms that penalise a
matched query for keeping a higher empty-column logit than its true class — one
gated on the oracle foreground map at the predicted centroid, one on matched
queries with `pIoU >= 0.5`. The empty column is a real output class, which is
what makes "nothing here" a decision the network learns to make rather than a
score cutoff applied afterwards.

**Inference.** One forward pass yields `(B, 400, 66)` polygons and `(B, 400, 6)`
class logits. A query is kept only when
a real class argmax exceeds the empty column; polygons are rasterised directly
from their rays. No threshold, no NMS, no deduplication, no clustering.

**What it is not.** It is not NuLite with a new head: the dense decoder's job is
replaced by one-to-one queries, and the dense branch survives only as the frozen
then thawed feature prior and foreground map. It is not a
segmentation-then-clustering pipeline, and it is not a YOLO-style anchor model.

## Evaluation

`raycasted/evals/eval_lsp.py` is the only literature-facing evaluator: dense parquet
masks, raw `nc+1` all-class argmax, no confidence threshold, no NMS, PIL polygon
fill, overlap ownership by greatest Euclidean interior distance. Rasterise-once
protocol and the 2026-10-25 correction:
`docs/diag/lsp-evaluator-correction-2026-10-25.md`.

Report `last.pt`. A paired `best.pt` sweep over the 12 CV runs scored **−0.0014 bPQ**
(worse in 10/12), so selecting on validator bPQ at the plateau loses accuracy.

`results.csv` is a trajectory diagnostic only. Its column count depends on which loss
weights are live, so bPQ must be read by header name (`metrics/bPQ`).

## 3-fold cross-validation (complete)

| rotation | train | val | test | output dir | oracle |
|---|---|---|---|---|---|
| r1 | fold1 (2,656) | fold2 (2,523) | fold3 (2,722) | `output/v2` | `nuLiteT-fold1-sep-t12.pt` |
| r2 | fold2 (2,523) | fold3 (2,722) | fold1 (2,656) | `output/v2-r2` | `nuLiteT-fold2-sep-t12.pt` |
| r3 | fold3 (2,722) | fold1 (2,656) | fold2 (2,523) | `output/v2-r3` | `nuLiteT-fold3-sep-t12.pt` |

Each rotation has its own frozen oracle trained on that rotation's **train** fold, so
the test fold is never in the oracle's train or val set. Fold binding is written into
every oracle checkpoint and re-checked at load time by
`raycasted/model/oracle_provenance.py`, which raises if the oracle's train or val fold
is the run's test fold (`nulite_allow_fold_leak` overrides deliberately).

### Backbone sweep (mean ± sd over the three rotations)

| backbone | params | bPQ | mPQ | macro bPQ | macro mPQ |
|---|---:|---|---|---|---|
| `fastvit_t8` | 6.20M | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 |
| `fastvit_t12` | 10.03M | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 |
| `fastvit_s12` | 11.95M | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 |
| `fastvit_sa12` | 14.06M | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 |

Unique parameters; `state_dict()` reports ~1.0M more because the two aliased
decoder layers (groups of 3) are listed twice.

Matcher note: `detr_matcher_lsp: true` entered this recipe on 2026-11-03, so the r1
backbone runs (2026-10-31…11-02) used the legacy matching cost while r2/r3 and every
mechanism arm used the LSP cost; the paired deltas replicate across both, and the r1
row is kept for continuity pending a post-review re-run.

The four backbones span 0.0033 bPQ while a change of test fold moves a fixed backbone
by up to 0.010 (rotation means r2 0.6398 > r1 0.6368 > r3 0.6319). **No backbone
ranking is claimed.** Fold2 is the hard test fold; fold1 is the easy one. bSQ is flat
across all 12 runs (0.8014–0.8089), so polygon quality is saturated and the remaining
error is detection/ownership.

### Mechanism ablations (t12, paired against each rotation's own control)

| arm | change | mean ΔbPQ | Δmacro bPQ | verdict |
|---|---|---:|---:|---|
| `noseedlevel` | `detr_seed_level: false` | −0.0038 ± 0.0006 | −0.0046 | map as 4th cross-attn level buys geometry |
| `nocontent` | `detr_seed_in_content: false` | +0.0009 ± 0.0020 | +0.0004 | null; sign flips across folds |
| `nomargin` | both margin weights → 0 | **−0.0085 ± 0.0006** | −0.0060 | strongest mechanism; prevents good polygons dying in the empty column |
| `seedloss` | `detr_seed_map_loss: true` | −0.0030 ± 0.0003 | −0.0022 | clean negative; direct EDT supervision trades recall for precision |

A consistent arm's paired-delta sd is 0.0003–0.0006, 7–14× below the cross-fold sd,
which is why three-fold paired deltas resolve ~0.003 effects that single-fold runs
could not. Full tables, cohorts and per-fold numbers:
`docs/runs/nulite-detr/cv3fold-and-ablation-results.md`.

## Mechanisms and status

Closed on 3-fold evidence: the margin pair (load-bearing, redundant by construction —
either term alone is inside ±0.002, the pair is super-additive), the seed map's
geometry contribution, and direct seed-map supervision (negative). Closed on
single-fold evidence: decoder geometry (18 configs, spread 0.0032 bPQ, ranking does
not transfer across widths), matcher cost (soft inside gate −0.0027, additive empty
cost +0.0019, λ=2 reverses, conditional +0.0005 with suppression moving the wrong
way), background/tissue appearance variants, CDN shortcut, RoPE, sliding-tile
attention, balanced proposal loss, and `detr_no_object_weight` 1.0 (flat PQ).

`norecast` (removing the inter-layer query correction, `detr_recast: false`) is
inside ±0.002 but improves mPQ (+0.0029) and macro mPQ (+0.0030) while saving 37k
parameters. It is a removal candidate, not a contributor; the projection is live
(~17.5% of query magnitude), so it is doing work without buying accuracy.

The dominant remaining failure is unchanged: many nuclei already have a good raw
polygon but their query stays empty (Train50: 8,782 of 66,654 GT). A balanced linear
probe on the exact 257-d head input reaches AUC 0.912 (0.892 size-controlled) against
a trained head at foreground recall 0.650, so the binding constraint is the one-to-one
Hungarian decision rule, not representation or capacity. `wrong_type` (974 of 8,917
audited GT) is untouched by every mechanism tried.

## Checkpoints

Baseline: thin FastViT-T12, 10.03M params,
`output/v2/train52_fastvit-t12/weights/last.pt` (held-out fold3 bPQ 0.6372).
Smaller variant: Train50, thin FastViT-T8, 6.20M params,
`output/v2/train50_thin-t8-aggressive/weights/last.pt` (0.6337).
CV backbones and arms live under `output/v2-r2/` and `output/v2-r3/`.
Jetson ladder (t8 + t12 × three rotations): `docs/jetson-checkpoints.yaml`.

## Next steps

1. **Jetson deployment ladder** — t12 (reference) + t8 (edge candidate) × 3 rotations,
   FP16 TensorRT, with FP32/ORT parity on r1 only. Blockers: `build_trt_engine.sh` is
   FP16-only (no INT8/calibration path), INT8 calibration tiles must come from each
   rotation's train fold, and `eval_lsp_deploy.py --save-predictions` exists on the ORT
   path only.
2. **Paper** — the 3-fold tables are the citable numbers; the single-fold diagnostics
   are motivation only.
3. **Hygiene** — checkpoints pick up `_last_seed` / `_last_centroid_seed` forward-cache
   tensors (~8 MB in r3 files); five code comments still cite `docs/project.md`, now at
   `docs/archive/pre-detr-2026/project.md`; `tests/phase_10/` is stale against the
   current model (see below) and is not a CI gate.

## Stale tests (not a regression)

`tests/phase_10/` fails 24 of 224 tests. Four independent causes, all staleness:

- 11 × `KeyError: 'Detect'` — the tests build stock `yolo11n.yaml`, whose head is
  `Detect`; `3ec1407` removed `Detect` from `builder.py`'s dispatch since no RayCastED
  config uses it.
- 7 × `ImportError`/assertion in `test_resoconv_filters.py` — written against
  `ResoConvDS`, `DWT_HF`, `HFResidual`, deleted in `0a7cee8` (ResoConv collapsed to one
  variant, wavelet switched db2 → haar).
- 5 × `ValueError: could not broadcast (32,) into (64,)` and one `(0, 34)` vs `(0, 66)`
  — tests hard-code 32 rays; the model uses 64.
- 2 × `lambda_smooth` annealing assertions — the current config sets `loss_smooth: 0.0`.

## Reproduction

The user runs training. Baseline (T12):

```bash
uv run python -m raycasted.pipeline --config main/pannuke-thin-t12.yaml \
  --output output/v2 --stage train --epochs 600 --end 332 --batch 16 --device 0 \
  --name train52_fastvit-t12
```

Smaller variant (T8): `SKIP_SEG=1 DET_NAME=train50_thin-t8-aggressive scripts/train_thin_t8.sh`.

CV detectors: `ROTATIONS="r2 r3" scripts/train_cv_detectors.sh`.
CV ablations: `ROTATIONS="r2 r3" ARMS="noseedlevel nocontent nomargin seedloss" scripts/train_cv_ablations.sh`.
Oracles: `SEG_VARIANTS="t8 t12 s12 sa12" scripts/train_cv_oracles.sh`.

Evaluation:

```bash
uv run python -m raycasted.evals.eval_lsp \
  --weights <last.pt> --data-dir <rotation>/transformed/test \
  --parquet raycasted/data/dataset/PanNuke/data/fold<N>-00000-of-00001.parquet \
  --batch 8 --workers 0 --device 0 --save-predictions
uv run python -m raycasted.evals.audit_lsp_cohorts --cache <npz> --parquet <parquet> --output-prefix <prefix>
```
