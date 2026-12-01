# AGENTS.md — RayCastED current working instructions

## Project state — 2026-12-01

This repository is the **RayCastED** project on branch
`feature/nulite-raycast-seg`. The old YOLO26-FCN material is historical only;
do not use its architecture, loss, or metric guidance for current work.

The objective is PanNuke nuclei detection without inference-time NMS,
clustering, confidence-threshold tuning, or post-hoc deduplication. The model
must make the foreground/empty and ownership decisions directly through its
one-to-one query head.

Read `HANDOVER.md` before changing model, loss, configuration, evaluation, or
training plans. It is the current experiment record.

## Boundaries

- Do not edit code, configuration, documentation, checkpoints, or active-run
  files unless the user explicitly requests a change.
- Do not launch, stop, resume, or interrupt training. The user controls
  training. Frozen-checkpoint evaluation and read-only diagnostics are allowed
  when requested and when the GPU is idle.
- Preserve the NMS-free inference contract. Polygon overlap ownership inside
  `eval_lsp.py` is evaluator-only mask construction, not inference
  post-processing.
- Do not treat validator PQ, historical FCN results, or contaminated historical
  NuLite measurements as literature-comparable.

## Current architecture

NuLite-DETR is the current query-based **version of RayCastED**, not a separate
project or model line. The baseline is a thin model, `fastvit_t12`; the smaller
variant replaces only the backbone with `fastvit_t8`. A frozen
NuLite U-Net produces the foreground map and also supplies `b3`/`b4`/`b5` to
the DETR decoder through depthwise-pointwise fusion adapters, and the oracle is
thawed from epoch 50 except for `np_head`. The decoder predicts a centroid plus
64 rays and independent sigmoid logits for five nucleus classes plus explicit
no-object. Foreground at inference is the raw all-class argmax: a query is
retained only when a real class beats the empty column.

The head uses 400 fixed grid queries, class-aware Hungarian one-to-one
matching, and `cost_inside`. Five decoder layers share three distinct
transformer weights (`detr_shared_layer_groups: 3`) at `hd` 192 / `d_ffn` 512.

The oracle is an **input, not a constant**: every training run consumes a frozen
`nuLiteT-fold<N>-sep-<variant>.pt` whose seed map and skip features are baked
into the graph. A rotation must use an oracle trained on that rotation's own
training fold, never on its val or test fold — the fold binding is recorded in
the checkpoint and re-checked at load time, and a contaminated pairing raises
unless `training.nulite_allow_fold_leak: true` is set deliberately.

Main implementation files:

- `raycasted/model/nulite_detr_model.py` — model, loss composition, oracle and
  auxiliary objectives.
- `raycasted/model/nulite_detr_loss.py` — Hungarian matcher and polygon loss.
- `raycasted/model/blocks/nulite_detr.py` — query decoder and recasting.
- `raycasted/model/blocks/nulite.py` — NuLite encoder-decoder and oracle.
- `raycasted/model/train.py` — config wiring, data collation, validator labels,
  oracle loading.
- `raycasted/model/train_nulite_seg.py` — standalone oracle trainer.
- `raycasted/model/oracle_provenance.py` — fold inference from paths, and the
  load-time contamination check.
- `raycasted/export/export_nulite_detr.py` — ONNX + `.meta.json` export.
- `raycasted/evals/eval_lsp.py` — the literature-facing evaluator.
- `raycasted/evals/audit_lsp_cohorts.py` — per-nucleus failure cohorts.
- `raycasted/evals/eval_lsp_deploy.py` — ONNX Runtime / TensorRT evaluator.
- `main/pannuke-thin-t12.yaml` — the baseline recipe.
- `main/pannuke-thin-t8.yaml` — the smaller variant, used for the
  parameter-efficiency argument.
- `main/pannuke-cv-fold{2,3}-{t8,t12,s12,sa12}.yaml` — the CV rotation recipes
  (identical to the `thin` recipes except `split_map` and `nulite_ckpt`).
- `scripts/train_thin_t8.sh` — two-stage seg-then-det runner for the thin
  recipes (scripted for the T8 variant).
- `scripts/train_cv_oracles.sh` — ingest, transform and oracle training per
  rotation and backbone.
- `scripts/train_cv_detectors.sh` — backbone CV sweep.
- `scripts/train_cv_ablations.sh` — mechanism ablation sweep.

## Evaluation protocol

`raycasted/evals/eval_lsp.py` is the sole literature-facing evaluator.

- Use original dense PanNuke masks from the held-out fold parquet.
- Keep raw query outputs using the `nc+1` all-class argmax; apply no confidence
  threshold and no NMS.
- Rasterize polygons with PIL. Resolve overlap pixels by greatest Euclidean
  interior distance, matching LSP-DETR test-time mask ownership.
- Report per-image bPQ/mPQ then their means, plus per-tissue macro values over
  all 19 tissues. Use final `last.pt` for a completed run.

`last.pt` is deliberate: a paired sweep of all 12 CV checkpoints showed
`best.pt` is **−0.0014 bPQ** (better in 2/12) and −0.0017 macro mPQ (better in
0/12) on the held-out fold, because at this plateau validator bPQ is noise.

Result parsing: in `eval_lsp` logs the per-tissue table header is
`tissue bDQ bSQ bPQ mPQ F1 P R`, the `Average` line gives macro bPQ / macro mPQ
(mean over tissues), and the `Whole-fold totals` block gives bPQ/mPQ plus the
separate `mMPQ` (per-class mean, not the macro mPQ). In `results.csv` locate
bPQ by the `metrics/bPQ` header — the column count depends on which loss
weights are live (33 for the full config, 32 for a single-margin arm, 29 for
`nomargin`).

`eval_pannuke.py` and historical output documents use other protocols. They may
help compare an internal training trajectory, but cannot support claims against
LSP-DETR or LKCell. Details and the evaluator correction are in
`docs/diag/lsp-evaluator-correction-2026-10-25.md`.

## Data and cross-validation

PanNuke folds are fold1=2,656, fold2=2,523, fold3=2,722 tiles; classes are
0–4 and there are 19 tissue types. Dense GT parquets are in
`raycasted/data/dataset/PanNuke/data/`.

Three rotations are trained and evaluated; each has its own oracle:

| rotation | train | val | test (held out) | output | run names |
|---|---|---|---|---|---|
| r1 | fold1 | fold2 | fold3 | `output/v2` | `train50_thin-t8-aggressive`, `train52_fastvit-*` |
| r2 | fold2 | fold3 | fold1 | `output/v2-r2` | `train67_cv-fold2-<v>` |
| r3 | fold3 | fold1 | fold2 | `output/v2-r3` | `train68_cv-fold3-<v>` |

Tensorboard/trainer output and `output/evals/*` are local; only documents are
tracked. `data.yaml` is generated by the train stage, so a freshly transformed
split directory will not have one yet.

## Current evidence

Held-out `last.pt`, `eval_lsp.py`, raw `nc+1` argmax, no NMS. Numbers below are
means ± sd across the three rotations (sd is fold variance, not seed noise).

| backbone | params | bPQ | mPQ | macro bPQ | macro mPQ |
|---|---:|---|---|---|---|
| `fastvit_t8` | 6.20M | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 |
| `fastvit_t12` | 10.03M | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 |
| `fastvit_s12` | 11.95M | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 |
| `fastvit_sa12` | 14.06M | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 |

Params are unique parameters (`sum(p.numel() for p in model.parameters())`), which
counts the two aliased decoder layers once. `state_dict()` is ~1.0M larger for
every variant because `detr_shared_layer_groups: 3` makes layers 3 and 4 reuse
layers 0 and 1, and `state_dict` lists each alias separately — do not quote file
or state-dict sizes as parameter counts.

**No backbone ranking is claimed.** The four backbones span 0.0033 mean bPQ
while a single fold moves one backbone by up to 0.010 (rotation means r2 0.6398
> r1 0.6368 > r3 0.6319; fold2 is the hard test fold). The thin t12 is the
reported baseline; the thin t8 is the smaller variant, reported for the
parameter-efficiency argument. Reference gap: LSP-DETR bPQ 0.675 / mPQ 0.482.

Paired mechanism deltas over the three rotations (t12, one mechanism removed
per arm):

| arm | ΔbPQ | Δmacro mPQ | reading |
|---|---:|---:|---|
| `nomargin` (both margin weights → 0) | **−0.0085 ± 0.0006** | −0.0045 | strongest effect; 447 fewer matches, 482 more well-formed suppressed nuclei |
| `noseedlevel` (map off the cross-attention levels) | −0.0038 ± 0.0006 | −0.0057 | the map acts on geometry/polygon shape, not on the decision |
| `seedloss` (direct EDT map supervision on) | −0.0030 ± 0.0003 | −0.0035 | additive arm, clean negative: fewer, more conservative predictions |
| `nocontent` (map off the score head) | +0.0009 ± 0.0020 | −0.0014 | null, sign flips across folds |

Paired-delta sd is 0.0003–0.0006 for the consistent arms, 7–14× smaller than
the cross-fold sd, so ~0.003 effects are resolvable only when every arm is
evaluated on the same three folds as its control.

The dominant held-out failure is unchanged and rotation-invariant: many small
nuclei already have a good raw polygon but their query stays empty
(`good_suppressed_bg`, largest on fold2). A balanced linear probe on the exact
proposal features reaches AUC 0.912 (0.892 size-controlled) against a trained
head whose foreground recall is 0.650, so the binding constraint is the
one-to-one Hungarian decision rule, not representation or capacity.

## Documents

Current:

- `HANDOVER.md` — experiment record and next steps.
- `docs/runs/nulite-detr/cv3fold-and-ablation-results.md` — the citable 3-fold
  backbone and mechanism tables, paired deltas, cohorts.
- `docs/runs/nulite-detr/diagnostics-and-closed-ablations.md` — consolidated
  fault analysis, dead hypotheses, closed ablation axes.
- `docs/runs/nulite-detr/run-records-and-ablation-plans.md` — subsumed run
  records and the original pre-registered ablation plans.
- `docs/diag/lsp-evaluator-correction-2026-10-25.md` — why the evaluator
  changed, and which older numbers are not comparable.
- `docs/paper/eval-protocol.md`, `docs/paper/architecture.md` — protocol and
  architecture write-ups.
- `docs/deploy/nulite-detr-jetson.md`, `docs/jetson-checkpoints.yaml` — the
  ONNX/TensorRT ladder.
- `docs/archive/pre-detr-2026/` — the FCN/YOLO26 era, historical only.

## Working rules for new ablations

- Start from an explicit control configuration and change one mechanism.
- Keep class-aware Hungarian matching, raw argmax inference, and no NMS fixed
  unless the experiment explicitly tests one of those contracts.
- Use `--epochs 600 --end 332` for this current controlled series so the
  learning-rate schedule and stop point match every run from Train30 onward.
- Evaluate every arm on all three rotations against its own rotation's control.
  A single-fold delta of ~0.003 is inside the fold noise and settles nothing.
- Add focused loss/gradient/config tests. Run the NuLite integration tests,
  scoped Ruff, and `git diff --check` before handing off a code change.
- Evaluate a completed checkpoint on the genuine held-out fold before drawing
  conclusions. Break outcomes down by good-polygon/background suppression,
  no-good-polygon misses, size, crowding, type, and duplicates.

Historical FCN and pre-correction NuLite records remain in git history and
`docs/archive/` for provenance only.
