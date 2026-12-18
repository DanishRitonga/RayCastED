# AGENTS.md — RayCastED current working instructions

## Project state — 2026-12-01

This repository is the **RayCastED** project on branch `feature/nulite-raycast-seg`. The old YOLO26-FCN material is historical only. Do not use its architecture, loss, or metric guidance for current work.

The objective is PanNuke nuclei detection without inference-time NMS, clustering, confidence-threshold tuning, or post-hoc deduplication. The model must make the foreground/empty decision and the ownership decision directly through its one-to-one query head.

Read `HANDOVER.md` before you change the model, loss, configuration, evaluation, or training plans. `HANDOVER.md` is the current experiment record.

## Boundaries

- Do not edit code, configuration, documentation, checkpoints, or active-run files unless the user explicitly requests a change.
- Do not launch, stop, resume, or interrupt training. The user controls training. Frozen-checkpoint evaluation and read-only diagnostics are permitted when the user requests them and the GPU is idle.
- Keep the NMS-free inference contract. Polygon overlap ownership inside `eval_lsp.py` is evaluator-only mask construction. It is not inference post-processing.
- Do not treat validator PQ, historical FCN results, or contaminated historical NuLite measurements as literature-comparable.

## Current architecture

NuLite-DETR is the current query-based **version of RayCastED**. It is not a separate project or model line. The baseline is a thin model with the `fastvit_t12` backbone. The smaller variant replaces only the backbone with `fastvit_t8`. A frozen NuLite U-Net produces the foreground map. It also supplies `b3`, `b4`, and `b5` to the DETR decoder through depthwise-pointwise fusion adapters. The oracle is thawed from epoch 50, except for `np_head`. The decoder predicts a centroid, 64 rays, and independent sigmoid logits for five nucleus classes plus an explicit no-object class. Foreground at inference is the raw all-class argmax. The model keeps a query only when a real class beats the empty column.

The head uses 400 fixed grid queries, class-aware Hungarian one-to-one matching, and `cost_inside`. Five decoder layers share three distinct transformer weights (`detr_shared_layer_groups: 3`) at `hd` 192 and `d_ffn` 512.

The oracle is an **input, not a constant**. Every training run consumes a frozen `nuLiteT-fold<N>-sep-<variant>.pt` file. The seed map and skip features of that file are part of the graph. A rotation must use an oracle trained on that rotation's own training fold. It must never use an oracle trained on the val or test fold. The fold binding is recorded in the checkpoint and is re-checked at load time. A contaminated pairing raises an error unless `training.nulite_allow_fold_leak: true` is set deliberately.

Main implementation files:

- `raycasted/model/nulite_detr_model.py` — model, loss composition, oracle, and auxiliary objectives.
- `raycasted/model/nulite_detr_loss.py` — Hungarian matcher and polygon loss.
- `raycasted/model/blocks/nulite_detr.py` — query decoder and recasting.
- `raycasted/model/blocks/nulite.py` — NuLite encoder-decoder and oracle.
- `raycasted/model/train.py` — config wiring, data collation, validator labels, and oracle loading.
- `raycasted/model/train_nulite_seg.py` — standalone oracle trainer.
- `raycasted/model/oracle_provenance.py` — fold inference from paths and the load-time contamination check.
- `raycasted/export/export_nulite_detr.py` — ONNX and `.meta.json` export.
- `raycasted/evals/eval_lsp.py` — the literature-facing evaluator.
- `raycasted/evals/audit_lsp_cohorts.py` — per-nucleus failure cohorts.
- `raycasted/evals/eval_lsp_deploy.py` — ONNX Runtime and TensorRT evaluator.
- `main/pannuke-thin-t12.yaml` — the baseline recipe.
- `main/pannuke-thin-t8.yaml` — the smaller variant, used for the parameter-efficiency argument.
- `main/pannuke-cv-fold{2,3}-{t8,t12,s12,sa12}.yaml` — the CV rotation recipes. They are identical to the `thin` recipes except for `split_map` and `nulite_ckpt`.
- `scripts/train_thin_t8.sh` — two-stage seg-then-det runner for the thin recipes (scripted for the T8 variant).
- `scripts/train_cv_oracles.sh` — ingest, transform, and oracle training for each rotation and backbone.
- `scripts/train_cv_detectors.sh` — backbone CV sweep.
- `scripts/train_cv_ablations.sh` — mechanism ablation sweep.

## Evaluation protocol

`raycasted/evals/eval_lsp.py` is the only literature-facing evaluator.

- Use the original dense PanNuke masks from the held-out fold parquet.
- Keep the raw query outputs with the `nc+1` all-class argmax. Do not apply a confidence threshold or NMS.
- Rasterise polygons with PIL. Resolve overlap pixels by greatest Euclidean interior distance, as in LSP-DETR test-time mask ownership.
- Report per-image bPQ/mPQ and their means. Also report per-tissue macro values over all 19 tissues.
- Use the final `last.pt` for a completed run.

`last.pt` is deliberate. A paired sweep of all 12 CV checkpoints showed that `best.pt` is **−0.0014 bPQ** on the held-out fold. It is better in 2 of 12 runs. It is also −0.0017 macro mPQ, with 0 of 12 runs better. At this plateau, validator bPQ is noise.

Result parsing: in `eval_lsp` logs, the per-tissue table header is `tissue bDQ bSQ bPQ mPQ F1 P R`. The `Average` line gives macro bPQ and macro mPQ, which are means over tissues. The `Whole-fold totals` block gives bPQ/mPQ plus the separate `mMPQ` value, which is a per-class mean, not the macro mPQ. In `results.csv`, find bPQ by the `metrics/bPQ` header. The column count depends on which loss weights are active: 39 for the full config, 37 for a single-margin arm, and 35 for `nomargin`. These counts include the explicit `train_loss`, `train_time`, `val_time`, `total_time`, `fitness`, and `best_fitness` columns.

`eval_pannuke.py` and historical output documents use other protocols. They can help you compare an internal training trajectory, but they cannot support claims against LSP-DETR or LKCell. Details and the evaluator correction are in `docs/diag/lsp-evaluator-correction-2026-10-25.md`.

## Data and cross-validation

PanNuke folds have these sizes: fold1 = 2,656 tiles, fold2 = 2,523 tiles, and fold3 = 2,722 tiles. Classes are 0–4. There are 19 tissue types. Dense ground-truth parquets are in `raycasted/data/dataset/PanNuke/data/`.

Three rotations are trained and evaluated. Each rotation has its own oracle.

|rotation|train|val|test (held out)|output|run names|
|---|---|---|---|---|---|
|r1|fold1|fold2|fold3|`output/v2`|`train50_thin-t8-aggressive`, `train52_fastvit-*`|
|r2|fold2|fold3|fold1|`output/v2-r2`|`train67_cv-fold2-<v>`|
|r3|fold3|fold1|fold2|`output/v2-r3`|`train68_cv-fold3-<v>`|

Tensorboard and trainer output and `output/evals/*` are local. Only documents are tracked. The train stage generates `data.yaml`. A freshly transformed split directory therefore does not have `data.yaml` yet.

## Current evidence

Held-out `last.pt`, `eval_lsp.py`, raw `nc+1` argmax, no NMS. The values below are means ± sd across the three rotations. The sd is fold variance, not seed noise.

|backbone|params|bPQ|mPQ|macro bPQ|macro mPQ|
|---|---:|---|---|---|---|
|`fastvit_t8`|6.20M|0.6340 ± 0.0036|0.4564 ± 0.0050|0.6495 ± 0.0063|0.4606 ± 0.0101|
|`fastvit_t12`|10.03M|0.6362 ± 0.0047|0.4590 ± 0.0077|0.6526 ± 0.0061|0.4616 ± 0.0120|
|`fastvit_s12`|11.95M|0.6371 ± 0.0054|0.4575 ± 0.0057|0.6522 ± 0.0073|0.4594 ± 0.0122|
|`fastvit_sa12`|14.06M|0.6373 ± 0.0028|0.4591 ± 0.0054|0.6517 ± 0.0042|0.4609 ± 0.0065|

The parameter values are unique parameters, calculated as `sum(p.numel() for p in model.parameters())`. This count includes the two aliased decoder layers only once. `state_dict()` is approximately 1.0M larger for every variant because `detr_shared_layer_groups: 3` makes layers 3 and 4 reuse layers 0 and 1, and `state_dict` lists each alias separately. Do not quote file sizes or state-dict sizes as parameter counts.

**No backbone ranking is claimed.** The four backbones span 0.0033 mean bPQ, but a single fold moves one backbone by up to 0.010. The rotation means are r2 0.6398, r1 0.6368, and r3 0.6319. Fold2 is the hard test fold. The thin T12 is the reported baseline. The thin T8 is the smaller variant, reported for the parameter-efficiency argument. The reference gap is LSP-DETR bPQ 0.675 and mPQ 0.482.

Paired mechanism deltas over the three rotations (T12, one mechanism removed per arm):

|arm|ΔbPQ|Δmacro mPQ|reading|
|---|---:|---:|---|
|`nomargin` (both margin weights → 0)|**−0.0085 ± 0.0006**|−0.0045|Strongest effect. 447 fewer matches and 482 more well-formed suppressed nuclei.|
|`noseedlevel` (map off the cross-attention levels)|−0.0038 ± 0.0006|−0.0057|The map acts on geometry and polygon shape, not on the decision.|
|`seedloss` (direct EDT map supervision on)|−0.0030 ± 0.0003|−0.0035|Additive arm with a clean negative result. Fewer and more conservative predictions.|
|`nocontent` (map off the score head)|+0.0009 ± 0.0020|−0.0014|Null result. The sign flips across folds.|

The paired-delta sd is 0.0003–0.0006 for the consistent arms. This value is 7 to 14 times smaller than the cross-fold sd. Effects of approximately 0.003 are therefore resolvable only when every arm is evaluated on the same three folds as its control.

The dominant held-out failure is unchanged and rotation-invariant. Many small nuclei already have a good raw polygon, but their query stays empty (`good_suppressed_bg`, largest on fold2). A balanced linear probe on the exact proposal features reaches AUC 0.912 (0.892 size-controlled). The trained head reaches AUC 0.849 and foreground recall 0.650. The binding constraint is therefore the one-to-one Hungarian decision rule, not representation or capacity.

## Documents

Current:

- `HANDOVER.md` — experiment record and next steps.
- `docs/runs/nulite-detr/cv3fold-and-ablation-results.md` — the citable 3-fold backbone and mechanism tables, paired deltas, and cohorts.
- `docs/runs/nulite-detr/diagnostics-and-closed-ablations.md` — consolidated fault analysis, dead hypotheses, and closed ablation axes.
- `docs/runs/nulite-detr/run-records-and-ablation-plans.md` — subsumed run records and the original pre-registered ablation plans.
- `docs/diag/lsp-evaluator-correction-2026-10-25.md` — why the evaluator changed and which older numbers are not comparable.
- `docs/paper/eval-protocol.md`, `docs/paper/architecture.md` — protocol and architecture write-ups.
- `docs/deploy/nulite-detr-jetson.md`, `docs/jetson-checkpoints.yaml` — the ONNX/TensorRT ladder.
- `docs/archive/pre-detr-2026/` — the FCN/YOLO26 era, historical only.

## Documentation style

Write each new document in ASD-STE100 (Simplified Technical English).
Apply this rule to each change in a current document.
Do not apply this rule to historical records in `docs/archive/` or to superseded source records.

- Use sentences of no more than 20 words for instructions and 25 words for descriptions.
- Use the active voice and simple tenses.
- Put one instruction in each sentence.
- Use "must" for a requirement. Use "do not" for a prohibition.
- Use one technical noun for each concept, and use the same noun each time.
- Do not use semicolons, contractions, Latin abbreviations such as "e.g." and "i.e.", or metaphors.
- Keep code identifiers, commands, tables, and measured values unchanged.

## Working rules for new ablations

- Start from an explicit control configuration and change one mechanism.
- Keep class-aware Hungarian matching, raw argmax inference, and no NMS fixed unless the experiment explicitly tests one of those contracts.
- Use `--epochs 600 --end 332` for this controlled series so that the learning-rate schedule and stop point match every run from Train30 onward.
- Evaluate every arm on all three rotations against its own rotation's control. A single-fold delta of approximately 0.003 is inside the fold noise and settles nothing.
- Add focused loss, gradient, and config tests. Run the NuLite integration tests, scoped Ruff, and `git diff --check` before you hand off a code change.
- Evaluate a completed checkpoint on the genuine held-out fold before you draw conclusions. Break outcomes down by good-polygon/background suppression, no-good-polygon misses, size, crowding, type, and duplicates.

Historical FCN and pre-correction NuLite records remain in git history and `docs/archive/` for provenance only.
