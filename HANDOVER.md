# RayCastED handover — 2026-12-01

## Objective

The objective is to match or beat LSP-DETR on PanNuke under the LSP-DETR evaluation protocol. Inference must stay end-to-end and free of NMS. The published LSP-DETR 3-fold macro reference is **bPQ 0.675 and mPQ 0.482**. The current 3-fold mean is **bPQ 0.6362 and mPQ 0.4590** for the T12 baseline. The gap is approximately 0.039 bPQ. The gap is not closed.

NuLite-DETR is the current query-based version of RayCastED. It keeps the RayCastED radial polygon representation. It replaces the dense FCN head with a Hungarian one-to-one query decoder. NuLite-DETR is not a separate project.

## The model

RayCastED is a query-based instance-segmentation model for nuclei. It has one end-to-end output stage. Each query answers three questions. Is a nucleus present at this position? Which class does it have? What is its outline? The answer is the detection and the mask at the same time. The model has no mask head, no watershed, no pixel clustering, no confidence threshold, and no NMS at inference. The forward pass returns polygons.

**Object representation.** Every instance is a star-convex polygon with a centroid, 64 radial distances sampled at equal angles, and a class. The polygon is the mask. The output has a fixed size: 66 values for each query (`cx, cy, d0…d63`) and a separate class-logit column with `nc+1` values. The fixed size does not depend on nucleus size. Segmentation quality is measurable for each instance without rasterisation during training.

**Frozen prior instead of a backbone-FPN.** A DETR model normally builds multi-scale features from a generic backbone and a feature pyramid. Here a modified NuLite U-Net replaces that whole stage. The U-Net is trained first, without a detector, as a **foreground–background separation oracle** on the same training fold. The modifications are three. First, the model removes NuLite's instance-assembly path: the dense nucleus-prediction map and the clustering/watershed stage. The U-Net remains as a source of features and maps. Second, the model keeps the NuLite prediction head (`NPHead`) but retrains it against a foreground-versus-background target. The head therefore emits one **foreground map**, not instance-specific outputs. Third, depthwise–pointwise fusion adapters tap the raw U-Net fusion concatenations before the upsampling stages. Each adapter is DW 3x3, BN, GELU, PW 1x1, and a transposed convolution. The adapter restores the native stride and projects the result to the decoder hidden width. Thus `b3`, `b4`, and `b5` come from inside the U-Net, not from its final outputs.

Inside the detector the oracle has two roles. It supplies the three skip feature levels. It also supplies the foreground map. The detection head uses the map as a fourth deformable cross-attention level and as a scalar in the classification head. During detector training the oracle starts frozen. It is thawed at epoch 50, but its prediction head stays frozen. Thus the detector adapts the prior's features without drift of the prior. The oracle is a strong geometric prior, not a foreground gate. Removal from the cross-attention levels costs 0.0038 bPQ. Removal from the score head changes nothing measurable.

**Query set.** The queries follow the LSP-DETR construction. The number and spacing of anchors follow from the minimum nucleus size. Every nucleus with at least the minimum extent contains a query anchor. In practice, 400 queries sit on a fixed 20x20 grid over the 256 px tile. One cell is 12.8 px, or 3.2 µm at 0.25 mpp. Each query is initialised with content sampled at its anchor and a learned embedding. Each predicted centroid is confined to its own cell. The queries partition the image. Two queries cannot claim the same nucleus. Duplicate detections are therefore impossible by construction. The model does not remove them afterwards.

**Decoder.** Five deformable attention layers share three distinct parameter groups. The hidden width is 192 and the FFN width is 512. The layers cross-attend to `b3`, `b4`, `b5`, and the foreground map as an additional level. Between layers the model re-encodes the predicted polygon and feeds it back as the next query state: centroid and log-radii. Refinement is therefore iterative in polygon space, not a single regression. The model supervises every layer. It uses only the last layer at inference.

**Supervision.** The matcher is class-aware Hungarian matching with the LSP-DETR cost (shipped through `detr_matcher_lsp`). The cost has four terms. The first is a focal class cost. The second is a centroid L1 cost. The third is a log-space radial distance measured from the predicted centroid. The fourth is a hard veto of 9999 when the predicted centroid falls outside the ground-truth polygon. The cost has no IoU term. The `−log pIoU` term is a loss on matched pairs, not a matching cost. The empty column does not participate in matching. The model learns the empty column only through the classification loss and the margins. The `detr_cost_inside: 10.0` key belongs to an unused legacy matcher branch.

The loss has six terms. The first is focal loss over `nc+1` classes with an explicit learned empty column. The next three are Huber centroid loss, log-space ray L1 loss, and `−log pIoU` loss. The last two are ownership-margin terms. The margins penalise a matched query when it keeps a higher empty-column logit than its true-class logit. One margin is gated on the oracle foreground map at the predicted centroid. The other margin applies to matched queries with `pIoU >= 0.5`. The empty column is a real output class. The network therefore learns the decision "nothing here". The model does not apply a score cutoff afterwards.

**Inference.** One forward pass yields `(B, 400, 66)` polygons and `(B, 400, 6)` class logits. The model keeps a query only when a real-class argmax is higher than the empty column. The model rasterises polygons directly from their rays. There is no threshold, NMS, deduplication, or clustering.

**What it is not.** NuLite-DETR is not NuLite with a new head. One-to-one queries replace the dense decoder's job. The dense branch survives only as the feature prior and foreground map. The model is not a segmentation-then-clustering pipeline. It is not a YOLO-style anchor model.

## Evaluation

`raycasted/evals/eval_lsp.py` is the only literature-facing evaluator. It uses dense parquet masks, the raw `nc+1` all-class argmax, no confidence threshold, no NMS, PIL polygon fill, and overlap ownership by greatest Euclidean interior distance. The rasterise-once protocol and the 2026-10-25 correction are in `docs/diag/lsp-evaluator-correction-2026-10-25.md`.

Report `last.pt`. A paired `best.pt` sweep over the 12 CV runs scored **−0.0014 bPQ**. It was worse in 10 of 12 runs. Selection on validator bPQ at the plateau therefore loses accuracy.

`results.csv` is a trajectory diagnostic only. Its column count depends on which loss weights are active. Read bPQ by the `metrics/bPQ` header name.

## 3-fold cross-validation (complete)

| rotation | train | val | test | output dir | oracle |
|---|---|---|---|---|---|
| r1 | fold1 (2,656) | fold2 (2,523) | fold3 (2,722) | `output/v2` | `nuLiteT-fold1-sep-t12.pt` |
| r2 | fold2 (2,523) | fold3 (2,722) | fold1 (2,656) | `output/v2-r2` | `nuLiteT-fold2-sep-t12.pt` |
| r3 | fold3 (2,722) | fold1 (2,656) | fold2 (2,523) | `output/v2-r3` | `nuLiteT-fold3-sep-t12.pt` |

Each rotation has its own frozen oracle. The oracle is trained on that rotation's **train** fold. The test fold is therefore never in the oracle's train or val set. The fold binding is written into every oracle checkpoint. `raycasted/model/oracle_provenance.py` re-checks the binding at load time. It raises an error when the oracle's train or val fold is the run's test fold. `nulite_allow_fold_leak` overrides this check only when set deliberately.

### Backbone sweep (mean ± sd over the three rotations)

| backbone | params | bPQ | mPQ | macro bPQ | macro mPQ |
|---|---:|---|---|---|---|
| `fastvit_t8` | 6.20M | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 |
| `fastvit_t12` | 10.03M | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 |
| `fastvit_s12` | 11.95M | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 |
| `fastvit_sa12` | 14.06M | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 |

The table reports unique parameters. `state_dict()` reports approximately 1.0M more because the two aliased decoder layers are listed twice.

Matcher note: `detr_matcher_lsp: true` entered this recipe on 2026-11-03. The r1 backbone runs (2026-10-31 to 11-02) therefore used the legacy matching cost. The r2/r3 runs and every mechanism arm used the LSP cost. The paired deltas replicate across both costs. The r1 row is kept for continuity until a post-review re-run.

The four backbones span 0.0033 bPQ. A change of test fold moves a fixed backbone by up to 0.010. The rotation means are r2 0.6398, r1 0.6368, and r3 0.6319. **No backbone ranking is claimed.** Fold2 is the hard test fold and fold1 is the easy one. bSQ is flat across all 12 runs (0.8014–0.8089). Polygon quality is therefore saturated, and the remaining error is detection or ownership.

### Mechanism ablations (t12, paired against each rotation's own control)

| arm | change | mean ΔbPQ | Δmacro bPQ | verdict |
|---|---|---:|---:|---|
| `noseedlevel` | `detr_seed_level: false` | −0.0038 ± 0.0006 | −0.0046 | The map as a 4th cross-attention level improves geometry. |
| `nocontent` | `detr_seed_in_content: false` | +0.0009 ± 0.0020 | +0.0004 | Null result. The sign flips across folds. |
| `nomargin` | both margin weights → 0 | **−0.0085 ± 0.0006** | −0.0060 | Strongest mechanism. It prevents good polygons from dying in the empty column. |
| `seedloss` | `detr_seed_map_loss: true` | −0.0030 ± 0.0003 | −0.0022 | Negative result. Direct EDT supervision trades recall for precision. |

For a consistent arm, the paired-delta sd is 0.0003–0.0006. This value is 7 to 14 times smaller than the cross-fold sd. Three-fold paired deltas can therefore resolve effects of approximately 0.003. Single-fold runs cannot. Full tables, cohorts, and per-fold numbers are in `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`.

## Mechanisms and status

Three mechanisms are closed on 3-fold evidence. The margin pair is necessary. The two terms are redundant by construction: either term alone is inside ±0.002, and the pair is super-additive. The seed map's geometry contribution is closed. Direct seed-map supervision is closed as a negative result.

These mechanisms are closed on single-fold evidence: decoder geometry, matcher cost, background and tissue appearance variants, the CDN shortcut, RoPE, sliding-tile attention, balanced proposal loss, and `detr_no_object_weight` 1.0. Decoder geometry used 18 configurations with a spread of 0.0032 bPQ, and its ranking does not transfer across widths. Matcher cost results are: soft inside gate −0.0027, additive empty cost +0.0019, λ=2 reverses, and conditional +0.0005 with suppression moving the wrong way. `detr_no_object_weight` 1.0 gave flat PQ.

`norecast` removes the inter-layer query correction (`detr_recast: false`). It is inside ±0.002 but improves mPQ (+0.0029) and macro mPQ (+0.0030) while saving 37k parameters. It is a removal candidate, not a contributor. The projection is active (approximately 17.5% of query magnitude). It does work but does not buy accuracy.

The dominant remaining failure is unchanged. Many nuclei already have a good raw polygon, but their query stays empty. Train50 has 8,782 such cases among 66,654 ground-truth nuclei. A balanced linear probe on the exact 257-d head input reaches AUC 0.912 (0.892 size-controlled). The trained head reaches AUC 0.849 and foreground recall 0.650. The binding constraint is therefore the one-to-one Hungarian decision rule, not representation or capacity. The `wrong_type` cohort (974 of 8,917 audited ground-truth nuclei) is unchanged by every mechanism tried.

## Checkpoints

Baseline: thin FastViT-T12, 10.03M parameters, `output/v2/train52_fastvit-t12/weights/last.pt`. Its held-out fold3 bPQ is 0.6372.

Smaller variant: Train50, thin FastViT-T8, 6.20M parameters, `output/v2/train50_thin-t8-aggressive/weights/last.pt`. Its held-out bPQ is 0.6337.

The CV backbones and arms are under `output/v2-r2/` and `output/v2-r3/`. The Jetson ladder (T8 and T12 for three rotations) is in `docs/jetson-checkpoints.yaml`.

## Next steps

1. **Jetson deployment ladder.** Export the T12 reference and the T8 edge candidate for all three rotations. Use FP16 TensorRT. Check FP32/ORT parity on r1 only. Blockers: `build_trt_engine.sh` supports FP16 only, with no INT8 or calibration path. INT8 calibration tiles must come from each rotation's train fold. `eval_lsp_deploy.py --save-predictions` exists on the ORT path only.
2. **Paper.** The 3-fold tables are the citable numbers. The single-fold diagnostics are motivation only.
3. **Hygiene.** Checkpoints contain `_last_seed` and `_last_centroid_seed` forward-cache tensors (approximately 8 MB in r3 files). Five code comments still cite `docs/project.md`, which is now `docs/archive/pre-detr-2026/project.md`. `tests/phase_10/` is stale against the current model (see below) and is not a CI gate.

## Stale tests (not a regression)

`tests/phase_10/` fails 24 of 224 tests. There are four independent causes, all from staleness.

- 11 × `KeyError: 'Detect'`. The tests build the stock `yolo11n.yaml`, whose head is `Detect`. Commit `3ec1407` removed `Detect` from the dispatch in `builder.py` because no RayCastED config uses it.
- 7 × `ImportError` or assertion in `test_resoconv_filters.py`. The tests use `ResoConvDS`, `DWT_HF`, and `HFResidual`, which commit `0a7cee8` deleted. ResoConv collapsed to one variant and the wavelet changed from db2 to haar.
- 5 × `ValueError: could not broadcast (32,) into (64,)` and one `(0, 34)` versus `(0, 66)`. The tests hard-code 32 rays. The model uses 64.
- 2 × `lambda_smooth` annealing assertions. The current config sets `loss_smooth: 0.0`.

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
