# RayCastED v3 design: point-prompted star-convex segmentation

Status: proposed design for discussion. Date: 2026-12-15.
This document records the v3 architecture. It does not record a trained result.

## 1. Scope

v3 replaces the NuLite oracle path with a point-detection front end. It builds
star-convex polygons from the detected points. It removes the foreground map.
It removes the SAM segmentor. It keeps one forward pass and one end-to-end
training stage.

v3 keeps these contracts from RayCastED:
- The model makes the foreground/empty decision and the ownership decision directly.
- Inference uses no NMS, no clustering, no deduplication, and no confidence threshold.
- Inference returns polygons from one forward pass.
- A point is retained only when the raw argmax selects a real class.

The v3 model has two modules. Pass 1 detects points. Pass 2 builds one polygon
for each point. The word "pass" means one coarse-to-fine decoding step inside
the same network. It does not mean a separate detector stage.

## 2. Current baseline and the failure

Measured values from `HANDOVER.md` and `docs/diag/`:
- 3-fold mean for `fastvit_t12`: bPQ 0.6362 and mPQ 0.4590.
- LSP-DETR reference: bPQ 0.675 and mPQ 0.482.
- bSQ is flat at 0.8014 to 0.8089 across 12 runs. Polygon quality is saturated.
- Held-out detection F1 is 0.7987, precision is 0.8270, and recall is 0.7724
  for the fold3 control `train52_fastvit-t12`.
- The main held-out failure is `good_suppressed_bg`. A good raw polygon gets an
  empty logit larger than every class logit. Train50 has 8,782 of 66,654 GT in
  this cohort.
- The best good-query margin is median -2.264. Only 12.6% of these queries are
  above -0.5.
- The verdict is committed at the encoder proposal layer.
- The foreground-map scalar has AUC 0.503 at the grid cell center. Content
  features have AUC 0.722.
- A balanced linear probe on the exact proposal features reaches AUC 0.912 with
  recall 0.931. The trained head reaches AUC 0.849 with recall 0.650.
- The seed map affects geometry. `noseedlevel` costs -0.0038 bPQ on 3 folds. The
  map does not affect the decision. `nocontent` is a null result.
- The ownership margin pair is the strongest mechanism. `nomargin` costs
  -0.0085 bPQ on 3 folds.

The binding constraint is the one-to-one decision rule. The decision is
entangled with polygon geometry. The polygon head can veto a detection through
the empty column.

## 3. Design goals

- Raise detection F1 from 0.799 to at least 0.84. This is the primary goal.
- Keep bSQ at or above 0.80.
- Keep NMS-free and threshold-free inference.
- Keep one stage and one end-to-end training loss.
- Keep the parameter count near 8 to 12 M for the Jetson ladder.
- Remove the NuLite oracle pre-training and the fold-bound oracle checkpoints.

The 0.84 detection F1 target comes from the PromptNucSeg reported detection F1.
That value uses a different evaluator. Treat the value as a target, not as a
result.

## 4. Architecture

```mermaid
flowchart TD
  X["256x256 tile"] --> BB["FastViT T8/T12 + FPN<br/>P1 s2, P2 s4, P3 s8, P4 s16, P5 s32"]
  BB --> A["anchor grid 8px or 16px"]
  A --> C1["coarse ROI at anchor from P2"]
  C1 --> OFF["offset head: point delta in own cell"]
  OFF --> PT["point p"]
  PT --> MSD["MSD ROI at p over P2..P5"]
  PT --> GP["patches at p from P1, P2, P3"]
  PT --> NB["K-nearest neighbor map"]
  MSD --> OBJ["objectness head"]
  MSD --> CLS["class head"]
  MSD --> ENC["scale fusion + conv encoder"]
  GP --> ENC
  NB --> ENC
  ENC --> DP["optional centroid residual dp"]
  ENC --> RAY["ray head: 64 log-radii"]
  OBJ -->|"argmax = nucleus"| POLY["polygon = point + dp + rays"]
  CLS --> POLY
  DP --> POLY
  RAY --> POLY
```

### 4.1 Shared backbone and FPN

- Use FastViT-T8 or FastViT-T12 as the backbone.
- Use a lightweight FPN to produce P2, P3, P4 and P5 at strides 4, 8, 16 and 32.
- Add a stride-2 feature P1 for pass 2. Upsample P2 with a 1x1 convolution, or
  expose a FastViT early stage.

### 4.2 Pass 1: point detection

Anchors:
- Place anchors on a regular grid. Use an interval of 8 px or 16 px on the
  256 px tile.
- Each anchor must predict a point inside its own grid cell.
- The cell confinement keeps the partition property. Two anchors cannot claim
  the same point. Duplicate suppression is structural.

Two-step decoding for each anchor:
1. Sample a coarse ROI feature from P2 at the anchor. Predict a 2-D offset to
   the nucleus point.
2. Shift the anchor by the offset. Sample multi-scale decoding features (MSD)
   from P2 to P5 at the shifted point. Predict objectness, class and rays from
   these features.

Heads:
- Objectness head: one binary logit for nucleus versus background.
- Class head: C-way softmax over the five nucleus classes.

The point head trains with one-to-one point matching. The matching cost is the
objectness probability minus alpha times the L2 distance.

Two reasons support a binary objectness head plus a separate class head:
- The `good_suppressed_bg` failure is a detection failure. The `wrong_type`
  failure is a classification failure. The two failures are independent.
- A binary objectness head optimizes detection recall on its own. Class confusion
  cannot suppress a detection.

### 4.3 Pass 2: polygon construction

Inputs at each point p:
- Multi-scale patches from P1 (stride 2), P2 (stride 4) and P3 (stride 8).
  Sample each patch at p.
- The MSD ROI vector from pass 1.
- Optional neighbor context: a channel with Gaussian marks at the K nearest
  other points.

Encoder:
- Use a 1x1 convolution to fuse the scales. Use 3 to 4 convolution layers after
  the fusion.
- Keep the size near 0.3 to 1 M parameters. Pass 2 is a head, not a network.

Outputs:
- 64 log-radii. The rays and the point define the polygon.
- An optional bounded centroid residual dp. Clamp dp to plus or minus 2 px. The
  output point is p + dp.

The polygon head has no empty class. A detected point always produces a polygon.
No downstream step can veto a detection.

Ray targets:
- Compute the target rays from the predicted point. Use ray-polygon intersection.
  The existing LSP ray loss already does this.
- Supervise pass 2 on matched points only. Unmatched points get no polygon loss.

### 4.4 Inference contract

1. Run the backbone and the FPN.
2. Pass 1 computes objectness for each anchor.
3. Retain an anchor when the raw objectness argmax selects nucleus.
4. Pass 2 runs on retained points only. Output one polygon per point.
5. Rasterise the polygons directly from the rays.

Inference uses no confidence threshold, no NMS, no clustering, no deduplication,
no proposal subset, no crop, and no second network.

To avoid any ambiguity, call the two steps "coarse-to-fine deformable anchor
decoding". Do not call them a two-stage pipeline.

## 5. Design decisions

| ID | Decision | Choice | Reason |
|---|---|---|---|
| D1 | Detection head | Binary objectness plus separate class head | The two failure cohorts are independent |
| D2 | Offset range | Confine to the anchor cell | Keeps the partition and the NMS-free property |
| D3 | Pass 2 input | Multi-scale patches plus MSD ROI vector | Shape is spatial. Small nuclei need P1 |
| D4 | Transformer | Remove the decoder | The verdict was committed there. MLP heads are enough |
| D5 | Foreground map | Do not use it | The point head is the foreground decision |
| D6 | Segmentor | Radial polygon head | No SAM. Keep fixed-size polygons and the parameter budget |
| D7 | Ownership margins | Remove them | They only stop a good polygon from dying in the empty column |
| D8 | Neighbor context | Optional K-nearest point channel | Cheap guard for contact bSQ |

## 6. Loss and matching

Matcher:
- Use one-to-one Hungarian matching over anchors and GT centroids.
- Use `cost = objectness_prob - alpha * L2(point, gt_centroid)`.
- Do not use a polygon term, a radial term, or an inside veto.

Loss:
- Matched anchors: objectness target 1, class cross-entropy, offset L1 to the
  GT centroid, and the ray loss.
- Unmatched anchors: objectness target 0, with a background weight beta. Start
  at 1 to 2.
- Ray loss: log-ray L1 plus (-log pIoU), on matched points only.
- Do not use the ownership margin pair. The margin pair only exists to keep a
  good polygon out of the empty column.
- Do not use the seed-map loss. v3 has no foreground map.

## 7. Removed v2 mechanisms

| Mechanism | Status in v3 | Reason |
|---|---|---|
| NuLite oracle and thaw schedule | Remove | No separate pre-training stage |
| Fold-binding check | Remove | No oracle checkpoint |
| Foreground map as a 4th level | Remove | No foreground map |
| `detr_seed_in_content` | Remove | No foreground map |
| `detr_seed_map_loss` | Remove | No foreground map |
| Ownership margin pair | Remove | The empty column cannot veto the polygon |
| Recast and ray re-encoding | Remove | No transformer decoder |
| Conditional denoising queries | Remove | Null result in v2 |
| Soft inside gate | Remove | No inside veto |
| Empty-column cost | Remove | The empty column moves to objectness |

## 8. Risks and required checks

- Precision is now only the objectness head's job. Watch precision and recall
  separately, not only F1.
- Duplicate points within one nucleus are still possible when a nucleus spans two
  cells. Re-audit the duplicate cohort.
- The offset can fall outside small nuclei. Add a soft inside penalty only if the
  audit shows off-nucleus prompts.
- Removing the seed map can cost small-nucleus shape quality. Check small-nucleus
  bSQ against the v2 control.
- Contact shape quality can drop without the global decoder. Test the neighbor
  context channel.
- The PromptNucSeg numbers use a different protocol. Re-evaluate under
  `eval_lsp` before any literature claim.

## 9. Planned experiments

1. Prize bound on a frozen control checkpoint. Force-fire every query with
   pIoU >= 0.5 against a GT. Measure the bPQ ceiling of fixing the decision.
2. Recall decomposition. Split the gap into "current model missed" and "current
   model suppressed" with a point head.
3. Fold1 point head only. Confirm detection F1 before building pass 2.
4. Pass 2 bSQ check. Confirm bSQ >= 0.80 and check small-nucleus and contact
   cohorts.
5. 3-fold paired deltas. Run r2 and r3 first. Run r1 for continuity.

## 10. Open questions

- D1: binary objectness plus class head, or one C+1 head? Recommendation is
  binary plus class.
- D2: hard cell confinement, or a free deformable offset? Recommendation is
  confinement.
- D4: transformer-free, or a small local-attention window on the polygon patch?
  Recommendation is transformer-free first.
- Anchor interval: 8 px or 16 px?
- Include the bounded centroid residual dp?
- Patch window: size-adaptive, or fixed multi-scale?
- Run pass 2 dense on all anchors, or sparse on retained points?
- Add an optional auxiliary mask focal loss later for feature shaping?

## 11. References

- DPA-P2PNet: Deformable Proposal-Aware P2PNet for Accurate Point-Based Cell
  Detection. AAAI 2024. Shui et al.
- PromptNucSeg: Unleashing the Power of Prompt-driven Nucleus Instance
  Segmentation. ECCV 2024. arXiv:2311.15939. Shui et al.
- P2PNet: Rethinking Counting and Localization in Crowds: A Purely Point-Based
  Framework. ICCV 2021. Song et al.
- `HANDOVER.md` and `docs/diag/` for the measured v2 baseline.
