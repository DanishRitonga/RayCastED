# RayCastED v3 design: point-prompted star-convex segmentation

Status: proposed design for discussion. Date: 2026-12-15. Revised after review.
This document records the v3 architecture. It does not record a trained result.

## 1. Scope

v3 replaces the NuLite oracle path with a point-detection front end. It builds
star-convex polygons from the detected points. It does not use a promptable
segmentor; pass 2 builds the polygons itself. It keeps one forward pass and one
end-to-end training stage.

The point prediction is the foreground prior in v3. Pass 1 outputs a binary
objectness score and a point for each anchor; pass 2 receives only the points
that pass 1 retains. No foreground map is used in v3. The frozen NuLite map is
deferred; it may return as a geometry aid for pass 2 if that is needed later.

v3 keeps these contracts from RayCastED:
- The model makes the foreground/empty decision and the ownership decision directly.
- Inference uses no NMS, no clustering, no deduplication, and no confidence threshold.
- Inference returns polygons from one forward pass.
- A point is retained only when the raw argmax of the binary objectness head
  selects nucleus.
- Each anchor's point is confined to its own grid cell.

The v3 model has two modules. Pass 1 detects points. Pass 2 builds one polygon
and one class for each retained point. The word "pass" means one coarse-to-fine
decoding step inside the same network. It does not mean a separate detector
stage or a separate training stage.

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
  X["256x256 tile"] --> BB["FastViT T8/T12 + FPN<br/>P2 s4, P3 s8, P4 s16, P5 s32"]
  BB --> A["anchor grid 8px"]
  A --> C1["coarse ROI at anchor from P2"]
  C1 --> OFF["offset head: point delta in own cell"]
  OFF --> PT["point p"]
  PT --> MSD["MSD ROI at p over P2..P5"]
  PT --> GP["patches at p from P2, P3, P4"]
  PT --> NB["K-nearest neighbor map"]
  MSD --> OBJ["objectness head (binary)"]
  MSD --> ENC["scale fusion + conv encoder"]
  GP --> ENC
  NB --> ENC
  ENC --> DP["centroid residual dp"]
  ENC --> RAY["ray head: 64 log-radii"]
  ENC --> CLS["class head: 5-way softmax"]
  OBJ -->|"argmax = nucleus"| POLY["polygon = p + dp + rays"]
  DP --> POLY
  RAY --> POLY
  CLS --> POLY
```

### 4.1 Shared backbone and FPN

- Use FastViT-T8 or FastViT-T12 as the backbone.
- Use a lightweight FPN to produce P2, P3, P4 and P5 at strides 4, 8, 16 and 32.
- No stride-2 (P1) level is used. P2PNet uses a single-level feature map and
  DPA-P2PNet's FPN has three levels whose finest level is stride 4. FastViT's
  `features_only` output also starts at stride 4. Exposing the stride-2 stem
  stage is a separate arm, taken only if the small-nucleus shape check fails.

### 4.2 Pass 1: point detection

Anchors:
- Place anchors on a regular grid with an interval of 8 px on the 256 px tile
  (32x32 = 1,024 anchors). An 8 px interval leaves about 1% of nuclei sharing a
  cell with another, against about 4% at 16 px.
- Each anchor must predict a point inside its own grid cell.
- The cell confinement gives the partition property: two anchors cannot predict
  the same point. It does not by itself prevent two anchors in adjacent cells
  from placing points inside the same nucleus. That duplicate case is a learned
  outcome and is audited (Section 8).

Two-step decoding for each anchor:
1. Sample a coarse ROI feature from P2 at the anchor. Predict a 2-D offset to
   the nucleus point.
2. Shift the anchor by the offset. Sample multi-scale decoding features (MSD)
   from P2 to P5 at the shifted point. Predict objectness from these features.

Heads:
- Objectness head: one binary logit for nucleus versus background.
- No class head in pass 1. Pass 1 is a pure foreground prior: it decides only
  whether a point is a nucleus point.

The point head trains with one-to-one point matching. The matching cost is the
negative objectness probability plus alpha times the L2 distance (alpha = 0.1,
as in DPA-P2PNet).

Two reasons support a binary objectness head in pass 1 with the class head in
pass 2:
- The `good_suppressed_bg` failure is a detection failure. The `wrong_type`
  failure is a classification failure. The two failures are independent.
- A binary objectness head optimises detection recall on its own. Class confusion
  cannot suppress a detection.

### 4.3 Pass 2: polygon and class construction

Inputs at each retained point p:
- Multi-scale patches from P2 (stride 4), P3 (stride 8) and P4 (stride 16).
  Sample each patch at p. The patch span must be at least 48 px so the largest
  nuclei fit; check the size inside the encoder.
- The MSD ROI vector from pass 1.
- Optional neighbor context: a channel with Gaussian marks at the K nearest
  other points.

Encoder:
- Use a 1x1 convolution to fuse the scales. Use 3 to 4 convolution layers after
  the fusion.
- Keep the size near 0.3 to 1 M parameters. Pass 2 is a head, not a network.
- A small local-attention window is a planned arm, not the default (Section 9).

Outputs:
- 64 log-radii. The rays and the point define the polygon.
- A bounded centroid residual dp. Clamp dp to plus or minus 2 px. The output
  point is p + dp.
- A 5-way softmax class head. Class is decided in pass 2, from the pass-2
  encoder features.

The polygon head has no empty class. A detected point always produces a polygon.
No downstream step can veto a detection.

Ray targets:
- Compute the target rays from the predicted point. Use ray-polygon intersection.
  The existing LSP ray loss already does this.
- Supervise pass 2 on matched points only. Unmatched points get no polygon loss.

### 4.4 Inference contract

1. Run the backbone and the FPN.
2. Pass 1 computes objectness for each anchor.
3. Retain an anchor when the raw argmax of the binary objectness head selects
   nucleus.
4. Pass 2 runs on retained points only. Pad retained points to a fixed K_max
   (for example 64) so export and deployment keep static shapes; padded slots
   are masked out. Output one polygon and one class per retained point.
5. Rasterise the polygons directly from the rays.

Inference uses no confidence threshold, no NMS, no clustering, no deduplication,
no proposal subset, no crop, no foreground map, and no second network.

To avoid any ambiguity, call the two steps "coarse-to-fine deformable anchor
decoding". Do not call them a two-stage pipeline.

## 5. Design decisions

| ID | Decision | Choice | Reason |
|---|---|---|---|
| D1 | Detection head | Binary objectness in pass 1; 5-way class head in pass 2 | The two failure cohorts are independent; pass 1 is a pure foreground prior |
| D2 | Offset range | Confine to the anchor cell | Keeps the partition and the NMS-free property |
| D3 | Pass 2 input | Multi-scale patches at p plus MSD ROI vector | Shape is spatial; patches from P2 to P4; P1 deferred |
| D4 | Transformer | Remove the decoder for v3-0; keep a small local-attention window as an arm | The verdict was committed in the decoder in v2; test whether local context returns any of the depth gain |
| D5 | Foreground map | No frozen map in v3; the point prediction is the prior | The point head decides foreground; the map is deferred for geometry |
| D6 | Segmentor | Radial polygon head | No SAM. Keep fixed-size polygons and the parameter budget |
| D7 | Ownership margins | Remove from the v3 core; future arm with negative points or a matched-objectness margin | The empty column cannot veto; negative points are the alternative |
| D8 | Neighbor context | Optional K-nearest point channel | Shape guard for contacts; not a decision cue |
| D9 | Retention rule | Binary objectness argmax selects nucleus | No empty class exists; class is 5-way in pass 2 |
| D10 | Pass-2 batching | Sparse on retained points, padded to K_max for export | Static shapes for export while paying only for retained points |
| D11 | Inside veto | Removed from the core matcher; tested as an arm | LSP-DETR's ablation gives -6.1 bPQ without its inner-mask cost |

## 6. Loss and matching

Matcher:
- Use one-to-one Hungarian matching over anchors and GT centroids.
- Use `cost = -objectness_prob + 0.1 * L2(point, gt_centroid)`.
- Do not use a polygon term, a radial term, or an inside veto in the core. The
  inside veto is a planned arm (D11).

Loss:
- Matched anchors: objectness target 1 and offset L1 to the GT centroid.
- Unmatched anchors: objectness target 0 with background weight 0.4, as in the
  DPA-P2PNet/P2PNet criterion (`eos_coef = 0.4`, weighted cross-entropy).
  Focal is a separate arm.
- Class: 5-way cross-entropy on matched points, in pass 2.
- Ray loss: log-ray L1 plus (-log pIoU), on matched points only.
- Do not use the ownership margin pair. The margin pair only exists to keep a
  good polygon out of the empty column; the empty column is gone.
- Do not use the seed-map loss. v3 has no foreground map.

## 7. Removed v2 mechanisms

| Mechanism | Status in v3 | Reason |
|---|---|---|
| NuLite oracle and thaw schedule | Remove | No separate pre-training stage |
| Fold-binding check | Remove | No oracle checkpoint |
| Foreground map as a 4th level | Remove | No frozen map in v3; deferred for geometry |
| `detr_seed_in_content` | Remove | No foreground map |
| `detr_seed_map_loss` | Remove | No foreground map |
| Ownership margin pair | Remove from core; arm planned | The empty column cannot veto the polygon; negative points are the alternative |
| Recast and ray re-encoding | Remove | No transformer decoder |
| Conditional denoising queries | Remove | Null result in v2 |
| Soft inside gate | Remove from core; arm planned | No inside veto in the core; LSP-DETR ablation is the contrary evidence |
| Empty-column cost | Remove | The empty column moves to objectness |
| Stride-2 (P1) feature level | Deferred | Not in DPA-P2PNet; FastViT features start at stride 4 |
| SAM segmentor | Not used | Pass 2 builds the polygons itself |

## 8. Risks and required checks

- Precision is now only the objectness head's job. Watch precision and recall
  separately, not only F1.
- Duplicate points within one nucleus are still possible when a nucleus spans two
  cells. Re-audit the "two fires per nucleus" cohort after the fold-1 point
  head.
- The offset can fall outside small nuclei. Add a soft inside penalty only if the
  audit shows off-nucleus prompts.
- No foreground map: check small-nucleus bSQ against the v2 control. P1 is
  deferred; exposing the stride-2 stage is a separate arm.
- Contact and large-nucleus shape quality can drop without the global decoder.
  Test the local-attention arm and the neighbor context channel.
- The pass-2 patch span must cover the largest nuclei (about 48 px). Report bSQ
  split by size and contact.
- Export shapes: retained points are variable. Pad to K_max.

## 9. Planned experiments

1. Prize bound on a frozen control checkpoint. For each currently unmatched GT,
   force-fire its best suppressed query (pIoU >= 0.5 against that GT). Do not
   fire queries whose GT is already matched. Report bDQ and bPQ separately, and
   the detection F1 ceiling.
2. Recall decomposition. Split the gap into "current model missed" and "current
   model suppressed" with a point head.
3. Fold1 point head only. Confirm detection F1, precision and recall separately,
   and the duplicate-fire cohort before building pass 2.
4. Pass 2 bSQ check. Confirm bSQ >= 0.80, split by size and contact.
5. 3-fold paired deltas. Run r2 and r3 first. Run r1 for continuity.
6. Inside-veto arm: add a point-inside-GT-mask term to the matching cost.
7. Objectness loss arm: weighted cross-entropy (background 0.4) against focal.
8. Decoder arm: small local-attention window in pass 2 against the conv encoder.
9. Neighbour arm: K-nearest point context and a matched-objectness margin (or
   negative points).
10. P1 arm: stride-2 stem feature for small-nucleus bSQ, only if the stride-4
    check fails.

## 10. Resolved and open questions

Resolved:
- D1: binary objectness in pass 1; 5-way class head in pass 2.
- D2: confine to the anchor cell; 8 px anchor interval.
- D4: transformer-free first; local-attention window as an arm.
- dp: include, clamped to plus or minus 2 px.
- Patch window: fixed multi-scale span of at least 48 px from P2 to P4; P1
  deferred.
- Pass 2: sparse on retained points, padded to K_max; trained on matched points
  only.
- Aux mask loss: deferred together with the foreground map.

Open:
- Patch size adaptivity or a size-conditioned window.
- K_max value.
- D11 inside veto, D7 margins/negative points, local attention: all arms.
- Whether a foreground map helps pass-2 geometry later.

## 11. References

- DPA-P2PNet: Deformable Proposal-Aware P2PNet for Accurate Point-Based Cell
  Detection. AAAI 2024. Shui et al.
- PromptNucSeg: Unleashing the Power of Prompt-driven Nucleus Instance
  Segmentation. ECCV 2024. arXiv:2311.15939. Shui et al.
- P2PNet: Rethinking Counting and Localization in Crowds: A Purely Point-Based
  Framework. ICCV 2021. Song et al.
- CenterNet: Objects as Points. Zhou, Wang, Krahenbuhl. 2019. arXiv:1904.07850.
- FCOS: Fully Convolutional One-Stage Object Detection. Tian et al. 2019.
  arXiv:1904.01355.
- StarDist: Cell Detection with Star-convex Polygons. Schmidt et al. 2018.
  arXiv:1806.03535.
- `HANDOVER.md` and `docs/diag/` for the measured v2 baseline.
