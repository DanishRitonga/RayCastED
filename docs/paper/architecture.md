# NuLite-DETR Architecture

> Status: current as of 2026-12-01. Describes the model the reported 3-fold numbers are
> produced by: thin FastViT-T12 baseline (10.03M unique parameters) and its smaller
> FastViT-T8 variant (6.20M). Earlier revisions of this document described the
> train18–36 era; those ladder numbers used a superseded evaluation protocol and are
> not comparable to anything here.

## Positioning

RayCastED converts an instance-segmentation model that **requires post-processing**
(NuLite's 3 aux heads + watershed/instance assembly) into a **lighter end-to-end model**
by replacing the head with a **star-convex-polygon query head**. End-to-end means: *no
instance assembly at inference — the head's 1:1 output IS the segmentation* (NMS-free,
watershed-free, post-processing-free).

## Design principles

1. **Single query-based head (1:1 Hungarian matching).** Replaces the multi-scale FCN
   anchor heads (the source of same-scale duplicate predictions) with one DETR-style head
   whose matching is one-to-one — duplicates are structurally impossible.
2. **A frozen foreground prior instead of a backbone-FPN.** The stage a DETR normally
   fills with a generic backbone-FPN is filled by a modified NuLite U-Net, trained
   beforehand on its own as a foreground–background separation oracle, frozen for the
   first 50 detector epochs and then thawed except its prediction head.
3. **1:1 matching with an inner-mask cost.** The Hungarian cost includes a term that
   dominates whenever the predicted centroid falls outside the GT polygon, biasing
   matching toward well-centered predictions (LSP-DETR-inspired).
4. **Detection is a classification problem.** The bottleneck is bDQ — deciding that a
   nucleus exists at a query — not boundary quality. The regression terms therefore
   mirror the proven FCN losses (analytical-ray log-space L1, polar-IoU, centroid Huber),
   and two ownership margins act directly on the foreground/empty decision.

## Forward pass

```
Image (256x256, RGB)
  └─ FastViT encoder (timm, features_only, ImageNet-1k)      [4 stages, strides 4/8/16/32]
       └─ NuLite decoder (5 ConvTranspose2d stages) → {b5 (st16), b4 (st8), b3 (st4), b1 (st1)}
  ├─ b1 + decoder0(image) → NP head → foreground map (256x256)
  ├─ fusion adapters on b3/b4/b5 (DW-PW, native stride restored) ─┐
  ├─ foreground map (+1 projected level) ─────────────────────────┤
  └─ NuLite DETR decoder ─────────────────────────────────────────┘ → polygons (B, 400, 66)
                                                                    + class logits (B, 400, 6)
```

### Pipeline stages

| Stage | Module | Output |
|---|---|---|
| Encoder | FastViT `t12` (baseline) / `t8` (smaller variant) via timm `features_only=True` | 4 scales, strides 4/8/16/32 |
| Decoder | NuLite-parity upsample (bottleneck + decoder1–4) | `b5`(256,st16) `b4`(128,st8) `b3`(64,st4) `b1`(64,st1) |
| Map head | `NPHead`: Conv(128→32)→BN→ReLU→Conv(32→1) on `cat(b1, decoder0(x))` | foreground logits (B,1,256,256) |
| Fusion adapters | per level: DW 3×3 → BN → GELU → PW 1×1 → ConvTranspose(×2) | `b3/b4/b5` at native stride, projected to `hd` |
| DETR head | `NuLiteDETRDecoder` — 400 grid queries, 5 layers / 3 weight groups | polygons (B, 400, 66) + class logits (B, 400, 6), column 5 = empty |

### Encoder–decoder and the oracle

- **Encoder**: `timm.create_model('fastvit_{t12,t8}.apple_in1k', features_only=True)`
  (MobileOne + RepMixer + ReparamLargeKernelConv blocks). The smaller variant changes
  only the encoder; the decoder and unified head are identical.
- **Decoder**: 5 NuLite-parity stages (`bottleneck_upsampler`, `decoder{4,3,2,1}_upsampler`),
  each `_ConvBlock(Conv2d→BN→ReLU→Dropout)` + `ConvTranspose2d(×2)`, with concat skips in
  NuLite order `[z_enc, b_dec]`. The baseline uses the separable variant (3×3 DW → 1×1 PW).
- `decoder0` = `_ConvBlock(3, dims[0], 3)` at full resolution; `b1` = deep semantic context
  at stride 1 — the U-Net-style dual path the map head reads.
- **Two-stage training.** The whole trunk above is first trained alone, without any
  detector, as a foreground–background separation oracle on the training fold. The
  detector then loads it frozen: the oracle's map and skip features are inputs to the
  graph, not parameters to be learned from scratch. At epoch 50 the U-Net is thawed so
  the detector can adapt the features, while `np_head` stays frozen so the map keeps the
  semantics it was pretrained with. Each rotation uses the oracle trained on its own
  training fold; the binding is recorded in the checkpoint and re-checked at load time.
- **Fusion adapters** exist because the oracle's skip tensors are raw fusion
  concatenations taken *before* its upsampling stages: the adapter restores native stride
  and projects to the decoder's hidden width.

### Foreground map (dual-use)

Target during oracle training = InstanSeg-exact: per-instance Euclidean distance transform
normalised so each nucleus centre = 1 and the boundary = 0, then `(edt − 0.5) × 15` ∈
[−7.5, +7.5]; loss = raw L1 on the logits (no sigmoid).

In the detector the map is consumed two ways:

| Role | Mechanism | Config | Measured ΔbPQ (3-fold paired) |
|---|---|---|---|
| Geometry level | projected to a 4th deformable cross-attention level at stride 4 | `detr_seed_level: true` | **−0.0038 ± 0.0006** when removed |
| Content scalar | raw logit bilinearly sampled at each query, concatenated into the class head | `detr_seed_in_content: true` | +0.0009 ± 0.0020 when removed (null) |

Two further roles exist in the code but are **not** part of the shipped recipe: the map as
a concatenated feature channel (`detr_seed_feature: false`) and the direct seed-map L1 loss
during detector training (`lambda_seg` is zeroed in the two-stream path; forcing it on with
`detr_seed_map_loss: true` measured −0.0030 ± 0.0003).

The map is therefore a **geometric prior, not a foreground gate**: it improves polygon
shape fidelity and how readily the head commits, and it does not measurably change which
queries are kept.

### DETR head (NuLiteDETRDecoder)

- **Query init (LSP-DETR grid, no learned selection).** `n_side = round(1/grid_size)` →
  20×20 = 400 query cells covering the whole image, one cell ≈ 3.5 µm at 256 px / 0.25 mpp.
  The construction follows LSP-DETR's minimum-nucleus-size argument: every nucleus of at
  least minimum extent contains a query anchor inside it. Each query = grid centroid `p0`
  + content bilinearly sampled from the projected P2 map at `p0` + base radius.
- **Decoder**: 5 deformable transformer layers sharing 3 distinct weight groups
  (`detr_shared_layer_groups: 3`, so layers 3 and 4 reuse layers 0 and 1), `hd = 192`,
  `d_ffn = 512`. Each layer: `self-attn → deformable cross-attn over {b3, b4, b5, map
  level} → FFN`. SAP-DETR-style confinement keeps each query's centroid within its own
  grid cell (drift ≤ half cell).
- **Recasting**: after layer 3 a `SegmentationQueryRecast` module corrects query
  *content*, not geometry: it samples features in a 3×3 stencil within ±4 px of the
  predicted centroid, averages them weighted by the (detached) foreground map, and adds a
  gated projection of that descriptor to the query embedding. The gate is driven by the
  query itself, its background probability and the local map evidence, so routing evidence
  cannot improve its own loss by manipulating the logits. The projection is
  zero-initialised, so the module starts as an exact identity and layers 4–5 refine from
  whatever correction it learns.
- **Per-layer heads**: polygon MLP (66-dim) + class head (`nc + 1`, explicit empty
  column). Only the final layer is used at inference; intermediates are supervised
  through per-layer matching.
- **Inference**: one forward pass → polygons `(B, 400, 66)` plus raw class logits
  `(B, 400, 6)`. A query is kept only when a real class
  argmax exceeds the empty column; `conf = 1 − P(empty)` is a ranking score, never a
  threshold. No NMS, no anchor decode, no deduplication.

### Loss & matching

- **Matching**: Hungarian (`scipy.linear_sum_assignment`) **per image**, class-aware,
  in LSP-DETR's cost form (shipped via `detr_matcher_lsp`; the `detr_cost_inside = 10`
  knob belongs to the unused legacy matcher branch): cost = `focal(class)` + `|Δcentroid|₁`
  + `mean |log r̂ − log r|` with the radial target measured from the **predicted** centroid,
  plus `9999·1[centroid ∉ GT polygon]` — a hard veto, the device that took early bPQ from
  0.30 to 0.67. There is no IoU term in the cost; `−log pIoU` is a loss term on matched
  pairs, not a matching cost. The empty column does not participate in matching — it is
  learned purely through the classification loss and the margins below.
- **Per-layer matching**: the matcher is re-run per decoder layer (DINO/LSP-DETR scheme) so
  every layer's aux loss uses its own assignment (`detr_per_layer_match`).
- **Classification**: focal loss with an explicit empty column; unmatched queries are
  pushed to empty (`detr_no_object_weight = 2.0`).
- **Regression (matched pairs only)**:
  - `loss_xy` = Huber(centroid, δ = 0.05) × 500
  - `loss_l1` = log-space L1 vs **analytical GT rays** computed from the (detached)
    predicted centroid × 14
  - `loss_piou` = `−log(pIoU.clamp(1e-4))` vs static GT rays × 3.0
  - `loss_smooth` = curvature smoothness (0.0 in config)
- **Ownership margins** (final layer only, both weight 0.5): a matched query is penalised
  for keeping a higher empty-column logit than its true class —
  `seg_fg_margin`, gated on the oracle's map at the predicted centroid, and
  `viable_owner_fg`, applied to every matched query with detached `pIoU ≥ 0.5`.

## Why NMS-free works

Duplicate detections are impossible by construction: 400 grid queries compete via 1:1
Hungarian matching; the empty-column focal loss plus the ownership margins suppress
unassigned queries; the inner-mask cost forces the matched query to be the well-centred
one; per-layer matching with shared weights sharpens winner selection. Measured: ~1.2×
predictions vs GT (FCN-era RayCastED was 2.3×; early DETR attempts were 6×).

## Evidence

Held-out `last.pt`, `eval_lsp.py`, raw `nc+1` argmax, no NMS, mean ± sd over three
rotations (sd is fold variance, not seed noise):

| variant | params | GFLOPs | bPQ | mPQ | macro bPQ | macro mPQ |
|---|---:|---:|---|---|---|---|
| `fastvit_t8` | 6.20M | 16.69 | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 |
| `fastvit_t12` (**baseline**) | 10.03M | 24.97 | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 |
| `fastvit_s12` | 11.95M | 26.58 | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 |
| `fastvit_sa12` | 14.06M | 27.15 | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 |

Reference: LSP-DETR bPQ 0.675 / mPQ 0.482, LKCell 0.684 / 0.503. The gap is ≈ 0.039 bPQ.
The four backbones span 0.0033 bPQ while a change of test fold moves a fixed backbone by
up to 0.010, so **no backbone ranking is claimed**; the T8 variant is reported for the
parameter-efficiency argument.

Mechanism ablations (t12, one mechanism removed per arm, paired against each rotation's
own control):

| arm | mean ΔbPQ | reading |
|---|---:|---|
| ownership margins off | **−0.0085 ± 0.0006** | strongest measured mechanism; prevents good polygons dying in the empty column |
| map off the cross-attention levels | −0.0038 ± 0.0006 | the prior buys geometry |
| direct map supervision on | −0.0030 ± 0.0003 | fewer, more conservative predictions |
| map off the class head | +0.0009 ± 0.0020 | null |

Closed axes: decoder geometry (18 configs, spread 0.0032 bPQ, ranking does not transfer
across widths), matcher cost (soft inside gate, additive/conditional empty-column cost),
background and tissue appearance variants, CDN shortcut, RoPE, sliding-tile attention,
proposal re-weighting, and `detr_no_object_weight` 1.0. The dominant remaining failure is
unchanged: many nuclei already have a good raw polygon but their query stays empty.

Full tables and cohorts: `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`.
Failure analysis: `docs/runs/nulite-detr/diagnostics-and-closed-ablations.md`.

## Diagram

```mermaid
flowchart LR
    classDef inp fill:#1F4E79,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef enc fill:#2E75B6,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef dec fill:#3F7C46,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef seed fill:#7A5A00,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef det fill:#9E3B00,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef head fill:#B25D0E,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef out fill:#5B2D86,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold
    classDef loss fill:#595959,stroke:#fff,stroke-width:2px,color:#fff,font-weight:bold

    IMG["Image 256x256 RGB"]
    subgraph ENC["Encoder — FastViT (ImageNet-1k, frozen then thawed)"]
        S1["S1 stride 4"] --> S2["S2 stride 8"] --> S3["S3 stride 16"] --> S4["S4 stride 32"]
    end
    subgraph DEC["Decoder — NuLite-parity upsample"]
        BN["bottleneck"] --> B5["b5 st16"]
        B5 --> D4["decoder4"] --> B4["b4 st8"]
        B4 --> D3["decoder3"] --> B3["b3 st4"]
        B3 --> D2["decoder2"] --> B1["b1 st1"]
    end
    subgraph SEG["Foreground prior"]
        DEC0["decoder0 3→dims0"] --> CAT["cat"]
        B1 --> CAT
        CAT --> NP["NP head (frozen after epoch 50)"]
        NP --> SEED["foreground map 256x256"]
    end
    subgraph DET["Detection — NuLite DETR decoder"]
        FUSE["fusion adapters DW→PW (native stride)"] --> P["1x1 input_proj"]
        GRID["fixed 20x20 grid p0"] --> Q["400 queries"]
        Q --> L1["layer 1"] --> L2["layer 2"] --> L3["layer 3 (weights of L1)"] --> L4["layer 4 (weights of L2)"] --> L5["layer 5"]
        L5 --> R5["polygon head 66-dim"]
        L5 --> C5["class head 5 + empty"]
    end
    OUT["polygons (B, 400, 66) + logits (B, 400, 6) — no NMS"]

    IMG --> S1
    S4 --> BN
    S3 --> D4
    S2 --> D3
    S1 --> D2
    IMG --> DEC0
    B3 --> FUSE
    B4 --> FUSE
    B5 --> FUSE
    SEED --> LVL["seed level st4"]
    LVL --> Q
    SEED --> Q
    FUSE --> Q
    R5 --> OUT
    C5 --> OUT

    LOSS(["losses: focal + Huber + ray L1 + polar-IoU + 2 ownership margins"]):::loss
    L1 -.-> LOSS
    L2 -.-> LOSS
    L3 -.-> LOSS
    L4 -.-> LOSS
    R5 -.-> LOSS
    C5 -.-> LOSS

    class IMG inp
    class S1,S2,S3,S4 enc
    class BN,D4,D3,D2,B5,B4,B3,B1,DEC0 dec
    class CAT,NP,SEED seed
    class FUSE,P,GRID,LVL,Q,L1,L2,L3,L4,L5 det
    class R5,C5 head
    class OUT out
```

*At inference only the final layer's polygon and class heads are produced. The map is
computed on every forward because the detector consumes it; no seed loss is applied. Layers
3 and 4 share parameters with layers 1 and 2 (`detr_shared_layer_groups: 3`).*
