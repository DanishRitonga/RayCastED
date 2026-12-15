# NuLite-DETR Architecture

> Status: current as of 2026-12-01. This document describes the model that produces the reported 3-fold numbers: the thin FastViT-T12 baseline (10.03M unique parameters) and its smaller FastViT-T8 variant (6.20M). Earlier revisions described the train18–36 era. Those ladder numbers used a superseded evaluation protocol and are not comparable to anything here.

## Positioning

NuLite requires post-processing: three auxiliary heads and a watershed or instance-assembly stage. RayCastED replaces that head with a star-convex-polygon query head. The result is a lighter end-to-end model. End-to-end means that the head's one-to-one output **is** the segmentation. The model needs no instance assembly, NMS, watershed, or post-processing at inference.

## Design principles

1. **Single query-based head with one-to-one Hungarian matching.** One DETR-style head replaces the multi-scale FCN anchor heads that produced same-scale duplicate predictions. Matching is one-to-one, so duplicates are structurally impossible.
2. **A frozen foreground prior instead of a backbone-FPN.** A modified NuLite U-Net fills the stage that a DETR normally fills with a generic backbone-FPN. The U-Net is trained beforehand as a foreground–background separation oracle. It is frozen for the first 50 detector epochs and then thawed, except for its prediction head.
3. **One-to-one matching with an inner-mask cost.** The Hungarian cost has a term that dominates when the predicted centroid falls outside the GT polygon. Matching is therefore biased toward well-centred predictions, as in LSP-DETR.
4. **Detection is a classification problem.** The bottleneck is bDQ, which is the decision that a nucleus exists at a query. The bottleneck is not boundary quality. The regression terms therefore mirror the proven FCN losses: analytical-ray log-space L1, polar IoU, and centroid Huber. Two ownership margins act directly on the foreground/empty decision.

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
| Encoder | FastViT `t12` (baseline) or `t8` (smaller variant) through timm `features_only=True` | 4 scales, strides 4/8/16/32 |
| Decoder | NuLite-parity upsample (bottleneck and decoder1–4) | `b5`(256,st16) `b4`(128,st8) `b3`(64,st4) `b1`(64,st1) |
| Map head | `NPHead`: Conv(128→32)→BN→ReLU→Conv(32→1) on `cat(b1, decoder0(x))` | foreground logits (B,1,256,256) |
| Fusion adapters | for each level: DW 3×3 → BN → GELU → PW 1×1 → ConvTranspose(×2) | `b3/b4/b5` at native stride, projected to `hd` |
| DETR head | `NuLiteDETRDecoder`: 400 grid queries, 5 layers, 3 weight groups | polygons (B, 400, 66) and class logits (B, 400, 6). Column 5 is the empty column. |

### Encoder–decoder and the oracle

- **Encoder**: `timm.create_model('fastvit_{t12,t8}.apple_in1k', features_only=True)`. The blocks are MobileOne, RepMixer, and ReparamLargeKernelConv. The smaller variant changes only the encoder. The decoder and unified head are identical.
- **Decoder**: five NuLite-parity stages (`bottleneck_upsampler`, `decoder{4,3,2,1}_upsampler`). Each stage is `_ConvBlock(Conv2d→BN→ReLU→Dropout)` followed by `ConvTranspose2d(×2)`. The concatenation skips follow NuLite order `[z_enc, b_dec]`. The baseline uses the separable variant (3×3 DW → 1×1 PW).
- `decoder0` is `_ConvBlock(3, dims[0], 3)` at full resolution. `b1` is deep semantic context at stride 1. The map head reads this U-Net-style dual path.
- **Two-stage training.** The whole trunk is first trained alone, without a detector, as a foreground–background separation oracle on the training fold. The detector then loads the trunk frozen. The oracle's map and skip features are inputs to the graph, not parameters learned from scratch. At epoch 50 the U-Net is thawed so that the detector can adapt the features. `np_head` stays frozen so that the map keeps the semantics from pretraining. Each rotation uses the oracle trained on its own training fold. The checkpoint records the binding, and the loader re-checks it.
- **Fusion adapters** are necessary because the oracle's skip tensors are raw fusion concatenations taken before its upsampling stages. The adapter restores the native stride and projects the tensor to the decoder hidden width.

### Foreground map (dual use)

During oracle training, the target is InstanSeg-exact. The trainer computes a per-instance Euclidean distance transform and normalizes it so that each nucleus centre is 1 and the boundary is 0. The trainer then maps the result to `(edt − 0.5) × 15`, which is in [−7.5, +7.5]. The loss is a raw L1 loss on the logits, with no sigmoid.

The detector uses the map in two ways:

| Role | Mechanism | Config | Measured ΔbPQ (3-fold paired) |
|---|---|---|---|
| Geometry level | projected to a 4th deformable cross-attention level at stride 4 | `detr_seed_level: true` | **−0.0038 ± 0.0006** when removed |
| Content scalar | raw logit sampled bilinearly at each query and concatenated into the class head | `detr_seed_in_content: true` | +0.0009 ± 0.0020 when removed (null) |

The code contains two further roles, but they are **not** part of the shipped recipe. The first is the map as a concatenated feature channel (`detr_seed_feature: false`). The second is direct seed-map L1 loss during detector training. `lambda_seg` is zeroed in the two-stream path. Forcing the loss on with `detr_seed_map_loss: true` measured −0.0030 ± 0.0003.

The map is therefore a **geometric prior, not a foreground gate**. It improves polygon shape fidelity and how readily the head commits. It does not measurably change which queries are kept.

### DETR head (NuLiteDETRDecoder)

- **Query init (LSP-DETR grid, no learned selection).** `n_side = round(1/grid_size)` gives 20×20 = 400 query cells that cover the whole image. One cell is 12.8 px, or 3.2 µm at 256 px and 0.25 mpp. The construction follows LSP-DETR's minimum-nucleus-size argument: every nucleus with at least the minimum extent contains a query anchor. The configured minimum nucleus diameter is 3.5 µm. Each query consists of the grid centroid `p0`, content sampled bilinearly from the projected P2 map at `p0`, and a base radius.
- **Decoder**: five deformable transformer layers share three distinct weight groups (`detr_shared_layer_groups: 3`, so layers 3 and 4 reuse layers 0 and 1). `hd = 192` and `d_ffn = 512`. Each layer applies self-attention, deformable cross-attention over {b3, b4, b5, map level}, and an FFN. SAP-DETR-style confinement keeps each query's centroid within its own grid cell (drift ≤ half a cell).
- **Recasting**: after layer 3, a `SegmentationQueryRecast` module corrects query *content*, not geometry. It samples features in a 3×3 stencil within ±4 px of the predicted centroid. It averages the features with weights from the detached foreground map and adds a gated projection of that descriptor to the query embedding. The gate uses the query, its background probability, and the local map evidence. Routing evidence therefore cannot improve its own loss by manipulating the logits. The projection is zero-initialised, so the module starts as an exact identity. Layers 4–5 refine from the correction that the module learns.
- **Per-layer heads**: a polygon MLP (66 dimensions) and a class head (`nc + 1`, with an explicit empty column). Only the final layer is used at inference. The intermediate layers are supervised through per-layer matching.
- **Inference**: one forward pass gives polygons `(B, 400, 66)` and raw class logits `(B, 400, 6)`. A query is kept only when a real-class argmax exceeds the empty column. `conf = 1 − P(empty)` is a ranking score, never a threshold. There is no NMS, anchor decode, or deduplication.

### Loss and matching

- **Matching**: Hungarian matching (`scipy.linear_sum_assignment`) is **per image** and class-aware. It uses the LSP-DETR cost form, shipped through `detr_matcher_lsp`. The `detr_cost_inside = 10` key belongs to the unused legacy matcher branch. The cost is `focal(class)` plus `|Δcentroid|₁` plus `mean |log r̂ − log r|` with the radial target measured from the **predicted** centroid, plus `9999·1[centroid ∉ GT polygon]`. The last term is a hard veto. This veto took early bPQ from 0.30 to 0.67. The cost has no IoU term. `−log pIoU` is a loss term on matched pairs, not a matching cost. The empty column does not participate in matching. The model learns it only through the classification loss and the margins below.
- **Per-layer matching**: the matcher runs again for each decoder layer, as in DINO and LSP-DETR. Each layer's auxiliary loss therefore uses its own assignment (`detr_per_layer_match`).
- **Classification**: focal loss with an explicit empty column. Unmatched queries are pushed to the empty column (`detr_no_object_weight = 2.0`).
- **Regression (matched pairs only)**:
  - `loss_xy` = Huber(centroid, δ = 0.05) × 500
  - `loss_l1` = log-space L1 against **analytical GT rays** computed from the detached predicted centroid, × 14
  - `loss_piou` = `−log(pIoU.clamp(1e-4))` against static GT rays, × 3.0
  - `loss_smooth` = curvature smoothness (0.0 in the config)
- **Ownership margins** (final layer only, both weights 0.5): a matched query is penalised when it keeps a higher empty-column logit than its true class. `seg_fg_margin` is gated on the oracle map at the predicted centroid. `viable_owner_fg` applies to every matched query with detached `pIoU ≥ 0.5`.

## Why NMS-free works

Duplicate detections are impossible by construction. The 400 grid queries compete through one-to-one Hungarian matching. The empty-column focal loss and the ownership margins suppress unassigned queries. The inner-mask cost forces the matched query to be the well-centred one. Per-layer matching with shared weights sharpens winner selection. The measured ratio is approximately 1.2 predictions per GT. The FCN-era RayCastED ratio was 2.3, and early DETR attempts reached 6.

## Evidence

Held-out `last.pt`, `eval_lsp.py`, raw `nc+1` argmax, no NMS. Values are mean ± sd over three rotations. The sd is fold variance, not seed noise.

| variant | params | GFLOPs | bPQ | mPQ | macro bPQ | macro mPQ |
|---|---:|---:|---|---|---|---|
| `fastvit_t8` | 6.20M | 16.69 | 0.6340 ± 0.0036 | 0.4564 ± 0.0050 | 0.6495 ± 0.0063 | 0.4606 ± 0.0101 |
| `fastvit_t12` (**baseline**) | 10.03M | 24.97 | 0.6362 ± 0.0047 | 0.4590 ± 0.0077 | 0.6526 ± 0.0061 | 0.4616 ± 0.0120 |
| `fastvit_s12` | 11.95M | 26.58 | 0.6371 ± 0.0054 | 0.4575 ± 0.0057 | 0.6522 ± 0.0073 | 0.4594 ± 0.0122 |
| `fastvit_sa12` | 14.06M | 27.12 | 0.6373 ± 0.0028 | 0.4591 ± 0.0054 | 0.6517 ± 0.0042 | 0.4609 ± 0.0065 |

The GFLOPs values are a lower bound from `torch.utils.flop_counter` at batch 1 and 256×256. They cover convolution and matrix multiplication only and exclude deformable-attention grid sampling.

Reference: LSP-DETR bPQ 0.675 and mPQ 0.482. LKCell bPQ 0.684 and mPQ 0.503. The gap is approximately 0.039 bPQ. The four backbones span 0.0033 bPQ, while a change of test fold moves a fixed backbone by up to 0.010. **No backbone ranking is claimed.** The T8 variant is reported for the parameter-efficiency argument.

Mechanism ablations (T12, one mechanism removed per arm, paired against each rotation's own control):

| arm | mean ΔbPQ | reading |
|---|---:|---|
| ownership margins off | **−0.0085 ± 0.0006** | strongest measured mechanism. It prevents good polygons from dying in the empty column. |
| map off the cross-attention levels | −0.0038 ± 0.0006 | the prior improves geometry. |
| direct map supervision on | −0.0030 ± 0.0003 | fewer and more conservative predictions. |
| map off the class head | +0.0009 ± 0.0020 | null result. |

These axes are closed: decoder geometry, matcher cost, background and tissue appearance variants, the CDN shortcut, RoPE, sliding-tile attention, proposal re-weighting, and `detr_no_object_weight` 1.0. Decoder geometry used 18 configurations with a spread of 0.0032 bPQ, and its ranking does not transfer across widths. Matcher cost covered the soft inside gate and additive or conditional empty-column cost. The dominant remaining failure is unchanged: many nuclei already have a good raw polygon, but their query stays empty.

Full tables and cohorts are in `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`. Failure analysis is in `docs/runs/nulite-detr/diagnostics-and-closed-ablations.md`.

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

*At inference, the model produces only the final layer's polygon and class heads. The map is computed on every forward pass because the detector uses it. The model applies no seed loss. Layers 3 and 4 share parameters with layers 1 and 2 (`detr_shared_layer_groups: 3`).*
