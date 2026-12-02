# RayCastED — manuscript draft (final-for-review)

> Status: finalized draft for review, 2026-12-02. Companion to
> `manuscript-plan.md`. Every number traces to
> `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`,
> `output/cv3fold/per_class.json`, or `docs/runs/nulite-detr/backbone-variants-compute.md`.
> Every citation verified against arXiv / Crossref / PMLR on 2026-12-02
> (identifiers listed in the References section). Figures F1a/F1b are being
> redrawn by the author; F2–F5 are produced.

**Title.** RayCastED: A RayCast End-to-End Query Model for Lightweight,
NMS-Free Nuclei Instance Segmentation in Histopathology Images
*(thesis-paper title style: "RayCastED: ..." + descriptive phrase)*

**Authors.** Danish D. Ritonga; *[TODO: advisor/author list]*

**Keywords.** nuclei instance segmentation, histopathology, star-convex
polygons, one-to-one assignment, edge deployment, panoptic quality

---

## Abstract

Nuclei instance segmentation models that are lightweight enough for edge
deployment almost universally depend on post-hoc instance assembly — NMS,
watershed, or embedding clustering — which adds a second, compounding cost
on top of the network itself: cleanup that grows super-linearly with
instance count, runs on the CPU at the edge, and depends on hand-tuned
thresholds. We present RayCastED, a single-stage detector that makes the
detection, ownership, and segmentation decisions directly in one forward
pass: a frozen foreground prior supplies features and a boundary map to a
one-to-one query decoder that predicts star-convex polygons (a centroid plus
64 radial distances) with an explicit no-object column, so a query is kept
only when a real class beats the empty logit — no confidence threshold, no
NMS, no clustering, no deduplication. On PanNuke under LSP-DETR's 3-fold
cross-validation protocol, RayCastED reaches 0.6362 ± 0.0047 binary PQ at
10.0M parameters (0.6340 at 6.2M), against LSP-DETR's 0.675 at 45M — 0.039
bPQ below the only other post-processing-free method at 22% of its
parameters, and within 0.020 of the closest post-processing-dependent model
(HoVer-NeXt, 36.1M) at 28% of its parameters. Paired 3-fold ablations
isolate what makes this regime work: removing the ownership margin pair
costs 0.0085 bPQ by letting already-well-formed polygons die in the
no-object column, while the frozen prior acts geometrically (−0.0038 as a
cross-attention level) and direct supervision of the map is negative. The
residual gap localizes to the one-to-one decision rule, not representation:
segmentation quality (bSQ) is flat across all 12 runs. On a Jetson Orin
Nano, the exported ONNX graph runs at 21.8–24.7 ms/image (TensorRT FP16)
with nothing to post-process.

---

## 1 Introduction

**The lightweight problem.** Nuclei segmentation is the entry point of
computational pathology — tumor grading, cellular composition, TIL scoring
(Basu et al., 2024) — and it is increasingly expected to run where the
slides are: on machines co-located with the scanner, not on GPU clusters.
Privacy rules restrict moving patient data to the cloud (Saldanha et al.,
2022), and centralized GPU infrastructure is prohibitive for all but the
largest centers (Verghese et al., 2023). The natural deployment target is
an embedded accelerator such as the Jetson Orin Nano, whose memory and
power budget cap models at a small fraction of what the state of the art
consumes: LKCell needs 163.8M parameters (Cui et al., 2024), CellViT-SAM-H
699.7M (Hörst et al., 2024), and even the leanest transformer detector,
LSP-DETR, needs 45M (Pekár et al., 2026). The lightweight regime — models
under ~35M parameters that these devices can actually host — is where the
field's accuracy/size frontier is thinnest, and it is where most clinical
installations will have to operate.

**Probing what lightweight models do instead.** How do the existing
lightweight models resolve individual nuclei, then? The answer is: not in
the network. The network itself sets the primary compute bill — parameters
and FLOPs, which is what Table 1's efficiency columns measure — but the
lightweight models add a *second*, qualitatively different cost on top of
it. Two patterns dominate. *Multi-stage pipelines* split the task — a
segmentation or oracle network produces a probability or distance field,
and a second, hand-built stage converts it into instances; NuLite, the
current lightweight reference at 12.05M parameters, runs three segmentation
heads followed by thresholding, watershed, and morphological cleanup
(Tommasino et al., 2026). *Post-hoc assembly* keeps a single network but
resolves instances after it: StarDist deduplicates per-pixel polygons with
NMS (Schmidt et al., 2018), CPP-Net refines contours then separates them
(Chen et al., 2023), the HoVer-Net family watersheds horizontal/vertical
maps (Graham et al., 2019; Baumann et al., 2024). The assembly stage
compounds the network's cost: it grows super-linearly with instance count
(the network's cost is fixed per tile, the cleanup's is not), its
thresholds are hand-tuned per dataset, and it is where duplicate, split,
and merge artifacts originate. On an edge device it also runs on the CPU
the network just vacated — the published whole-slide timings range from
1.42 s/mm² (StarDist) to 21.2 s/mm² (CPP-Net) (Pekár et al., 2026), a 15×
spread across models of nearly identical network cost (30–35 GFLOPs) that
is attributable to the assembly chain. Every sub-45M model on the PanNuke
frontier pays this tax; the only post-processing-free method is 45M.

**RayCastED: lightweight and fully end-to-end.** This paper presents
RayCastED as an alternative: a lightweight model whose detection,
ownership, and segmentation decisions are all made inside a single forward
pass, with no multi-stage hand-off and no post-hoc assembly of any kind —
no confidence threshold, no NMS, no clustering, no deduplication. The
model couples three ideas. A *frozen foreground prior* — a U-Net trained
beforehand, per rotation, as a foreground–background oracle — supplies
multi-scale features and a boundary map; its assembly pathway is deleted.
A *one-to-one query decoder* with 400 fixed grid queries makes duplicates
structurally impossible (Pekár et al., 2026). And an *explicit empty
column with ownership margins* makes "nothing here" a learned decision
rather than a threshold: two margin terms penalise matched queries that
keep a higher empty logit than their true class, which we show is the
single load-bearing mechanism of the design.

Contributions:
1. **A lightweight, fully end-to-end alternative** at the frontier —
   10.03M params / 24.97 GFLOPs → 0.6362 ± 0.0047 bPQ; 6.20M variant →
   0.6340 (PanNuke 3-fold CV, LSP-DETR's protocol, final checkpoints);
   0.039 bPQ below the only other post-processing-free method at 22% of
   its parameters, within 0.020 of the closest assembly-dependent model at
   28%.
2. **Edge measurement** — 21.8–24.7 ms/image (TensorRT FP16, batch 8,
   Jetson Orin Nano 8GB); the ONNX graph contains only raw decoder
   outputs, so the no-assembly claim holds in deployment, not just in
   training.
3. **Mechanism isolation** — paired 3-fold ablations with cohort-level
   reading: the ownership margin pair is the load-bearing mechanism
   (−0.0085 ± 0.0006 without it); the frozen prior acts through geometry
   (−0.0038 as a fourth cross-attention level), not through the decision
   (+0.0009 ± 0.0020 when removed from the score head — null); directly
   supervising the map is a clean negative (−0.0030 ± 0.0003).
4. **Residual-gap diagnosis** — polygon quality is saturated (bSQ flat
   0.8014–0.8089 across 12 runs); the gap to LSP-DETR lives in the
   foreground decision, quantified per class (§6, §8).

## 2 Related work

**Lightweight models and their post-processing dependency.** StarDist
predicts radial distances per pixel and deduplicates with NMS (Schmidt et
al., 2018); HoVer-Net (Graham et al., 2019) and HoVer-NeXt (Baumann et
al., 2024) predict horizontal/vertical maps and separate instances by
watershed; CPP-Net refines contour sampling (Chen et al., 2023); NuLite
compresses the HoVer-Net recipe to 12.05M parameters with FastViT
(Tommasino et al., 2026) — and keeps the threshold + watershed +
morphological post-processing. The pattern is consistent: small models
lean *hardest* on post-hoc cleanup. We remove the safety net entirely,
which is only possible because ownership is structural.

**DETR-based nuclei segmentation.** DETR introduced parallel set
prediction with a no-object class (Carion et al., 2020); Deformable DETR
and DINO made it trainable at scale (Zhu et al., 2021; Zhang et al.,
2023). LSP-DETR (Pekár et al., 2026) is the direct predecessor of our
head: grid queries, an inner-mask matching veto, per-layer matching, an
explicit empty column, and star-convex objects. We keep its query
construction and matcher form, replace its backbone-FPN with a *frozen
foreground prior*, add ownership margins, and study what that prior is
actually for.

**One-to-one assignment as the ownership mechanism.** In one-stage
detection, one-to-one assignment removes the need for NMS; SAP-DETR
(Liu et al., 2023) popularised dense query grids with local refinement,
which LSP-DETR and this work both build on. We extend this to instance
segmentation, where the decision is not only "which query owns this
nucleus" but "does anything exist here" — the margin pair (§3) acts
directly on the latter.

## 3 Method

We describe the full architecture in Fig. 1a and one decoder layer in
detail in Fig. 1b.

### 3.1 Object representation

Each nucleus is a star-convex polygon: a centroid and 64 radial distances
sampled at uniform angles (Schmidt et al., 2018; Xie et al., 2020). The
detector emits two tensors: polygons `(B, 400, 66)` (`cx, cy, d0…d63`) and
class logits `(B, 400, 6)` (five nucleus classes + an explicit empty
column, independent sigmoid heads). Per-instance quality is measurable
without rasterization, and the output size is fixed regardless of nucleus
count.

### 3.2 Frozen foreground prior

A modified NuLite U-Net (Tommasino et al., 2026) is first trained alone,
per rotation, as a foreground–background separation oracle on the training
fold; its instance-assembly pathway is deleted. The detector then consumes
its outputs two ways: depthwise–pointwise fusion adapters tap the raw
encoder–decoder fusion concats *before* upsampling (restoring native
strides → `b3/b4/b5` at hidden width), and the foreground map serves as a
fourth deformable cross-attention level plus a scalar in the
classification head. The oracle is frozen for the first 50 epochs, then
thawed except its prediction head, so the map keeps its pretrained
semantics. Each rotation uses the oracle trained on its own train fold —
the binding is recorded in the checkpoint and re-checked at load time.

### 3.3 Query decoder

400 queries sit on a fixed 20×20 grid (LSP-DETR's minimum-nucleus-size
construction: every nucleus above minimum extent contains an anchor;
Pekár et al., 2026). Five deformable transformer layers share three
distinct weight groups (hidden 192, FFN 512), cross-attending to
`b3/b4/b5` plus the foreground-map level. After layer 3, a recast module
corrects each query's content embedding from features sampled in a ±4 px
stencil around its predicted centroid; the projection is zero-initialised
so the module starts as an identity. Cell confinement keeps each centroid
inside its grid cell.

### 3.4 Loss and matching

Matching is Hungarian, per image, class-aware, in LSP-DETR's cost form:
`focal class + centroid L1 + log-space radial (measured from the *predicted*
centroid) + 9999·1[centroid ∉ GT]` — a hard veto that dominates
misassignment. The empty column does not participate in matching; there is
no IoU term in the cost. The loss combines focal over `nc+1` (empty weight
2.0; Lin et al., 2017), Huber centroid (δ=0.05, weight 500), log-space ray
L1 against analytical rays recomputed from the detached predicted centroid
(weight 14), `−log pIoU` (weight 3.0; Xie et al., 2020), per-layer matching
(DINO/LSP look-forward-twice), and the **ownership margin pair** (both
weight 0.5, final layer): a matched query with local foreground evidence,
or with detached polygon IoU ≥ 0.5, is penalised for keeping a higher empty
logit than its true class.

### 3.5 Inference

One forward pass; keep a query iff a real-class argmax beats the empty
column. `1 − P(∅)` is a ranking score only. No threshold, no NMS, no
clustering, no deduplication.

## 4 Evaluation protocol

PanNuke (Gamper et al., 2019; dataset extension Gamper et al., 2020):
7,901 tiles, 19 tissues, 5 classes; folds 2,656/2,523/2,722. Three
rotations (each fold held out once), each with its own oracle. Metrics
follow LSP-DETR (Pekár et al., 2026): per-image bPQ/mPQ (Hungarian,
IoU > 0.5), per-tissue macro over 19 tissues as the headline, centroid F1
(r = 12, global). Overlap ownership: overlapping pixels assigned to the
mask with the greatest Euclidean interior distance — evaluator-side,
matching LSP-DETR's test-time treatment. We report final checkpoints
(`last.pt`): a paired `best.pt` sweep over the 12 runs lost 0.0014 bPQ
(better in 2/12) — checkpoint selection on a plateau is noise.

## 5 Results

**T1 (anchor comparison) + F2 (frontier).** `[table T1 from plan; figure
fig_efficiency_frontier]` Our t12 sits 0.039 bPQ below LSP-DETR at 22% of
its parameters; the closest post-processing-dependent model (HoVer-NeXt,
0.656) is 0.020 above at 28% of our parameters; NuLite-T, at near-equal
parameters (12.05M vs 10.03M, same FastViT encoder family), reaches 0.670
*with* watershed — the concrete price of deleting the post-processing
stage († its protocol averages three training sessions and is not the
held-out 3-fold CV; quoted for context only).

**T1b (compute cost).** `[table — layout follows LSP-DETR Table 8]` The
two cost axes from §1 made concrete — the network (params, FLOPs) and the
assembly stage (post-processing and its complexity):

| method | params | GFLOPs | pipeline complexity | post-processing |
|---|---:|---:|---|---|
| LKCell | 163.8M | 48 | O(n log n + kn) | watershed |
| CellViT | 699.7M | 214 | O(n²) | watershed |
| CPP-Net | 34.7M | 30 | O(n + k²) | contour assembly |
| StarDist | 32.3M | 35 | O(n + k²) | NMS + watershed |
| HoVer-NeXt | 36.1M | 24 | O(n log n + kn)† | watershed |
| LSP-DETR | 45.0M | 26 | O(n) | none |
| NuLite-T | 12.05M | 19.8 | O(n log n + kn)‡ | threshold + watershed + morphology |
| **RayCastED t8** | **6.20M** | **16.69** | **O(n)** | **none** |
| **RayCastED t12** | **10.03M** | **24.97** | **O(n)** | **none** |
| **RayCastED s12** | **11.95M** | **26.58** | **O(n)** | **none** |
| **RayCastED sa12** | **14.06M** | **27.15** | **O(n)** | **none** |

† HoVer-NeXt's reported runtime excludes its post-processing (per
LSP-DETR). ‡ Not stated by NuLite; classified with the watershed family it
uses. Our GFLOPs include the frozen oracle forward (7.68–14.99 GFLOPs
depending on variant), which is part of the detector graph; complexity is
O(n) — a fixed 400-query head over a linear encoder–decoder pair.
The network column separates the size axis, the post-processing column the
assembly axis; RayCastED is the only method that is minimal on both.

**T3 (backbone sweep).** `[table from plan]` The four FastViT variants span
0.0033 bPQ while one fold moves a fixed backbone by 0.010; rotations
dominate (r2 0.6398 > r1 0.6368 > r3 0.6319); fold2 is hardest. No backbone
ranking is claimed — the finding is insensitivity, which is what licenses
running all mechanism arms at t12 only.

**T2 (mechanism ablations) + F4.** `[table from plan; figure fig_paired_deltas]`
- **Margins off: −0.0085 ± 0.0006 bPQ.** Negative in all three rotations
  (spread 0.0011, ≈14× the paired sd). Shapes improve without it (bSQ
  +0.0023) while detection collapses (bDQ −0.0147, R −0.046, P +0.050).
  Cohorts: −447 matched, +482 well-formed-but-suppressed, −482 unmatched.
  The margins do not add recall; they stop the one-to-one head from letting
  already-good polygons die in the empty column. The two margin terms are
  individually dispensable (each inside ±0.002) but jointly super-additive
  (≈5× their sum) — one requirement, implemented twice.
- **Map off the cross-attention levels: −0.0038 ± 0.0006.** Matched count
  nearly unchanged (−30); polygon metrics drop (bSQ −0.0034). The frozen
  map buys geometry, not the decision.
- **Map off the score head: +0.0009 ± 0.0020 — null**, sign flips across
  folds. Together with the above, this localizes the prior's action to the
  attention path.
- **Direct map supervision on: −0.0030 ± 0.0003 — clean negative.** Recall
  for precision with no shape gain; supervising the map with an EDT loss
  makes the model more conservative without improving the polygons it can
  already convert.
- **Resolvability.** A consistent arm's paired-delta sd is 0.0003–0.0006,
  7–14× below the cross-run sd — ≈0.003 effects are resolvable only because
  every arm is evaluated on the same three held-out folds as its control.

**T5 (per-class).** `[tables from plan]` Despite the aggregate bPQ gap, the
per-class detection profile is at the per-pixel state of the art: Dead F1
0.492 (HoVer-NeXt 0.492, LSP-DETR 0.474, LKCell 0.391, CellViT 0.363),
Inflammatory 0.683 (LSP 0.697; CellViT/LKCell ≈ 0.59), Connective 0.602
(CellViT/LKCell 0.535). Per-category PQ does not follow — the same
micro/macro divergence LSP-DETR reported for itself. Dead is
fold-noise-dominated (65–97 images per fold; our sd ±0.050 bPQ) and sits in
the published collapse band (0.128 vs 0.130–0.155).

## 6 Analysis: where the remaining error lives

*(single-fold audit, labeled as such: first 384 sorted tiles per held-out
fold, 8.9–9.2k GT; figures F5a/F5b)*

Across all 12 runs, bSQ is flat (0.8014–0.8089): polygon shape is not the
bottleneck. The dominant failure is the foreground decision — nuclei whose
best raw query polygon already exceeds IoU 0.5 with ground truth but whose
query stays empty. **F5a** shows the pooled audit: all suppressed nuclei
have best-query IoU > 0.5, with best fg−∅ margins spread from −0.01 to
−9.9 (median −1.7) — the decision is usually decisive, not a near tie.
**F5b** shows the margin pair is the mechanism that directly attacks it:
without the margins, 457–514 more well-formed polygons per rotation die in
the empty column. Classification errors are the second cohort
(`wrong_type`), quantified per class in T5 and untouched by every mechanism
tried (Connective 27.2% of matched nuclei type-wrong, Inflammatory 17.4%,
Dead 22.5%, Neoplastic 9.1%, Epithelial 10.0%; 3,188 total across the
pooled audits). The binding constraint is the one-to-one decision rule
itself, not representation capacity — which is why capacity knobs (decoder
geometry, 18 configs, 0.0032 spread, ranking not transferring across
widths) and matcher-cost variants were all closed without moving the
frontier.

## 7 Deployment

*(latency now; accuracy columns pending re-verification)*

The exported ONNX graph contains only the raw decoder outputs
(`dec_polygons (B,400,66)`, `dec_logits (B,400,6)`); the decode contract is
reproduced host-side and is constant-cost — there is nothing to
post-process except rasterization and evaluator-side ownership. On a Jetson
Orin Nano 8GB (TensorRT FP16, batch 8): **21.8/22.3/21.9 ms** per image for
t8 and **24.7/24.2/24.6 ms** for t12 across the three rotations — ≈41–45
images/s network-only. For scale: the published WSI pipeline timings of the
comparators range from 1.42 s/mm² (StarDist) to 21.2 s/mm² (CPP-Net), with
post-processing included (Pekár et al., 2026); ours has no post-processing
to include.

## 8 Limitations

- The gap to LSP-DETR is open (−0.039 bPQ); we claim the *contract and the
  cost*, not parity.
- sd throughout is fold variance; seed noise has never been measured.
- Mechanism arms are t12-only, licensed by backbone insensitivity.
- Classification errors (`wrong_type`) are untouched by every mechanism
  tried — T5 quantifies them.
- Cohort audits cover the first 384 sorted tiles per fold (deterministic
  prefix), not the full fold.
- The deployment numbers are latency-only until the six runs are
  re-verified through the evaluation chain.

## 9 Conclusion

In the lightweight regime, nuclei segmentation has so far meant choosing
between multi-stage pipelines and accuracy. RayCastED shows the choice is
not forced: a one-to-one query head with an explicit empty column,
margin-driven ownership, and a frozen foreground prior delivers 0.636 bPQ
at 6–10M parameters in a single forward pass, with measured edge latency
and no post-processing anywhere. The margin pair — the mechanism that keeps
good polygons out of the empty column — is the load-bearing design element,
and the remaining frontier is the decision rule itself, not representation.

---

## Figures

| id | file | content |
|---|---|---|
| F1a | `paper/fig/architecture.{tex,pdf}` (being redrawn manually) | main architecture |
| F1b | `paper/fig/layer.{tex,pdf}` (being redrawn manually) | one decoder layer in detail |
| F2 | `fig_efficiency_frontier.{pdf,png}` | bPQ vs parameters, all RayCastED variants |
| F3 | `docs/paper/per-tissue-gt-vs-prediction-p75.*` | per-tissue GT vs prediction (p75 selection) |
| F4 | `fig_paired_deltas.{pdf,png}` | paired mechanism deltas (bPQ, macro mPQ) |
| F5a | `fig_suppression_margin.{pdf,png}` | suppression: IoU vs fg−∅ margin |
| F5b | `fig_suppression_nomargin.{pdf,png}` | suppression counts, control vs margins off |

## Tables

Locked tables (T1 anchor comparison, T1b compute cost, T2 mechanism
ablations, T3 backbone sweep, T4 deployment latency, T5 per-class) live in
`paper/manuscript-plan.md` and are reproduced in §5/T1b above.

## Remaining open items

1. Author list / affiliations.
2. Venue & format (journal vs 4-page IEEE conference).
3. Deployment accuracy re-verification for T4's accuracy column (optional).
4. Probe analysis (linear probe AUC 0.912): re-run citably, or keep as
   labeled single-fold motivation (currently excluded from the draft).

---

## References (verified 2026-12-02)

All entries checked against arXiv abstract pages, Crossref DOI records, or
PMLR proceedings on the date above. Two corrections were applied to the
previously used bibliography: the CPP-Net DOI is
`10.1109/TIP.2023.3237013` (not `…3248038`), and the Cellpose entry now
cites the verified 2021 Nature Methods paper (the earlier entry conflated
it with Cellpose-SAM).

1. **Baumann, E., Dislich, B., Rumberger, J. L., Nagtegaal, I. D., Rodríguez
   Martínez, M., Zlobec, I.** (2024). HoVer-NeXt: A fast nuclei segmentation
   and classification pipeline for next generation histopathology. *MIDL
   2024*, PMLR 250. [PMLR proceedings]
2. **Basu, A., Senapati, P., Deb, M., Rai, R., Dhal, K. G.** (2024). A
   survey on recent trends in deep learning for nucleus segmentation from
   histopathology images. *Evolving Systems* 15(1), 203–248.
   doi:10.1007/s12530-023-09491-3
3. **Carion, N., Massa, F., Synnaeve, G., Usunier, N., Kirillov, A.,
   Zagoruyko, S.** (2020). End-to-end object detection with transformers.
   *ECCV 2020*. arXiv:2005.12872
4. **Chen, S., Ding, C., Liu, M., Cheng, J., Yang, J., Tao, D.** (2023).
   CPP-Net: Context-aware polygon proposal network for nucleus
   segmentation. *IEEE Trans. Image Processing* 32, 980–994.
   doi:10.1109/TIP.2023.3237013
5. **Cui, Z., Yao, J., Zeng, L., Yang, J., Liu, W., Wang, X.** (2024).
   LKCell: Efficient cell nuclei instance segmentation with large
   convolution kernels. arXiv:2407.18054
6. **Gamper, J., Koohbanani, N. A., Benes, K., Graham, S., Jahanifar, M.,
   Khurram, S. A., Azam, A., Hewitt, K., Rajpoot, N.** (2019). PanNuke: An
   open pan-cancer histology dataset for nuclei instance segmentation and
   classification. *MICCAI 2019*, LNCS. doi:10.1007/978-3-030-23937-4_2
7. **Gamper, J., Koohbanani, N. A., Graham, S., Jahanifar, M., Khurram, S.
   A., Azam, A., Hewitt, K., Rajpoot, N.** (2020). PanNuke dataset
   extension, insights and baselines. arXiv:2003.10778
8. **Graham, S., Vu, Q. D., Raza, S. E. A., Azam, A., Tsang, Y. W., Kwak,
   J. T., Rajpoot, N.** (2019). HoVer-Net: Simultaneous segmentation and
   classification of nuclei in multi-tissue histology images. *Medical
   Image Analysis* 58, 101563. doi:10.1016/j.media.2019.101563
9. **Hörst, F., Rempe, M., Heine, L., Seibold, C., Keyl, J., Baldini, G.,
   Ugurel, S., Siveke, J., Grünwald, B., Egger, J., Kleesiek, J.** (2024).
   CellViT: Vision transformers for precise cell segmentation and
   classification. *Medical Image Analysis* 94, 103143.
   doi:10.1016/j.media.2024.103143; arXiv:2306.15350
10. **Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P.** (2017).
    Focal loss for dense object detection. *ICCV 2017*. arXiv:1708.02002
11. **Liu, J., Liu, Q., Ding, C., Liu, M., Han, H., Ding, E., Wang, G.**
    (2023). SAP-DETR: Bridging the gap between salient points and
    query-based transformer detector for fast model convergency. *CVPR
    2023*. arXiv:2211.02006
12. **Pekár, M., Musil, V., Nenutil, R., Holub, P., Brázdil, T.** (2026).
    LSP-DETR: Efficient and scalable nuclei segmentation in whole-slide
    images. *Computer Methods and Programs in Biomedicine*.
    doi:10.1016/j.cmpb.2026.109614; arXiv:2601.03163
13. **Ronneberger, O., Fischer, P., Brox, T.** (2015). U-Net: Convolutional
    networks for biomedical image segmentation. *MICCAI 2015*, LNCS.
    doi:10.1007/978-3-319-24574-4_28; arXiv:1505.04597
14. **Saldanha, O. L., et al.** (2022). Swarm learning for decentralized
    artificial intelligence in cancer histopathology. *Nature Medicine*
    28(6), 1234–1244. doi:10.1038/s41591-022-01768-5
15. **Schmidt, U., Weigert, M., Broaddus, C., Myers, G.** (2018). Cell
    detection with star-convex polygons. *MICCAI 2018*, LNCS.
    doi:10.1007/978-3-030-00934-2_30
16. **Stringer, C., Wang, T., Michaelos, M., Pachitariu, M.** (2021).
    Cellpose: A generalist algorithm for cellular segmentation. *Nature
    Methods* 18, 100–106. doi:10.1038/s41592-020-01018-x
17. **Tommasino, C., Russo, C., Rinaldi, A. M.** (2026). NuLite:
    Lightweight and fast model for nuclei instance segmentation and
    classification. *Biomedical Signal Processing and Control* 114,
    109333. doi:10.1016/j.bspc.2025.109333; arXiv:2408.01797
18. **Verghese, A. R., Bhatt, J., Badgwell, M., Thompson, M., Rakha, E.
    A.** (2023). Computational pathology in cancer diagnosis, prognosis,
    and prediction — present day and prospects. *Journal of Pathology*
    261(1), 1–15. doi:10.1002/path.6163
19. **Xie, E., Sun, P., Song, X., Wang, W., Liang, D., Shen, C., Luo, P.**
    (2020). PolarMask: Single shot instance segmentation with polar
    representation. *CVPR 2020*. doi:10.1109/CVPR42600.2020.01221
20. **Zhang, H., Feng, L., Ni, Y., et al.** (2023). DINO: DETR with
    improved denoising anchor boxes for end-to-end object detection. *ICLR
    2023*. arXiv:2203.03605
21. **Zhu, X., Su, W., Lu, L., Li, B., Wang, X., Dai, J.** (2021).
    Deformable DETR: Deformable transformers for end-to-end object
    detection. *ICLR 2021*. arXiv:2010.04159
22. **Graf, R., et al.** (2024). InstanSeg: An embedding-based instance
    segmentation algorithm optimized for accurate, efficient and portable
    cell segmentation. arXiv:2408.15954 *[cited only for the EDT target
    provenance; journal version not verified at time of writing]*

### BibTeX (ready to paste; keys match the inline citations)

```bibtex
@article{pekar2026lsp, title={LSP-DETR: Efficient and Scalable Nuclei Segmentation in Whole-Slide Images}, author={Pek{\'a}r, Martin and Musil, Vojt{\v e}ch and Nenutil, Richard and Holub, Petr and Br{\'a}zdil, Tom{\'a}{\v s}}, journal={Computer Methods and Programs in Biomedicine}, year={2026}, doi={10.1016/j.cmpb.2026.109614}}
@article{tommasino2026nulite, title={NuLite -- Lightweight and Fast Model for Nuclei Instance Segmentation and Classification}, author={Tommasino, Cristian and Russo, Cristiano and Rinaldi, Antonio M.}, journal={Biomedical Signal Processing and Control}, volume={114}, pages={109333}, year={2026}, doi={10.1016/j.bspc.2025.109333}}
@article{cui2024lkcell, title={LKCell: Efficient Cell Nuclei Instance Segmentation with Large Convolution Kernels}, author={Cui, Ziwei and Yao, Jingfeng and Zeng, Lunbin and Yang, Juan and Liu, Wenyu and Wang, Xinggang}, journal={arXiv preprint arXiv:2407.18054}, year={2024}}
@article{horst2024cellvit, title={CellViT: Vision Transformers for Precise Cell Segmentation and Classification}, author={H{\"o}rst, Fabian and Rempe, Moritz and Heine, Lukas and Seibold, Constantin and Keyl, Julius and Baldini, Giulia and Ugurel, Selma and Siveke, Jens and Gr{\"u}nwald, Barbara and Egger, Jan and Kleesiek, Jens}, journal={Medical Image Analysis}, volume={94}, pages={103143}, year={2024}, doi={10.1016/j.media.2024.103143}}
@inproceedings{gamper2019pannuke, title={PanNuke: An Open Pan-Cancer Histology Dataset for Nuclei Instance Segmentation and Classification}, author={Gamper, Jevgenij and Koohbanani, Navid Alemi and Benes, Ksenija and Graham, Simon and Jahanifar, Mostafa and Khurram, Syed Ali and Azam, Ayesha and Hewitt, Katherine and Rajpoot, Nasir}, booktitle={MICCAI}, year={2019}, doi={10.1007/978-3-030-23937-4_2}}
@inproceedings{schmidt2018stardist, title={Cell Detection with Star-Convex Polygons}, author={Schmidt, Uwe and Weigert, Martin and Broaddus, Curtis and Myers, Gene}, booktitle={MICCAI}, pages={265--273}, year={2018}, doi={10.1007/978-3-030-00934-2_30}}
@article{graham2019hovernet, title={HoVer-Net: Simultaneous Segmentation and Classification of Nuclei in Multi-Tissue Histology Images}, author={Graham, Simon and Vu, Quoc Dang and Raza, Shan E Ahmed and Azam, Ayesha and Tsang, Yee Wah and Kwak, Jin Tae and Rajpoot, Nasir}, journal={Medical Image Analysis}, volume={58}, pages={101563}, year={2019}, doi={10.1016/j.media.2019.101563}}
@inproceedings{baumann2024hovernext, title={HoVer-NeXt: A Fast Nuclei Segmentation and Classification Pipeline for Next Generation Histopathology}, author={Baumann, Eduard and Dislich, Benjamin and Rumberger, Jan Lukas and Nagtegaal, Iris D. and Rodr{\'i}guez Mart{\'i}nez, Mar{\'i}a and Zlobec, Inti}, booktitle={MIDL}, series={PMLR}, volume={250}, year={2024}}
@article{chen2023cppnet, title={CPP-Net: Context-Aware Polygon Proposal Network for Nucleus Segmentation}, author={Chen, Shanshan and Ding, Changxing and Liu, Ming and Cheng, Jun and Yang, Jie and Tao, Dacheng}, journal={IEEE Transactions on Image Processing}, volume={32}, pages={980--994}, year={2023}, doi={10.1109/TIP.2023.3237013}}
@article{stringer2021cellpose, title={Cellpose: A Generalist Algorithm for Cellular Segmentation}, author={Stringer, Carsen and Wang, Tim and Michaelos, Michalis and Pachitariu, Marius}, journal={Nature Methods}, volume={18}, pages={100--106}, year={2021}, doi={10.1038/s41592-020-01018-x}}
@inproceedings{carion2020detr, title={End-to-End Object Detection with Transformers}, author={Carion, Nicolas and Massa, Francisco and Synnaeve, Gabriel and Usunier, Nicolas and Kirillov, Alexander and Zagoruyko, Sergey}, booktitle={ECCV}, year={2020}}
@inproceedings{zhu2021deformable, title={Deformable DETR: Deformable Transformers for End-to-End Object Detection}, author={Zhu, Xizhou and Su, Weijie and Lu, Lewei and Li, Bin and Wang, Xiaogang and Dai, Jifeng}, booktitle={ICLR}, year={2021}}
@inproceedings{zhang2023dino, title={DINO: DETR with Improved DeNoising Anchor Boxes for End-to-End Object Detection}, author={Zhang, Hao and Feng, Li and Ni, Yao and others}, booktitle={ICLR}, year={2023}}
@inproceedings{lin2017focal, title={Focal Loss for Dense Object Detection}, author={Lin, Tsung-Yi and Goyal, Priya and Girshick, Ross and He, Kaiming and Doll{\'a}r, Piotr}, booktitle={ICCV}, year={2017}}
@inproceedings{liu2023sapdetr, title={SAP-DETR: Bridging the Gap Between Salient Points and Query-Based Transformer Detector for Fast Model Convergency}, author={Liu, Jiayi and Liu, Qing and Ding, Changxing and Liu, Ming and Han, Hu and Ding, Errui and Wang, Guang}, booktitle={CVPR}, year={2023}}
@inproceedings{ronneberger2015unet, title={U-Net: Convolutional Networks for Biomedical Image Segmentation}, author={Ronneberger, Olaf and Fischer, Philipp and Brox, Thomas}, booktitle={MICCAI}, year={2015}, doi={10.1007/978-3-319-24574-4_28}}
@inproceedings{xie2020polarmask, title={PolarMask: Single Shot Instance Segmentation with Polar Representation}, author={Xie, Enze and Sun, Peize and Song, Xiaoge and Wang, Wenhai and Liang, Ding and Shen, Chunhua and Luo, Ping}, booktitle={CVPR}, year={2020}, doi={10.1109/CVPR42600.2020.01221}}
@article{basu2024survey, title={A Survey on Recent Trends in Deep Learning for Nucleus Segmentation from Histopathology Images}, author={Basu, Anusua and Senapati, Pradip and Deb, Mainak and Rai, Rebika and Dhal, Krishna Gopal}, journal={Evolving Systems}, volume={15}, number={1}, pages={203--248}, year={2024}, doi={10.1007/s12530-023-09491-3}}
@article{saldanha2022swarm, title={Swarm Learning for Decentralized Artificial Intelligence in Cancer Histopathology}, author={Saldanha, Oliver L. and others}, journal={Nature Medicine}, volume={28}, number={6}, pages={1234--1244}, year={2022}, doi={10.1038/s41591-022-01768-5}}
@article{verghese2023computational, title={Computational Pathology in Cancer Diagnosis, Prognosis, and Prediction -- Present Day and Prospects}, author={Verghese, Anjali R. and Bhatt, Jyotsna and Badgwell, Mark and Thompson, Michael and Rakha, Emad A.}, journal={The Journal of Pathology}, volume={261}, number={1}, pages={1--15}, year={2023}, doi={10.1002/path.6163}}
```
