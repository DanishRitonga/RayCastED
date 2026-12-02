# RayCastED manuscript plan

Status: planning locked 2026-12-02. Discussion artifact — not the manuscript itself.
Citable number source: **only** `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`
(plus its artifacts now copied to `output/cv3fold/` and `output/cv_abl/`).
All prior benchmarks are unusable (pre-2026-10-25 bugged evaluator protocol).

---

## Framing

**Thesis (reframe, settled):** lightweight nuclei segmentation models rely on either
multi-stage pipelines or post-hoc processing. We present the lightweight,
single-stage alternative: one-to-one queries with an explicit empty class on a
radial-polygon object representation, backed by a frozen foreground prior —
no threshold, no NMS, no clustering, no deduplication — measured on the edge.

The gap to LSP-DETR (−0.039 bPQ) is the premise, not a weakness: the paper is
about the lightweight regime, where the known trade-off is
"small model → needs post-processing." We occupy the empty corner.

## Title (working)

- **"Small Nuclei Segmentation Models Shouldn't Need Post-Processing:
  Single-Stage, NMS-Free Instance Segmentation with One-to-One Queries"**
- Alternates: "RayCastED: Closing the Efficiency Gap for Post-Processing-Free
  Nuclei Segmentation" · "The Lightweight Regime of Nuclei Instance
  Segmentation: One-to-One Queries without NMS on an Edge GPU"

Assumed template: IEEE two-column (A4, `\textwidth` = 181 mm). Venue open.

## Narrative spine

Lightweight nuclei segmentation exists in a bind: accurate models are heavy
(LKCell 163.8M) — the network itself being the primary compute cost — and the
lightweight ones lean on multi-stage pipelines and post-hoc assembly
(watershed, embedding clustering, NMS, threshold tuning) that add a
compounding second cost: super-linear growth with instance count, CPU-bound
cleanup at the edge, hand-tuned thresholds. We replace all of it with a
one-to-one query head that makes
the foreground and ownership decisions directly. Under LSP-DETR's own protocol
it reaches 0.6362 ± 0.0047 bPQ at 10.03M params (6.20M variant at 0.6340)
against LSP-DETR 0.675 at 45M, runs at 22–25 ms/img on a Jetson Orin Nano,
and paired 3-fold ablations isolate the two mechanisms that make the regime
work — the ownership margin pair and the prior's geometric role — while the
residual gap localizes to the one-to-one decision rule, not representation.

---

## Section flow

### §1 Introduction (~1 page)
- Opening move: the lightweight bind. Sub-15M nuclei models escape the
  accuracy/size trade-off only via multi-stage pipelines or post-hoc
  processing; heavy models escape by capacity (LKCell 163.8M, LSP-DETR 45M,
  CellViT-SAM-H 699.7M vs. what edge hardware affords).
- The contract, stated early and strictly: NMS-free = no confidence threshold,
  no NMS, no clustering, no deduplication; retention by raw `nc+1` argmax only.
- Contributions (4):
  1. Single-stage, NMS-free model at the lightweight frontier: 10.03M /
     24.97 GFLOPs → 0.6362 ± 0.0047 bPQ; 6.20M variant → 0.6340
     (3-fold PanNuke, LSP-DETR's protocol).
  2. Edge measurement: 21.8–24.7 ms/img TRT fp16 on Orin Nano 8GB
     (network-only), ONNX graph containing only raw decoder outputs.
  3. Mechanism isolation (paired 3-fold, cohort-level): margin pair
     −0.0085 ± 0.0006; map-as-4th-level −0.0038 (geometry); direct map
     supervision −0.0030 (negative); score-head null (+0.0009 ± 0.0020).
  4. Residual-gap diagnosis: shape saturated (bSQ flat 0.8014–0.8089 across
     12 runs); the frontier gap is the decision rule, not representation.

### §2 Related work (~0.75 page)
- Thread 1 — lightweight models and their post-processing dependency:
  StarDist/HoVer-Net-family pipelines, NuLite (12.05M + threshold + watershed
  + morphology — the archetype we delete the post-processing from), the
  pattern that small models lean hardest on post-hoc cleanup.
- Thread 2 — DETR line: DETR → Deformable-DETR → DINO; LSP-DETR grid queries;
  SAP-DETR confinement. We inherit grid queries, `cost_inside`-style veto,
  per-layer matching, empty column; change the object (star-convex polygon),
  add ownership margins, keep the prior.
- Thread 3 — one-to-one ownership literature (o2o assignment, NMS-free
  detection): "one-to-one + explicit empty class" as the ownership mechanism.

### §3 Method (~2 pages; backbone = `docs/paper/architecture.md`, corrected)
Order, each subsection ending in "why":
1. Object representation: star-convex polygon, 66-dim + separate `nc+1`
   logits; per-instance quality without rasterization; fixed output size.
2. Frozen foreground prior: two-stage training; per-rotation oracle on its
   own train fold (fold binding recorded, load-time check); DW-PW fusion
   adapters on raw fusion concats; thawed at epoch 50 except `np_head`.
3. Query decoder: 400 fixed grid queries (LSP min-nucleus-size construction),
   5 layers / 3 shared weight groups, hd 192 / FFN 512, deformable
   cross-attention over b3/b4/b5 + map level, recast after L3 (content,
   zero-init identity), cell confinement.
4. Loss & matching: **shipped LSP-form matcher** — `focal class + centroid L1
   + log-space radial (from predicted centroid) + 9999·[centroid ∉ GT]`;
   no IoU term in the cost (`−log pIoU` is a loss on matched pairs; the
   `detr_cost_inside = 10` knob is the unused legacy branch). Loss = focal
   (nc+1, w∅ 2.0) + Huber xy (500) + log-ray L1 (14) + −log pIoU (3.0) +
   ownership margins (0.5/0.5, hinge true-class vs empty); per-layer matching.
5. Inference: polygons `(B,400,66)` + logits `(B,400,6)`; keep iff argmax ≠
   empty; `conf = 1−P(∅)` is a ranking score only.

### §4 Evaluation protocol (~0.5 page)
- PanNuke 3 folds (2,656 / 2,523 / 2,722), 5 classes, 19 tissues; rotations
  r1/r2/r3 table; per-rotation oracle provenance.
- Metrics: per-image bPQ/mPQ (IoU > 0.5 Hungarian), per-tissue macro over 19
  tissues = headline; centroid F1 (r=12, global). mMPQ ≠ macro mPQ if used.
- Hygiene: `last.pt` with the paired `best.pt` control (−0.0014, better in
  2/12) as justification; empty-GT images skipped; no threshold anywhere.
- Protocol matches LSP-DETR (Graham 3-fold CV, final checkpoint, per-tissue
  macro; their overlap resolution is evaluator-side, same device as ours).

### §5 Results (all numbers from the cv3fold doc)
- **T1 anchor comparison** (locked, below) + **F2 efficiency frontier**.
- **T2 mechanism ablations**: paired-delta table + cohort shifts, one
  paragraph each:
  - `nomargin` −0.0085 ± 0.0006: −447 matched / +482 suppressed / −482
    unmatched; P +0.050, R −0.046, bSQ **up** +0.0023 — margins don't add
    recall; they stop good polygons dying in the empty column.
    Super-additive: singles ≈ −0.0017 each-side vs joint −0.0083 (≈5×).
  - `noseedlevel` −0.0038: matched −30 only, bSQ −0.0034 → geometry, not
    the decision.
  - `nocontent` +0.0009 ± 0.0020: null, sign flips → localizes the map's
    action to the attention path.
  - `seedloss` −0.0030 ± 0.0003: recall-for-precision, no shape gain —
    clean negative.
- **T3 backbone sweep**: t8/t12/s12/sa12 mean ± sd; the finding is
  insensitivity (0.0033 spread vs 0.010 fold movement); rotation ordering
  r2 > r1 > r3; fold2 hardest (largest `good_suppressed_bg` 1,308–1,419).
  No ranking claimed.
- **Resolvability argument** (short subsection): paired-delta sd 0.0003–0.0006
  is 7–14× below the cross-run sd; ≈0.003 effects resolvable only paired.
- `last.pt` control: `best.pt` sweep −0.0014, better in 2/12, macro mPQ
  better in 0/12.

### §6 Analysis: where the remaining error lives (~1 page)
- Shape saturated (bSQ flat 0.8014–0.8089, all 12 runs) → error is the
  foreground/empty decision.
- Suppression diagnosis (single-fold audit, labeled as such): nuclei with
  good raw polygons whose query stays empty; decision made at the proposal
  layer (margin ≈ −3.0), median best-good-query margin −2.3.
- **F5 suppression scatter**: per-instance polygon IoU vs fg−∅ margin,
  colored by cohort (`output/{cv3fold,cv_abl}/*_cohort.csv`).
- Closed axes summary: decoder geometry (18 configs, 0.0032 spread, ranking
  doesn't transfer), matcher variants, ∅-weight 1.0.

### §7 Deployment — the reframe's payoff (0.5 page)
- Graph contract: ONNX = raw `(B,400,66)` + `(B,400,6)` only; decode
  host-side but constant-cost (no NMS/dedup/clustering kernels).
- Latency: t8 21.8/22.3/21.9 ms, t12 24.7/24.2/24.6 ms per img (TRT fp16,
  batch 8, Orin Nano 8GB, JetPack 6.2) → ~41–45 img/s network-only.
- **Accuracy columns only after the six runs are re-verified through the
  cv3fold chain.** Until then: latency + no-post-processing argument only.
- Honest note: CPU-side rasterize + EDT ownership dominates wall time;
  evaluator-side mask construction (protocol device), not inference
  post-processing.

### §8 Limitations
- Gap to LSP-DETR open (−0.039 bPQ); no parity claimed.
- Fold variance ≠ seed noise (never measured); single seed per config.
- Mechanism arms t12-only (justified by backbone insensitivity).
- `wrong_type` untouched by all mechanisms → T5 per-class table quantifies.
- Cohort audits cover the first 384 sorted tiles (deterministic prefix),
  8.9–9.2k GT instances — state wherever cohort counts are cited.

### §9 Conclusion
Lightweight regime no longer requires choosing between multi-stage pipelines
and accuracy; the margin pair + one-to-one queries carry the ownership
decision; the decision rule itself is the open frontier.

---

## Figures (IEEE A4, two-column)

| id | content | size | status | source |
|---|---|---|---|---|
| F1a | Architecture (main): NuLite-grammar U-Net row + LSP-DETR-style simplified layer row (chips → Init → Layer 1 ⋯ Layer L with descriptor-progress panels, feature bus, heads), legend, orthogonal routing | `\textwidth` | **drafted** (`paper/fig/architecture.{tex,pdf}`) | corrected `architecture.md` |
| F1b | Layer detail (LSP Fig-3 grammar): Self-Attn (STA/PE/W_QKW_V) → Norm → Cross-Attn over feature levels → Norm → FFN → Norm → heads (W_c, MLPs for p/r), residual rails | `\columnwidth` | **drafted** (`paper/fig/layer.{tex,pdf}`) | corrected `architecture.md` |
| F2 | Efficiency frontier: bPQ vs params (log-x); comparators open circles (post-hoc assembly, incl. NuLite-T†), LSP-DETR open diamond, ours = all four variants (t8/t12/s12/sa12) filled ± sd | `\columnwidth` | **done** (`fig_efficiency_frontier.*`) | T1 numbers |
| F3 | **Per-tissue GT vs prediction grid — LOCKED, p75 selection** | `\textwidth`, 181×93 mm | **done** (`docs/paper/per-tissue-gt-vs-prediction-p75.*`) | r1_t12 npz |
| F4 | Paired-delta comparison: grouped horizontal bars, ΔbPQ and Δmacro mPQ, both ± paired sd (mPQ sds derived from the doc's per-rotation tables; means match the doc) | `\textwidth`, 181×60 mm | **done** (`fig_paired_deltas.*`) | cv3fold doc |
| F5a | Suppression scatter: best-query IoU vs fg−∅ margin, pooled 3 rotations (legend above panel) | `\columnwidth`, 88×64 mm | **done** (`fig_suppression_margin.*`) | cohort CSVs |
| F5b | Suppressed counts: control vs margins-off per rotation | `\columnwidth`, 88×52 mm | **done** (`fig_suppression_nomargin.*`) | cohort JSONs |

**F3 spec (locked)**: 5×4 grid, 19 tissues + legend slot; per cell left = GT
outline (class color), right = prediction outline (class color) on the same
128×128 H&E crop (densest fully-contained window); 16 mm panels; class colors
`#E6194B` neoplastic / `#3CB44B` inflammatory / `#4363D8` connective /
`#FFD400` dead (3 px stroke) / `#D238BE` epithelial; selection = tile with
per-tile bPQ closest to the tissue's **75th percentile** among tiles with
≥18 nuclei (deterministic). Caption must state: left GT / right prediction;
p75 rule; rotation r1 (fold3), raw nc+1 argmax, no threshold/NMS.

## Tables

**T1 — anchor comparison (locked)**

| model | params | GFLOPs | bPQ | mPQ | post-processing | protocol |
|---|---:|---:|---|---|---|---|
| LKCell (L) | 163.8M | 48 | 0.684 | 0.503 | watershed | 3-fold CV |
| CellViT-SAM-H | 699.7M | 214 | 0.679 | 0.498 | watershed | 3-fold CV |
| CPP-Net | 34.7M | 30 | 0.680 | 0.485 | shape refine | 3-fold CV |
| StarDist | 32.3M | 35 | 0.669 | 0.474 | NMS + watershed | 3-fold CV |
| HoVer-NeXt (Tiny,16TTA) | 36.1M | 24 | 0.656 | 0.477 | watershed | 3-fold CV |
| LSP-DETR | 45.0M | 26 | 0.675 | 0.482 | none | 3-fold CV |
| NuLite-T† | 12.05M | 19.8 | 0.670 | 0.490 | threshold + watershed + morphology | † avg of 3 trainings, not held-out CV |
| **RayCastED t12** | **10.03M** | **24.97** | **0.6362 ± 0.0047** | **0.4590 ± 0.0077** | **none** | 3-fold CV |
| **RayCastED t8** | **6.20M** | **16.69** | **0.6340 ± 0.0036** | **0.4564 ± 0.0050** | **none** | 3-fold CV |

† Footnote: NuLite reports the average of three training sessions on PanNuke;
its released checkpoints are trained on the full dataset, so its numbers are
not verifiably under the held-out 3-fold protocol — quoted for context only.
LKCell column: recomputed by the LSP-DETR authors from official logs; cite
LSP-DETR as source. Frontier sentences: 0.039 bPQ below LSP-DETR at 22% of
its params; 0.020 below closest post-processing method (HoVer-NeXt) at 28%
of its params; NuLite-T at ≈equal params reaches 0.670 with watershed.

**T1b — compute cost** (layout = LSP-DETR Table 8): method | params |
GFLOPs | pipeline complexity | post-processing stage. Comparators from
LSP-DETR T8 (complexity classes as they classify them) + NuLite T6
(params/GFLOPs @256; complexity inferred from its watershed family —
flagged). Ours: t8/t12/s12/sa12, 16.69/24.97/26.58/27.15 GFLOPs incl. the
baked oracle pass (7.68–14.99), O(n), post-processing none. Two-axis
reading: network cost (primary) vs assembly cost (secondary, compounding).

**T2 — mechanism ablations** (arm | change | ΔbPQ ± sd | ΔbSQ | ΔbDQ | ΔP | ΔR | cohort shifts). Full per-rotation numbers → supplement.

**T3 — backbone sweep** (params | GFLOPs total + oracle share | bPQ/mPQ/macro ± sd | F1). Oracle shares 7.68 (t8) – 14.99 (sa12) GFLOPs of the totals.

**T4 — edge deployment** (per rotation × t8/t12: params | GFLOPs | ms/img TRT fp16 | img/s). Accuracy columns pending re-verification.

**T5/S5 — per-class PQ + detection P/R/F1** — **eval done, table locked**
(`output/cv3fold/per_class.{json,log}`: all 12 backbone caches, full folds;
each run's cross-check reproduces the CV doc's bPQ/mPQ exactly — same
protocol). Our t12, 3-fold mean ± sd, vs LSP-DETR paper Tables 4–5
(category PQ = per-image PQ over images containing the class — same
convention as ours):

*Per-category PQ (3-fold)*

| model | Neo. | Infl. | Conn. | Dead | Epith. |
|---|---|---|---|---|---|
| HoVer-NeXt | 0.536 | 0.418 | 0.415 | 0.154 | 0.515 |
| CellViT | 0.581 | 0.417 | 0.423 | 0.149 | 0.583 |
| LKCell | 0.584 | 0.437 | 0.425 | 0.155 | 0.585 |
| LSP-DETR | 0.574 | 0.413 | 0.408 | 0.130 | 0.545 |
| **RayCastED t12** | **0.533 ± 0.009** | **0.400 ± 0.011** | **0.388 ± 0.002** | **0.128 ± 0.050** | **0.521 ± 0.012** |

*Per-category detection F1 (3-fold)*

| model | Neo. | Infl. | Conn. | Dead | Epith. |
|---|---|---|---|---|---|
| HoVer-NeXt | 0.720 | 0.681 | 0.646 | 0.492 | 0.728 |
| CellViT | 0.705 | 0.583 | 0.535 | 0.363 | 0.728 |
| LKCell | 0.710 | 0.590 | 0.535 | 0.391 | 0.747 |
| LSP-DETR | 0.750 | 0.697 | 0.627 | 0.474 | 0.754 |
| **RayCastED t12** | **0.722 ± 0.004** | **0.683 ± 0.007** | **0.602 ± 0.006** | **0.492 ± 0.065** | **0.736 ± 0.004** |

(P/R per category available for ours and for CellViT/LKCell/LSP-DETR in
LSP Table 5 — full table in supplement.)

Readings:
1. **Detection profile is at per-pixel-SOTA level despite the bPQ gap**:
   Dead F1 0.492 (= HoVer-NeXt, above LSP-DETR 0.474); Inflammatory 0.683 ≈
   LSP 0.697, well above CellViT/LKCell 0.58–0.59; Connective 0.602 above
   CellViT/LKCell 0.535; Neoplastic/Epithelial within 0.02 of the best.
2. **Same micro/macro divergence LSP-DETR reported for itself**: strong
   per-class detection does not translate into per-category PQ (PQ is
   macro-averaged per image; the DETR loss is density-weighted).
3. **Dead is fold-noise-dominated**: only 65–97 images per fold contain
   Dead; our sd there is ±0.050 bPQ / ±0.065 F1, so quote Dead with its
   variance and place it in the published band (0.128 vs 0.130–0.155).
4. **Reconciliation vs cohorts** (pooled 3×384-image audits, t12):
   wrong-type rate tracks per-class F1 — Connective 27.2% of matched are
   type-wrong (F1 0.602), Inflammatory 17.4% (0.683), Dead 22.5% (0.492),
   Neoplastic 9.1% (0.722), Epithelial 10.0% (0.736); total 3,188
   wrong-type matches. This is the quantitative anchor for "classification
   errors untouched by all mechanisms tried" (§8).
t8 per-class numbers exist in the same JSON (Dead F1 0.509 ± 0.046 — t8 is
*higher* than t12 on Dead) → include as a supplement row/column.

**Supplement**: S1 full 12-run per-rotation table · S2 full cohort table ·
S3 per-tissue table (19×12, from `output/cv3fold/*.log`) · S4 closed-axes
list · S5 `best.pt` control · best-bPQ variant of F3.

---

## Citations

Must-have: LSP-DETR (Pekár et al., CMPB, arXiv:2601.03163 — also source of the
comparator columns and the Graham protocol description) · NuLite (Tommasino,
Russo, Rinaldi, BSPC 114:109333, arXiv:2408.01797) · LKCell (Cui et al. 2024) ·
CellViT (Hörst et al., MedIA 2024) · PanNuke (Gamper et al. 2020) ·
FastViT (Apple, CVPR 2023) · Graham et al. 2019 (3-fold protocol origin).
Method lineage: DETR (Carion 2020) · Deformable DETR (Zhu 2021) ·
DINO (Zhang 2022) · focal loss (Lin 2017) · InstanSeg (EDT target source) ·
scipy Hungarian. Per-pixel assembly: HoVer-Net (Graham 2019) · StarDist
(Schmidt 2018) · Cellpose (Stringer 2021) · U-Net (Ronneberger 2015) ·
HoVer-NeXt (Baumann 2024) · CPP-Net (Chen 2023). Maybe: SAP-DETR (confinement).

## Provenance rules (hard)

1. Only `cv3fold-and-ablation-results.md` + its artifacts
   (`output/cv3fold/`, `output/cv_abl/`) are citable. Pre-2026-10-25
   evaluations, train18–36 ladder, validator fitness, `eval_pannuke.py`,
   YOLO26-era docs, `docs/thesis_appendix_snippets.md`: unusable.
2. HF Jetson `results/eval_*.md`: latency citable; accuracy only after
   re-verification through the cv3fold chain.
3. Params/GFLOPs: `docs/runs/nulite-detr/backbone-variants-compute.md`
   (evaluator-independent; GFLOPs include the baked oracle — oracle share is
   the second column).
4. sd = fold variance, never seed noise; single seed; say so in limitations.
5. Cohort counts: first-384-tile deterministic prefix of each held-out fold.
6. Every quoted number traces to the citable doc or its local artifacts.

## Open decisions / pending actions

1. Venue & format (journal vs 4-page IEEE conference; compresses by cutting
   §6→0.5p, §7→one paragraph, F3 → supplement or 10-tissue subset).
2. T5 per-class eval — **landed** (`output/cv3fold/per_class.{json,log}`);
   table locked in the T5 section; remaining work is typesetting
   (LaTeX) + the t8/s12/sa12 supplement columns.
3. Deployment accuracy re-verification (six `eval_lsp_deploy --dense-gt`
   runs) — optional, needed only for T4 accuracy columns.
4. Review phase: add more models to T1 (CellViT256, HoVer-Net, Micro-Net,
   DIST — each needs a protocol verdict before entering).
5. Probe analysis (AUC 0.912): re-run citably or keep as labeled single-fold
   motivation in §6.
