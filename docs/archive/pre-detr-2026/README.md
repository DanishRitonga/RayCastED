# Archive: pre-DETR RayCastED (YOLO26/FCN era, Feb-Jun 2026)

Historical only. These documents describe a **YOLOv26-derived anchor-based FCN** with a
32-ray polygon head and YOLO-style one-to-many/one-to-one (o2m/o2o) dual assignment — not
the current model, a query-based NuLite-DETR (400 grid queries, 64 rays, class-aware
Hungarian matching, `nc+1` argmax, frozen NuLite-T8 U-Net oracle). Nothing here should
set current architecture, loss, metric, or training policy; `HANDOVER.md` governs. The
metrics below use a **non-comparable protocol** (§5).

## 1. Project history and status

`project.md` (plan v4.17) is the full spec: convert Ultralytics YOLOv26 from a bbox
detector into a "raycast polygon detector" for dense TIL/nucleus detection, each
detection being a centroid plus 32 radial distances (11.25° spacing, θ₁ = 0° East,
counter-clockwise). DFL removed, 34-value head, rays via Softplus for strict positivity.
Five-term loss with `lambda_smooth` annealed 0.05 → 0 over 50 epochs; `RayCastAssigner`
subclasses `TaskAlignedAssigner` (polar-IoU, 75th-percentile-radius containment);
subclass-not-fork for Ultralytics; one unified format `[class_id, cx, cy, d_1..d_32]`
everywhere; normalisation only in the DataLoader.

`status.md` (2026-04-12) records `eval_pannuke.py` and a 175-epoch PanNuke run (yolo26s,
`crop_size=256`, batch 16): mAP50 0.56, mAP50-95 0.40, precision 0.606, recall 0.553. Its
bug table's real findings: a validator double-normalisation that collapsed mAP, and a
training/inference XY-decode mismatch (`(anchor+sigmoid)·stride` vs
`(sigmoid·2−0.5+anchor)·stride`); the rest is Ultralytics plumbing. `refactor_plan.md` is
an unused uv-workspace plan (`core`, `etl`, `model`, `deploy`, so ETL needs no torch) —
never created.

## 2. Historical model / architecture work

`backbone_neck_modification.md` proposes replacing every strided 3×3 Conv with `ResoConv`
(fixed DB2 DWT LL/LH/HL/HH + concat + 1×1 Conv) and `C3k2_LK` (large-kernel depthwise
C3k2, UniRepLKNet-style dilated reparameterisation, K = 13/9/7 at P2/P3/P4), plus a
custom `raycasted_parse_model` to escape Ultralytics' local `base_modules` frozenset.
Motivation: the gap was detection quality (DQ), not shape quality (SQ).

`ablation.md` is the run ledger (yolo26s, 64 rays, 256px, 200 epochs, old polygon-GT
protocol): Run 11 (Hungarian o2o, `tal_topk=13`, β=3.0) AJI 0.558 / mAP@0.5 0.428;
Run 14b (ResoConv, reflect padding) best overall — AJI 0.561, mAP@0.5 0.432, SQ 0.750,
3.73M params; Run 16 (LK backbone only) best DQ 0.684 while Run 16b (LK in both)
**regressed** to 0.678 and Run 18 (ResoConv + LK) failed to compound (0.405); Run 25
(hybrid bior2.2 LL + db2 HF wavelet) best AJI 0.563. Dead ends: COCO-pretrained backbone
(regression), focal loss, QFL, P2 scale, `-log(IoU)` and centerness (marginal). Gap then:
SQ within ~8% of LSP-DETR, DQ ~16% behind.

`hierarchical_cls.md` splits classification into a 1-channel focal-BCE binary head over
all 5,376 anchors plus an nc-channel class head on fg anchors only, stop-gradient on the
binary branch, inference `sigmoid(binary) × sigmoid(class)` (gate 0.01). Rationale: with
`topk2=1` only ~28 anchors/image are foreground, starving the cls head.

## 3. Findings and technique notes

`effective_techniques.md` ("verified experimentally"): `bg_fg_ratio_o2o=0` (t23) mAP50
0.411 → 0.517 and overprediction 7.5× → 0.94×; inter-scale competition, softmax over
P2/P3/P4 at inference (t49) +0.013 mAP50; `topk2` annealed 3 → 1 over epochs 67–200;
hierarchical CLS (t71) bDQ 0.322 → 0.628, fg/bg gap 2.5× → 28.6×, lower recall;
`assigner_beta` 6.0 → 2.0 (t74) mAP50 0.530 → 0.544, bDQ 0.628 → 0.660. Dead ends: NWD
(removed), suppress loss, 2-stage threshold, PredictionRefinementAttention.

Still true now: one-to-one assignment starvation for small nuclei is the binding
constraint (cf. Train50 probe AUC 0.912 vs foreground recall 0.650); decision quality is
the bottleneck while polygon geometry is competitive; softer matching helps dense
near-circular nuclei; stop-gradient decoupling of an fg/bg signal is safe. Superseded:
anchors, `topk`, o2m/o2o, `bg_fg_ratio_o2o`, inter-scale softmax, and 5,376-anchor
gradient arithmetic — the DETR decoder has no anchor grid and no o2m branch.

`research_findings.md` is a ranked reading list (DCN in the regression head, switchable
atrous conv, LKA/VAN, grid-sampling ray targets at the predicted centroid, asymmetric
`max()` bound loss, data-driven ray bounds, augmentations, gradient clipping 0.1), framed
around "98.7% background anchors" — absent from the DETR formulation. Durable: LSP-DETR
`cost_inner`/grid-sample containment, log-space ray L1, range-L1 tolerance bands,
weighted class-and-tissue sampling, backbone freeze/thaw, distance-transform overlap
resolution at evaluation only.

## 4. ETL / pipeline notes

`etl_refactor.md` specifies a 3-tier "composition over inheritance" ingestion layer:
Tier 1 stateful `BaseDataIngestor`, Tier 2 stateless per-format toolkits (`image`,
`geojson`, `parquet`, `mat`, `raycast_gpu`), Tier 3 format-named parsers with
config-driven column mapping; the integer `ingestion_method` dispatch became a string
`ingestor` registry. It also covers `RayCastTileDataset` (offline `.npz` tiles,
tissue-constrained random crop, stain jitter / scale / translate / flips / 90° rotations,
single normalisation point) and a LSP-DETR-style `WeightedClassSampler`
(inverse-frequency tissue × class weights, γ=0.85, off by default).

`etl-gpu-raycast.md` replaces per-cell shapely ray casting with a batched PyTorch solver:
pad variable-length contours, shoelace centroid, crossing-number point-in-polygon with
nearest-vertex fallback, Cramer's-rule ray/edge solve, validity filtering, nearest-hit
`min`; ~0.5ms → ~0.01ms per cell, shapely kept as fallback. Its companion
`etl-gpu-transform.md` gives `StainEstimatorGPU`, Macenko in torch (`eigh`, `pinv`,
`quantile`), sequential-GPU first and batched deferred, ~5ms → ~0.6ms per tile.

## 5. Historical benchmarks — NOT comparable to the current protocol

`paper/benchmark.md` was produced by `eval_pannuke.py` on PanNuke Fold3: **2,722 tiles,
65,848 GT instances, conf 0.49–0.50, polygon (ray-polygon) GT, global PQ accumulation,
largest-first mask-overlap resolution**. The current protocol differs on every axis:
`eval_lsp.py`, original dense parquet masks (**66,654 instances** — the 806 tiny nuclei
the polygon ETL dropped are present), raw `nc+1` all-class argmax with **no confidence
threshold and no NMS**, per-image bPQ/mPQ means, Euclidean distance-transform pixel
ownership. The old table is **not literature-comparable and must not be cited**; its
32-ray predictions were also scored against chord-inscribed 64-ray polygon GT (an inner
approximation of the boundary), inflating SQ versus dense-mask GT. Its later NuLite-DETR
block warns that those runs were evaluated on **fold3, their own training fold** (conf
0.20), so only relative comparison is valid.

Orientation figures only: LKCell bPQ 0.679 / mPQ 0.520, StarDist 0.595, RayCastED-b
0.602 (3.03M, 3.5ms/img). The current baseline (Train50, 6.16M) reports bPQ 0.6337 /
mPQ 0.4546 on the corrected held-out protocol — not comparable. `benchmark-nuclei.md`
gives per-class centroid F1 (≤12px, class-correct) on the old protocol, durable only for
rare-class behaviour (StarDist necrosis F1 ≈ 0.002 vs ~0.39 for the raycast family);
`benchmark-tissue.md` gives per-tissue bPQ/mPQ over 19 tissues (LKCell covers only 16;
Colorectal and Lung are hardest).

## 6. Deployment and one run record

`deployment.md`: ONNX export (static graph, one2many heads stripped, inter-scale
competition inside the graph, raw logits + `.meta.json` geometry sidecar), validated
against PyTorch at `atol=1e-4` (~5e-5 observed); TensorRT via `trtexec` FP32/FP16/
FP16+CUDA-graphs on Jetson Orin Nano; a self-contained `eval_jetson.py` needing only
numpy/scipy/opencv/pycuda/system TensorRT. Timings: Orin Nano ~38ms/img FP32, ~19ms FP16
(256×256), desktop ~2.7ms/img; expect ±0.01 metric drift from TensorRT fusion even in
FP32. The path is bound to the old 32-ray FCN output format.

`runs/train74.md` (2026-05-29) is the best old FCN run: 400 max epochs, stopped at
329/best 229, one change (`assigner_beta` 6.0 → 2.0). Val mAP50 0.544, bPQ 0.549,
bDQ 0.660, bSQ 0.778, o2o fg/bg gap 66×, overprediction 0.99× GT; recall 39.8% small /
74.2% medium / 81.4% large. Its conclusion matches the current one: assignment tuning
only selects better from an existing anchor grid, so small nuclei need another mechanism.

## 7. MonuSAC dataset spec and bibliography

`data.typ` (Typst; `data.pdf` is only its render) describes **MoNuSAC**, not PanNuke:
ignore class 0; 40× → 0.25 MPP; 256×256 tiles with 15% overlap; classes `0 Ambiguous,
1 Epithelial, 2 Lymphocyte, 3 Macrophage, 4 Neutrophil`; tissues `0 Breast, 1 Kidney,
2 Lung, 3 Prostate`. A second section notes **SegPath**
(`{antigen}_{celltype}_{slideID}_{posx}_{posy}_HE.png` / `_mask.png`, 984×984, leftmost
WSI coordinate, mask stored as 0/1 not 0/255), marked unused as per-cell-type instance
segmentation needing stitching. Neither ordering matches PanNuke's 5 classes or 19
tissues.

`ref.bib` holds exactly one entry: `MoNuSAC2020`, Verma et al., IEEE TMI 40(12):3413–
3423, 2021, doi 10.1109/TMI.2021.3085712. The methods actually cited in prose (LSP-DETR,
PolarMask, StarDist, CPP-Net, SplineDist, WaveCNet, UniRepLKNet, RepLKNet, LKCell,
YOLOv10, DCNv2/v4, DetectoRS) are absent from it.

## Assets

`assets/` holds the three MoNuSAC figures `data.typ` embeds (`monusac_tis_dist.png`,
`monusac_cat_dist.png`, `monusac_tist_cat_map.png`: tissue distribution, category
distribution, tissue × category map). `paper/imgs/fold3-00000-of-00001_roi_{1,1032,1053,
1095,1097,125}/` holds six Fold3 qualitative examples, each `input.png` / `output.png` /
`seed_map.png` (~2.8M total) — old-method figures, not part of current evaluation.

## Notable contradictions with the DETR-era project

- Old docs claim "NMS-free end-to-end" through YOLO26 dual assignment; the current
  contract is NMS-free through one-to-one query matching with no anchor grid.
- `status.md` treats `eval_pannuke.py` as the evaluation entry point; `AGENTS.md` makes
  `eval_lsp.py` the sole literature-facing evaluator.
- `benchmark.md` was later annotated with a contamination warning that contradicts its
  own earlier framing of the NuLite-DETR rows as a valid table, and calls the method
  "Haar wavelet downsampling with SE attention" where `ablation.md` found DB2 (and a
  bior2.2/db2 hybrid) best with Haar's shift invariance poor.
- Instance counts differ by design: polygon GT 65,848 vs dense-mask 66,654.
- Old config `main/pannuke.yaml` / 32 rays vs current `main/pannuke-thin-t8.yaml` /
  64 rays, 5 decoder layers, `detr_hd` 192, frozen-then-thawed NuLite oracle.
