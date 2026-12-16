# RayCastED v3 references and prior art

Status: reference note for `DESIGN.md`. Date: 2026-12-16.

## 1. Purpose

This note compares the v3 design with prior work.
Section 2 maps each v3 component to its closest prior work.
Section 3 lists the items that v3 must add or check.
Section 4 lists the references.

The v3 design is not a new mechanism in isolation.
Each component has a precedent.
The contribution is the combination of:
- one-to-one matched points with a cell partition instead of NMS,
- star-convex rays from the point and a separate class pass,
- no transformer decoder, no frozen oracle, and no foreground map.

## 2. Components and prior work

| v3 component | closest prior work | finding | status for v3 |
|---|---|---|---|
| Dense one-to-one with a matching cost of negative objectness plus a location term | OneNet, DeFCN | A classification cost in the matching cost is necessary for NMS-free output. A predicted location cost is better than a predefined location cost. FCOS with one-to-one matching and a location-only cost reaches 34.9 AP (37.7 AP with NMS). With a classification cost and a predicted location cost it reaches 38.9 AP without NMS. CenterNet reaches 34.9 AP against 35.0 AP for the one-to-many control. | The v3 cost matches this design. The location term must use the predicted point. Report the objectness score gap. |
| Cell ownership | SOLO | The cell that contains the object centre is responsible. SOLO uses centre sampling with multiple positives per GT. It uses a confidence threshold, top-500 selection, and NMS at inference. One cell serves one instance. | v3 is stricter. It uses one positive per GT and an argmax only. The same-cell limitation remains at about 1% of nuclei with an 8 px grid. |
| Rays from a point | PolarMask, StarDist, LSP-DETR | PolarMask predicts a centre and N polar distances, with Polar IoU loss and Polar Centerness. StarDist predicts per-pixel rays and uses NMS. | v3 uses the same ray representation with log-ray L1 and pIoU. The cell partition replaces NMS. |
| Context for the polygon | CPP-Net, PointNu-Net | Centroid-only features are insufficient for large nuclei. CPP-Net samples a point set instead of the centroid pixel, fuses with confidence weights, and adds a shape-aware perceptual loss. PointNu-Net uses keypoint heatmaps and peak extraction. | v3 patches cover the boundary. Test the sampled point set and the SAP loss as arms. |
| Point stage and matching | P2PNet, DPA-P2PNet, PromptNucSeg | Point proposals with one-to-one matching. PromptNucSeg adds a prompter from DPA-P2PNet and a SAM segmentor. PromptNucSeg reports bPQ 0.6924 and mPQ 0.5123 on PanNuke. | v3 keeps the point stage. It removes SAM and the frozen oracle. |
| Query-based centroids | ACFormer, PCTrans, PointFormer | These methods predict nuclei positions as a set with transformers. PointFormer reports 70.6% bPQ on PanNuke. | This is the competing paradigm. Check the evaluation protocol before any comparison. |
| Sparse one-to-one supervision | YOLOv10, H-DETR, Group DETR | One-to-one matching gives weak supervision. YOLOv10 trains a one-to-many head next to the one-to-one head and uses the one-to-one head at inference. | A contract-safe arm for pass 1. |
| Recent point and flow methods | NuNext, DINO-Nucleus | NuNext reports severe foreground-background imbalance for dense anchors and queries (foreground below 4.5% in more than 90% of PanNuke tiles). DINO-Nucleus predicts foreground, centre, and flow with an endpoint consistency loss. | Related work. The imbalance applies to v3 with 2.2% positive anchors. |

The reported bPQ and F1 values use different evaluators.
Use `eval_lsp.py` before any literature comparison.

## 3. Items to add or check

1. Score gap. OneNet reports that the score gap between the top and the second
   prediction separates NMS-free detection from duplicates. For each GT, report
   objectness(owner) minus objectness(best competitor). A small gap predicts the
   "two fires per nucleus" failure.
2. Matching cost balance. v3 uses negative objectness and 0.1 times L2 in
   pixels. Report the matching margin and vary alpha. Do not use the anchor
   position in the location term.
3. One-to-many auxiliary branch. Use a training-only one-to-many head as in
   YOLOv10 or H-DETR. Keep the one-to-one head at inference. This is the
   literature answer when pass-1 recall is low.
4. Sampled point set. CPP-Net samples a point set instead of the centroid pixel
   and fuses with confidence weights. Add this as an arm next to the square
   patch. Add the SAP loss as an arm if bSQ drops.
5. Objectness loss. DPA-P2PNet and P2PNet use weighted cross-entropy with
   background weight 0.4. Do not start with a background weight above 1. Test
   focal loss as a separate arm.

## 4. References

### 4.1 Point-based detection and assignment

- P2PNet: Rethinking Counting and Localization in Crowds: A Purely Point-Based
  Framework. Qingyu Song et al. ICCV 2021. https://arxiv.org/abs/2107.12746
- DPA-P2PNet: Deformable Proposal-Aware P2PNet for Accurate Point-Based Cell
  Detection. Zhongyi Shui et al. AAAI 2024. https://arxiv.org/abs/2303.02602
- OneNet: Towards End-to-End One-Stage Object Detection. Peize Sun et al.
  ICML 2021. https://arxiv.org/abs/2012.05780
- End-to-End Object Detection with Fully Convolutional Network. Jianfeng Wang
  et al. CVPR 2021. https://arxiv.org/abs/2012.03544
- YOLOv10: Real-Time End-to-End Object Detection. Ao Wang et al. NeurIPS 2024.
  https://arxiv.org/abs/2405.14458
- DETRs with Hybrid Matching. Ding Jia et al. CVPR 2023.
  https://arxiv.org/abs/2207.13080
- Fast DETR Training with Group-Wise One-to-Many Assignment. Qiang Chen et al.
  ICCV 2023. https://arxiv.org/abs/2207.13085

### 4.2 Grid assignment, boxes, and rays

- SOLO: Segmenting Objects by Locations. Xinlong Wang et al. ECCV 2020.
  https://arxiv.org/abs/1912.04488
- PolarMask: Single Shot Instance Segmentation with Polar Representation. Enze
  Xie et al. CVPR 2020. https://arxiv.org/abs/1909.13226
- Cell Detection with Star-convex Polygons. Uwe Schmidt et al. MICCAI 2018.
  https://arxiv.org/abs/1806.03535
- Objects as Points. Xingyi Zhou, Dequan Wang, Philipp Krahenbuhl. 2019.
  https://arxiv.org/abs/1904.07850
- FCOS: Fully Convolutional One-Stage Object Detection. Zhi Tian et al. ICCV
  2019. https://arxiv.org/abs/1904.01355

### 4.3 Nuclei segmentation and detection

- PointNu-Net: Keypoint-assisted Convolutional Neural Network for Simultaneous
  Multi-tissue Histology Nuclei Segmentation and Classification. Kai Yao et al.
  2021. https://arxiv.org/abs/2111.01557
- CPP-Net: Context-aware Polygon Proposal Network for Nucleus Segmentation.
  Shengcong Chen et al. IEEE TIP 2023. https://arxiv.org/abs/2102.06867
- PromptNucSeg: Unleashing the Power of Prompt-driven Nucleus Instance
  Segmentation. Zhongyi Shui et al. ECCV 2024.
  https://arxiv.org/abs/2311.15939
- Affine-Consistent Transformer for Multi-Class Cell Nuclei Detection. Huang et
  al. ICCV 2023. https://arxiv.org/abs/2310.14154
- PCTrans: Position-Guided Transformer with Query Contrast for Biological
  Instance Segmentation. Qi Chen et al. ICCVW 2023.
  https://openaccess.thecvf.com/content/ICCV2023W/BIC/html/Chen_PCTrans_Position-Guided_Transformer_with_Query_Contrast_for_Biological_Instance_Segmentation_ICCVW_2023_paper.html
- PointFormer: Keypoint-Guided Transformer for Simultaneous Nuclei Segmentation
  and Classification in Multi-Tissue Histology Images. IEEE TIP 2025.
  https://pubmed.ncbi.nlm.nih.gov/40323744/
- LSP-DETR: Efficient and Scalable Nuclei Segmentation in Whole-Slide Images.
  Matej Pekar et al. 2026. https://arxiv.org/abs/2601.03163
- NuNext: Reframing Nucleus Detection as Next-Point Detection. Zhongyi Shui et
  al. 2026. https://arxiv.org/abs/2603.07098
- DINO-Nucleus: Multi-Level Self-Supervised Features for Nucleus Instance
  Segmentation. Mohammad Sarhangzadeh et al. 2026.
  https://arxiv.org/abs/2611.09133

### 4.4 Evaluation

- `HANDOVER.md` and `docs/diag/` for the measured v2 baseline.
