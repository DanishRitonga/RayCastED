# v3 pass 2 design: point-prompted star-convex polygons

Status: initial version implemented. Date: 2026-12-19.

Implementation: `raycasted/model/polygon_head.py`, the pass-2 path in
`P2PNetModel`, config `main/pannuke-p2pnet-fastvit-pass2.yaml`, runner case
`fastvit_pass2`, the v3 branch in `eval_lsp.py` and `tests/test_p2pnet_pass2.py`.
The first run keeps dp and the neighbor channel off.
The pass-2 validation reports per-image bPQ and mPQ when `p2pnet_val_parquet`
is set. The metrics use the `eval_lsp.py` protocol.
The readout runs on the first epoch, each epoch that is a multiple of
`p2pnet_pq_every`, and the final epoch. The config sets `p2pnet_pq_every` to 5.
The `best.pt` fitness is the mean of bPQ and mPQ.
A head-only run freezes the point stage. It trains only `p1_conv` and
`polygon_head`. The config is `main/pannuke-p2pnet-fastvit-pass2-headonly.yaml`.
It uses ray and pIoU weights of 0.25 and a learning rate of 5e-4.

## 1. Scope and goal

Pass 2 turns the pass-1 points into star-convex polygons. It keeps the pass-1
point detector and adds a polygon head. Inference stays one forward pass and one
end-to-end training stage. Each output is a point, 64 rays and a class. The
class comes from pass 1. Pass 2 predicts shape only and has no empty class.

## 2. Backbone and pass-1 control

Use FastViT-T12 for the first pass-2 runs.

FastViT-T12 fold-3 `best.pt` readouts, seed 42:

| backbone | binary F1 | precision | recall | multiclass F1 |
|---|---:|---:|---:|---:|
| ConvNeXt-S | 0.8348 | 0.8543 | 0.8161 | 0.6596 |
| FastViT-T12 | 0.8256 | 0.8598 | 0.7940 | 0.6557 |
| TinyNeXt-S | 0.8182 | 0.8795 | 0.7650 | 0.6572 |

The reason is recall. Pass 2 cannot recover a nucleus that pass 1 missed. The
recall difference is a direct bPQ ceiling. FastViT-T12 is 0.0288 above
TinyNeXt-S in recall and has a higher binary F1. Keep TinyNeXt-S as the edge
row and ConvNeXt-S as the upper bound.

Pass-1 warm-start checkpoint: `output/v3/p2pnet-fastvit/weights/best.pt`
(seed 42). The seed-43 checkpoint is the fallback.

## 3. Shared features and sampling

Pass 2 shares the pass-1 FastViT-T12 backbone and the SimpleFPN. The FPN outputs
P2, P3 and P4 at strides 4, 8 and 16, with 256 channels. Add one stride-2 level
P1:

- P1 = 1x1 conv on `F.interpolate(P2, scale_factor=2)`.
- P1 is 128x128 on a 256 px tile. Start with 64 channels.

For each point p in pixels, sample three fixed windows with `grid_sample`:

| level | stride | window | window size in pixels |
|---|---:|---:|---:|
| P1 | 2 | 32x32 | 64x64 |
| P2 | 4 | 16x16 | 64x64 |
| P3 | 8 | 8x8 | 64x64 |

The P1 window covers large nuclei. The P3 window gives context. All sampling is
differentiable in p.

Also pass these inputs:

- the pass-1 MSD ROI vector at the point's anchor (256 channels),
- a point embedding: a small MLP on the normalized (x, y).

Optional ablations, off in the first run:

- a neighbor channel with Gaussian marks at the K nearest other points,
- a bounded centroid residual dp: 2 values, tanh scaled to plus or minus 2 px.

## 4. Polygon head

First head:

- Encode each patch with a small CNN: 3 layers, 64 channels, 3x3, ReLU.
- Resize and fuse the three scales with a 1x1 conv.
- Add the MSD ROI vector and the point embedding.
- A two-layer MLP outputs 64 log-radii. Rays are positive (softplus).
- Expected cost: about 0.3 to 0.8 M parameters.

Fallback if fold-2 bSQ is low on small or elongated nuclei: ray-casting. For
each of the 64 angles, sample the P1 feature along the ray at D distances (2 to
32 px), run a 1D conv and regress the boundary distance.

Start without dp and without the neighbor channel. Add them only if an ablation
shows a need.

## 5. Targets and loss

The dataset returns labels `[class, cx, cy, rays]`, normalized by the crop size,
with 64 rays. The augmentations already transform the polygons. Pass 2 uses the
same transformed label.

Supervise pass 2 on matched points only. Pass 1's Hungarian matching gives the
matched (anchor, GT) pairs for each image.

For one matched pair:

- p is the matched predicted point in pixels.
- The matched GT polygon is `(gt_xy, gt_rays)` from `batch['bboxes']`.
- Build pixel vertices with `_normed_rays_to_vertices(gt_xy_px, gt_rays_norm,
  crop_size, ray_cos, ray_sin)`.
- Compute the target rays from p with `analytical_gt_rays(p.detach(),
  gt_vertices, ray_cos, ray_sin, crop_size)`. This yields normalized ray lengths
  from the predicted point to the GT boundary along the 64 angles. The target is
  well defined when p is inside the GT polygon.
- Ray loss: `_log_space_ray_loss(pred_rays_norm, target_rays)`.
- Add `-log(polar_iou_torch(pred_rays_norm, gt_rays_norm))`.

A matched point outside the GT polygon is skipped. Use `_points_inside_star` to
flag it and log the count. Unmatched points get no polygon loss.

The point is detached for the target computation. The sampling at p stays
differentiable, so the loss can also move the point head through the shared
features. The pass-1 loss is unchanged.

Loss weights: the v2 gains (`l1` 14, `piou` 3) do not transfer because the v2
loss is normalized differently. Calibrate against the pass-1 loss. At the
start, the pass-1 loss is about 0.02 to 0.05 per batch. Start with a small
pass-2 weight and check the gradient magnitudes and the loss balance.

Loss names with aux off: `cls_loss`, `reg_loss`, `ray_loss`, `piou_loss`.

## 6. Training integration

Extend `P2PNetModel` with a `pass2` flag and the polygon head.

- `forward(images, return_features=False)` keeps the pass-1 outputs. With
  `pass2` and `return_features`, it also returns the FPN features, P1 and the
  pass-1 ROI features needed for sampling.
- `loss(batch)`: run pass 1, run the Hungarian matching, then run pass 2 on the
  matched points only. Return the total loss and the four loss items.
- Inference: add `predict_polygons(images)`. Keep points whose raw argmax
  selects a real class. Gather their anchor features, sample the patches at
  those points, run the polygon head, and return polygons in pixels, labels and
  scores. The class decision stays in pass 1. The polygon head has no empty
  class. There is one forward graph and one loss. The only selection is the
  pass-1 argmax, which the existing contract already uses.

Warm start:

- Load the pass-1 FastViT-T12 seed-42 checkpoint. Load the pass-1 keys only
  (`strict=False`) and initialize the polygon head randomly.
- The run is a joint fine-tune. It is not a separate training stage.
- A frozen pass-1 run is allowed for development only. Freeze pass 1, train the
  polygon head on fold 2, and check the ray target and the head fit.
- The final run is joint.

Config: `main/pannuke-p2pnet-fastvit-pass2.yaml` with `p2pnet_pass2: true`.
Runner case: `fastvit_pass2`. Old checkpoints load with a class default
`pass2 = False`.

## 7. Evaluation

`raycasted/evals/eval_lsp.py` is the literature-facing evaluator. It currently
loads the NuLite-DETR interface. Add a v3 inference branch:

- Load the v3 checkpoint with `torch.load(..., weights_only=False)`. Use the
  `ema` weights, as in the point readout.
- Call `model.predict_polygons(images)`. Get polygons in pixels
  `[cx, cy, 64 rays]`, labels and scores.
- Reuse `ParquetGT`, the rasterisation and the PQ code. Do not change the
  evaluator protocol.
- Report bPQ, mPQ, bDQ and bSQ per image, per tissue and for the whole fold.
  Also report the point F1 and the duplicate rate for context.

Compare with LSP-DETR (bPQ 0.675, mPQ 0.482), the v2 control (0.6362, 0.4590)
and the pass-1 point F1.

## 8. Experiments and order

1. Unit tests. Cover the ray target from an interior point, the ray loss and
   pIoU, the polygon head forward and gradient, and check that the polygon head
   has no empty class.
2. Frozen pass-1 diagnostic on fold 2. Check the target computation and the
   head fit before joint training.
3. Joint fold-2 development from the pass-1 checkpoint. Monitor the point F1
   against the baseline and bSQ.
4. Fold-3 readout with `eval_lsp.py`.
5. Fold-2 ablations, one at a time: P1 off, dp on, neighbor channel on, patch
   CNN against ray-casting, loss weights.
6. Rotations r2 and r3 after the fold-1 result is stable.
7. Edge variant: TinyNeXt-S. Swap only the backbone, input channels and
   normalization in the config.

## 9. Risks and open questions

- Pass-1 recall is the bPQ ceiling. FastViT-T12 recall is 0.7940 at fold-3
  `best.pt`.
- Small nuclei: the median radius is about 3.8 px at 256. P1 is required. Check
  the small-nucleus bSQ cohort.
- Point outside the GT polygon: the matched point can be off-centre. The target
  rays are defined only inside the GT. Skip those pairs and report the count.
- Off-centre prompts: any interior point gives a valid star polygon, but the
  rays are less uniform. Add the bounded dp only if bSQ shows a need.
- Head capacity and overfitting: compare fold-2 bSQ with the train bSQ.
- Joint training can degrade the point head. Monitor point detF1 per epoch. Keep
  the pass-1 loss weight. Consider a short frozen pass-2 warm-up.
- Contacts: there is no neighbor context in the first run. Use the neighbor
  channel ablation if contact bSQ is low.
- Inference count: pass 2 runs on the fired points only. The count varies per
  image. Export to ONNX or TensorRT needs a fixed max count or a padded set.
  This is a deploy step.
- The v2 bSQ was about 0.80 with a transformer decoder and the seed map. The
  pass-2 target is bSQ at least 0.80. The full bPQ is bDQ times bSQ. Measure bDQ
  on fold 3.

## 10. Files

- `raycasted/model/p2pnet_model.py`: P1, polygon head, pass-2 loss and the
  inference path.
- `raycasted/training/trainer.py`: pass-2 loss names.
- `raycasted/evals/eval_lsp.py`: v3 inference branch.
- `main/pannuke-p2pnet-fastvit-pass2.yaml`.
- `tests/test_p2pnet_pass2.py`.
- `scripts/train_p2pnet_backbone.sh`: runner cases `fastvit_pass2` and
  `fastvit_pass2_headonly`.
- `raycasted/training/point_validator.py`: optional per-image bPQ and mPQ.
- `main/pannuke-p2pnet-fastvit-pass2.yaml`: sets `p2pnet_val_parquet` and
  `p2pnet_pq_every`. It prints bPQ and mPQ in the terminal table. It selects
  `best.pt` by `0.5 * (bPQ + mPQ)`.
- `main/pannuke-p2pnet-fastvit-pass2-headonly.yaml`: freezes the point stage
  and trains only the pass-2 head.
