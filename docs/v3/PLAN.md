# v3 step 1: point-detection backbone test (ConvNeXt-S against FastViT-T12)

Status: planned. Date: 2026-12-18. No run in this plan has started.

## 1. Purpose

This plan answers one question. Can FastViT-T12 replace the DPA-P2PNet backbone
for point detection on PanNuke?

The v3 design builds its point stage on FastViT features (`DESIGN.md`, Section 4.1). No measurement supports that choice. This plan measures it before any v3 change.

This plan does not test the one-to-many training head. That head is the next step after run B.

## 2. Runs

| Run | Role | Backbone | Parameter estimate |
|---|---|---|---|
| A | Control. Reproduce the released PromptNucSeg prompter. | ConvNeXt-S | about 54 M |
| B | Test. Change only the backbone. | FastViT-T12 | about 10 M |

The parameter values are estimates from the layer sizes. Record the measured
count of each model with `sum(p.numel() for p in model.parameters())`.

## 3. What "reproduce exactly" means here

The DPA-P2PNet paper reports results on CoNSeP, BCData and a private PD-L1
dataset. Its default trunk is ResNet-50. I found no public training code for
the paper and no PanNuke result from the paper.

Run A therefore uses the public implementation. It is the `prompter` directory
of the PromptNucSeg repository at commit `fce029082bf2`. That implementation
differs from the paper in three points:

- The backbone is ConvNeXt-S.
- The dataset recipe is PanNuke.
- An auxiliary foreground-mask branch from PromptNucSeg is present.

Both runs remove the auxiliary mask branch. That branch is not part of
DPA-P2PNet, and v3 has no foreground map. Run A therefore differs from the
paper model in two points: the backbone and the dataset. Run B changes only
the backbone.

## 4. What stays fixed in both runs

Model, from `prompter/models/dpa_p2pnet.py`:

- An FPN with 3 outputs at strides 4, 8 and 16. Each output has 256 channels.
- Anchors at the centres of an 8 px grid. A 256 px tile has 1,024 anchors.
- Deformable point proposals. A two-layer MLP predicts an offset in pixels
  from the stride-4 sample at the anchor.
- Multi-scale sampling of the 3 pyramid levels at the moved point.
- A 3x3 convolution from 768 to 256 channels.
- Two MLPs of type FC-ReLU-Dropout-FC with dropout 0.1. They output 2
  coordinates and 6 class logits.
- No mask head and no second FPN. The auxiliary mask branch is off.

Loss, from `prompter/criterion.py` and `prompter/matcher.py`:

- One-to-one Hungarian matching with `cost = -p_class + 0.1 * L2_distance_px`.
- Cross-entropy with weight 0.4 for the background class.
- Squared point error with weight 5e-3. The loss divides by the number of GT
  points.
- No mask loss. The auxiliary mask branch is off in both runs.

Training, from `prompter/main.py` and `prompter/config/pannuke123.py`:

- AdamW with weight decay 1e-4. Gradient clipping at 0.1.
- Learning rate 1e-4, multiplied by the total batch size and divided by 8.
  With one process and batch 16, the learning rate is 2e-4.
- Batch 16 per process. 200 epochs. The learning rate becomes 0.1 times its
  value at epoch 100.
- An EMA of the weights with decay 0.99. The EMA resets during the first 5
  epochs.
- Seed 42.
- The augmentations of `pannuke123.py`, unchanged.

Data:

- Rotation r1. Train on fold 1 (2,656 tiles). Validate on fold 2 (2,523
  tiles). Test on fold 3 (2,722 tiles). This is the `pannuke123` split of the
  released repository.
- Fold 1 gives 166 iterations per epoch at batch 16. 200 epochs give 33,200
  iterations.
- Ground-truth points follow the released rule. A point is the integer
  centroid of the largest contour of one instance mask. Its class is the type
  map value at that point.

## 5. What changes in run B

| Item | Run A | Run B |
|---|---|---|
| Backbone | ConvNeXt-S with ImageNet weights | FastViT-T12 with ImageNet weights (`fastvit_t12.apple_in1k`) |
| FPN input channels | 96, 192, 384, 768 | 64, 128, 256, 512 |
| timm version | One version, prefer 1.0.28 | Same as run A |

Use one timm version for both runs. Prefer timm 1.0.28 because it has both
backbones. If the released code cannot run on 1.0.28, use the newest version
that runs the released code and also has FastViT-T12, for both runs. Do not
import a bundled or vendored timm. Patch the clone if the released code pins
timm 0.6.13. Confirm that `convnext_small` and `fastvit_t12` both load from the
chosen version before run A. Keep all other values equal to `pannuke123.py`.

## 6. Evaluation

### 6.1 Inference modes

| Mode | Rule | Use |
|---|---|---|
| Released protocol | Keep a point when its class argmax is a nucleus class. Then apply 12 px point NMS. | Reproduction |
| Argmax-only | Keep a point when its class argmax is a nucleus class. Do not apply NMS. | The v3 contract and the duplicate rate |

### 6.2 Metric definitions

The definitions follow `prompter/engine.py` and `prompter/utils.py`.

- Match radius: 12 px.
- Matching: sort the retained points by class probability. Each point then
  takes the nearest unmatched GT point inside the radius.
- Binary P, R and F1: ignore the classes. P is TP divided by the number of
  retained points. R is TP divided by the number of GT points. F1 is the
  harmonic mean of P and R.
- Multiclass P, R and F1: compute each value for the 5 classes. Use only the
  points and the GT points of one class at a time. Then take the mean over
  the 5 classes.
- Duplicate rate: for each GT point, count the retained points within 12 px.
  The duplicate rate is the share of GT points with two or more such points.

### 6.3 Readout table

Report this table for each run.

| Inference mode | Binary P, R, F1 | Multiclass P, R, F1 | Duplicate rate |
|---|---|---|---|
| Released protocol | report | report | report |
| Argmax-only | report | report | report |

### 6.4 Weights and fold

- Evaluate on fold 3.
- Primary weights: `best.pth`. Select it by the arithmetic mean of binary F1
  and multiclass F1 on fold 2: `(bF1 + mF1) / 2`.
- Compute both values under argmax-only inference. Do not use the NMS protocol
  for selection.
- The two terms have equal weight. Binary F1 is usually the larger value.
- Secondary weights: the EMA weights of the last epoch in `latest.pth`.

## 7. Reference values

| Source | Detection P | Detection R | Detection F1 | Note |
|---|---|---|---|---|
| PromptNucSeg paper, Table 2 | 0.82 | 0.85 | 0.84 | Mean of three folds. The table compares segmentation methods, so the values describe the full pipeline. |
| v2 control `train52_fastvit-t12` | 0.8270 | 0.7724 | 0.7987 | Fold 3. Polygon-based, with a different matching rule. |
| Released `pannuke123` prompter checkpoint | measure | measure | measure | Trained with the auxiliary mask branch. Step 4 in Section 8. |

The paper also reports classification P, R and F1 for each class. The
Neoplastic class has P 0.70, R 0.72 and F1 0.71. The paper does not report one
aggregate classification value.
Do not compare rows that use different protocols.

## 8. Steps

1. Environment. Create a separate environment for the released code. It must
   satisfy the README requirements: torch 2.0.1, mmcv and mmdet. Do not change
   the environment of this repository.
2. Clone. Clone PromptNucSeg at commit `fce029082bf2`. Do not copy its code
   into this repository.
3. Data export. Export the three parquet files into the layout of the released
   pipeline. Write the images, the instance maps, the type maps and the three
   point files. Use the released point rule.
4. Released checkpoint. Download the released `pannuke123` prompter
   checkpoint. It contains mask head weights. Evaluate it with the mask branch
   switched on. Dump its raw output on fold 3. Fill the last row of Section 7.
5. Run A. Start from the `prompter` directory:

   ```
   python main.py --config pannuke123.py --output_dir pannuke123_convnext --model-ema
   ```

   Apply the fix for defect 1 in Section 9. Apply the mask branch switch from
   Section 13 before the start.
6. Reproduction check. Compare run A with the released checkpoint (Section
   10.1).
7. Run B. Apply the changes in Section 5. Train with the same command and the
   same number of processes.
8. Evaluation. Dump the raw output of each run on fold 3. For each tile, save
   the 1,024 points and their 6 class probabilities. Compute the readout table
   of Section 6.3 for each run.
9. Results. Write the tables and the decision in
   `docs/v3/RESULTS-p2pnet-backbone.md`.

## 9. Known defects and risks

| # | Item | Fact | Action |
|---|---|---|---|
| 1 | `start_eval` | `prompter/main.py` reads `args.start_eval` at line 210. No file defines it. Training stops with an error after the first epoch. | Add `--start-eval` with default 0 to `parse_args()` before run A. |
| 2 | README command | The README names the config `dpa_pannuke123.py`. The repository at the pinned commit contains `pannuke123.py`. | Use `pannuke123.py`. |
| 3 | Mask branch switch | The constructor sets `with_mask` to `False`, but the code ignores it. The mask head is always built and always computed. | Gate the mask head, the `pred_masks` output and `loss_mask` on `with_mask`. Use `False` in both runs. |
| 4 | `SyncBatchNorm` | Only the mask head uses it. Both runs build no mask head. | A plain start should work. I have not tested this. |
| 5 | Learning rate | The code scales it with the total batch size. | Use the same number of processes for both runs. |
| 6 | Environment | The environment of this repository has no mmcv, no mmdet and no pytorch-toolbelt. | Use the separate environment from step 1. |
| 7 | Seeds | Each run uses one seed. The seed noise of this model is unknown. | Apply the rule in Section 10.2. |
| 8 | Unconstrained points | DPA-P2PNet does not confine its points to cells. Duplicate points are possible without NMS. | Report the duplicate rate. Do not add a rule in this plan. |
| 9 | timm version | A bundled or pinned timm 0.6.13 can shadow the installed package. FastViT-T12 needs a newer timm. | Use one timm version for both runs. Patch the clone if the released code pins 0.6.13. |

## 10. Decision rules

### 10.1 Reproduction check for run A

- Compare binary F1 under the released protocol on fold 3.
- Run A passes if its value is within 0.010 of the value of the released
  checkpoint.
- The released checkpoint was trained with the auxiliary mask branch. Run A is
  trained without it.
- PromptNucSeg reports a gain of 0.004 PQ from that branch on CPM-17. It does
  not report the effect on detection F1.
- If run A fails, do not interpret run B. Check the environment, the data
  export and the learning rate first.

### 10.2 Backbone test

- Primary value: binary F1 under argmax-only inference on fold 3, with
  `best.pth`.
- Gap = F1 of run A minus F1 of run B.
- Pass: gap is 0.010 or less. FastViT-T12 is viable for the v3 point stage.
- Unclear: the gap is above 0.010 and up to 0.020. Repeat both runs with a
  second seed. Decide with the mean of the two seeds.
- Fail: the gap is above 0.020. Test a larger backbone or a stride-2 level
  before v3 uses FastViT-T12.

The thresholds are a pre-registered choice, not a measured noise level.

## 11. Not in this plan

- The other two rotations. Add them only after a pass, when a result must be
  cited.
- Polygon metrics such as bPQ and mPQ. These runs output points and classes
  only.
- The v3 changes: binary objectness, cell confinement and pass 2. These are deferred until the point stage is validated.
- The one-to-many training head. It follows run B. See Section 12.
- ResNet-50, the default trunk of the paper. Add it as an extra run only if a
  paper-exact control is required.

## 12. One-to-many auxiliary training head

This section pre-registers the auxiliary one-to-many arm. The runs use the same
data, recipe and seed 42 as their controls.

### 12.1 What the arm tests

The model adds two separate auxiliary MLP heads on the same ROI features:
`aux_cls_head` and `aux_reg_head`. Each GT assigns its `topk = 4` nearest
anchors to the auxiliary heads. The nearest GT wins an anchor conflict. The
auxiliary loss is cross-entropy over all anchors plus MSE on assigned anchors.
Its weight is 0.5.

The main one-to-one head is unchanged. Its Hungarian targets, class loss and
point loss are the same as the control. The number of positive targets on the
main head does not change.

This arm tests whether auxiliary one-to-many supervision improves the shared
features and the main one-to-one head. It does not test more positives on the
main head. That is a different variant and needs a separate pre-registration.

Inference is unchanged. The inference contract stays one-to-one. The auxiliary
heads run only in `loss`.

### 12.2 Arms and controls

| arm | control | treatment | control fold-3 argmax binF1 | control duplicate |
|---|---|---|---:|---:|
| V | FastViT-T12 seed 42 | FastViT-T12 aux seed 42 | 0.8256 | 0.0428 |
| T | TinyNeXt-S seed 42 | TinyNeXt-S aux seed 42 | 0.8182 | 0.0331 |

The controls are the `best.pt` EMA fold-3 readouts in
`docs/v3/RESULTS-p2pnet-backbone.md`.

Treatment configs:

- `main/pannuke-p2pnet-fastvit-aux.yaml`
- `main/pannuke-p2pnet-tinynext-aux.yaml`

Runner cases: `fastvit_aux` and `tinynext_aux`.

### 12.3 Decision rule

Primary value: argmax-only binary F1 on fold 3 with `best.pt` (EMA).

Let `delta = aux F1 - control F1`. A positive delta means the auxiliary head
improves the arm.

| outcome | rule |
|---|---|
| pass, adopt the aux head | delta >= +0.010 and the duplicate guard holds |
| unclear | -0.010 < delta < +0.010 |
| fail, drop the aux head | delta <= -0.010 or the duplicate guard fails |

The 0.010 threshold is the Section 10.2 threshold. A drop of 0.010 or more is a
fail for adoption.

On the unclear outcome, run seed 43 for both the treatment and its control.
Adopt the aux head only if the two-seed mean delta is at least +0.010 and the
duplicate guard holds.

Duplicate-rate guard: the treatment duplicate rate at `best.pt` must not exceed
its control by more than 0.010 absolute. The concrete caps are:

| arm | control duplicate | cap |
|---|---:|---:|
| V FastViT-T12 | 0.0428 | 0.0528 |
| T TinyNeXt-S | 0.0331 | 0.0431 |

The duplicate rate is the share of GT points with two or more retained points
within 12 px. This matches Section 6.2. If the unclear outcome goes to a second
seed, the two-seed mean duplicate rate must hold the same guard.

Report binary P/R/F1, multiclass P/R/F1 and the duplicate rate for the
argmax-only and released modes.

### 12.4 Constraints

- The inference contract does not change. A point is retained only when the raw
  argmax selects a nucleus class. There is no NMS.
- Do not change the main head targets or the matching.
- Do not mix the aux-arm result with the backbone decision.

### 12.5 ProgLoss variants (FastViT and TinyNeXt)

The fixed-weight aux arm of Section 12.3 ran on FastViT-T12 seed 42. Its fold-3
`best.pt` readout is 0.8170 against the control 0.8256. The delta is -0.0086,
inside the unclear band. The duplicate guard holds, 0.0378 against the cap
0.0528.

The FastViT ProgLoss arm ran as well. Its fold-3 `best.pt` readout is 0.8196
against the control 0.8256. The delta is -0.0060, inside the unclear band. The
duplicate guard holds, 0.0438 against the cap 0.0528. The `last.pt` readout is
0.8174, delta -0.0082.

The new arm tests the ProgLoss schedule plus the aux-CE scale on the same two
heads. It is a separate arm and not a rerun of Section 12.3.

The arm changes two inputs at once: the o2o/o2m loss-weight schedule and the
aux class loss division by `topk`. A result therefore measures the bundle, not
the schedule alone. A pass does not isolate the schedule from the aux class
scale. If the bundle passes, a follow-up arm can separate them.

Treatment: `main/pannuke-p2pnet-fastvit-prog.yaml`. Runner case:
`fastvit_prog`.

The model applies these changes when `p2pnet_progloss` is true:

- The o2o loss weight is 0.2 at the first training epoch and rises linearly to
  0.9 at the last epoch.
- The o2m loss weight is 0.8 at the first training epoch and falls linearly to
  0.1 at the last epoch.
- The weights update once per epoch from `epoch / (epochs - 1)`.
- The aux class loss is divided by `p2pnet_aux_topk` (4) before the o2m weight.
  The aux point loss is not divided.
- The main head targets, the matching and the inference contract do not change.

Control: FastViT-T12 seed 42 baseline, fold-3 `best.pt` argmax binary F1 0.8256,
duplicate 0.0428. Duplicate cap 0.0528.

Decision rule: use Section 12.3 with `delta = bundle F1 - control F1`. Adopt
only if `delta >= +0.010` and the duplicate guard holds. If the unclear band
triggers a second seed, run seed 43 for the treatment and the control.

TinyNeXt arm: treatment `main/pannuke-p2pnet-tinynext-prog.yaml`, runner case
`tinynext_prog`. Control: TinyNeXt-S seed 42 baseline, fold-3 `best.pt` argmax
binary F1 0.8182, duplicate 0.0331. Duplicate cap 0.0431. The bundle and the
decision rule are the same as for FastViT.

The TinyNeXt arm is pre-registered separately because the backbone dynamics
differ. It ran after the FastViT result was recorded.

The TinyNeXt ProgLoss arm ran. Its fold-3 `best.pt` readout is 0.8135 against
the control 0.8182. The delta is -0.0047, inside the unclear band. The duplicate
guard holds, 0.0425 against the cap 0.0431. For `last.pt` only, the delta is
-0.0055 and the duplicate is 0.0423. That is an unregistered check. The
pre-registered duplicate guard applies to `best.pt` only.

## 13. Work to write before training

| Item | Proposed path | Status |
|---|---|---|
| Data export from the parquet files | `scripts/export_pannuke_p2pnet.py` | not written |
| Raw output dump and point evaluation | `raycasted/evals/eval_points.py` | not written |
| Run B config and backbone loader | `prompter/config/pannuke123_fastvit.py` in the clone | not written |
| Mask branch switch in the released code | `prompter/models/dpa_p2pnet.py`, `prompter/criterion.py` and `prompter/utils.py` in the clone | not written |
| Checkpoint selection by `(bF1 + mF1) / 2` under argmax-only | `prompter/main.py` in the clone | not written |
