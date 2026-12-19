# v3 backbone test: ConvNeXt-S, FastViT-T12 and TinyNeXt-S

Status: complete. Date: 2026-12-19.
This document records the step-1 backbone test from `PLAN.md`.

## 1. Purpose

The test answers one question. Can FastViT-T12 replace the ConvNeXt-S backbone
for point detection on PanNuke?

Run A uses ConvNeXt-S and is the control. Run B uses FastViT-T12 and is the
treatment. The two runs differ only in the backbone and the FPN input channels.
Run C uses TinyNeXt-S and tests how small the point stage can be.

## 2. Setup

### 2.1 Data

Rotation r1, the `pannuke123` split:

| split | fold | tiles |
|---|---|---:|
| train | fold1 | 2,656 |
| val | fold2 | 2,523 |
| test | fold3 | 2,722 |

The ETL tiles are in `output/v3/transformed`. The test readout uses fold3 only.
This is one fold, not a three-fold average.

### 2.2 Recipe

| item | value |
|---|---|
| epochs | 200 |
| batch | 16 |
| image size | 256 px |
| optimizer | AdamW, betas (0.9, 0.999) |
| learning rate | 2e-4 |
| weight decay | 1e-4 |
| scheduler | MultiStepLR, milestone 100, gamma 0.1 |
| EMA | 0.99, constant |
| gradient clip | 0.1 |
| seed | 42 |
| anchors | 8 px grid, 1,024 anchors |
| FPN | 3 outputs at strides 4, 8 and 16, 256 channels |
| loss | cross-entropy with background weight 0.4, MSE point 5e-3 |
| matching | Hungarian, cost = -p_class + 0.1 * L2_px |
| trainer | `raycasted.training.trainer.RayCastTrainer` |

The model uses a timm backbone with `features_only=True`, deformable point
proposals and multi-scale decoding. It uses no Ultralytics code.

The control config is `main/pannuke-p2pnet-convnext.yaml`. The treatment config
is `main/pannuke-p2pnet-fastvit.yaml`. The tiny config is
`main/pannuke-p2pnet-tinynext.yaml`. The data config is `main/pannuke-etl.yaml`.
The runner is `scripts/train_p2pnet_backbone.sh`.

Measured parameter counts:

| arm | backbone | backbone parameters | model parameters |
|---|---|---:|---:|
| A | ConvNeXt-S | 49.5 M | 53.56 M |
| B | FastViT-T12 | 6.5 M | 10.37 M |
| C | TinyNeXt-S | 1.12 M | 4.96 M |

### 2.3 Deviations from the plan

- The plan used the external PromptNucSeg clone and its trainer. These runs use
  the in-repo standalone trainer.
- The reproduction gate in plan Section 10.1 compares run A with the released
  `pannuke123` checkpoint. That gate does not apply to the in-repo trainer.
- The in-repo dataset augmentations differ from `pannuke123.py`.
  - The released config has operations that the in-repo set lacks. The set is
    ColorJitter, RandomGridShuffle, Downscale (0.5x, p=0.15), ZoomBlur and
    GaussNoise.
  - The released ShiftScaleRotate uses shift 0.3 and scale 0.1 at p=0.5. The
    in-repo run uses translate 0.1 and scale 0.7 to 1.3. The in-repo translate
    is weaker. The in-repo scale range is wider.
  - The in-repo set uses stain jitter, flips and rot90.
- Run C uses timm 1.0.32 and its own input normalization. The mean is 0.50196
  and the std is 0.0039216. Runs A and B use timm 1.0.28 and ImageNet
  normalization.
- The model, loss, optimizer, scheduler and EMA match the released recipe.

### 2.4 Checkpoint selection

`best.pt` is selected on fold2 by the mean of argmax-only binary F1 and
multiclass F1, using the EMA weights. The fold3 readout evaluates the EMA
weights of `best.pt`. The `last.pt` readout is secondary.

The CSV epoch column is one-indexed. The checkpoint stores the zero-indexed
epoch.

## 3. Results

### 3.1 Validation selection

| arm | best epoch | best fitness | last epoch | last fitness |
|---|---:|---:|---:|---:|
| A ConvNeXt-S | 61 | 0.7557 | 200 | 0.7461 |
| B FastViT-T12 | 60 | 0.7471 | 200 | 0.7418 |
| C TinyNeXt-S | 189 | 0.7430 | 200 | 0.7418 |

Fitness is `(detF1 + clsF1) / 2` under argmax-only inference on fold2.

### 3.2 Fold-3 readout, best.pt

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | A | 0.8543 | 0.8161 | 0.8348 | 0.6777 | 0.6430 | 0.6596 | 0.0340 |
| argmax | B | 0.8598 | 0.7940 | 0.8256 | 0.6793 | 0.6345 | 0.6557 | 0.0428 |
| argmax | C | 0.8795 | 0.7650 | 0.8182 | 0.7014 | 0.6194 | 0.6572 | 0.0331 |
| released | A | 0.8724 | 0.8102 | 0.8402 | 0.6963 | 0.6354 | 0.6641 | 0.0103 |
| released | B | 0.8882 | 0.7872 | 0.8347 | 0.7033 | 0.6260 | 0.6618 | 0.0085 |
| released | C | 0.9009 | 0.7584 | 0.8236 | 0.7203 | 0.6092 | 0.6594 | 0.0078 |

### 3.3 Fold-3 readout, last.pt

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | A | 0.8785 | 0.7820 | 0.8274 | 0.6995 | 0.6026 | 0.6464 | 0.0278 |
| argmax | B | 0.8830 | 0.7712 | 0.8233 | 0.7030 | 0.5991 | 0.6460 | 0.0268 |
| argmax | C | 0.8818 | 0.7640 | 0.8187 | 0.7048 | 0.6139 | 0.6552 | 0.0317 |
| released | A | 0.8923 | 0.7760 | 0.8301 | 0.7134 | 0.5945 | 0.6467 | 0.0089 |
| released | B | 0.8984 | 0.7653 | 0.8265 | 0.7191 | 0.5932 | 0.6487 | 0.0075 |
| released | C | 0.9016 | 0.7575 | 0.8233 | 0.7215 | 0.6048 | 0.6567 | 0.0078 |

### 3.4 Second-seed readout

Run B seed 43 and run C seed 43, fold 3, EMA. B43 is run B seed 43. C43 is run C
seed 43.

Best.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | B43 | 0.8705 | 0.7870 | 0.8266 | 0.6895 | 0.6199 | 0.6525 | 0.0369 |
| argmax | C43 | 0.8706 | 0.7759 | 0.8205 | 0.7043 | 0.6110 | 0.6516 | 0.0371 |
| released | B43 | 0.8942 | 0.7801 | 0.8332 | 0.7109 | 0.6117 | 0.6570 | 0.0079 |
| released | C43 | 0.8942 | 0.7687 | 0.8267 | 0.7246 | 0.6012 | 0.6534 | 0.0083 |

Last.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | B43 | 0.8854 | 0.7668 | 0.8218 | 0.7085 | 0.5978 | 0.6470 | 0.0279 |
| argmax | C43 | 0.8712 | 0.7760 | 0.8209 | 0.7019 | 0.6124 | 0.6521 | 0.0367 |
| released | B43 | 0.9015 | 0.7603 | 0.8249 | 0.7233 | 0.5907 | 0.6483 | 0.0073 |
| released | C43 | 0.8944 | 0.7686 | 0.8268 | 0.7206 | 0.6019 | 0.6533 | 0.0083 |

### 3.5 Seed means

Means are argmax-only binary F1 on fold 3.

| arm | checkpoint | seed 42 | seed 43 | mean | spread |
|---|---|---:|---:|---:|---:|
| B FastViT-T12 | best.pt | 0.8256 | 0.8266 | 0.8261 | 0.0010 |
| C TinyNeXt-S | best.pt | 0.8182 | 0.8205 | 0.8194 | 0.0023 |
| B FastViT-T12 | last.pt | 0.8233 | 0.8218 | 0.8226 | 0.0015 |
| C TinyNeXt-S | last.pt | 0.8187 | 0.8209 | 0.8198 | 0.0022 |

### 3.6 Auxiliary-head readouts

Fold 3, EMA. The control is the FastViT-T12 seed-42 baseline. The `aux` arm is
the fixed-weight one-to-many head. The `prog` arm is the ProgLoss bundle.

Best.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | control | 0.8598 | 0.7940 | 0.8256 | 0.6793 | 0.6345 | 0.6557 | 0.0428 |
| argmax | aux | 0.8703 | 0.7698 | 0.8170 | 0.7006 | 0.5976 | 0.6433 | 0.0378 |
| argmax | prog | 0.8609 | 0.7821 | 0.8196 | 0.6756 | 0.6077 | 0.6394 | 0.0438 |
| released | control | 0.8882 | 0.7872 | 0.8347 | 0.7033 | 0.6260 | 0.6618 | 0.0085 |
| released | aux | 0.8963 | 0.7630 | 0.8243 | 0.7241 | 0.5897 | 0.6475 | 0.0071 |
| released | prog | 0.8917 | 0.7750 | 0.8292 | 0.7022 | 0.5985 | 0.6454 | 0.0078 |

Last.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | control | 0.8830 | 0.7712 | 0.8233 | 0.7030 | 0.5991 | 0.6460 | 0.0268 |
| argmax | aux | 0.8774 | 0.7636 | 0.8165 | 0.7061 | 0.5900 | 0.6406 | 0.0333 |
| argmax | prog | 0.8771 | 0.7653 | 0.8174 | 0.7029 | 0.5919 | 0.6410 | 0.0344 |
| released | control | 0.8984 | 0.7653 | 0.8265 | 0.7191 | 0.5932 | 0.6487 | 0.0075 |
| released | aux | 0.9001 | 0.7573 | 0.8226 | 0.7266 | 0.5825 | 0.6436 | 0.0069 |
| released | prog | 0.9000 | 0.7589 | 0.8235 | 0.7245 | 0.5848 | 0.6447 | 0.0075 |

Both arms lower recall and multiclass F1 against the control. The `prog` arm
recovers part of the `aux` loss but stays below the control.

### 3.7 TinyNeXt ProgLoss readout

Fold 3, EMA. The control is the TinyNeXt-S seed-42 baseline. `prog` is the
ProgLoss bundle.

Best.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | control | 0.8795 | 0.7650 | 0.8182 | 0.7014 | 0.6194 | 0.6572 | 0.0331 |
| argmax | prog | 0.8692 | 0.7645 | 0.8135 | 0.6983 | 0.6120 | 0.6508 | 0.0425 |
| released | control | 0.9009 | 0.7584 | 0.8236 | 0.7203 | 0.6092 | 0.6594 | 0.0078 |
| released | prog | 0.8997 | 0.7580 | 0.8228 | 0.7242 | 0.6021 | 0.6553 | 0.0078 |

Last.pt:

| mode | arm | bin P | bin R | bin F1 | mcls P | mcls R | mcls F1 | duplicate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| argmax | control | 0.8818 | 0.7640 | 0.8187 | 0.7048 | 0.6139 | 0.6552 | 0.0317 |
| argmax | prog | 0.8683 | 0.7647 | 0.8132 | 0.6947 | 0.6104 | 0.6481 | 0.0423 |
| released | control | 0.9016 | 0.7575 | 0.8233 | 0.7215 | 0.6048 | 0.6567 | 0.0078 |
| released | prog | 0.8989 | 0.7583 | 0.8226 | 0.7199 | 0.6014 | 0.6531 | 0.0078 |

The bundle lowers binary and multiclass F1 against the control. The duplicate
rate is higher. The `last.pt` duplicate is 0.0423. That is an unregistered
check. The pre-registered duplicate guard applies to `best.pt` only.

## 4. Decision

The plan Section 10.2 primary value is argmax-only binary F1 on fold3 with
`best.pt`.

| item | value |
|---|---:|
| run A binary F1 | 0.8348 |
| run B binary F1, seed 42 | 0.8256 |
| run B binary F1, seed 43 | 0.8266 |
| run B mean over two seeds | 0.8261 |
| gap, A minus B mean | +0.0087 |
| pass band | 0.010 or less |
| verdict | pass |

FastViT-T12 passes the backbone test at both seeds and at the two-seed mean.
The seed-42 gap is +0.0092. The two-seed mean gap is +0.0087. The `last.pt`
mean gap is +0.0049. The result is therefore not an artifact of best-checkpoint
selection.

The pass is narrow. Run A has one seed only. The run B seed spread is 0.0010 at
`best.pt` and 0.0015 at `last.pt`. The plan sets the thresholds as a
pre-registered choice, not as a measured noise level.

### 4.1 TinyNeXt-S arm

The same pass band applies to the comparison with run A.

| checkpoint | A binary F1 | C seed 42 | C seed 43 | C mean | gap, A minus C mean | band |
|---|---:|---:|---:|---:|---:|---|
| best.pt | 0.8348 | 0.8182 | 0.8205 | 0.8194 | +0.0154 | unclear |
| last.pt | 0.8274 | 0.8187 | 0.8209 | 0.8198 | +0.0077 | pass |

TinyNeXt-S is in the unclear band at `best.pt` and in the pass band at
`last.pt` on the two-seed mean. Against FastViT-T12 the `best.pt` mean gap is
+0.0067.

TinyNeXt-S has 4.96 M model parameters. That is 10.8 times fewer than ConvNeXt-S
and 2.1 times fewer than FastViT-T12. It has higher precision and lower recall
than both arms. Its multiclass F1 is close to the other arms, 0.6572 against
0.6596 and 0.6557.

### 4.2 Auxiliary-head arms

The Section 12.3 decision rule applies to each bundle.

| arm | delta, best.pt | duplicate, best.pt | cap | guard | outcome |
|---|---:|---:|---:|---|---|
| FastViT fixed aux | -0.0086 | 0.0378 | 0.0528 | holds | unclear |
| FastViT ProgLoss | -0.0060 | 0.0438 | 0.0528 | holds | unclear |
| TinyNeXt ProgLoss | -0.0047 | 0.0425 | 0.0431 | holds | unclear |

None of the arms passes. The delta is below zero in all three. Adoption requires
`delta >= +0.010`. The formal unclear rule would call for a seed-43 pair, but the
negative sign makes adoption unlikely.

At `last.pt` the TinyNeXt ProgLoss duplicate rate is 0.0423 and the delta is
-0.0055. That is an unregistered secondary check. The pre-registered duplicate
guard applies to `best.pt` only.

## 5. Limits and next steps

- Run A has one seed. The second seeds cover run B and run C only. The FastViT
  mean gap is 0.0013 below the pass boundary.
- FastViT has higher argmax-only duplicates on `best.pt`, 0.0428 against 0.0340.
  Under NMS it has fewer duplicates, 0.0085 against 0.0103. The extra points are
  close neighbours that NMS removes.
- FastViT has higher precision and lower recall on `best.pt`.
- TinyNeXt-S has a checkpoint-sensitive gap: +0.0154 at `best.pt` and +0.0077 at
  `last.pt` on the two-seed mean. Its recall is lower than both other arms.
- The seed spread is 0.0010 for run B and 0.0023 for run C at `best.pt`.
- TinyNeXt-S uses timm 1.0.32 and a non-ImageNet normalization. The A and B
  checkpoints still load under 1.0.32, but the training environments differ.
- This is one rotation. Add r2 and r3 only after the seed check.
- The aux one-to-many arm is pre-registered in `PLAN.md` Section 12. The
  controls are FastViT-T12 0.8256 and TinyNeXt-S 0.8182. The duplicate caps are
  0.0528 and 0.0431.
- The fixed-weight FastViT aux arm finished at fold-3 `best.pt` 0.8170 against
  the control 0.8256. The delta is -0.0086, in the unclear band. The duplicate
  rate is 0.0378 against the cap 0.0528.
- The FastViT ProgLoss bundle finished at fold-3 `best.pt` 0.8196 against the
  control 0.8256. The delta is -0.0060, in the unclear band. The duplicate rate
  is 0.0438 against the cap 0.0528. The bundle is the schedule plus the aux-CE
  topk scale, so the result attributes to the bundle.
- The TinyNeXt ProgLoss bundle finished at fold-3 `best.pt` 0.8135 against the
  control 0.8182. The delta is -0.0047, in the unclear band. The duplicate rate
  is 0.0425 against the cap 0.0431, so the guard holds. The `last.pt` readout is
  delta -0.0055 and duplicate 0.0423. That is an unregistered check. The
  pre-registered duplicate guard applies to `best.pt` only.
- The next design step is v3 pass 2, the point to star-convex polygon head. Run
  it on the chosen backbone.

## 6. Artifacts and reproduction

Weights:

- `output/v3/p2pnet-convnext/weights/{best,last}.pt`
- `output/v3/p2pnet-fastvit/weights/{best,last}.pt`
- `output/v3/p2pnet-tinynext/weights/{best,last}.pt`
- `output/v3/p2pnet-fastvit-seed43/weights/{best,last}.pt`
- `output/v3/p2pnet-tinynext-seed43/weights/{best,last}.pt`
- `output/v3/p2pnet-fastvit-aux/weights/{best,last}.pt`
- `output/v3/p2pnet-fastvit-prog/weights/{best,last}.pt`
- `output/v3/p2pnet-tinynext-prog/weights/{best,last}.pt`

Evaluation JSON:

- `output/v3/eval/p2pnet-convnext-best.json`
- `output/v3/eval/p2pnet-convnext-last.json`
- `output/v3/eval/p2pnet-fastvit-best.json`
- `output/v3/eval/p2pnet-fastvit-last.json`
- `output/v3/eval/p2pnet-tinynext-best.json`
- `output/v3/eval/p2pnet-tinynext-last.json`
- `output/v3/eval/p2pnet-fastvit-seed43-best.json`
- `output/v3/eval/p2pnet-fastvit-seed43-last.json`
- `output/v3/eval/p2pnet-tinynext-seed43-best.json`
- `output/v3/eval/p2pnet-tinynext-seed43-last.json`
- `output/v3/eval/p2pnet-fastvit-aux-best.json`
- `output/v3/eval/p2pnet-fastvit-aux-last.json`
- `output/v3/eval/p2pnet-fastvit-prog-best.json`
- `output/v3/eval/p2pnet-fastvit-prog-last.json`
- `output/v3/eval/p2pnet-tinynext-prog-best.json`
- `output/v3/eval/p2pnet-tinynext-prog-last.json`

Training:

```bash
scripts/train_p2pnet_backbone.sh convnext
scripts/train_p2pnet_backbone.sh fastvit
scripts/train_p2pnet_backbone.sh tinynext
scripts/train_p2pnet_backbone.sh fastvit 43
scripts/train_p2pnet_backbone.sh tinynext 43
scripts/train_p2pnet_backbone.sh fastvit_aux
scripts/train_p2pnet_backbone.sh fastvit_prog
scripts/train_p2pnet_backbone.sh tinynext_prog
```

Test readout:

```bash
uv run python -m raycasted.evals.eval_p2pnet_test \
  --weights output/v3/p2pnet-convnext/weights/best.pt \
  --split-dir output/v3/transformed/test --which ema --device 0 \
  --output output/v3/eval/p2pnet-convnext-best.json
```

Use the same command for the FastViT and TinyNeXt arms, their `seed43` and `prog`
runs, and for `last.pt`.

## 7. References

- `docs/v3/PLAN.md`
- `docs/v3/DESIGN.md`
- DPA-P2PNet. AAAI 2024. Shui et al.
- PromptNucSeg. ECCV 2024. arXiv:2311.15939. Shui et al.
