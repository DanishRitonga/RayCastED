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

## 4. Decision

The plan Section 10.2 primary value is argmax-only binary F1 on fold3 with
`best.pt`.

| item | value |
|---|---:|
| run A binary F1 | 0.8348 |
| run B binary F1 | 0.8256 |
| gap, A minus B | +0.0092 |
| pass band | 0.010 or less |
| verdict | pass |

FastViT-T12 passes the backbone test. The pass margin is 0.0008. The `last.pt`
gap is +0.0041. The result is therefore not an artifact of best-checkpoint
selection.

The pass is narrow. These values come from one seed. The plan sets the thresholds
as a pre-registered choice, not as a measured noise level.

### 4.1 TinyNeXt-S arm

The same pass band applies to the comparison with run A.

| checkpoint | A binary F1 | C binary F1 | gap, A minus C | band |
|---|---:|---:|---:|---|
| best.pt | 0.8348 | 0.8182 | +0.0165 | unclear |
| last.pt | 0.8274 | 0.8187 | +0.0088 | pass |

TinyNeXt-S is in the unclear band at `best.pt` and in the pass band at
`last.pt`. Against FastViT-T12 the `best.pt` gap is +0.0074.

TinyNeXt-S has 4.96 M model parameters. That is 10.8 times fewer than ConvNeXt-S
and 2.1 times fewer than FastViT-T12. It has higher precision and lower recall
than both arms. Its multiclass F1 is close to the other arms, 0.6572 against
0.6596 and 0.6557.

## 5. Limits and next steps

- The primary gap is 0.0008 below the pass boundary. Run both arms with a second
  seed before a strong claim.
- FastViT has higher argmax-only duplicates on `best.pt`, 0.0428 against 0.0340.
  Under NMS it has fewer duplicates, 0.0085 against 0.0103. The extra points are
  close neighbours that NMS removes.
- FastViT has higher precision and lower recall on `best.pt`.
- TinyNeXt-S has a checkpoint-sensitive gap: +0.0165 at `best.pt` and +0.0088 at
  `last.pt`. Its recall is lower than both other arms.
- TinyNeXt-S uses timm 1.0.32 and a non-ImageNet normalization. The A and B
  checkpoints still load under 1.0.32, but the training environments differ.
- This is one rotation. Add r2 and r3 only after the seed check.
- The next design step is v3 pass 2, the point to star-convex polygon head. Run
  it on the chosen backbone.

## 6. Artifacts and reproduction

Weights:

- `output/v3/p2pnet-convnext/weights/{best,last}.pt`
- `output/v3/p2pnet-fastvit/weights/{best,last}.pt`
- `output/v3/p2pnet-tinynext/weights/{best,last}.pt`

Evaluation JSON:

- `output/v3/eval/p2pnet-convnext-best.json`
- `output/v3/eval/p2pnet-convnext-last.json`
- `output/v3/eval/p2pnet-fastvit-best.json`
- `output/v3/eval/p2pnet-fastvit-last.json`
- `output/v3/eval/p2pnet-tinynext-best.json`
- `output/v3/eval/p2pnet-tinynext-last.json`

Training:

```bash
scripts/train_p2pnet_backbone.sh convnext
scripts/train_p2pnet_backbone.sh fastvit
scripts/train_p2pnet_backbone.sh tinynext
```

Test readout:

```bash
uv run python -m raycasted.evals.eval_p2pnet_test \
  --weights output/v3/p2pnet-convnext/weights/best.pt \
  --split-dir output/v3/transformed/test --which ema --device 0 \
  --output output/v3/eval/p2pnet-convnext-best.json
```

Use the same command for the FastViT and TinyNeXt arms and for `last.pt`.

## 7. References

- `docs/v3/PLAN.md`
- `docs/v3/DESIGN.md`
- DPA-P2PNet. AAAI 2024. Shui et al.
- PromptNucSeg. ECCV 2024. arXiv:2311.15939. Shui et al.
