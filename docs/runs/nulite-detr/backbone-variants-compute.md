# Backbone variants — parameters and compute

Batched forward at 1×3×256×256, FP32, measured from the r1 `last.pt` checkpoints.

| variant | params | params (state_dict) | GFLOPs | GFLOPs (oracle pass) |
|---|---:|---:|---:|---:|
| `fastvit_t8` | 6,196,173 | 7,218,152 | 16.69 | 7.68 |
| `fastvit_t12` | 10,031,133 | 11,068,418 | 24.97 | 13.90 |
| `fastvit_s12` | 11,951,005 | 12,988,290 | 26.58 | 14.70 |
| `fastvit_sa12` | 14,058,397 | 15,089,532 | 27.15 | 14.99 |
