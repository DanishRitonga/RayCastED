# Diagnostics and closed ablations — consolidated record

This file consolidates the Tier-1 diagnostic notes and the closed single-fold ablation records that previously lived in separate documents. Each section refers back to its original document. The originals remain in the repository for full detail: per-tissue tables, probe scripts, and logs.

Everything here is **single fold, single seed** and predates the 3-fold CV. The 3-fold numbers are in `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`, and those are the numbers to cite. The material below is the mechanism analysis that explains them.

The protocol for every number below is `eval_lsp` on the held-out fold, with dense parquet ground truth, the raw `nc+1` argmax, no confidence threshold, and no NMS. A number that came from a contaminated historical run is labelled as such.

---

## 1. The failure that the architecture addresses

Sources: `docs/diag/query-classification-failures-2026-10-28.md`, `docs/diag/foreground-map-not-used-2026-11-01.md`, and `docs/diag/undocumented-findings-2026-10-30.md`.

The measurements used the then-current models (train34, train36, and train50). The dominant error is **not** duplicate ownership and **not** missing geometry. It is the foreground/empty decision. Many nuclei have a best raw query polygon with IoU > 0.5 against the ground truth, but the empty logit is larger than every class logit.

Failure cohorts for train50 T8 on held-out fold3: matched 6,929, `good_suppressed_bg` 1,163, and unmatched predictions 1,262. The full-fold audit found 8,782 suppressed nuclei.

### 1.1 What was ruled out

| hypothesis | evidence |
|---|---|
| A duplicate query takes the slot | Only 8.4% of suppressed GTs have another foreground query within 8 px. |
| The query is placed in the wrong cell | Forcing a query onto the exact GT centroid raises firing only from 8.1% to 14.3%. |
| Oracle evidence is missing | The seed median is 0.768 at suppressed GT centroids, and it is >0.5 for 73.4%. |
| Gradient starvation | Suppression persists with no measurable gradient deficit. |
| Cross-attention starvation | **100.0%** of suppressed query rows have at least 1 of 16 samples inside the nucleus. Suppressed nuclei have a *higher* inside-fraction than matched nuclei. |
| Size confounding alone | Regressing out log area makes the clustering *worse* (0.665 → 0.644) and halves small-nucleus recall. |
| Representation ceiling | A balanced linear probe on the exact proposal features reaches AUC 0.912 (0.892 size-controlled). The trained head reaches AUC 0.849. More capacity does not help. |
| Local-maxima query selection | The result is 52.9–162.8 peaks per image for 22.8 nuclei per image. |

The decision is already made at the **encoder proposal layer**. Suppressed queries are at approximately −3.0 at that layer and never recover across the decoder layers. The verdict is therefore committed before decoder refinement, which is why polygon refinement cannot rescue it.

The suppression is usually decisive, not a near tie. The best good-query foreground-minus-empty margin has a median of −2.3, and only 12.6% of cases are above −0.5.

### 1.2 The seed map gives real information, but only in a small region

The oracle map contains genuine nucleus evidence, but only **at the exact nucleus centre**:

- The seed median is 0.768 at the GT centroid, and it is >0.5 for 73.4% of cases.
- At the grid-cell centre, the same scalar has AUC 0.503. The 3×3 local maximum has AUC 0.515. Multi-scale patches give 0.494–0.526, and the combination gives 0.544. These values compare with 0.722 for the content features.
- `content + seed` equals `content` to three decimal places.

A grid query at a distance up to approximately 12.8 px has lost the signal. Centroid regression from a map patch works well (mean error 0.797 px, median 0.502 px). However, only 44.1% of GTs have a local maximum within 6 px.

Two further facts constrained every later design:

- **Weights are not the problem.** The seed column already has 2.1–3.5 times its fair weight: 0.131 at the encoder and 0.221 at the decoder, against a fair share of 0.062. More weight on an uninformative value amplifies noise.
- **Local maxima are the wrong operator** for this target. The training target is a per-instance normalized EDT with a peak of 1 for every nucleus, independent of size. Elongated nuclei therefore have ridges, and touching nuclei are discontinuous. Connected components cut spurious proposals by approximately 12 times, but coverage collapses: GT coverage is 0.464 at τ>2 and 0.123 at τ>4.
- **Oracle-off costs −0.0281 bPQ.** In train34, zeroing the oracle at inference changed 0.6325 to 0.6044, with bSQ −0.0160, `no_good_polygon` +887, `matched` −1,216, and suppression only +342. The map is necessary, but its effect is geometric, not detection-related.

### 1.3 Firewalled supervision — the recurring failure mode

Every attempt to route the map or an auxiliary signal into the decision was bypassed by the optimizer:

| attempt | outcome |
|---|---|
| nucleus conditional-DN class embed (train35) | 0.6302. The answer hides in `denoising_class_embed`: swapping that row costs −7.88 logits, while the DN token and seed contribute exactly 0.000. |
| CDN token-only (train37) | 0.6251, null |
| real→DN attention opened (train38) | collapsed by epoch 20 |
| Cayley-STRING RoPE (train39) | 0.6301, null. Zeroing positions costs −0.033, so positions matter, but replacing absolute PE adds nothing. |
| `DenseAuxHead` | never reached `predict` |
| `detr_map_modulation` + `seed_in_content_pooled` (train47) | perturbs content by 1–2%, inside ±0.002. Stopped. |
| seed as an extra classifier column | one scalar among 257 features. One-to-one Hungarian never penalises neglect of it. |

### 1.4 Where the matching rule lets suppression through

`RayCastHungarianMatcher.forward` in LSP mode computes `cost = cost_class + cost_xy + cost_radial + 9999·(¬inside)` with `pred_sel = p_scores[:, g_cls]`. **The empty column never participates in matching.** The inside gate is binary geometry. A query with an excellent polygon but a negative class logit can still win the match. The best-IoU query for a suppressed GT has a margin of −2.264, against +9.447 for a matched query. That is the structural reason the loss never sees the empty-versus-foreground decision for well-formed nuclei. Adding the empty column to `cost_class` in the additive row-constant form is the one matcher change that moved a cohort in the designed direction (section 3.2).

### 1.5 Consequence for the shipped design

The map is kept because it improves geometry as a fourth deformable level. It is not kept because the head reads it. See `docs/diag/foreground-map-not-used-2026-11-01.md` for the inference probes and section 4.3 for the training-side confirmation. The ownership decision is supported by the margin pair (section 3.3), which is the largest measured effect in the programme.

---

## 2. Decoder geometry — closed

Source: `docs/runs/nulite-detr/t12-decoder-grid-results.md` (2026-11-10).

The study used six T12 variants, each with 332 epochs and one key changed. All results were re-verified on a fresh machine, and every digit reproduced.

| variant | params | bPQ | ΔbPQ | note |
|---|---:|---:|---:|---|
| base (`ndl 5`, `hd 192`, groups 5) | 10.03M | 0.6372 | — | control |
| `detr_ndl: 4` | 9.94M | 0.6369 | −0.0003 | |
| `detr_ndl: 6` | 10.12M | 0.6362 | −0.0010 | |
| `shared_layer_groups: 2` | 9.54M | 0.6363 | −0.0009 | |
| `shared_layer_groups: 0` (distinct) | 11.02M | 0.6355 | −0.0017 | best precision 0.8347 |
| `detr_hd: 128` | 9.00M | 0.6340 | −0.0032 | |
| `detr_hd: 256` | 11.34M | 0.6363 | −0.0009 | best macro mPQ 0.4621 |

The parameters are unique parameters, measured from each checkpoint. `state_dict()` totals are approximately 1.0M larger for shared-layer configurations because aliased layers are listed twice. Never quote file sizes or state-dict sizes as parameter counts.

The total spread is 0.0032 bPQ. No variant clears +0.002 on both bPQ and macro bPQ. The T8 ranking does **not** transfer to T12: `ndl6` gives +0.0036 on T8 and −0.0010 on T12, while `hd128` gives −0.0004 on T8 and −0.0032 on T12. Decoder geometry is exhausted. The ranking is not stable enough to justify a change, so the shipped setting stays.

Query density was settled separately. 400 grid queries (grid 0.05) and 900 queries (grid 0.033, train9) were a wash, and 900 produced more spurious fires.

---

## 3. Matcher and ownership objective

### 3.1 Soft inside gate — rejected

Source: `docs/runs/nulite-detr/soft-inside-gate-results.md` (2026-11-11).

`train56_soft-inside` used `detr_matcher_soft_inside` with frozen w=20 and p=2, for 332 epochs at 10.03M parameters. Held-out results: bPQ 0.6345 (**−0.0027**, past the −0.002 reject line), bDQ −0.0023, macro bPQ −0.0018, and F1 −0.0030. Cohorts: matched −26, suppressed −14, `no_good_polygon` +30, and unmatched predictions +73. The targeted cohort moved in the right direction, but two larger effects cancelled it, and recall was flat.

The diagnostic that closed this axis was the flip rate. It was almost independent of w: 28.6% at w=2 and 25.4% at w=1000. This is not a tunable softness knob. It is a structural change in which query a GT may select. **The inside gate is not the binding constraint.**

### 3.2 Empty-column cost — swept and closed

Sources: `docs/runs/nulite-detr/empty-column-cost-results.md` and `docs/runs/nulite-detr/empty-column-cost-conditional-results.md`.

The additive row-constant empty-column cost (`train57_empty-cost`, λ=1.0) gave these results:

| metric | value | Δ vs control |
|---|---:|---:|
| bPQ | 0.6391 | **+0.0019** |
| bDQ | — | +0.0034 |
| bSQ | — | +0.0005 |
| mPQ | — | +0.0036 |
| macro bPQ | — | +0.0012 |
| macro mPQ | — | −0.0009 |
| F1 | — | +0.0027 |
| P / R | — | −0.0014 / +0.0062 |

Cohorts: matched **+102**, suppressed **−118**, `no_good_polygon` +19, `wrong_type` +50, unmatched −4, and raw +94. This is the first matcher arm whose cohort movement matches its design. It converts suppressed nuclei into matches without adding output. It still misses the pre-registered bar of +0.002 on both bPQ and macro bPQ, so it was **not adopted**.

λ=2.0 (`train58_empty-cost-l2`) gives bPQ 0.6360 (−0.0012). The response is non-monotone, and `good_suppressed_bg` improves by only 12. The pre-registered stopping rule fired, and the λ sweep is closed. λ=1 is the best point and is still below the bar.

Conditional mode (`train59_empty-cond`) renormalizes the class cost over {class, ∅}. It gives bPQ 0.6365 (−0.0007) with suppression **+78**. The designed cohort moves in the wrong direction. Making the class cost scale-free turns a recall-side fix into a precision-side one. The useful shape is the additive row-constant form, and that axis is fully swept.

### 3.3 The margin pair — the largest measured effect

Source: `docs/runs/nulite-detr/margin-term-split-results.md` (2026-11-17).

`nomargin`, which sets both `detr_seg_fg_margin_weight` and `detr_viable_owner_fg_weight` to 0, costs **−0.0083 bPQ** on fold3. Across three folds it costs **−0.0085 ± 0.0006** (see the CV document). The pair has two terms:

- `L_seg_fg_margin` (0.5) is evidence-gated. It applies to matched queries only. Its weight is a 3×3 `grid_sample` of `sigmoid(seed)` at the predicted centroid, within ±4 px. The loss is the hinge `ReLU(1 + z_∅ − z_true)`.
- `L_viable_owner_fg` (0.5) is ungated. It applies to every matched query with detached pIoU ≥ 0.5, and uses `softplus(1 + z_∅ − z_true)`.

| arm | bPQ | Δ | macro bPQ | macro mPQ | P | R |
|---|---:|---:|---:|---:|---:|---:|
| control (train52) | 0.6372 | — | 0.6566 | 0.4618 | 0.8270 | 0.7724 |
| segonly (train64) | 0.6373 | +0.0001 | 0.6574 | 0.4628 | 0.8425 | 0.7584 |
| viableonly (train65) | 0.6354 | −0.0018 | 0.6562 | 0.4574 | 0.8408 | 0.7574 |
| nomargin (train63) | 0.6289 | **−0.0083** | 0.6507 | 0.4576 | 0.8756 | 0.7271 |

Neither term is necessary by itself. Both are inside the ±0.002 band. The pair is necessary in a super-additive way: the single removals sum to −0.0017, while the joint removal is −0.0083 (approximately 5 times larger). This is one requirement implemented twice. Both single removals move the operating point in the same way (P +0.014, R −0.014, F1 flat). The cohort shift is the whole mechanism: −452 matched, +457 suppressed, and −456 unmatched predictions. The pair does not add raw recall. It stops the one-to-one head from letting a good polygon die in the empty column.

Both terms stay at 0.5. If the pair were simplified, `seg_fg_margin` is the defensible survivor. It is gated by the frozen oracle's own seed map, so it answers the documented failure that the head ignores the seed. `viable_owner_fg` is a reweighted duplicate of the ∅-column objective. That is a preference inside noise, not a measured difference.

---

## 4. Foreground-map consumers

Source: `docs/runs/nulite-detr/fg-map-ablation-plan.md` and `docs/runs/nulite-detr/fg-map-ablation-results.md`.

The map has four consumers. Only one touches the decision, and two are inactive configuration in every shipped recipe.

| # | knob | path | decision? |
|---|---|---|---|
| 1 | `detr_seed_in_content` | seed logit concatenated to the score head (`score_in = hd+1`) | yes. It is the only one. |
| 2 | `detr_seed_level` | map projected as a fourth deformable level | no (geometry) |
| 3 | `detr_hybrid_peaks` | local maxima as queries. Inert: read only under `query_selection: hybrid`, and all recipes use `grid`. | no |
| 4 | `seed_map_target` + `lambda_seg` | L1 to the InstanSeg EDT built in collate. Inert by default; `lambda_seg` is forced to 0 in the frozen branch. | no |

Single-fold fold3 results (control `train52_fastvit-t12` 0.6372):

| arm | change | bPQ | Δ | reading |
|---|---|---:|---:|---|
| `nocontent` | `detr_seed_in_content: false` | 0.6365 | −0.0007 | The map is not necessary for the decision. |
| `noseedlevel` | `detr_seed_level: false` | 0.6332 | **−0.0040** | The fourth level matters for geometry and for whether the head commits. |
| `fgcentroid` | centroid-potential oracle | 0.6387 | +0.0015 | Corpus-wide 3-fold: −0.0038. Not adopted. |
| `seedloss` | `detr_seed_map_loss: true` (additive) | 0.6343 | −0.0029 | Direct EDT supervision makes the model more conservative. |

The 3-fold confirmation is in the CV document: `noseedlevel` −0.0038 ± 0.0006, `nocontent` +0.0009 ± 0.0020 (null, sign flips), and `seedloss` −0.0030 ± 0.0003.

The pre-registered rules and verdicts are these. The `nocontent` null fired, so the map is not necessary for the foreground/empty decision. The `noseedlevel` drop fired. No arm cleared the +0.002 adoption bar. `fgcentroid-wide` was never trained, because rule 1 already showed that the decision path is not where the map matters.

The map's contribution is **geometric**: approximately 0.004 bPQ through the fourth deformable level. Its influence on the foreground decision is below measurement resolution. A cleaner centroid target shifts the operating point toward recall without improving PQ. Direct supervision of the map does not help. The manuscript therefore uses only the binary foreground–background plateau map and keeps the centroid map as a future-work pointer.

---

## 5. Cross-cutting lessons

1. **The validator is not a result.** In every arm above, the validator bPQ ranking disagreed with the held-out ranking. `noseedlevel` was the best validator model and cost 0.004 on the held-out fold. `empty-cost` λ=2 reversed the result. The `best.pt` sweep lost 0.0014. Validator numbers are trajectory diagnostics.
2. **Coherent cohort movement is necessary evidence.** Some arms failed despite the right aggregate direction: the soft inside gate and the conditional empty cost. They failed because the designed cohort moved the wrong way or was cancelled by a larger cohort. Read the cohorts, not only bPQ.
3. **Effects of approximately 0.003 bPQ are resolvable only when paired.** The paired-delta sd of a consistent arm across folds is 0.0003–0.0006, against 0.0036–0.0054 for a single run. This is why the 3-fold design is used for mechanism claims.
4. **Firewalled supervision is the dominant failure mode of this model family.** When an auxiliary signal does not enter the matching cost or the decisive logit, the optimizer discards it. The signal can be informative, but it has no effect.
5. **Nothing here touches `wrong_type`.** The `wrong_type` cohort (974 of 8,917 at audit scale) is unchanged by every matcher, margin, and map arm. It is the one failure cohort that no mechanism above addresses.
