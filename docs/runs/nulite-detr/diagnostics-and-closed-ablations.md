# Diagnostics and closed ablations — consolidated record

This file consolidates the Tier-1 diagnostic notes and the closed single-fold
ablation records that previously lived in separate documents. Each section
points back to its original document; the originals remain in the repository for
full detail (per-tissue tables, probe scripts, logs).

Everything here is **single fold, single seed** and predates the 3-fold CV. The
3-fold numbers live in `docs/runs/nulite-detr/cv3fold-and-ablation-results.md`
and are the ones to cite; the material below is the mechanism analysis that
explains them.

Protocol in every number below: `eval_lsp`, held-out fold, dense parquet GT,
raw `nc+1` argmax, no confidence threshold, no NMS. Where a number came from a
contaminated historical run it is labelled as such.

---

## 1. The failure the architecture is built around

Sources: `docs/diag/query-classification-failures-2026-10-28.md`,
`docs/diag/foreground-map-not-used-2026-11-01.md`,
`docs/diag/undocumented-findings-2026-10-30.md`.

Measured on the then-current models (train34 / train36 / train50), the dominant
error is **not** duplicate ownership and **not** missing geometry. It is the
foreground/empty decision: nuclei whose best raw query polygon already has
IoU > 0.5 with the GT nevertheless get an empty logit larger than every class
logit.

Failure cohorts (train50 T8, held-out fold3): matched 6,929 / `good_suppressed_bg`
1,163 / unmatched predictions 1,262 (full-fold audit: 8,782 suppressed nuclei).

### 1.1 What was ruled out

| hypothesis | evidence |
|---|---|
| Duplicate queries stealing the slot | only 8.4% of suppressed GTs have another foreground query within 8 px |
| Query placed in the wrong cell | forcing a query onto the exact GT centroid lifts firing only 8.1% → 14.3% |
| Missing oracle evidence | seed median 0.768 at suppressed GT centroids, >0.5 for 73.4% |
| Gradient starvation | suppression persists with no measurable gradient deficit |
| Cross-attention starvation | **100.0%** of suppressed query rows have ≥1 of 16 samples inside the nucleus; suppressed nuclei see a *higher* inside-fraction than matched ones |
| Size confounding alone | regressing out log area makes the clustering *worse* (0.665 → 0.644) and halves small-nucleus recall |
| Representation ceiling | balanced linear probe on the exact proposal features reaches AUC 0.912 (0.892 size-controlled) vs the trained head at 0.849 — more capacity does not help |
| Local-maxima query selection | 52.9–162.8 peaks/image for 22.8 nuclei/image |

Where the decision is made: suppressed queries are already ≈ −3.0 at the
**encoder proposal layer** and never recover across the decoder layers. The
verdict is committed before decoder refinement, which is why polygon
refinement cannot rescue it.

The suppression is usually decisive, not a near tie: the best good-query
foreground-minus-empty margin has median −2.3, and only 12.6% sit above −0.5.

### 1.2 The seed map's information is real but localised

The oracle map carries genuine nucleus evidence, but only *at the exact
nucleus centre*:

- seed median 0.768 at the GT centroid, >0.5 for 73.4%;
- at the grid-cell centre the same scalar has AUC 0.503, 3×3 local-max 0.515,
  multi-scale patches 0.494–0.526, combined 0.544 — against 0.722 for the
  content features;
- `content + seed` equals `content` to three decimals.

A grid query up to ~12.8 px away has lost the signal. Consistently, centroid
regression from a map patch works well (mean error 0.797 px, median 0.502) but
only 44.1% of GTs have a local maximum within 6 px.

Two further facts that constrained every later design:

- **Weights are not the problem.** The seed column is already weighted 2.1–3.5×
  above a fair share (encoder 0.131, decoder 0.221 of the mean content row
  norm, fair share 0.062). More weight on an uninformative value amplifies
  noise.
- **Local maxima are the wrong operator** for this target: the training target
  is a per-instance normalised EDT (peak 1 for every nucleus regardless of
  size), so elongated nuclei have ridges and touching nuclei are
  discontinuous. Connected components cut spurious proposals ~12× but coverage
  collapses (GT covered 0.464 at τ>2, 0.123 at τ>4).
- **Oracle-off costs −0.0281 bPQ** (train34, oracle zeroed at inference:
  0.6325 → 0.6044, bSQ −0.0160, `no_good_polygon` +887, `matched` −1,216,
  suppression only +342). The map is load-bearing, but *geometrically*, not for
  detection.

### 1.3 Firewalled supervision — the recurring failure mode

Every attempt to route the map or an auxiliary signal into the decision was
bypassed by the optimiser:

| attempt | outcome |
|---|---|
| nucleus conditional-DN class embed (train35) | 0.6302; the answer hides in `denoising_class_embed` (swapping that row costs −7.88 logits) while the DN token and seed contribute exactly 0.000 |
| CDN token-only (train37) | 0.6251, null |
| real→DN attention opened (train38) | collapsed by epoch 20 |
| Cayley-STRING RoPE (train39) | 0.6301, null (zeroing positions is −0.033, so positions matter but replacing absolute PE adds nothing) |
| `DenseAuxHead` | never reached `predict` |
| `detr_map_modulation` + `seed_in_content_pooled` (train47) | perturbs content by 1–2%, inside ±0.002, stopped |
| seed as an extra classifier column | one scalar among 257 features, and 1:1 Hungarian never penalises neglecting it |

### 1.4 Where the matching rule lets suppression through

`RayCastHungarianMatcher.forward` in LSP mode computes
`cost = cost_class + cost_xy + cost_radial + 9999·(¬inside)` with
`pred_sel = p_scores[:, g_cls]`. **The empty column never participates in
matching**, and the inside gate is binary geometry — a query with an excellent
polygon but a negative class logit still wins the match (best-IoU query per
suppressed GT has margin −2.264 vs +9.447 for matched). That is the structural
reason the loss never sees the empty-vs-foreground decision for well-formed
nuclei. Putting the empty column into `cost_class` (additive row-constant form)
is the one matcher change that produced a cohort move in the designed
direction (§3.2).

### 1.5 Consequence for the shipped design

The map is kept because it improves geometry (4th deformable level), not
because the head reads it: see `docs/diag/foreground-map-not-used-2026-11-01.md`
for the inference probes and §4.3 for the training-side confirmation. The
ownership decision is instead supported by the margin pair (§3.3), which is the
largest measured effect in the programme.

---

## 2. Decoder geometry — closed

Source: `docs/runs/nulite-detr/t12-decoder-grid-results.md` (2026-11-10).

Six T12 variants, 332 epochs each, one key different, all re-verified on a fresh
machine (every digit reproduced).

| variant | params | bPQ | ΔbPQ | note |
|---|---:|---:|---:|---|
| base (`ndl 5`, `hd 192`, groups 5) | 10.03M | 0.6372 | — | control |
| `detr_ndl: 4` | 9.94M | 0.6369 | −0.0003 | |
| `detr_ndl: 6` | 10.12M | 0.6362 | −0.0010 | |
| `shared_layer_groups: 2` | 9.54M | 0.6363 | −0.0009 | |
| `shared_layer_groups: 0` (distinct) | 11.02M | 0.6355 | −0.0017 | best precision 0.8347 |
| `detr_hd: 128` | 9.00M | 0.6340 | −0.0032 | |
| `detr_hd: 256` | 11.34M | 0.6363 | −0.0009 | best macro mPQ 0.4621 |

Params are unique parameters, measured from each checkpoint. `state_dict()`
totals are ~+1.0M for shared-layer configs because aliased layers are listed
twice; never quote file or state-dict sizes as parameter counts.

Total spread 0.0032 bPQ. No variant clears +0.002 on both bPQ and macro bPQ, and
the T8 ranking does **not** transfer to T12 (`ndl6` +0.0036 on T8 vs −0.0010 on
T12; `hd128` −0.0004 vs −0.0032). Decoder geometry is exhausted; the ranking is
not stable enough to justify any change, so the shipped setting stays.

Query density was also settled separately: 400 grid queries (grid 0.05) vs 900
(grid 0.033, train9) was a wash, with more spurious fires at 900.

---

## 3. Matcher and ownership objective

### 3.1 Soft inside gate — rejected

Source: `docs/runs/nulite-detr/soft-inside-gate-results.md` (2026-11-11).

`train56_soft-inside` (`detr_matcher_soft_inside`, frozen w=20 p=2), 332 ep,
10.03M. Held-out: bPQ 0.6345 (**−0.0027**, past the −0.002 reject line), bDQ
−0.0023, macro bPQ −0.0018, F1 −0.0030. Cohorts: matched −26, suppressed −14,
`no_good_polygon` +30, unmatched predictions +73 — the targeted cohort moved the
right way but two larger effects cancelled it, and recall was flat.

Diagnostic that closed the axis: the flip rate was nearly independent of w
(28.6% at w=2 vs 25.4% at w=1000), so this is not a tunable softness knob but a
structural change in which query a GT may pick. **The inside gate is not the
binding constraint.**

### 3.2 Empty-column cost — swept and closed

Sources: `docs/runs/nulite-detr/empty-column-cost-results.md`,
`docs/runs/nulite-detr/empty-column-cost-conditional-results.md`.

Additive row-constant empty-column cost (`train57_empty-cost`, λ=1.0):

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

Cohorts: matched **+102**, suppressed **−118**, `no_good_polygon` +19,
`wrong_type` +50, unmatched −4, raw +94. This is the first matcher arm whose
cohort movement matches its design (it converts suppressed nuclei into matches
without adding output). It still misses the pre-registered bar (+0.002 on both
bPQ and macro bPQ) → **not adopted**.

λ=2.0 (`train58_empty-cost-l2`) gives bPQ 0.6360 (−0.0012): non-monotone, and
`good_suppressed_bg` only improves by 12. Pre-registered stopping rule fired; the
λ sweep is closed, λ=1 is the best point and still below the bar.

Conditional mode (`train59_empty-cond`, renormalising the class cost over
{class, ∅}) gives bPQ 0.6365 (−0.0007) with suppression **+78** — the designed
cohort moves the wrong way. Reading: making the class cost scale-free turns a
recall-side fix into a precision-side one. The useful shape is the additive
row-constant one, and that axis is fully swept.

### 3.3 The margin pair — the largest measured effect

Source: `docs/runs/nulite-detr/margin-term-split-results.md` (2026-11-17).

`nomargin` (both `detr_seg_fg_margin_weight` and `detr_viable_owner_fg_weight`
→ 0) costs **−0.0083 bPQ** on fold3, and three-fold it is **−0.0085 ± 0.0006**
(see the CV doc). Splitting the pair into its two terms:

- `L_seg_fg_margin` (0.5) — evidence-gated: matched queries only, weight =
  3×3 `grid_sample` of `sigmoid(seed)` at the predicted centroid ±4 px, hinge
  `ReLU(1 + z_∅ − z_true)`;
- `L_viable_owner_fg` (0.5) — ungated: every matched query with detached
  pIoU ≥ 0.5, `softplus(1 + z_∅ − z_true)`.

| arm | bPQ | Δ | macro bPQ | macro mPQ | P | R |
|---|---:|---:|---:|---:|---:|---:|
| control (train52) | 0.6372 | — | 0.6566 | 0.4618 | 0.8270 | 0.7724 |
| segonly (train64) | 0.6373 | +0.0001 | 0.6574 | 0.4628 | 0.8425 | 0.7584 |
| viableonly (train65) | 0.6354 | −0.0018 | 0.6562 | 0.4574 | 0.8408 | 0.7574 |
| nomargin (train63) | 0.6289 | **−0.0083** | 0.6507 | 0.4576 | 0.8756 | 0.7271 |

Neither term is individually load-bearing (both inside the ±0.002 band), but the
pair is **super-additively** load-bearing: the singles sum to −0.0017 while the
joint removal is −0.0083 (≈5×). One requirement implemented twice; both single
removals move the operating point identically (P +0.014, R −0.014, F1 flat).
Cohort shift is the whole mechanism: −452 matched, +457 suppressed, −456
unmatched predictions. The pair does not add raw recall; it stops the one-to-one
head from letting a good polygon die in the empty column.

Both terms are kept at 0.5. If the pair were ever simplified,
`seg_fg_margin` is the defensible survivor (it is gated by the frozen oracle's
own seed map, i.e. it answers the documented "head ignores the seed" failure);
`viable_owner_fg` is a reweighted duplicate of the ∅-column objective. That is a
preference inside noise, not a measured difference.

---

## 4. Foreground-map consumers

Source: `docs/runs/nulite-detr/fg-map-ablation-plan.md`,
`docs/runs/nulite-detr/fg-map-ablation-results.md`.

The map has four consumers; only one touches the decision, and two are dead
configuration in every shipped recipe.

| # | knob | path | decision? |
|---|---|---|---|
| 1 | `detr_seed_in_content` | seed logit concatenated to the score head (`score_in = hd+1`) | yes — the only one |
| 2 | `detr_seed_level` | map projected as a 4th deformable level | no (geometry) |
| 3 | `detr_hybrid_peaks` | local maxima as queries — inert, only read under `query_selection: hybrid`; all recipes use `grid` | no |
| 4 | `seed_map_target` + `lambda_seg` | L1 to the InstanSeg EDT built in collate — inert by default, `lambda_seg` forced to 0 in the frozen branch | no |

Single-fold Fold3 results (control `train52_fastvit-t12` 0.6372):

| arm | change | bPQ | Δ | reading |
|---|---|---:|---:|---|
| `nocontent` | `detr_seed_in_content: false` | 0.6365 | −0.0007 | map is not load-bearing for the decision |
| `noseedlevel` | `detr_seed_level: false` | 0.6332 | **−0.0040** | the 4th level matters (geometry, and whether the head commits) |
| `fgcentroid` | centroid-potential oracle | 0.6387 | +0.0015 | corpus-wide 3-fold: −0.0038; not adopted |
| `seedloss` | `detr_seed_map_loss: true` (additive) | 0.6343 | −0.0029 | direct EDT supervision makes the model more conservative |

Three-fold confirmation (see the CV doc): `noseedlevel` −0.0038 ± 0.0006,
`nocontent` +0.0009 ± 0.0020 (null, sign flips), `seedloss` −0.0030 ± 0.0003.

Pre-registered rules and verdicts: the `nocontent` null fired (map not
load-bearing for the fg/empty decision); the `noseedlevel` drop fired; no arm
cleared the +0.002 adoption bar. `fgcentroid-wide` was never trained — rule 1
already showed the decision path is not where the map matters.

What this establishes: the map's contribution is **geometric** (~0.004 bPQ
through the 4th deformable level), its influence on the foreground decision is
below measurement resolution, a cleaner centroid target shifts the operating
point toward recall without improving PQ, and supervising the map directly does
not help. The manuscript stance is therefore to use only the binary fg−bg
plateau map, with the centroid map kept as a future-work pointer.

---

## 5. Cross-cutting lessons

1. **The validator is not a result.** In every arm above the validator bPQ
   ranking disagreed with the held-out ranking (`noseedlevel` was the best
   validator model and cost 0.004 held-out; `empty-cost` λ=2 reversed; the
   `best.pt` sweep lost 0.0014). Validator numbers are trajectory diagnostics.
2. **Coherent cohort movement is necessary evidence.** The arms that failed
   despite the right aggregate direction (soft inside gate, conditional empty
   cost) failed because the designed cohort moved the wrong way or was cancelled
   by a larger one. Always read the cohorts, not just bPQ.
3. **Effects of ~0.003 bPQ are resolvable only paired.** The paired-delta sd of a
   consistent arm across folds is 0.0003–0.0006, versus 0.0036–0.0054 for a
   single run — hence the 3-fold design for mechanism claims.
4. **Firewalled supervision is the dominant failure mode of this model family.**
   An auxiliary signal that does not enter the matching cost or the decisive
   logit gets optimised away, no matter how informative it is.
5. **Nothing here touches `wrong_type`.** The `wrong_type` cohort (974 / 8,917
   at the audit scale) is unchanged by every matcher, margin and map arm; it is
   the one failure cohort no mechanism above addresses.
