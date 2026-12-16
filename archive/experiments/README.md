# Archived closed experiments

This directory keeps recipes, runners, and tests for experimental mechanisms that are not part of the shipped NuLite-DETR recipes. The implementation of those mechanisms was removed from `raycasted/` during the cleanup.

## Contents

- `main/` — recipes for closed mechanisms and historical geometry/backbone variants
- `scripts/` — training runners for those recipes
- `tests/` — focused tests for removed mechanisms

The retained recipes are under `main/` and cover the baseline T12/T8, the four-backbone sweep, and the four 3-fold paper ablations (`nocontent`, `nomargin`, `noseedlevel`, `seedloss`).
