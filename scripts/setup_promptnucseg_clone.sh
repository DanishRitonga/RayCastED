#!/usr/bin/env bash
# Prepare the external PromptNucSeg prompter clone for the v3 backbone test.
#
# The clone stays outside this repository. This script:
#   1. hides the bundled timm 0.6.13 so both runs use one installed timm
#   2. applies the mask-gating, timm, start_eval and selection patches
#
# Usage:
#   scripts/setup_promptnucseg_clone.sh [path-to-clone]
#
# The separate environment must satisfy the clone README. This test needs:
#   torch, torchvision, timm>=0.9 (FastViT), mmengine, mmcv, mmdet,
#   albumentations, scikit-image, opencv-python, pytorch-toolbelt, wandb.
# The clone does not use Ultralytics.

set -euo pipefail

CLONE="${1:-../PromptNucSeg}"
PATCH="$(cd "$(dirname "$0")" && pwd)/promptnucseg_pannuke123.patch"

if [ ! -d "$CLONE/prompter" ]; then
  echo "no PromptNucSeg clone at $CLONE" >&2
  exit 1
fi

if [ -d "$CLONE/prompter/timm" ]; then
  mv "$CLONE/prompter/timm" "$CLONE/prompter/_timm_bundled"
  echo "hid bundled timm at $CLONE/prompter/_timm_bundled"
fi

git -C "$CLONE" apply --check "$PATCH"
git -C "$CLONE" apply "$PATCH"
echo "applied $(basename "$PATCH")"
