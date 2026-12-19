#!/usr/bin/env bash
# Train one P2PNet backbone arm for the v3 backbone test on PanNuke r1.
#
# Usage:
#   scripts/train_p2pnet_backbone.sh convnext   # run A, control
#   scripts/train_p2pnet_backbone.sh fastvit    # run B, treatment
#   scripts/train_p2pnet_backbone.sh tinyvit    # Small alternative
#   scripts/train_p2pnet_backbone.sh tinynext   # Smallest alternative
#   scripts/train_p2pnet_backbone.sh fastvit 43 # second seed
#   scripts/train_p2pnet_backbone.sh fastvit_aux   # one-to-many aux head
#   scripts/train_p2pnet_backbone.sh tinynext_aux # one-to-many aux head
#   scripts/train_p2pnet_backbone.sh fastvit_prog # aux head with ProgLoss
#   scripts/train_p2pnet_backbone.sh tinynext_prog # aux head with ProgLoss
#   scripts/train_p2pnet_backbone.sh fastvit_pass2 # pass 2 polygon head
#   scripts/train_p2pnet_backbone.sh fastvit_pass2_headonly # frozen point stage, pass-2 head only
#
# The ETL tiles are reused from output/v3/transformed. Both arms use the same
# recipe; the configs differ only in backbone and FPN input channels. An
# optional numeric seed appends -seed<seed> to the run name and overrides
# training.seed.

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:?usage: $0 convnext|fastvit|tinyvit|tinynext [seed] [extra pipeline args]}"
shift

SEED=""
if [[ "${1:-}" =~ ^[0-9]+$ ]]; then
  SEED="$1"
  shift
fi

MODEL=""
EPOCHS=200

case "$VARIANT" in
  convnext)
    TRAIN_CONFIG=main/pannuke-p2pnet-convnext.yaml
    NAME=p2pnet-convnext
    ;;
  fastvit)
    TRAIN_CONFIG=main/pannuke-p2pnet-fastvit.yaml
    NAME=p2pnet-fastvit
    ;;
  tinyvit)
    TRAIN_CONFIG=main/pannuke-p2pnet-tinyvit.yaml
    NAME=p2pnet-tinyvit
    ;;
  tinynext)
    TRAIN_CONFIG=main/pannuke-p2pnet-tinynext.yaml
    NAME=p2pnet-tinynext
    ;;
  fastvit_aux)
    TRAIN_CONFIG=main/pannuke-p2pnet-fastvit-aux.yaml
    NAME=p2pnet-fastvit-aux
    ;;
  tinynext_aux)
    TRAIN_CONFIG=main/pannuke-p2pnet-tinynext-aux.yaml
    NAME=p2pnet-tinynext-aux
    ;;
  fastvit_prog)
    TRAIN_CONFIG=main/pannuke-p2pnet-fastvit-prog.yaml
    NAME=p2pnet-fastvit-prog
    ;;
  tinynext_prog)
    TRAIN_CONFIG=main/pannuke-p2pnet-tinynext-prog.yaml
    NAME=p2pnet-tinynext-prog
    ;;
  fastvit_pass2)
    TRAIN_CONFIG=main/pannuke-p2pnet-fastvit-pass2.yaml
    MODEL=output/v3/p2pnet-fastvit/weights/best.pt
    NAME=p2pnet-fastvit-pass2
    ;;
  fastvit_pass2_headonly)
    TRAIN_CONFIG=main/pannuke-p2pnet-fastvit-pass2-headonly.yaml
    MODEL=output/v3/p2pnet-fastvit/weights/best.pt
    NAME=p2pnet-fastvit-pass2-headonly
    EPOCHS=40
    ;;
  *)
    echo "unknown variant: $VARIANT (use convnext, fastvit, tinyvit, tinynext, fastvit_aux, tinynext_aux, fastvit_prog, tinynext_prog, fastvit_pass2 or fastvit_pass2_headonly)" >&2
    exit 1
    ;;
esac

EXTRA=()
if [ -n "$SEED" ]; then
  NAME="${NAME}-seed${SEED}"
  EXTRA=(--seed "$SEED")
fi

MODEL_ARGS=()
if [ -n "$MODEL" ]; then
  MODEL_ARGS=(--model "$MODEL")
fi

exec uv run python -m raycasted.pipeline \
  --config main/pannuke-etl.yaml \
  --train-config "$TRAIN_CONFIG" \
  --output output/v3 \
  --stage train \
  --epochs "$EPOCHS" \
  --end "$EPOCHS" \
  --batch 16 \
  --device 0 \
  --name "$NAME" \
  "${MODEL_ARGS[@]}" \
  "${EXTRA[@]}" \
  "$@"
