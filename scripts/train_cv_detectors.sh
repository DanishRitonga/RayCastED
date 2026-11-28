#!/usr/bin/env bash
# 3-fold CV, detector stage, for every FastViT backbone in the sweep
# (t8 / t12 / s12 / sa12). Oracle stage lives in scripts/train_cv_oracles.sh.
#
# Rotation map (each fold is train in one rotation, val in another, test in the
# third; the frozen oracle is always trained on the rotation's own training fold
# so it never sees the held-out one):
#
#   rotation  | train | val   | test  | output dir    | run name
#   ----------|-------|-------|-------|---------------|----------------------
#   r1 (done) | fold1 | fold2 | fold3 | output/v2     | train52_fastvit-<v>
#   r2        | fold2 | fold3 | fold1 | output/v2-r2  | train67_cv-fold2-<v>
#   r3        | fold3 | fold1 | fold2 | output/v2-r3  | train68_cv-fold3-<v>
#
# Every run is a byte-identical copy of the measured single-fold ablation for
# that backbone (main/pannuke-thin-<v>.yaml): the CV recipe changes exactly two
# keys, datasets.PanNuke.split_args.split_map (rotation) and
# training.nulite_ckpt (that rotation's oracle). So a CV model is the same model
# every ablation measured, which is what makes the CV table comparable.
#
# The NMS-free inference contract is untouched: no confidence threshold, no NMS,
# no clustering, no post-hoc deduplication. Each run is ~6-6.7 h at
# --epochs 600 --end 332 (12 rotation x backbone pairs = ~52 h total), so
# VARIANTS/ROTATIONS exist to run the sweep in slices.
#
# Usage:
#   scripts/train_cv_detectors.sh                       # both rotations, all 4 backbones
#   ROTATIONS="r2" scripts/train_cv_detectors.sh        # one rotation (r2 backbone sweep)
#   VARIANTS="t8 s12" ROTATIONS="r2" scripts/train_cv_detectors.sh
#   DRY_RUN=1 ROTATIONS="r2" scripts/train_cv_detectors.sh   # print, run nothing
#   FORCE=1 VARIANTS="t8" scripts/train_cv_detectors.sh # discard a partial run dir
#
# Completed runs are skipped automatically (weights/last.pt present), so the
# script is safe to relaunch after an interruption. A directory that exists
# without a last.pt is a partial run from an aborted start and is refused
# unless FORCE=1, which removes it first.
set -euo pipefail

cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
DEVICE=${DEVICE:-0}
BATCH=${BATCH:-16}
WORKERS=${WORKERS:-4}
DET_EPOCHS=${DET_EPOCHS:-600}
DET_END=${DET_END:-332}

OUTPUT_R2=${OUTPUT_R2:-output/v2-r2}
OUTPUT_R3=${OUTPUT_R3:-output/v2-r3}
LOG_DIR=${LOG_DIR:-output/logs}

ROTATIONS=${ROTATIONS:-"r2 r3"}
VARIANTS=${VARIANTS:-"t8 t12 s12 sa12"}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}

mkdir -p "$LOG_DIR"

log() { printf '[cv-det] %s\n' "$*"; }

for r in $ROTATIONS; do
  case "$r" in
    r2|r3) ;;
    *) log "ERROR: unknown rotation '$r' (known: r2 r3)"; exit 2 ;;
  esac
done
for v in $VARIANTS; do
  case "$v" in
    t8|t12|s12|sa12) ;;
    *) log "ERROR: unknown backbone '$v' (known: t8 t12 s12 sa12)"; exit 2 ;;
  esac
done

recipe_for() {
  case "$1" in
    r2) echo "main/pannuke-cv-fold2-$2.yaml" ;;
    r3) echo "main/pannuke-cv-fold3-$2.yaml" ;;
  esac
}

out_for() {
  case "$1" in
    r2) echo "$OUTPUT_R2" ;;
    r3) echo "$OUTPUT_R3" ;;
  esac
}

run_for() {
  case "$1" in
    r2) echo "train67_cv-fold2-$2" ;;
    r3) echo "train68_cv-fold3-$2" ;;
  esac
}

train_fold_for() {
  case "$1" in
    r2) echo fold2 ;;
    r3) echo fold3 ;;
  esac
}

val_fold_for() {
  case "$1" in
    r2) echo fold3 ;;
    r3) echo fold1 ;;
  esac
}

test_fold_for() {
  case "$1" in
    r2) echo fold1 ;;
    r3) echo fold2 ;;
  esac
}

count_for() {
  case "$1" in
    fold1) echo 2656 ;;
    fold2) echo 2523 ;;
    fold3) echo 2722 ;;
  esac
}

check_tiles() {
  local dir=$1 want=$2 label=$3
  [[ -d "$dir" ]] || { log "ERROR: missing tile dir $dir (run scripts/train_cv_oracles.sh first)"; return 1; }
  local got
  got=$(find "$dir" -maxdepth 1 -type f | wc -l)
  if [[ "$got" != "$want" ]]; then
    log "ERROR: $label has $got tiles, expected $want — wrong split_map or a partial transform"
    return 1
  fi
  log "ok: $label $got tiles"
}

# The recipe is the single source of truth for which oracle this run loads, so
# read nulite_ckpt out of it instead of reconstructing the filename.
oracle_of_recipe() {
  sed -n 's/^[[:space:]]*nulite_ckpt:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$1" | head -1
}

log "rotations: $ROTATIONS | backbones: $VARIANTS | ${DET_EPOCHS} epochs, stop at ${DET_END}$([[ "$DRY_RUN" == "1" ]] && echo ' | DRY RUN')"

for r in $ROTATIONS; do
  out=$(out_for "$r")
  tr_fold=$(train_fold_for "$r")
  va_fold=$(val_fold_for "$r")
  te_fold=$(test_fold_for "$r")

  log "================ rotation $r: train $tr_fold, val $va_fold, test $te_fold -> $out ================"
  check_tiles "$out/transformed/train" "$(count_for "$tr_fold")" "$r train ($tr_fold)"
  check_tiles "$out/transformed/val" "$(count_for "$va_fold")" "$r val ($va_fold)"

  for v in $VARIANTS; do
    recipe=$(recipe_for "$r" "$v")
    run=$(run_for "$r" "$v")
    dir="$out/$run"

    [[ -f "$recipe" ]] || { log "ERROR: missing recipe $recipe"; exit 1; }
    oracle=$(oracle_of_recipe "$recipe")
    [[ -n "$oracle" ]] || { log "ERROR: $recipe has no nulite_ckpt"; exit 1; }
    [[ -f "$oracle" ]] || { log "ERROR: $recipe points at missing oracle $oracle"; exit 1; }

    if [[ -f "$dir/weights/last.pt" ]]; then
      log "$r/$v: complete, skipping $dir"
      continue
    fi
    if [[ -d "$dir" ]]; then
      if [[ "$FORCE" == "1" ]]; then
        log "$r/$v: removing partial run dir $dir (FORCE=1)"
        rm -rf "$dir"
      else
        log "ERROR: $dir exists without weights/last.pt — a partial run from an aborted start."
        log "       remove it by hand, or relaunch with FORCE=1, then rerun this script."
        exit 1
      fi
    fi

    log "$r/$v: oracle $oracle"
    if [[ "$DRY_RUN" == "1" ]]; then
      log "$r/$v: would run $run"
      continue
    fi

    log "$r/$v: training $run ($(date '+%F %H:%M:%S'))"
    "$PY" -m raycasted.pipeline \
      --config "$recipe" \
      --output "$out" \
      --stage train \
      --epochs "$DET_EPOCHS" \
      --end "$DET_END" \
      --batch "$BATCH" \
      --device "$DEVICE" \
      --workers "$WORKERS" \
      --name "$run" 2>&1 | tee "$LOG_DIR/cv_${r}_${v}_det.log"
    log "$r/$v: done $dir/weights/last.pt ($(date '+%F %H:%M:%S'))"
  done
done

log "detector stage complete"
for r in $ROTATIONS; do
  for v in $VARIANTS; do
    ls -l "$(out_for "$r")/$(run_for "$r" "$v")/weights/last.pt" 2>/dev/null \
      || echo "  MISSING $(out_for "$r")/$(run_for "$r" "$v")/weights/last.pt"
  done
done

cat <<'EOF'

Evaluate each rotation on its own held-out fold (eval_lsp.py is the sole
literature protocol: dense GT parquet, raw nc+1 all-class argmax, no threshold,
no NMS, PIL polygon rasterization with interior-distance ownership):

  r1: output/v2/train52_fastvit-<v>/weights/last.pt   -> fold3 parquet
  r2: output/v2-r2/train67_cv-fold2-<v>/weights/last.pt -> fold1 parquet
  r3: output/v2-r3/train68_cv-fold3-<v>/weights/last.pt -> fold2 parquet

  for r in r2 r3; do
    case $r in
      r2) out=output/v2-r2; run=train67_cv-fold2; par=fold1 ;;
      r3) out=output/v2-r3; run=train68_cv-fold3; par=fold2 ;;
    esac
    for v in t8 t12 s12 sa12; do
      .venv/bin/python -m raycasted.evals.eval_lsp \
        --weights "$out/$run-$v/weights/last.pt" \
        --data-dir "$out/transformed/test" \
        --parquet "raycasted/data/dataset/PanNuke/data/$par-00000-of-00001.parquet" \
        --batch 8 --device 0 --workers 0 \
        --save-predictions "output/evals/cv_${r}_${v}.npz"
      .venv/bin/python -m raycasted.evals.audit_lsp_cohorts \
        --cache "output/evals/cv_${r}_${v}.npz" \
        --parquet "raycasted/data/dataset/PanNuke/data/$par-00000-of-00001.parquet" \
        --output-prefix "output/evals/cv_${r}_${v}"
    done
  done

Report per-backbone mean +/- std over the three rotations across the three final
fold checkpoints (r1 is already the train52_fastvit-<v> family).
EOF
