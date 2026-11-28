#!/usr/bin/env bash
# 3-fold CV of the mechanism ablations that justify the proposed design.
#
# Four arms, all on the T12 control architecture (main/pannuke-thin-t12.yaml,
# i.e. the train52_fastvit-t12 configuration that every measured ablation used):
#
#   arm          | recipe diff from the control                        | 1-fold Delta bPQ
#   -------------|----------------------------------------------------|-----------------
#   noseedlevel  | training.detr_seed_level: false                     | -0.0040
#   nocontent    | training.detr_seed_in_content: false                | -0.0007
#   nomargin     | training.detr_seg_fg_margin_weight: 0.0             | -0.0083
#                | training.detr_viable_owner_fg_weight: 0.0           |
#   seedloss     | training.detr_seed_map_loss: true (opt-in, ON)      | -0.0029
#
# noseedlevel/nocontent/nomargin all touch the foreground map the frozen NuLite
# oracle produces: the first two detach the map from the decoder's 4th
# cross-attention level and from the score head, the third removes the
# cohort-margin supervision that reads the map's local foreground evidence.
# seedloss is the opposite direction - it ADDS the direct L1(seed_map, InstanSeg
# EDT) supervision that ships OFF by default, to answer "why not supervise the
# map directly?" with a CV-paired number rather than a single fold. Its own
# pre-registered rule in docs/runs/nulite-detr/fg-map-ablation-results.md already
# failed at 1 fold (bPQ -0.0029, macro bPQ -0.0008), so treat this arm as a
# defensive control: it is expected to be neutral-to-negative in bPQ and is the
# only arm that trades recall for precision. The centroid-potential map is NOT
# used in any arm - the binary plateau map is the only map target here.
#
# Rotation map (each fold is train in one rotation, val in another, test in the
# third; every rotation loads the oracle trained on its OWN training fold, so no
# arm can see its held-out fold):
#
#   rotation | train | val   | test  | output dir   | run name
#   ---------|-------|-------|-------|--------------|----------------------------
#   r1       | fold1 | fold2 | fold3 | output/v2    | trainNN_<arm>
#   r2       | fold2 | fold3 | fold1 | output/v2-r2 | trainNN_cv-fold2-<arm>
#   r3       | fold3 | fold1 | fold2 | output/v2-r3 | trainNN_cv-fold3-<arm>
#
# (NN is the arm's base number: 69 noseedlevel, 70 nocontent, 71 nomargin,
# 72 seedloss. The r1 run of each arm carries its base number, the r2/r3 runs
# hang off it.)
#
# r1 uses the existing single-fold arm recipes unchanged - those are the runs
# whose numbers the arms were measured on. Only r2/r3 need CV copies
# (main/pannuke-cv-fold{2,3}-t12-<arm>.yaml), and each of those differs from the
# arm recipe in exactly two keys (split_map, nulite_ckpt) and from the CV
# control (main/pannuke-cv-fold{2,3}-t12.yaml) in exactly the arm's own keys.
#
# The NMS-free inference contract is untouched: raw nc+1 all-class argmax, no
# confidence threshold, no NMS, no clustering, no post-hoc dedup. Each run is
# ~6.5 h at --epochs 600 --end 332 (4 arms x 3 rotations = 12 runs, ~78 h), so
# ARMS/ROTATIONS exist to run the sweep in slices.
#
# Usage:
#   scripts/train_cv_ablations.sh                              # all arms, all rotations
#   ARMS="seedloss" scripts/train_cv_ablations.sh              # one arm, 3 rotations
#   ARMS="noseedlevel nomargin" ROTATIONS="r2 r3" scripts/train_cv_ablations.sh
#   DRY_RUN=1 scripts/train_cv_ablations.sh                    # print, run nothing
#   FORCE=1 ARMS="nomargin" scripts/train_cv_ablations.sh      # discard a partial run dir
#
# Completed runs are skipped automatically (weights/last.pt present), so the
# script is safe to relaunch after an interruption. A directory that exists
# without a last.pt is a partial run from an aborted start and is refused unless
# FORCE=1, which removes it first.
set -euo pipefail

cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
DEVICE=${DEVICE:-0}
BATCH=${BATCH:-16}
WORKERS=${WORKERS:-4}
DET_EPOCHS=${DET_EPOCHS:-600}
DET_END=${DET_END:-332}

OUTPUT_R1=${OUTPUT_R1:-output/v2}
OUTPUT_R2=${OUTPUT_R2:-output/v2-r2}
OUTPUT_R3=${OUTPUT_R3:-output/v2-r3}
LOG_DIR=${LOG_DIR:-output/logs}

ROTATIONS=${ROTATIONS:-"r1 r2 r3"}
ARMS=${ARMS:-"noseedlevel nocontent nomargin seedloss"}
DRY_RUN=${DRY_RUN:-0}
FORCE=${FORCE:-0}

mkdir -p "$LOG_DIR"

log() { printf '[cv-abl] %s\n' "$*"; }

for r in $ROTATIONS; do
  case "$r" in
    r1|r2|r3) ;;
    *) log "ERROR: unknown rotation '$r' (known: r1 r2 r3)"; exit 2 ;;
  esac
done
for a in $ARMS; do
  case "$a" in
    noseedlevel|nocontent|nomargin|seedloss) ;;
    *) log "ERROR: unknown arm '$a' (known: noseedlevel nocontent nomargin seedloss)"; exit 2 ;;
  esac
done

# r1 keeps the measured single-fold arm recipes; r2/r3 get the CV copies.
recipe_for() {  # $1 rotation, $2 arm
  case "$1:$2" in
    r1:noseedlevel) echo main/pannuke-thin-t12-fgmap-noseedlevel.yaml ;;
    r1:nocontent)   echo main/pannuke-thin-t12-fgmap-nocontent.yaml ;;
    r1:nomargin)    echo main/pannuke-thin-t12-nomargin.yaml ;;
    r1:seedloss)    echo main/pannuke-thin-t12-fgmap-seedloss.yaml ;;
    r2:*)           echo "main/pannuke-cv-fold2-t12-${2}.yaml" ;;
    r3:*)           echo "main/pannuke-cv-fold3-t12-${2}.yaml" ;;
  esac
}

arm_num_for() {  # $1 arm
  case "$1" in
    noseedlevel) echo 69 ;;
    nocontent)   echo 70 ;;
    nomargin)    echo 71 ;;
    seedloss)    echo 72 ;;
  esac
}

out_for() {  # $1 rotation
  case "$1" in
    r1) echo "$OUTPUT_R1" ;;
    r2) echo "$OUTPUT_R2" ;;
    r3) echo "$OUTPUT_R3" ;;
  esac
}

run_for() {  # $1 rotation, $2 arm
  local n; n=$(arm_num_for "$2")
  case "$1" in
    r1) echo "train${n}_$2" ;;
    r2) echo "train${n}_cv-fold2-$2" ;;
    r3) echo "train${n}_cv-fold3-$2" ;;
  esac
}

train_fold_for() { case "$1" in r1) echo fold1 ;; r2) echo fold2 ;; r3) echo fold3 ;; esac; }
val_fold_for()   { case "$1" in r1) echo fold2 ;; r2) echo fold3 ;; r3) echo fold1 ;; esac; }
test_fold_for()  { case "$1" in r1) echo fold3 ;; r2) echo fold1 ;; r3) echo fold2 ;; esac; }

count_for() { case "$1" in fold1) echo 2656 ;; fold2) echo 2523 ;; fold3) echo 2722 ;; esac; }

check_tiles() {
  local dir=$1 want=$2 label=$3
  [[ -d "$dir" ]] || { log "ERROR: missing tile dir $dir"; return 1; }
  local got
  got=$(find "$dir" -maxdepth 1 -type f | wc -l)
  if [[ "$got" != "$want" ]]; then
    log "ERROR: $label has $got tiles, expected $want - wrong split_map or a partial transform"
    return 1
  fi
  log "ok: $label $got tiles"
}

# The recipe is the single source of truth for which oracle this run loads.
oracle_of_recipe() {
  sed -n 's/^[[:space:]]*nulite_ckpt:[[:space:]]*\([^[:space:]#]*\).*/\1/p' "$1" | head -1
}

# Refuse to launch an arm whose own flags do not match the arm definition. A
# copy-paste slip here would silently train another control run (or, for
# seedloss, another control too) instead of an ablation.
check_arm_flags() {  # $1 recipe, $2 arm
  local recipe=$1 arm=$2 ok=0
  case "$arm" in
    noseedlevel)
      grep -Eq '^[[:space:]]*detr_seed_level:[[:space:]]*false' "$recipe" || ok=1 ;;
    nocontent)
      grep -Eq '^[[:space:]]*detr_seed_in_content:[[:space:]]*false' "$recipe" || ok=1 ;;
    nomargin)
      grep -Eq '^[[:space:]]*detr_seg_fg_margin_weight:[[:space:]]*0(\.0+)?[[:space:]]*#' "$recipe" || ok=1
      grep -Eq '^[[:space:]]*detr_viable_owner_fg_weight:[[:space:]]*0(\.0+)?[[:space:]]*#' "$recipe" || ok=1 ;;
    seedloss)
      # The only additive arm: its flag must be ON, and the control must not be.
      grep -Eq '^[[:space:]]*detr_seed_map_loss:[[:space:]]*true' "$recipe" || ok=1 ;;
  esac
  if [[ "$ok" != 0 ]]; then
    log "ERROR: $recipe does not carry the '$arm' switch (stale or wrong recipe)"
    return 1
  fi
  # The centroid map is not part of this manuscript; any arm that picks it up is
  # a configuration error, not an experiment.
  if grep -Eq '^[[:space:]]*nulite_oracle_kind:[[:space:]]*(fg_centroid|center)' "$recipe"; then
    log "ERROR: $recipe uses a centroid-potential oracle - out of scope for this sweep"
    return 1
  fi
  log "ok: arm $arm switch present in $recipe"
}

log "rotations: $ROTATIONS | arms: $ARMS | ${DET_EPOCHS} epochs, stop at ${DET_END}$([[ "$DRY_RUN" == "1" ]] && echo ' | DRY RUN')"

for r in $ROTATIONS; do
  out=$(out_for "$r")
  tr_fold=$(train_fold_for "$r")
  va_fold=$(val_fold_for "$r")
  te_fold=$(test_fold_for "$r")

  log "================ rotation $r: train $tr_fold, val $va_fold, test $te_fold -> $out ================"
  check_tiles "$out/transformed/train" "$(count_for "$tr_fold")" "$r train ($tr_fold)"
  check_tiles "$out/transformed/val" "$(count_for "$va_fold")" "$r val ($va_fold)"

  for a in $ARMS; do
    recipe=$(recipe_for "$r" "$a")
    run=$(run_for "$r" "$a")
    dir="$out/$run"

    [[ -f "$recipe" ]] || { log "ERROR: missing recipe $recipe"; exit 1; }
    oracle=$(oracle_of_recipe "$recipe")
    [[ -n "$oracle" ]] || { log "ERROR: $recipe has no nulite_ckpt"; exit 1; }
    [[ -f "$oracle" ]] || { log "ERROR: $recipe points at missing oracle $oracle"; exit 1; }
    # Belt and braces with the trainer's [oracle-provenance] check: the oracle
    # must be named for this rotation's training fold and never for its test fold.
    case "$oracle" in
      *"$tr_fold"*) ;;
      *) log "ERROR: $r loads $oracle, which is not a $tr_fold oracle"; exit 1 ;;
    esac
    case "$oracle" in
      *"$te_fold"*) log "ERROR: $r would load its own test-fold oracle $oracle - leak"; exit 1 ;;
    esac
    check_arm_flags "$recipe" "$a" || exit 1

    if [[ -f "$dir/weights/last.pt" ]]; then
      log "$r/$a: complete, skipping $dir"
      continue
    fi
    if [[ -d "$dir" ]]; then
      if [[ "$FORCE" == "1" ]]; then
        log "$r/$a: removing partial run dir $dir (FORCE=1)"
        rm -rf "$dir"
      else
        log "ERROR: $dir exists without weights/last.pt - a partial run from an aborted start."
        log "       remove it by hand, or relaunch with FORCE=1, then rerun this script."
        exit 1
      fi
    fi

    log "$r/$a: oracle $oracle"
    if [[ "$DRY_RUN" == "1" ]]; then
      log "$r/$a: would run $run"
      continue
    fi

    log "$r/$a: training $run ($(date '+%F %H:%M:%S'))"
    "$PY" -m raycasted.pipeline \
      --config "$recipe" \
      --output "$out" \
      --stage train \
      --epochs "$DET_EPOCHS" \
      --end "$DET_END" \
      --batch "$BATCH" \
      --device "$DEVICE" \
      --workers "$WORKERS" \
      --name "$run" 2>&1 | tee "$LOG_DIR/cv_abl_${r}_${a}.log"
    log "$r/$a: done $dir/weights/last.pt ($(date '+%F %H:%M:%S'))"
  done
done

log "ablation sweep complete"
for r in $ROTATIONS; do
  for a in $ARMS; do
    ls -l "$(out_for "$r")/$(run_for "$r" "$a")/weights/last.pt" 2>/dev/null \
      || echo "  MISSING $(out_for "$r")/$(run_for "$r" "$a")/weights/last.pt"
  done
done

cat <<'EOF'

Evaluate each arm on each rotation's own held-out fold (eval_lsp.py is the sole
literature protocol: dense GT parquet from the held-out fold, raw nc+1 all-class
argmax, no threshold, no NMS). The paired control is the existing 3-fold T12
table in output/evals/cv3fold/ (r1_t12 / r2_t12 / r3_t12), so every arm delta is
computed per rotation against the same fold, then averaged over the three.

  for a in noseedlevel nocontent nomargin seedloss; do
    n=69; [ "$a" = nocontent ] && n=70; [ "$a" = nomargin ] && n=71; [ "$a" = seedloss ] && n=72
    for r in r1 r2 r3; do
      case $r in
        r1) out=output/v2;    run=train${n}_$a;              par=fold3 ;;
        r2) out=output/v2-r2; run=train${n}_cv-fold2-$a;     par=fold1 ;;
        r3) out=output/v2-r3; run=train${n}_cv-fold3-$a;     par=fold2 ;;
      esac
      .venv/bin/python -m raycasted.evals.eval_lsp \
        --weights "$out/$run/weights/last.pt" \
        --data-dir "$out/transformed/test" \
        --parquet "raycasted/data/dataset/PanNuke/data/$par-00000-of-00001.parquet" \
        --batch 8 --device 0 --workers 0 \
        --save-predictions "output/evals/cv_abl/${r}_$a.npz"
      .venv/bin/python -m raycasted.evals.audit_lsp_cohorts \
        --cache "output/evals/cv_abl/${r}_$a.npz" \
        --parquet "raycasted/data/dataset/PanNuke/data/$par-00000-of-00001.parquet" \
        --output-prefix "output/evals/cv_abl/${r}_$a"
    done
  done
EOF
