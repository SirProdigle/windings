#!/bin/bash
# arm.sh : one run of the organisers' PHerc0332 spiral fit (their recipe WC21) with one change, scored by their frozen scorer.
#
#   bash fitter/arm.sh OUT --set JSON [--store STORE] [--cache DIR] [--stage Va|Vb] [--seed 1|2]
#
# OUT      the run's folder (store copy, fitter output, logs, scores)
# --set    JSON merged over WC21's settings, e.g. '{"object_store_pcl_tags": ["seam-anchors", "auto-windings"]}'.
#          '{}' is WC21 itself. A value {"+": [...]} is appended to WC21's list instead of replacing it.
# --store  the store to fit (default WC21's own); copied once into OUT, as the fitter writes links into it
# --cache  the fitter's link cache (default OUT/cache). A store copied from another run can reuse that run's cache, which
#          saves the hour-long link refresh unless new objects are selected.
# --stage  Va: 10,000 steps from scratch (default). Vb: Va, then on to 25,000 steps, as published.
# --seed   1 (default) or 2
# Each stage is followed by a 0-step pass with the held-out patches back in, then the frozen scorer on CPU. The line
# "TSCORE ..." in OUT/logs/arm.log gives f025, f05 and held patches; OUT/scores_<stage>_s<seed>.json is what gate.sh reads.
# Stopped runs resume from the fitter's own autosave (every 1,000 steps): run the same line again.
#
# Environment: DATA, the dataset folder (.../spiral_datasets/PHerc0332/20251211183505); VILLA, the villa checkout at
# 0bddf2757 with its env in spiral-fitting/.venv; LASAGNA, the Lasagna L2 prediction folder (setup.sh makes all three).
# Memory: up to 33 GB of RAM on WC21's own objects, more than 46 GB with the automatic collections added; a 12 GB GPU.
# patches/ holds memory-only changes to the fitter (the numbers are unchanged). Every run sets the fitter files they touch
# to the fitter's commit with the patches applied, so keep changes of your own out of VILLA.
# ARM_EVAL_ON_HOST=0: the evaluation that ends every fit and held-out pass puts its quads on the GPU first, as the fitter
# does unpatched (it falls back to the host when the GPU is short). On the host (the default) they take 15 to 24 GB of
# RAM for a minute, a run's highest point once collections are added; on the GPU, with 424,124 collections added, 24 GB
# of its memory for ten seconds and 10 GB of RAM.
set -euo pipefail
case ${1:-} in -h|--help|'') sed -n '2,26p' "$0"; exit 0;; esac
main() {   # one function, read whole before it runs: editing this file cannot change a running arm
OUT=$(realpath -m "$1"); shift; SET='' STORE_IN='' CACHE='' STAGE=Va SEED=1
while [ $# -gt 0 ]; do case $1 in
  --set) SET=$2;; --store) STORE_IN=$2;; --cache) CACHE=$2;; --stage) STAGE=$2;; --seed) SEED=$2;;
  *) echo "arm.sh: unknown argument $1" >&2; exit 2;; esac; shift 2; done
die() { echo "arm.sh: $*" >&2; exit 1; }
[ -n "$SET" ] || die "--set is required ('{}' for WC21 itself)"
: "${DATA:?set DATA}" "${VILLA:?set VILLA}" "${LASAGNA:?set LASAGNA}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); MAINF=$DATA/wc21; PY=$VILLA/spiral-fitting/.venv/bin/python
JEMALLOC=$(ls /usr/lib64/libjemalloc.so.2 /usr/lib/x86_64-linux-gnu/libjemalloc.so.2 2>/dev/null | head -1 || true)
mkdir -p "$OUT/logs" "$OUT/overrides"; CACHE=${CACHE:-$OUT/cache}; ND=$OUT/D; NW=$ND/work; F=$OUT/F
[ -x "$PY" ] || die "no fitter env at $PY"
say() { echo "$(date '+%F %T') $(basename "$OUT"): $*" | tee -a "$OUT/logs/arm.log"; }

if [ ! -d "$F/work/s1" ]; then   # the frozen scorer, set up by the organisers' runner (which also rescores their seed 1)
  mkdir -p "$OUT/frozen_src"
  tar -xf "$DATA/eval/frozen_source_s1_f327248db2c1f694.tar.zst" -C "$OUT/frozen_src"
  bash "$MAINF/scripts/run_main.sh" score --data "$DATA" --src "$OUT/frozen_src" --villa "$VILLA" --out "$OUT" --seed 1 \
    > "$OUT/logs/score_check.log" 2>&1 || true
  [ -d "$F/work/s1" ] || die "the frozen scorer was not set up (see $OUT/logs/score_check.log)"
  say "published seed 1 rescored: $(grep -m1 'leaves compared' "$OUT/published/s1/compare.txt" 2>/dev/null || echo 'no comparison')"
fi

STORE=$OUT/store.vcobj
if [ ! -f "$STORE" ]; then
  if [ -n "$STORE_IN" ]; then cp --reflink=auto "$STORE_IN" "$STORE"
  else ( cd "$MAINF" && grep 'vcobj$' SHA256SUMS | sha256sum -c --quiet ) || die "the WC21 store differs from SHA256SUMS"
       cp --reflink=auto "$MAINF/m1121seam22_wc21.vcobj" "$STORE"; fi
  chmod u+w "$STORE"
fi
INP=$OUT/spiral-inputs.json
"$PY" - "$MAINF/inputs/spiral-inputs.json" "$INP" "$DATA/umbilicus/umbilicus.json" "$(ls "$LASAGNA"/*.lasagna.json | head -1)" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1])); d['umbilicus']['path'] = sys.argv[3]; d['lasagna']['manifest'] = sys.argv[4]
json.dump(d, open(sys.argv[2], 'w'), indent=2)
PYEOF

settings() {  # WC21's settings for stage $1 with --set merged in, to file $2; $3 = 1 for the held pass (nothing excluded)
  "$PY" - "$MAINF/inputs/overrides_$1.json" "$SET" "$2" "${3:-0}" <<'PYEOF'
import json, sys
c = json.load(open(sys.argv[1]))
for k, v in json.loads(sys.argv[2]).items():
    c[k] = c[k] + v['+'] if isinstance(v, dict) and set(v) == {'+'} else v
if sys.argv[4] == '1':
    c['object_store_patch_exclude_uuids'] = []
json.dump(c, open(sys.argv[3], 'w'), indent=1)
PYEOF
}
steps() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['optimizer_num_training_steps'])" "$1"; }
done_at() { [ -f "$1" ] && "$PY" -c "import torch,sys; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['completed_iterations'])" "$1" || echo 0; }
latest() { ls -td "$ND"/out/*_"$1" 2>/dev/null | head -1 || true; }

fit() {  # $1 tag, $2 settings file, $3 checkpoint to start from (or empty)
  local -a E=(FIT_SPIRAL_CONFIG_OVERRIDES="$(tr -d '\n' < "$2")" FIT_SPIRAL_OUT_DIR="$ND/out" FIT_SPIRAL_RUN_TAG="$1"
              WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
              FIT_SPIRAL_EVAL_QUADS_ON_HOST="${ARM_EVAL_ON_HOST:-1}"
              FIT_SPIRAL_HOST_SNAPSHOT="$OUT/host_snapshots")
  [ -n "${3:-}" ] && E+=(FIT_SPIRAL_RESUME_PATH="$3")
  # shellcheck disable=SC2054  # the commas belong to MALLOC_CONF
  [ -n "$JEMALLOC" ] && E+=(LD_PRELOAD="$JEMALLOC" MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:0 PYTHONMALLOC=malloc)
  say "fit $1 ${3:+from $(basename "$(dirname "$3")")}"
  nice -n 19 cat "$STORE" > /dev/null   # into the page cache: the fitter reads the store about three times over
  ( cd "$VILLA/spiral-fitting" && env -u FIT_SPIRAL_RESUME_PATH "${E[@]}" "$PY" fit_spiral.py --inputs "$INP" \
      --object-store "$STORE" --object-store-author windings --cache "$CACHE" ) >> "$OUT/logs/fit_$1.log" 2>&1 \
    || { rc=$?; [ $rc -gt 128 ] && { say "$1 stopped by signal $((rc - 128)); run again to resume"; exit $rc; }
         die "$1 failed (see $OUT/logs/fit_$1.log)"; }
}

stage() {  # $1 WC21 stage, $2 tag, $3 checkpoint to start from (Vb); resumes from the stage's own autosave
  local S=$OUT/overrides/$2.json N have ck R
  settings "$1" "$S"; N=$(steps "$S")
  R=$(latest "$2"); ck=${R:+$R/checkpoint_fitted.ckpt}; have=$(done_at "${ck:-/nonexistent}")
  if [ "$have" -ge "$N" ]; then say "$2 done ($have steps)"; return; fi
  if [ "$have" -gt 0 ]; then fit "$2" "$S" "$ck"; else fit "$2" "$S" "${3:-}"; fi
}

held() {  # $1 WC21 stage, $2 tag: the finished stage reloaded with the held-out patches, then scored
  local H=${2}_held S=$OUT/overrides/${2}_held.json N R P
  P=$(latest "$2")/checkpoint_fitted.ckpt; R=$(latest "$H")
  if [ -n "$R" ] && [ -f "$R/scores_trim.json" ]; then say "$H scored"; return; fi
  settings "$1" "$S" 1; N=$(steps "$S"); fit "$H" "$S" "$P"; R=$(latest "$H")
  "$PY" "$MAINF/scripts/held_ids.py" "$R" >> "$OUT/logs/arm.log"
  ( cd "$F/work/s1" && SPIRAL_ROOT=$F/spiral-fitting WORK_ROOT=$F/work CUDA_VISIBLE_DEVICES='' "$PY" "$F/work/s1/s1_score.py" "$R" \
      --out "$R/scores_trim.json" --train-records "$NW/s1_trim/anchors_train_records.json" \
      --held-records "$NW/s1_trim/anchors_held_records.json" ) > "$OUT/logs/score_$H.log" 2>&1 || die "scoring $H failed"
  say "TSCORE $2 $("$PY" "$MAINF/scripts/verify_held.py" "$P" "$R" "$N")"
  cp "$R/scores_trim.json" "$OUT/scores_$2.json"
}

# The patched fitter files are made beside the tree, from the fitter's own commit and the patches in order, and put in
# place where the tree differs: the same files whatever was applied before. (Asking the tree patch by patch, as 1.0.0 did,
# fails once a later patch has changed the same lines.)
made=$(mktemp -d); files=$(for p in "$HERE"/patches/*.patch; do git apply --numstat "$p" | cut -f3; done | sort -u)
for f in $files; do     # a file a patch adds is not in the commit
  mkdir -p "$made/$(dirname "$f")"; git -C "$VILLA" show "HEAD:$f" > "$made/$f" 2>/dev/null || rm -f "$made/$f"
done
( cd "$made" && for p in "$HERE"/patches/*.patch; do
    git apply "$p" || { echo "arm.sh: patch $(basename "$p") does not apply" >&2; exit 1; }; done ) \
  || die "the patches do not apply to the fitter at $(git -C "$VILLA" rev-parse --short HEAD) (they are made for 0bddf2757)"
changed=
for f in $files; do
  cmp -s "$made/$f" "$VILLA/$f" || { cp "$made/$f" "$VILLA/$f.arm-new" && mv "$VILLA/$f.arm-new" "$VILLA/$f"; changed+="$(basename "$f") "; }
done
rm -rf "$made"
[ -z "$changed" ] || say "fitter files set to the patched state: $changed"
A=Va_WC21_s${SEED}_10k; B=Vb_WC21_s${SEED}_25k
say "start: stage $STAGE seed $SEED; set $SET; store ${STORE_IN:-WC21}; fitter $(git -C "$VILLA" rev-parse --short HEAD)"
stage "$A" "Va_s$SEED"; held "$A" "Va_s$SEED"
if [ "$STAGE" = Vb ]; then stage "$B" "Vb_s$SEED" "$(latest "Va_s$SEED")/checkpoint_fitted.ckpt"; held "$B" "Vb_s$SEED"; fi
rm -rf "$OUT/host_snapshots"
say "done"
}
main "$@"; exit $?
