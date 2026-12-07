#!/bin/bash
# gate.sh : the organisers' promotion gate (eval/promote.py of the PHerc0332 dataset) between two runs of arm.sh, seed by seed.
#
#   bash fitter/gate.sh CAND REF [--stage Va|Vb] [--mode promote|equivalence]
#
# CAND, REF  run folders of arm.sh; seeds scored in both are paired
# promote.py names three paths on the organisers' workstation; they are pointed at REF's scorer records, the truth lines and
# the held patches' bounding boxes (read from REF's store). Out: CAND/promote_vs_<REF>.json and the report on stdout.
# Environment: DATA and VILLA, as for arm.sh.
set -euo pipefail
case ${1:-} in -h|--help|'') sed -n '2,10p' "$0"; exit 0;; esac
C=$(realpath "$1") R=$(realpath "$2"); shift 2; MODE=promote STAGE=Va
while [ $# -gt 0 ]; do case $1 in --mode) MODE=$2;; --stage) STAGE=$2;; *) echo "gate.sh: unknown argument $1" >&2; exit 2;; esac; shift 2; done
: "${DATA:?set DATA}" "${VILLA:?set VILLA}"
PY=$VILLA/spiral-fitting/.venv/bin/python G=$R/gate
mkdir -p "$G"
if [ ! -f "$G/promote.py" ]; then
  sed -e "s#/media/djosey/nvme4/fibers/PHerc0332_vcslices.volpkg.json#$DATA/slice_lines/PHerc0332_vcslices.volpkg.json#g" \
      -e "s#/media/djosey/nvme4/spiral_0332/work#$R/D/work#g" -e "s#/media/djosey/nvme4/spiral_0332#$R/D#g" \
      "$DATA/eval/promote.py" > "$G/promote.py"
  ! grep -q -E '/(media|home)/djosey' "$G/promote.py" || { echo "gate.sh: workstation paths remain in promote.py" >&2; exit 1; }
fi
if [ ! -d "$G/patch_meta" ]; then
  "$PY" - "$R/store.vcobj" "$G/patch_meta" <<'PYEOF'
import json, sys
from pathlib import Path
from vc_object_store.locations import open_store
out = Path(sys.argv[2])
with open_store(sys.argv[1], read_only=True) as s:
    for r in s.objects_by_kind('surface'):
        if r['name'].startswith('band-'):
            x0, y0, z0, x1, y1, z1 = r['surface']['bbox']
            d = out / f"{r['name']}.tifxyz"; d.mkdir(parents=True, exist_ok=True)
            (d / 'meta.json').write_text(json.dumps({'bbox': [[x0, y0, z0], [x1, y1, z1]]}))
PYEOF
fi
cands=() refs=()
for s in 1 2; do
  if [ -f "$C/scores_${STAGE}_s$s.json" ] && [ -f "$R/scores_${STAGE}_s$s.json" ]; then
    cands+=("$C/scores_${STAGE}_s$s.json"); refs+=("$R/scores_${STAGE}_s$s.json"); fi
done
[ ${#cands[@]} -gt 0 ] || { echo "gate.sh: no seed scored in both runs" >&2; exit 1; }
"$PY" "$G/promote.py" --cand "${cands[@]}" --ref "${refs[@]}" --mode "$MODE" --patch-meta-dir "$G/patch_meta" \
    --out "$C/promote_vs_$(basename "$R")$([ "$STAGE" = Va ] || echo "_$STAGE").json"
