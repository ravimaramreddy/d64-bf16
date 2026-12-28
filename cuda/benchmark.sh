#!/usr/bin/env bash
# Run the D64 half of the fixed-batch test in two fresh worker processes.
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
case "${1:-}" in
    h100) export CHECK157=147 TAG157=k43sg ;;
    b200) export CHECK157=146 TAG157=k166 ;;
    *) echo 'Usage: bash cuda/benchmark.sh h100|b200' >&2; exit 2 ;;
esac
cd "$1"
if [[ ! -s bench86.json || ! -s bench86-confirm.json || ! -s runtime/release.json ]]; then
    echo "Run bash build86.sh all in cuda/$1 first." >&2
    exit 1
fi
export PATH="$PWD/bin:/usr/local/cuda/bin:$PATH" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1
unset PYTHONPATH PYTHONOPTIMIZE
interpreter="$PWD/sserve/bin/python"
worker() {
    uv run --offline --no-project --python "$interpreter" python -u "$@"
}
worker final86.py sources
if [[ ! -s "runtime/sg$CHECK157-check.json" ]]; then
    bash "$root/install$CHECK157.sh"
fi
for f in cases11.py verify69.py prompts8.json spec.json examples69.json "$root/verify157.py"; do
    dst="runtime/${f##*/}"
    if [[ -e $dst ]]; then
        cmp "$f" "$dst"
    else
        cp "$f" "$dst"
    fi
done
cd runtime
worker verify157.py
worker verify157.py --confirm
worker - "$TAG157" <<'PY'
from pathlib import Path
import json, sys

seconds = 0
tokens = 0
for suffix in ("", "-confirm"):
    path = Path(f"bench157-{sys.argv[1]}{suffix}.json")
    data = json.loads(path.read_bytes())
    if not data["example_match"] or data["stock_score_matches"] != 8 or len(data["rows"]) != 8:
        raise SystemExit(f"Reference check failed in {path}")
    for row in data["rows"]:
        if len(row["tokens"]) != 8 or any(len(seq) != 129 for seq in row["tokens"]):
            raise SystemExit(f"Unexpected token count in {path}")
        seconds += row["full"]
        tokens += 8 * 129
print(f"D64  {tokens:,} output tokens in {seconds:.4f} s  ({tokens / seconds:,.2f} tokens/s)")
PY
