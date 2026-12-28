#!/usr/bin/env bash
# Run from a clean checkout with a C compiler and a local Python 3.11+ interpreter.
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'rm -f "$tmp/roundtrip"; rmdir "$tmp"' EXIT
"${CC:-cc}" -std=c11 -Wall -Wextra -O2 reference/roundtrip.c reference/fixed.c -o "$tmp/roundtrip"
"$tmp/roundtrip"
echo
for script in cuda/*.sh; do bash -n "$script"; done
for dev in h100 b200; do
    echo "Checking $dev"
    (cd "cuda/$dev" && bash -n build86.sh && uv run --offline --isolated --python '>=3.11' python -B final86.py sources)
done
echo
uv run --offline --isolated --python '>=3.11' python -B benchmarks/check.py
