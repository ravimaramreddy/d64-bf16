#!/bin/bash
# Compile and run the pinned, single-GPU Gemma text worker.
set -euo pipefail
cd "$(dirname "$0")"
base="$PWD"
export PATH="$base/bin:/usr/local/cuda/bin:$PATH" DO_NOT_TRACK=1 OMP_NUM_THREADS=4
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=240
export HF_HOME="${HF_HOME:-$base/hf}" UV_CACHE_DIR="${UV_CACHE_DIR:-$base/uv-cache}"
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
unset PYTHONPATH PYTHONOPTIMIZE
serve(){ uv run --offline --no-project --python "$base/sserve/bin/python" python -u "$@"; }
read_model(){ uv run --offline --no-project --python "$base/reader/bin/python" python -u "$@"; }
offline(){ export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; }
env86(){
    if [[ ! -x sserve/bin/python ]];then uv venv --python 3.12 sserve;fi
    if [[ ! -x reader/bin/python ]];then uv venv --python 3.12 reader;fi
    uv pip install --python sserve/bin/python --requirement requirements.txt
    uv pip install --python reader/bin/python huggingface-hub==0.36.0
}
fetch86(){
    read_model fetch.py
    read_model tokenizer16.py
    if [[ ! -e text ]];then read_model extract11.py;fi
    test -s export11.json
}
compile86(){
    serve final86.py sources
    case "$(cat tier)" in h100) gpu=sm_90;;b200) gpu=sm_100;; *) exit 2;;esac
    while read -r lib file;do
        echo "Compiling $lib for $gpu"
        nvcc -std=c++17 -O3 -arch="$gpu" --split-compile=4 -Xcompiler -fPIC -shared "cuda/$file" -o "_$lib.so.new"
        mv "_$lib.so.new" "_$lib.so"
    done <compile.tsv
}
pack86(){
    offline
    serve final86.py sources
    mkdir -p runtime
    if [[ ! -e runtime/d64-archive ]];then serve pack72.py --write runtime/d64-archive;fi
    serve final86.py link
}
verify86(){
    offline
    serve final86.py prepare
    if [[ "$1" == confirm ]];then (cd test86;serve verify69.py --confirm);else (cd test86;serve verify69.py);fi
    serve final86.py "$1"
}
if (( $# == 0 ));then echo 'Use all or one of env, fetch, compile, pack, verify, confirm, run.';exit 2;fi
mode=$1;shift
case "$mode" in
    env) env86;;
    fetch) fetch86;;
    compile) compile86;;
    pack) pack86;;
    verify|confirm) verify86 "$mode";;
    run) offline;cd runtime;serve run69.py "$@";;
    all) env86;fetch86;compile86;pack86;verify86 verify;verify86 confirm;;
    *) exit 2;;
esac
