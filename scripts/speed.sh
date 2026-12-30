#!/usr/bin/env bash
# Throughput, time per denoising step and KV memory. Run on an otherwise idle GPU.
# Usage: OUT=runs/speed bash scripts/speed.sh
set -euo pipefail
OUT=${OUT:-runs/speed}
PARALLEL="entropy,q=0.4,tau=0.4"

python bench.py --base basil-1b --batch 1,8,64,256 --out "$OUT" \
  --policies "standard;standard-2;standard-1;loopmdm;last-loop;coal;coal-2;coal-1"
python bench.py --base basil-1b --batch 1,8 --repeat 1 --policies "standard,cache=0" --out "$OUT"

python bench.py --base ALoDLM-1.7B --batch 1,8,64,256 --n 16 --policies "standard;last-loop;coal;coal-one" --out "$OUT"
python bench.py --base ALoDLM-1.7B --batch 1,8,64,256 --n 16 --decode "$PARALLEL" --policies "standard;last-loop;coal" --out "$OUT"

python bench.py --base ldlm-1.3b-control-anneal-s1337 --batch 1,8,64 --n 16 --out "$OUT" \
  --policies "standard;standard-4;standard-2;loopmdm;last-loop;coal;coal-4;coal-2;coal-1"
python bench.py --base ldlm-1.3b-control-anneal-s1337 --batch 1 --repeat 1 --n 16 --policies "standard,cache=0" --out "$OUT"
