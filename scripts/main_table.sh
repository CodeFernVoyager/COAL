#!/usr/bin/env bash
# Main results: accuracy on four benchmarks (Basil, ALoDLM) and per-token loss on WikiText-103 (LDLM).
# Usage: OUT=runs bash scripts/main_table.sh
set -euo pipefail
OUT=${OUT:-runs}

BLOCK="standard;standard-2;standard-1;loopmdm;last-loop;last-loop-1;two-copies;carry-1;cofre-1;coal;coal-2;coal-1"
TEXT="standard;standard-4;standard-2;standard-1;loopmdm;last-loop;last-loop-1;two-copies;carry-1;cofre-1;coal;coal-4;coal-2;coal-1"
WINDOW="standard;last-loop;two-copies;carry;coal"
PARALLEL="entropy,q=0.4,tau=0.4"

longest() { if [ "$1" = math500-test ]; then echo 4096; else echo 1024; fi; }

for data in gsm8k-test math500-test mbpp-test humaneval-test; do
  n=$(longest "$data")
  for seed in 0 1 2; do
    python run.py --base basil-1b --data "$data" --max_new "$n" --seed "$seed" --policies "$BLOCK" --out "$OUT/basil-1b"
  done
  for base in ALoDLM-1.7B ALoDLM-8B; do
    batch=64
    if [ "$base" = ALoDLM-8B ]; then batch=32; fi
    python run.py --base "$base" --data "$data" --max_new "$n" --batch "$batch" --policies "$WINDOW;coal-one" --out "$OUT/$base"
    python run.py --base "$base" --data "$data" --max_new "$n" --batch "$batch" --decode "$PARALLEL" --policies "$WINDOW" --out "$OUT/$base"
  done
done

for seed in 0 1 2; do
  for k in 1 4; do
    python run.py --base ldlm-1.3b-control-anneal-s1337 --data wiki-test:0:60 --max_new 256 --teacher "order,k=$k" \
      --seed "$seed" --policies "$TEXT" --out "$OUT/ldlm-1.3b"
  done
done
