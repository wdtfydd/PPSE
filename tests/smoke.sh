#!/usr/bin/env bash
set -eu
work=$(mktemp -d)
export OMP_NUM_THREADS=1
args=(--config configs/smoke.yaml --data "$work/data" --output "$work/out")
python -m ppse sample "${args[@]}"
python -m ppse train "${args[@]}"
python -m ppse predict "${args[@]}" --checkpoint "$work/out/ppse.pt"
python -m ppse evaluate "${args[@]}" --checkpoint "$work/out/ppse.pt"
test -s "$work/out/synthetic_ppse.npz"
