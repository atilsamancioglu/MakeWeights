#!/bin/bash
# Hand-written circuits plus open heads and neurons, against a random start of the same wide size. Two seeds, 5000 steps.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
go() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "$name" "$@" > "results/train_$name.log" 2>&1 || { echo "FAILED $name"; tail -n 3 "results/train_$name.log"; }; }
for seed in 1 2; do
  go wide_random_$seed --wide --seed $seed &
  go wide_hand_$seed --wide --seed $seed --init results/hand_big100.pt &
  wait
done
go hand_big100_lr1e-3 --init results/hand_big100.pt
for f in results/train_wide_*.log results/train_hand_big100_lr1e-3.log; do tail -n 1 "$f"; done
