#!/bin/bash
# Small-data test, stage 1: counts and training both see only the same 1M tokens. Each start gets the same settings.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
go() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "$name" --tokens 1000000 --steps 2000 --every 100 "$@" > "results/train_$name.log" 2>&1 || { echo "FAILED $name"; tail -n 3 "results/train_$name.log"; }; }
for drop in 0.2 0; do for lr in 1e-3 3e-4; do
  go small_hand_d${drop}_lr$lr --wide --drop $drop --lr $lr --init results/small_hand.pt &
  go small_random_d${drop}_lr$lr --wide --drop $drop --lr $lr &
  wait
done; done
go small_narrow_d0.2_lr1e-3 --drop 0.2 --lr 1e-3 &
go small_narrow_d0.2_lr3e-4 --drop 0.2 --lr 3e-4 &
wait
echo done
