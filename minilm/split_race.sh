#!/bin/bash
# Is the small-data loss caused by counting and training on the same text? Everybody gets the same 2M tokens, A + B.
#   split_hand    counts A, trains on B          split_random  trains on A + B
#   split_both    counts A + B, trains on A + B  split_more    counts A, trains on A + B
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
go() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "$name" --steps 3000 --every 200 --wide --lr 3e-4 "$@" > "results/train_$name.log" 2>&1 || { echo "FAILED $name"; tail -n 3 "results/train_$name.log"; }; }
for drop in 0.2 0; do
  go split_hand_d$drop --drop $drop --init results/small_hand.pt --tokens 1000000 --skip 1000000 &
  go split_random_d$drop --drop $drop --tokens 2000000 &
  wait
done
go split_both_d0.2 --drop 0.2 --init results/split_hand_2m.pt --tokens 2000000 &
go split_more_d0.2 --drop 0.2 --init results/small_hand.pt --tokens 2000000 &
wait
echo done
