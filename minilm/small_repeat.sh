#!/bin/bash
# Small-data test, stage 2: repeat the leading setting with a second seed, and try the embedding/output-only start.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
while pgrep -f minilm/small_grid.sh >/dev/null; do sleep 5; done
go() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "$name" --tokens 1000000 --steps 2000 --every 100 --wide --drop 0.2 --lr 3e-4 "$@" > "results/train_$name.log" 2>&1 || { echo "FAILED $name"; tail -n 3 "results/train_$name.log"; }; }
go small_hand_seed2 --seed 2 --init results/small_hand.pt &
go small_random_seed2 --seed 2 &
wait
go small_tokens --init results/small_hand.pt --part tokens
echo done
