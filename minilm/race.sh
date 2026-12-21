#!/bin/bash
# Every start gets the same data order and number of steps. Two runs at a time; stops a queue at the first failure.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
run() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "$name" "$@" > "results/train_$name.log" 2>&1 || { echo "FAILED $name"; tail -3 "results/train_$name.log"; return 1; }; }
( run hand_lr1e-3 --init results/hand.pt --lr 1e-3 && run tokens --init results/hand.pt --part tokens && run random_lr3e-4 --lr 3e-4 ) &
( run hand_lr3e-4 --init results/hand.pt --lr 3e-4 && run shuffled --init results/hand.pt --part shuffled ) &
wait
tail -qn 1 results/train_*.log
