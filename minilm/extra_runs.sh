#!/bin/bash
# Runs that were started by hand rather than by one of the race scripts. Same commands, one after another.
cd "$(dirname "$0")/.."
PY=${PY:-python}
$PY minilm/train.py --name random
$PY minilm/train.py --name random_lr2e-3 --lr 2e-3
for seed in 1 2 3; do
  $PY minilm/train.py --name wide_random_lr3e-4$([ $seed = 1 ] || echo _seed$seed) --wide --lr 3e-4 --seed $seed
done
$PY minilm/train.py --name split_hand_d0.2_seed2 --seed 2 --steps 3000 --every 200 --wide --lr 3e-4 --drop 0.2 --init results/small_hand.pt --tokens 1000000 --skip 1000000
$PY minilm/train.py --name split_random_d0_seed2 --seed 2 --steps 3000 --every 200 --wide --lr 3e-4 --tokens 2000000
