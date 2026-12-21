#!/bin/bash
# Same question with a small step budget and its own learning-rate schedule, two seeds.
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
PY=${PY:-python}
for seed in 1 2; do
  go() { name=$1; shift; caffeinate -i $PY minilm/train.py --name "short_${name}_$seed" --steps 750 --seed $seed "$@" > "results/train_short_${name}_$seed.log" 2>&1 || echo "FAILED $name $seed"; }
  go random & go hand --init results/hand.pt & go tokens --init results/hand.pt --part tokens &
  wait
done
for f in results/train_short_*.log; do tail -n 1 "$f"; done
