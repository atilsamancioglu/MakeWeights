# Writing a small language model's weights by counting

Code, data and results for the paper "Writing a Small Language Model's Weights by Counting Saves Training Steps, Not Data".

## Files
- `shuffle_test.py`: moves the weights of Qwen3.5-4B to other places and measures the loss (Section 3).
- `minilm/write_weights.py`: writes all weights of the small transformer from counts (Section 4). `factor.py` factorises the
  bigram table, `ngram.py` holds the n-gram baselines, `model.py` the transformer, `data.py` the corpus.
- `minilm/train.py`: ordinary training from a random or a written start (Sections 5 and 6).
- `minilm/*.sh`: the exact commands behind every run. `extra_runs.sh` lists runs that were started individually.
- `minilm/final_test.py`, `small_test.py`, `compare.py`, `plasticity.py`, `memorised.py`: tables and measurements.
- `paper/`: LaTeX source and `make_figures.py`, which draws the figures from `results/*.json`.
- `results/`: training curves and final tables as JSON. Model checkpoints are left out because of their size.
- `data/corpus.npz`: the tokenised corpus, with training text, development and test windows. `data/heldout.txt`, the
  text for the shuffle test, is in the Zenodo archive (doi:10.5281/zenodo.25479929), as are all files of this repository.

## Running it
Python 3.13 with the packages in `requirements.txt`. The code expects an Apple GPU (`mps`); on other hardware replace that
device name. Run everything from the project folder:

    python minilm/write_weights.py                                                        # results/hand.pt
    python minilm/write_weights.py --big 100 --save results/hand_big100.pt                # constant 100
    python minilm/write_weights.py --big 100 --tokens 1000000 --save results/small_hand.pt
    python minilm/write_weights.py --big 100 --tokens 2000000 --save results/split_hand_2m.pt
    python shuffle_test.py --text data/heldout.txt                                        # downloads nothing: Qwen3.5-4B must be in the local cache

The races need about 10 to 25 minutes per run on an M2 Max. Losses repeat to about four decimals when weights are rewritten;
training runs on a GPU are not bitwise repeatable.

## Licences
Code: MIT (see LICENSE). The text in `data/` comes from FineWeb-Edu (HuggingFaceFW/fineweb-edu), released under ODC-By 1.0.
