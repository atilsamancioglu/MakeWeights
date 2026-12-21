#!/bin/bash
# Builds main.pdf and the two upload packages in paper/dist. Needs tectonic, pdflatex is not required.
set -e
cd "$(dirname "$0")"
if grep -q '@@' main.tex; then echo "unfilled numbers in main.tex"; exit 1; fi
uv run --no-project --with matplotlib python make_figures.py
tectonic main.tex 2>&1 | grep -iE 'warning|error' || true
rm -rf dist; mkdir -p dist/code/paper/figures dist/code/results dist/code/data dist/code/minilm
tar -czf dist/arxiv-source.tar.gz main.tex figures/shuffle.pdf figures/races.pdf
cp main.pdf dist/paper.pdf
C=dist/code
cp ../README.md ../LICENSE ../requirements.txt ../shuffle_test.py $C/
cp ../minilm/*.py ../minilm/*.sh $C/minilm/
cp main.tex make_figures.py $C/paper/; cp figures/*.pdf $C/paper/figures/
cp ../results/*.json $C/results/
cp ../data/corpus.npz $C/data/; cp ${NEURON_EXPLORER:-../../neuron-explorer}/runs/weight_patterns/heldout.txt $C/data/
if grep -rIlE '/Users/|PycharmProjects|@gmail' $C; then echo "private path left in the package"; exit 1; fi
(cd dist && mv code making-weights && zip -qr code-and-data.zip making-weights && rm -rf making-weights)
ls -la dist
