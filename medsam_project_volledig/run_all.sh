#!/usr/bin/env bash
# Reproduce the main result in one command:  bash run_all.sh
# Expects the SegRap2023 data in data/images and data/task002 (see README).
set -euo pipefail

python -m pytest -q
python run_experiment.py --ct-root data/images --label-root data/task002 --subset test
python make_figure.py --subset test
