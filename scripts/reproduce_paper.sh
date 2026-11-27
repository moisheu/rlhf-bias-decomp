#!/usr/bin/env bash
# Regenerate every figure and table of the paper and check every reported number, using only
# the files committed under results/. CPU only. No model is loaded and nothing is downloaded.
#
#   pip install -r requirements.txt
#   bash scripts/reproduce_paper.sh
#
# PYTHON=... selects the interpreter (default: python).
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg
export HF_HUB_OFFLINE=1
PYTHON="${PYTHON:-python}"
start=$(date +%s)

echo "===== [1/4] Exploratory PKU-SafeRLHF agreement, from results/pku_scores.csv ====="
"$PYTHON" -m scripts.analysis.pku_agreement

echo "===== [2/4] Figures 1 to 6, from the results JSON ====="
"$PYTHON" -m scripts.make_figures

echo "===== [3/4] Tables 1 to 4 ====="
"$PYTHON" -m scripts.make_tables

echo "===== [4/4] Every reported number ====="
"$PYTHON" -m scripts.verify_paper_numbers --out tables/paper_numbers.md

echo
echo "Done in $(( $(date +%s) - start )) s."
if command -v git >/dev/null 2>&1 && git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  changed="$(git status --porcelain -- figures tables results)"
  if [ -z "$changed" ]; then
    echo "Regenerated files are identical to the committed ones."
  else
    echo "Regenerated files that differ from the committed ones:"
    echo "$changed"
  fi
fi
