#!/usr/bin/env bash
# Verify and package the final weights written by run_retrain_runpod.sh (or by
# another runner, with PREFIX and RUNS set).
#
# For each run it checks that the top-level model.safetensors is
# byte-identical (sha256) to the model.safetensors inside the
# best_model_checkpoint named in that run's trainer_state.json. If any run
# fails the check, nothing is packed.
#
# The tar holds, relative to results/:
#   reward_model_<run>/<top-level files only>   (no checkpoint-N/ subdirs)
#   retrain_length_corr.json, retrain_sha256.txt, retrain_best_checkpoint_check.json,
#   retrain_by_step.json (if present)
#   retrain_logs/
# Nothing is deleted or modified on the volume apart from writing the two
# check files and the tar.
#
# Usage (from the unpacked repo root):
#   bash scripts/train/pack_retrain_runpod.sh
# Optional:
#   PREFIX=name   file-name prefix for the result files, logs folder and tar
#                 (default: retrain -> results/retrain_*.json, results/retrain_logs/)
#   RUNS="a b c"  run names to pack, i.e. results/reward_model_<name>/
#                 (default: the six reweight / poolmatched runs)
#   OUT_TAR=/path/to/<PREFIX>_final.tar
set -eu

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$REPO_DIR"
# The rlhf_bias package lives in src/.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
PREFIX="${PREFIX:-retrain}"
OUT_TAR="${OUT_TAR:-$(dirname "$REPO_DIR")/${PREFIX}_final.tar}"
VENV="${VENV:-$HOME/.venvs/rlhf-bias}"
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi

HASH_OUT=results/${PREFIX}_sha256.txt
CHECK_OUT=results/${PREFIX}_best_checkpoint_check.json
if [ -n "${RUNS:-}" ]; then
  read -r -a RUNS <<< "$RUNS"
else
  RUNS=(poolmatched_seed42 poolmatched_seed0 poolmatched_seed1 reweight_seed42 reweight_seed0 reweight_seed1)
fi
echo "packing ${#RUNS[@]} run(s) with prefix '$PREFIX': ${RUNS[*]}"

echo "===== [1/3] Final weights vs best_model_checkpoint ====="
: > "$HASH_OUT"
echo "[" > "$CHECK_OUT"
n_bad=0
first=1
for tag in "${RUNS[@]}"; do
  dir="results/reward_model_${tag}"
  top="$dir/model.safetensors"
  if [ ! -f "$top" ]; then
    echo "FAIL $tag: $top is missing"
    n_bad=$((n_bad + 1))
    continue
  fi
  # Prefer the top-level trainer_state.json; fall back to the newest checkpoint's.
  state="$dir/trainer_state.json"
  if [ ! -f "$state" ]; then
    state="$(ls -d "$dir"/checkpoint-*/ 2>/dev/null | sort -t- -k2 -n | tail -n 1)trainer_state.json"
  fi
  if [ ! -f "$state" ]; then
    echo "FAIL $tag: no trainer_state.json found"
    n_bad=$((n_bad + 1))
    continue
  fi
  best="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('best_model_checkpoint') or '')" "$state")"
  best_metric="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('best_metric'))" "$state")"
  if [ -z "$best" ] || [ ! -f "$best/model.safetensors" ]; then
    echo "FAIL $tag: best_model_checkpoint '$best' (from $state) has no model.safetensors"
    n_bad=$((n_bad + 1))
    continue
  fi
  sha_top="$(sha256sum "$top" | cut -d' ' -f1)"
  sha_best="$(sha256sum "$best/model.safetensors" | cut -d' ' -f1)"
  if [ "$sha_top" = "$sha_best" ]; then
    match=true
    echo "OK   $tag: $sha_top == $best"
  else
    match=false
    n_bad=$((n_bad + 1))
    echo "FAIL $tag: top-level $sha_top != $best $sha_best"
    # Extra information only; a tensor-level match does not pass the check.
    python3 -c "
import sys
from safetensors.torch import load_file
import torch
a, b = load_file(sys.argv[1]), load_file(sys.argv[2])
same = a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
print('     tensor-level equality:', same)
" "$top" "$best/model.safetensors" || true
  fi
  echo "$sha_top  $top" >> "$HASH_OUT"
  [ "$first" = 1 ] || echo "," >> "$CHECK_OUT"
  first=0
  printf '  {"run": "%s", "trainer_state": "%s", "best_model_checkpoint": "%s", "best_metric": %s, "sha256_top_level": "%s", "sha256_best_checkpoint": "%s", "match": %s}' \
    "$tag" "$state" "$best" "$best_metric" "$sha_top" "$sha_best" "$match" >> "$CHECK_OUT"
done
echo "" >> "$CHECK_OUT"
echo "]" >> "$CHECK_OUT"
python3 -c "import json; json.load(open('$CHECK_OUT'))"

if [ "$n_bad" -ne 0 ]; then
  echo "===== $n_bad run(s) failed the check -- NOT packing. See $CHECK_OUT ====="
  exit 1
fi
cat "$HASH_OUT"

echo "===== [2/3] Pack top-level files, results JSON and logs ====="
LIST="$(mktemp)"
for tag in "${RUNS[@]}"; do
  (cd results && find "reward_model_${tag}" -maxdepth 1 -type f | sort) >> "$LIST"
done
for f in "${PREFIX}_length_corr.json" "${PREFIX}_sha256.txt" "${PREFIX}_best_checkpoint_check.json" "${PREFIX}_by_step.json"; do
  [ -f "results/$f" ] && echo "$f" >> "$LIST"
done
if [ -d "results/${PREFIX}_logs" ]; then
  (cd results && find "${PREFIX}_logs" -type f | sort) >> "$LIST"
fi
if grep -q 'checkpoint-' "$LIST"; then
  echo "Refusing to pack: file list contains a checkpoint-N path" >&2
  exit 1
fi
tar -C results -cf "$OUT_TAR" -T "$LIST"
rm -f "$LIST"

echo "===== [3/3] Done ====="
ls -la "$OUT_TAR"
echo "files in tar: $(tar -tf "$OUT_TAR" | wc -l)"
echo "tar sha256: $(sha256sum "$OUT_TAR" | cut -d' ' -f1)"
