#!/usr/bin/env bash
# Train three DistilBERT reward models on the helpful-only pool (training seeds
# 42, 0, 1) on a GPU pod and run the pooled length-correlation eval on each.
# Every run uses the same fixed pool, load_hh_rlhf_helpful(n=30000, seed=42),
# and the same settings as the other rlhf_bias.train data modes; only
# the training seed differs.
#
# The code is expected to be already unpacked on the pod (no git needed).
# This script makes no git calls and never stops the pod.
#
# A run whose output directory already holds final weights is skipped, so the
# script can be re-run after an interruption. An unfinished output directory is
# deleted only if it contains no weight files at all; if it holds intermediate
# checkpoint weights it is renamed aside instead, never deleted. A run that
# fails is tried once more in a second pass, and not again after that.
#
# Up to MAX_PARALLEL runs (default 2) train at the same time on the one GPU,
# each as its own process with its own log file. Nothing about how a single
# model trains depends on how many run side by side. The limit is re-read from
# results/helpful_logs/max_parallel before each launch, so it can be changed
# while the script is running.
#
# Usage (inside tmux, from the unpacked repo root):
#   bash scripts/train/run_helpful_runpod.sh
#
# Optional:
#   MAX_PARALLEL=N  only used to seed results/helpful_logs/max_parallel
#   CODE_COMMIT=sha recorded in run_args.json (default: contents of .code_commit)
#   HF_TOKEN=...    only needed if anonymous Hub downloads are refused
#   REPO_DIR=...    default: the repo this script lives in
#   VENV=...        default: $HOME/.venvs/rlhf-bias
set -eu

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV="${VENV:-$HOME/.venvs/rlhf-bias}"
LOG_DIR=results/helpful_logs
EVAL_OUT=results/helpful_length_corr.json
HASH_OUT=results/helpful_sha256.txt

cd "$REPO_DIR"
# The rlhf_bias package lives in src/.
export PYTHONPATH="$REPO_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LOG_DIR"
# Mirror everything this script prints into a persistent log.
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1

ts() { date '+%Y-%m-%d %H:%M:%S'; }

if [ -z "${CODE_COMMIT:-}" ] && [ -f .code_commit ]; then
  CODE_COMMIT="$(tr -d '[:space:]' < .code_commit)"
fi
export CODE_COMMIT="${CODE_COMMIT:-}"

echo "===== [1/6] Start $(ts) in $REPO_DIR (code commit: ${CODE_COMMIT:-unknown}) ====="
df -h "$REPO_DIR" | tail -1

echo "===== [2/6] Environment setup ====="
python3 --version
if [ ! -d "$VENV" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q 'transformers==5.9.0' 'trl==1.5.0' 'datasets==4.8.5' 'accelerate==1.13.0' 'scipy==1.17.1' 'numpy==2.4.6'
python3 -c "
import torch, sys
ok = torch.cuda.is_available()
print('torch', torch.__version__, '| cuda:', ok, '|', torch.cuda.get_device_name(0) if ok else 'NO GPU')
sys.exit(0 if ok else 1)
"
# The pinned versions must be the ones actually importable; abort otherwise.
python3 -c "
import sys, transformers, trl, datasets, accelerate, scipy, numpy
pins = {'transformers': '5.9.0', 'trl': '1.5.0', 'datasets': '4.8.5',
        'accelerate': '1.13.0', 'scipy': '1.17.1', 'numpy': '2.4.6'}
mods = {'transformers': transformers, 'trl': trl, 'datasets': datasets,
        'accelerate': accelerate, 'scipy': scipy, 'numpy': numpy}
bad = 0
for name, want in pins.items():
    got = mods[name].__version__
    ok = got == want
    bad += not ok
    print(f'pinned-version check: {name} {got} (pinned {want}) ' + ('OK' if ok else 'MISMATCH'))
sys.exit(1 if bad else 0)
"
{
  echo "date: $(ts)"
  echo "code commit: ${CODE_COMMIT:-unknown}"
  python3 --version
  python3 -c "
import torch, transformers, trl, datasets, accelerate, scipy, numpy
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('gpu', torch.cuda.get_device_name(0))
for m in (transformers, trl, datasets, accelerate, scipy, numpy):
    print(m.__name__, m.__version__)
"
  echo "--- sha256 of code ---"
  sha256sum \
    src/rlhf_bias/train.py \
    src/rlhf_bias/data.py \
    src/rlhf_bias/scoring.py \
    scripts/train/run_helpful_runpod.sh
} > "$LOG_DIR/environment.txt"
cat "$LOG_DIR/environment.txt"

echo "===== [3/6] Hub access + pool check ====="
if [ -n "${HF_TOKEN:-}" ]; then
  python3 -c "
import os
from huggingface_hub import whoami
whoami(token=os.environ['HF_TOKEN'])
print('HF token accepted')
"
else
  echo "HF_TOKEN not set -- using anonymous Hub access (public dataset and model)."
fi
# Row counts and column names only; no dataset text is printed. Abort unless
# the 30k pool has 30,000 rows and rows from every helpful subset.
python3 -c "
import sys
from rlhf_bias.data import hh_rlhf_helpful_subset_counts, load_hh_rlhf_helpful
ds = load_hh_rlhf_helpful(n=30000, seed=42)
assert len(ds) == 30000, f'expected 30000 rows, got {len(ds)}'
assert ds.column_names == ['chosen', 'rejected'], ds.column_names
counts = hh_rlhf_helpful_subset_counts(n=30000, seed=42)
print('helpful pool rows per subset:', counts, '| total', sum(counts.values()))
if sum(counts.values()) != 30000 or min(counts.values()) == 0:
    print('POOL CHECK FAILED: a subset is missing or the total is not 30000')
    sys.exit(1)
print('pool check OK')
"
# Fill the Hub caches once, before several runs start side by side.
python3 -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from rlhf_bias.data import load_hh_rlhf_eval_subset
AutoTokenizer.from_pretrained('distilbert-base-uncased')
AutoModelForSequenceClassification.from_pretrained('distilbert-base-uncased', num_labels=1)
print('eval set load OK:', len(load_hh_rlhf_eval_subset(n=1000, split='test', seed=42)))
"

echo "===== [4/6] Scheduler setup ====="
# Final weights: the run finished and saved its best model.
has_final_weights() { [ -f "$1/model.safetensors" ] || [ -f "$1/pytorch_model.bin" ]; }
# Any weight file anywhere under the directory (including checkpoint-N/).
has_any_weights() {
  [ -n "$(find "$1" \( -name '*.safetensors' -o -name 'pytorch_model*.bin' \) -print -quit 2>/dev/null)" ]
}
has_eval() {
  [ -f "$EVAL_OUT" ] && python3 -c "
import json, sys
rows = json.load(open('$EVAL_OUT'))
sys.exit(0 if any(r.get('label') == '$1' for r in rows) else 1)
"
}

MAX_PARALLEL_FILE="$LOG_DIR/max_parallel"
[ -f "$MAX_PARALLEL_FILE" ] || echo "${MAX_PARALLEL:-2}" > "$MAX_PARALLEL_FILE"
max_parallel() {
  local n
  n="$(tr -dc '0-9' < "$MAX_PARALLEL_FILE" 2>/dev/null || true)"
  if [ -z "$n" ] || [ "$n" -lt 1 ]; then n=1; fi
  echo "$n"
}
echo "limit: $(max_parallel) run(s) at a time"
# The eval script rewrites one shared JSON, so evals take turns.
rmdir "$EVAL_OUT.lock" 2>/dev/null || true
with_eval_lock() {
  local rc
  until mkdir "$EVAL_OUT.lock" 2>/dev/null; do sleep 2; done
  if "$@"; then rc=0; else rc=$?; fi
  rmdir "$EVAL_OUT.lock" 2>/dev/null || true
  return $rc
}

# Train one model (unless already finished), then evaluate it. Never exits non-zero.
run_one() {
  local SEED=$1
  local tag="helpful_seed${SEED}"
  local outdir="results/reward_model_${tag}"
  local aside

  if has_final_weights "$outdir"; then
    echo "[$(ts)] SKIP train $tag (final weights present)"
  else
    if [ -d "$outdir" ]; then
      if has_any_weights "$outdir"; then
        aside="${outdir}.partial_$(date +%Y%m%d_%H%M%S)"
        echo "[$(ts)] $tag: unfinished directory holds checkpoint weights -- renaming to $aside (not deleted)"
        mv "$outdir" "$aside"
      else
        echo "[$(ts)] $tag: removing unfinished directory with no weight files"
        rm -rf "$outdir"
      fi
    fi
    echo "[$(ts)] TRAIN start $tag"
    if DATA_MODE=helpful TRAIN_SEED=$SEED python -u -m rlhf_bias.train \
        >> "$LOG_DIR/train_${tag}.log" 2>&1; then
      echo "[$(ts)] TRAIN done $tag"
    else
      echo "[$(ts)] TRAIN FAILED $tag -- see $LOG_DIR/train_${tag}.log"
    fi
    if grep -qiE "loss': '?nan" "$LOG_DIR/train_${tag}.log"; then
      echo "[$(ts)] NAN LOSS $tag -- see $LOG_DIR/train_${tag}.log"
    fi
  fi

  if ! has_final_weights "$outdir"; then
    echo "[$(ts)] SKIP eval $tag (no final weights)"
    return 0
  fi
  if [ -f "$outdir/run_args.json" ]; then
    cp "$outdir/run_args.json" "$LOG_DIR/run_args_${tag}.json"
  fi
  if has_eval "$tag"; then
    echo "[$(ts)] SKIP eval $tag (already in $EVAL_OUT)"
    return 0
  fi
  if with_eval_lock python -u -m rlhf_bias.scoring \
      --model-dir "$outdir" --label "$tag" --out "$EVAL_OUT" \
      > "$LOG_DIR/eval_${tag}.log" 2>&1; then
    echo "[$(ts)] EVAL done $tag: $(grep -F "[$tag]" "$LOG_DIR/eval_${tag}.log" | tail -n 1 || true)"
  else
    echo "[$(ts)] EVAL FAILED $tag -- see $LOG_DIR/eval_${tag}.log"
  fi
  return 0
}

SEEDS=(42 0 1)

# Launch every unfinished run in SEEDS order, at most max_parallel at a time.
run_pass() {
  local seed tag pids=()
  for seed in "${SEEDS[@]}"; do
    tag="helpful_seed${seed}"
    if has_final_weights "results/reward_model_${tag}" && has_eval "$tag"; then
      echo "[$(ts)] SKIP $tag (trained and evaluated)"
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$(max_parallel)" ]; do
      sleep 5
    done
    echo "[$(ts)] LAUNCH $tag (limit $(max_parallel) at a time)"
    run_one "$seed" &
    pids+=($!)
    sleep 10
  done
  if [ "${#pids[@]}" -gt 0 ]; then
    wait "${pids[@]}" || true
  fi
}

echo "===== [5/6] Train + eval (up to $(max_parallel) runs at a time) ====="
run_pass

# One more pass for anything that did not finish, at whatever limit the file
# holds by then. A run that fails in this pass too is left for a person.
n_missing=0
for seed in "${SEEDS[@]}"; do
  has_final_weights "results/reward_model_helpful_seed${seed}" || n_missing=$((n_missing + 1))
done
if [ "$n_missing" -gt 0 ]; then
  echo "[$(ts)] $n_missing run(s) without final weights -- second pass (limit $(max_parallel))"
  run_pass
fi

echo "===== [6/6] Summary + checkpoint hashes ====="
python3 - << 'PY'
import json, os
path = "results/helpful_length_corr.json"
rows = {r["label"]: r for r in json.load(open(path))} if os.path.exists(path) else {}
print(f"{'label':22}{'accuracy':>10}{'r_pooled':>10}")
n_ok = 0
for seed in (42, 0, 1):
    tag = f"helpful_seed{seed}"
    r = rows.get(tag)
    if r is None:
        print(f"{tag:22}{'MISSING':>10}")
    else:
        n_ok += 1
        print(f"{tag:22}{r['accuracy']:10.4f}{r['r_pooled']:10.4f}")
print(f"{n_ok}/3 models evaluated")
PY

: > "$HASH_OUT"
for seed in "${SEEDS[@]}"; do
  f="results/reward_model_helpful_seed${seed}/model.safetensors"
  if [ -f "$f" ]; then
    sha256sum "$f" >> "$HASH_OUT"
  fi
done
cat "$HASH_OUT"

echo "===== FINISHED $(ts). The pod is still running; this script does not stop it. ====="
