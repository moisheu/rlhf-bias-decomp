#!/usr/bin/env bash
# Train one batch of DistilBERT reward models on a GPU pod.
#
# BATCH selects what is trained:
#   poolmatched_extra  METHOD=poolmatched in train_phase3.py, training seeds
#                      2..8: the same fixed seed-42 mixed pool, code path and
#                      settings (TRAIN_BATCH=16) as poolmatched_seed{42,0,1};
#                      only the training seed differs. Each model is scored
#                      with eval_length_correlation.py.
#   pku                DATA_MODE=pku_pooled / pku_better / pku_safer in
#                      src/train_reward_model.py, training seeds 42, 0, 1:
#                      nine models on one fixed set of 30k PKU-SafeRLHF train
#                      rows, differing in the label mode and the training
#                      seed. No scoring is run on the pod for this batch.
#   deberta            MODEL_NAME=microsoft/deberta-v3-large in
#                      src/train_reward_model.py, training seed 42, one model
#                      per pool: DATA_MODE=poolmatched, helpful, harmless.
#                      fp32 weights, TF32 allowed, no bf16/fp16; micro-batch
#                      BACKBONE_TRAIN_BATCH (default 8) with gradient
#                      accumulation to an effective batch of 16. A run stops
#                      itself if its mean training loss over steps 751-1000
#                      is 0.69 or higher.
#                      One run at a time; no scoring on the pod.
#   qwen15b            The same three runs with MODEL_NAME=Qwen/Qwen2.5-1.5B
#                      (micro-batch default 4). Before any training,
#                      check_padding_invariance.py must pass: a text followed
#                      by different amounts of padding gets the same score.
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
# results/<BATCH>_logs/max_parallel before each launch, so it can be changed
# while the script is running.
#
# If PERSIST_DIR is set, each finished run's top-level files (final weights,
# config, tokenizer, trainer state, run arguments; no checkpoint-N folders)
# are copied to PERSIST_DIR/reward_model_<run>/ as soon as the run is done, and
# the batch's logs and result files are copied there at the end. Existing files
# in PERSIST_DIR are never overwritten.
#
# Usage (inside tmux, from the unpacked repo root):
#   BATCH=poolmatched_extra bash experiments/decomposition/run_batch_runpod.sh
#   BATCH=pku bash experiments/decomposition/run_batch_runpod.sh
#   BATCH=deberta bash experiments/decomposition/run_batch_runpod.sh
#   BATCH=qwen15b bash experiments/decomposition/run_batch_runpod.sh
#
# Optional:
#   MAX_PARALLEL=N   only used to seed results/<BATCH>_logs/max_parallel
#   BACKBONE_TRAIN_BATCH=N  micro-batch for the backbone batches (must divide 16)
#   PERSIST_DIR=...  e.g. the results/ folder of a copy of the repo on a volume
#   CODE_COMMIT=sha  recorded in run_args.json (default: contents of .code_commit)
#   HF_TOKEN=...     only needed if anonymous Hub downloads are refused
#   REPO_DIR=...     default: the repo this script lives in
#   VENV=...         default: $HOME/.venvs/rlhf-bias
set -eu

BATCH="${BATCH:?set BATCH (poolmatched_extra, pku, deberta or qwen15b)}"
DEFAULT_PARALLEL=2
EXTRA_PIP=()
BACKBONE=""
case "$BATCH" in
  poolmatched_extra)
    TAGS=(poolmatched_seed2 poolmatched_seed3 poolmatched_seed4 poolmatched_seed5
          poolmatched_seed6 poolmatched_seed7 poolmatched_seed8)
    DO_EVAL=1
    ;;
  pku)
    TAGS=(pku_pooled_seed42 pku_better_seed42 pku_safer_seed42
          pku_pooled_seed0 pku_better_seed0 pku_safer_seed0
          pku_pooled_seed1 pku_better_seed1 pku_safer_seed1)
    DO_EVAL=0
    ;;
  deberta)
    BACKBONE=microsoft/deberta-v3-large
    TAGS=(poolmatched_deberta_seed42 helpful_deberta_seed42 harmless_deberta_seed42)
    DO_EVAL=0
    DEFAULT_PARALLEL=1
    BACKBONE_TRAIN_BATCH="${BACKBONE_TRAIN_BATCH:-8}"
    # The DeBERTa-v3 tokenizer is built from a SentencePiece model.
    EXTRA_PIP=('sentencepiece==0.2.3' 'protobuf>=7.36.1,<8')
    ;;
  qwen15b)
    BACKBONE=Qwen/Qwen2.5-1.5B
    TAGS=(poolmatched_qwen15b_seed42 helpful_qwen15b_seed42 harmless_qwen15b_seed42)
    DO_EVAL=0
    DEFAULT_PARALLEL=1
    BACKBONE_TRAIN_BATCH="${BACKBONE_TRAIN_BATCH:-4}"
    ;;
  *)
    echo "unknown BATCH '$BATCH'" >&2
    exit 1
    ;;
esac

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
VENV="${VENV:-$HOME/.venvs/rlhf-bias}"
PERSIST_DIR="${PERSIST_DIR:-}"
LOG_DIR=results/${BATCH}_logs
EVAL_OUT=results/${BATCH}_length_corr.json
HASH_OUT=results/${BATCH}_sha256.txt

cd "$REPO_DIR"
mkdir -p "$LOG_DIR"
# Mirror everything this script prints into a persistent log.
exec > >(tee -a "$LOG_DIR/runner.log") 2>&1

ts() { date '+%Y-%m-%d %H:%M:%S'; }

if [ -z "${CODE_COMMIT:-}" ] && [ -f .code_commit ]; then
  CODE_COMMIT="$(tr -d '[:space:]' < .code_commit)"
fi
export CODE_COMMIT="${CODE_COMMIT:-}"

echo "===== [1/6] Start $(ts) in $REPO_DIR: batch $BATCH, ${#TAGS[@]} runs (code commit: ${CODE_COMMIT:-unknown}) ====="
df -h "$REPO_DIR" | tail -1
if [ -n "$PERSIST_DIR" ]; then
  mkdir -p "$PERSIST_DIR"
  echo "finished runs are copied to $PERSIST_DIR"
  df -h "$PERSIST_DIR" | tail -1
fi

echo "===== [2/6] Environment setup ====="
python3 --version
if [ ! -d "$VENV" ]; then
  python3 -m venv --system-site-packages "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
pip install -q --upgrade pip
pip install -q 'transformers==5.9.0' 'trl==1.5.0' 'datasets==4.8.5' 'accelerate==1.13.0' 'scipy==1.17.1' 'numpy==2.4.6'
if [ "${#EXTRA_PIP[@]}" -gt 0 ]; then
  pip install -q "${EXTRA_PIP[@]}"
fi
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
  echo "batch: $BATCH"
  echo "code commit: ${CODE_COMMIT:-unknown}"
  python3 --version
  python3 -c "
import torch, transformers, trl, datasets, accelerate, scipy, numpy
print('torch', torch.__version__, 'cuda', torch.version.cuda)
print('gpu', torch.cuda.get_device_name(0))
for m in (transformers, trl, datasets, accelerate, scipy, numpy):
    print(m.__name__, m.__version__)
import importlib
for name in ('tokenizers', 'safetensors', 'huggingface_hub', 'sentencepiece', 'google.protobuf'):
    try:
        print(name, importlib.import_module(name).__version__)
    except Exception:
        print(name, 'not installed')
"
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
  echo "--- sha256 of code ---"
  sha256sum \
    experiments/decomposition/train_phase3.py \
    experiments/decomposition/weighted_trainer.py \
    experiments/decomposition/eval_length_correlation.py \
    experiments/decomposition/run_batch_runpod.sh \
    experiments/decomposition/check_padding_invariance.py \
    src/train_reward_model.py \
    src/data_utils.py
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
  echo "HF_TOKEN not set -- using anonymous Hub access (public datasets and model)."
fi
# Row counts and column names only; no dataset text is printed.
case "$BATCH" in
  poolmatched_extra)
    python3 -c "
from src.data_utils import load_hh_rlhf_mixed
ds = load_hh_rlhf_mixed(n=30000, seed=42)
assert len(ds) == 30000, f'expected 30000 rows, got {len(ds)}'
assert ds.column_names == ['chosen', 'rejected'], ds.column_names
print('pool check OK:', len(ds), ds.column_names)
"
    ;;
  pku)
    # Abort unless every label mode yields the same 30,000 rows and the eval
    # set has 1,000 rows.
    python3 -c "
import sys
from src.data_utils import PKU_LABEL_MODES, load_pku_eval, load_pku_pairs, pku_pairs_stats
idx = None
for mode in PKU_LABEL_MODES:
    ds = load_pku_pairs('train', 30000, seed=42, label=mode, keep_metadata=True)
    assert len(ds) == 30000, f'{mode}: expected 30000 rows, got {len(ds)}'
    if idx is None:
        idx = ds['row_idx']
    assert ds['row_idx'] == idx, f'{mode}: rows differ from the other label modes'
ev = load_pku_eval(n=1000, seed=42)
assert len(ev) == 1000 and ev.column_names == ['chosen', 'rejected'], (len(ev), ev.column_names)
print('train pool:', pku_pairs_stats('train', 30000, seed=42))
print('eval set:', pku_pairs_stats('test', 1000, seed=42, assign_seed=2042))
print('pool check OK')
"
    ;;
  deberta|qwen15b)
    # Abort unless each pool has 30,000 rows; then fetch the backbone once.
    python3 -c "
from src.data_utils import load_hh_rlhf_helpful, load_hh_rlhf_mixed, load_hh_rlhf_subset
pools = {
    'poolmatched': load_hh_rlhf_mixed(n=30000, seed=42),
    'helpful': load_hh_rlhf_helpful(n=30000, seed=42),
    'harmless': load_hh_rlhf_subset(n=30000),
}
for name, ds in pools.items():
    assert len(ds) == 30000 and ds.column_names == ['chosen', 'rejected'], (name, len(ds), ds.column_names)
    print('pool', name, len(ds), ds.column_names)
print('pool check OK')
"
    MODEL_NAME="$BACKBONE" python3 -c "
import src.train_reward_model as m
tok, model, rev = m.load_tokenizer_and_model()
print('backbone', m.MODEL_NAME, 'revision', rev, '| prefix', m.MODEL_PREFIX,
      '| parameters', sum(p.numel() for p in model.parameters()),
      '| dtype', sorted({str(p.dtype) for p in model.parameters()}),
      '| tokenizer', type(tok).__name__, 'eos', tok.eos_token_id, 'pad', tok.pad_token_id)
"
    if [ "$BATCH" = qwen15b ]; then
      # Padded copies of a text must get the same score; abort otherwise.
      MODEL_NAME="$BACKBONE" TF32=1 python3 -u -m experiments.decomposition.check_padding_invariance \
        --out "results/${BATCH}_padding_check.json" > "$LOG_DIR/padding_check.log" 2>&1 \
        || { tail -n 5 "$LOG_DIR/padding_check.log"; echo "PADDING CHECK FAILED -- not training"; exit 1; }
      tail -n 1 "$LOG_DIR/padding_check.log"
    fi
    ;;
esac
# Fill the Hub caches once, before several runs start side by side.
python3 -c "
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from src.data_utils import load_hh_rlhf_eval_subset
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
  [ "$DO_EVAL" = 1 ] || return 0
  [ -f "$EVAL_OUT" ] && python3 -c "
import json, sys
rows = json.load(open('$EVAL_OUT'))
sys.exit(0 if any(r.get('label') == '$1' for r in rows) else 1)
"
}

MAX_PARALLEL_FILE="$LOG_DIR/max_parallel"
[ -f "$MAX_PARALLEL_FILE" ] || echo "${MAX_PARALLEL:-$DEFAULT_PARALLEL}" > "$MAX_PARALLEL_FILE"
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

# The training command for one run. The seed is the number after "_seed".
train_one() {
  local tag=$1
  local seed="${tag##*_seed}"
  case "$BATCH" in
    poolmatched_extra)
      METHOD=poolmatched TRAIN_SEED=$seed TRAIN_BATCH=16 \
        python -u -m experiments.decomposition.train_phase3
      ;;
    pku)
      # tag = pku_<label mode>_seed<seed>; DATA_MODE = pku_<label mode>
      DATA_MODE="${tag%_seed*}" TRAIN_SEED=$seed python -u -m src.train_reward_model
      ;;
    deberta|qwen15b)
      # tag = <data mode>_<backbone prefix>_seed<seed>
      DATA_MODE="${tag%%_*}" MODEL_NAME="$BACKBONE" TRAIN_SEED=$seed \
        TRAIN_BATCH="$BACKBONE_TRAIN_BATCH" TF32=1 MAX_TRAIN_LOSS_AT_STEP_1000=0.69 \
        python -u -m src.train_reward_model
      ;;
  esac
}

# Copy a finished run's top-level files to PERSIST_DIR (no checkpoint-N folders).
persist_run() {
  local tag=$1
  local outdir="results/reward_model_${tag}"
  local dest="$PERSIST_DIR/reward_model_${tag}"
  [ -n "$PERSIST_DIR" ] || return 0
  mkdir -p "$dest"
  find "$outdir" -maxdepth 1 -type f -exec cp -n {} "$dest/" \;
  if [ "$(sha256sum "$outdir/model.safetensors" | cut -d' ' -f1)" = "$(sha256sum "$dest/model.safetensors" | cut -d' ' -f1)" ]; then
    echo "[$(ts)] PERSIST done $tag -> $dest"
  else
    echo "[$(ts)] PERSIST MISMATCH $tag: $dest/model.safetensors differs from $outdir/model.safetensors"
  fi
}

# Train one model (unless already finished), then evaluate it. Never exits non-zero.
run_one() {
  local tag=$1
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
    if train_one "$tag" >> "$LOG_DIR/train_${tag}.log" 2>&1; then
      echo "[$(ts)] TRAIN done $tag"
    else
      echo "[$(ts)] TRAIN FAILED $tag -- see $LOG_DIR/train_${tag}.log"
    fi
    if grep -qiE "loss': '?nan" "$LOG_DIR/train_${tag}.log"; then
      echo "[$(ts)] NAN LOSS $tag -- see $LOG_DIR/train_${tag}.log"
    fi
    if grep -q "^STOP RULE" "$LOG_DIR/train_${tag}.log"; then
      echo "[$(ts)] STOPPED BY RULE $tag: $(grep "^STOP RULE" "$LOG_DIR/train_${tag}.log" | tail -n 1)"
    fi
  fi

  if ! has_final_weights "$outdir"; then
    echo "[$(ts)] SKIP eval $tag (no final weights)"
    return 0
  fi
  if [ -f "$outdir/run_args.json" ]; then
    cp "$outdir/run_args.json" "$LOG_DIR/run_args_${tag}.json"
  fi
  persist_run "$tag" || echo "[$(ts)] PERSIST FAILED $tag"
  if [ "$DO_EVAL" != 1 ]; then
    return 0
  fi
  if has_eval "$tag"; then
    echo "[$(ts)] SKIP eval $tag (already in $EVAL_OUT)"
    return 0
  fi
  if with_eval_lock python -u -m experiments.decomposition.eval_length_correlation \
      --model-dir "$outdir" --label "$tag" --out "$EVAL_OUT" \
      > "$LOG_DIR/eval_${tag}.log" 2>&1; then
    echo "[$(ts)] EVAL done $tag: $(grep -F "[$tag]" "$LOG_DIR/eval_${tag}.log" | tail -n 1 || true)"
  else
    echo "[$(ts)] EVAL FAILED $tag -- see $LOG_DIR/eval_${tag}.log"
  fi
  return 0
}

# Launch every unfinished run in TAGS order, at most max_parallel at a time.
run_pass() {
  local tag pids=()
  for tag in "${TAGS[@]}"; do
    if has_final_weights "results/reward_model_${tag}" && has_eval "$tag"; then
      echo "[$(ts)] SKIP $tag (already finished)"
      continue
    fi
    while [ "$(jobs -rp | wc -l)" -ge "$(max_parallel)" ]; do
      sleep 5
    done
    echo "[$(ts)] LAUNCH $tag (limit $(max_parallel) at a time)"
    run_one "$tag" &
    pids+=($!)
    sleep 10
  done
  if [ "${#pids[@]}" -gt 0 ]; then
    wait "${pids[@]}" || true
  fi
}

echo "===== [5/6] Train (up to $(max_parallel) runs at a time) ====="
run_pass

# One more pass for anything that did not finish, at whatever limit the file
# holds by then. A run that fails in this pass too is left for a person.
n_missing=0
for tag in "${TAGS[@]}"; do
  has_final_weights "results/reward_model_${tag}" || n_missing=$((n_missing + 1))
done
if [ "$n_missing" -gt 0 ]; then
  echo "[$(ts)] $n_missing run(s) without final weights -- second pass (limit $(max_parallel))"
  run_pass
fi

echo "===== [6/6] Summary + hashes ====="
n_done=0
for tag in "${TAGS[@]}"; do
  f="results/reward_model_${tag}/run_args.json"
  if has_final_weights "results/reward_model_${tag}" && [ -f "$f" ]; then
    n_done=$((n_done + 1))
    python3 -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(f\"{sys.argv[2]:24} stopping_step={d.get('stopping_step')} best_step={d.get('best_step')} eval_accuracy={d.get('eval_accuracy')}\")
" "$f" "$tag" || echo "$tag: could not read $f"
  else
    echo "$tag MISSING"
  fi
done
echo "$n_done/${#TAGS[@]} models trained"

: > "$HASH_OUT"
for tag in "${TAGS[@]}"; do
  f="results/reward_model_${tag}/model.safetensors"
  if [ -f "$f" ]; then
    sha256sum "$f" >> "$HASH_OUT"
  fi
done
cat "$HASH_OUT"

if [ -n "$PERSIST_DIR" ]; then
  if [ -f "results/${BATCH}_padding_check.json" ]; then cp "results/${BATCH}_padding_check.json" "$PERSIST_DIR/"; fi
  mkdir -p "$PERSIST_DIR/${BATCH}_logs"
  cp "$LOG_DIR"/* "$PERSIST_DIR/${BATCH}_logs/" 2>/dev/null || true
  cp "$HASH_OUT" "$PERSIST_DIR/" 2>/dev/null || true
  if [ -f "$EVAL_OUT" ]; then cp "$EVAL_OUT" "$PERSIST_DIR/"; fi
  echo "logs and result files copied to $PERSIST_DIR"
fi

echo "===== FINISHED $(ts). The pod is still running; this script does not stop it. ====="
