#!/usr/bin/env bash
# Train the two remaining harmless-pool models, one after the other, with the
# training-loss stop rule (mean training loss over steps 751-1000 >= 0.69).
set -u
cd /root/work/rlhf-bias-decomp
source "$HOME/.venvs/rlhf-bias/bin/activate"
export CODE_COMMIT="$(tr -d '[:space:]' < .code_commit)"
ts() { date '+%Y-%m-%d %H:%M:%S'; }

# run_one <tag> <runner out file> <logs dir> <env assignments...>
run_one() {
  local tag=$1 out=$2 logdir=$3; shift 3
  local log="$logdir/train_${tag}.log" dir="results/reward_model_${tag}"
  echo "[$(ts)] TRAIN start $tag" >> "$out"
  if env "$@" TRAIN_SEED=42 TF32=1 MAX_TRAIN_LOSS_AT_STEP_1000=0.69 \
      python -u -m src.train_reward_model >> "$log" 2>&1 && [ -f "$dir/model.safetensors" ]; then
    cp "$dir/run_args.json" "$logdir/run_args_${tag}.json"
    if grep -q "^STOP RULE" "$log"; then
      echo "[$(ts)] STOPPED BY RULE $tag: $(grep "^STOP RULE" "$log" | tail -n 1)" >> "$out"
    fi
    echo "[$(ts)] TRAIN done $tag" >> "$out"
  else
    echo "[$(ts)] TRAIN FAILED $tag -- see $log" >> "$out"
  fi
}

run_one harmless_deberta_seed42_rerun /root/work/runner_deberta.out results/deberta_logs \
  DATA_MODE=harmless MODEL_NAME=microsoft/deberta-v3-large \
  MODEL_REVISION=64a8c8eab3e352a784c658aef62be1662607476f TRAIN_BATCH=8 OUTPUT_SUFFIX=_rerun
run_one harmless_qwen15b_seed42 /root/work/runner_qwen15b.out results/qwen15b_logs \
  DATA_MODE=harmless MODEL_NAME=Qwen/Qwen2.5-1.5B \
  MODEL_REVISION=8faed761d45a263340a0528343f099c05c9a4323 TRAIN_BATCH=4
echo "===== FINISHED (remaining runs) $(ts) =====" >> /root/work/runner_qwen15b.out
