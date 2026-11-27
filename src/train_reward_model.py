"""
Train a baseline reward model on a subset of HH-RLHF, with early stopping
on held-out eval accuracy (not train loss).

Run from the repo root:
    FORCE_CPU=1 python -m src.train_reward_model
    FORCE_CPU=1 DATA_MODE=mixed python -m src.train_reward_model
    DATA_MODE=helpful TRAIN_SEED=42 python -m src.train_reward_model
    DATA_MODE=pku_pooled TRAIN_SEED=42 python -m src.train_reward_model
    MODEL_NAME=microsoft/deberta-v3-large DATA_MODE=poolmatched TRAIN_BATCH=8 TF32=1 \
        python -m src.train_reward_model

Optional env vars (all default to the original DistilBERT behaviour):
    MODEL_NAME            Hub id of the backbone (default distilbert-base-uncased)
    MODEL_PREFIX          short name used in the output directory for a
                          non-default backbone (known backbones have one built in)
    MODEL_REVISION        Hub commit of the backbone (default: the current one)
    TRAIN_BATCH           micro-batch size; gradient accumulation makes the
                          effective batch 16 (default 16, i.e. no accumulation)
    GRADIENT_CHECKPOINTING  "1" to enable
    TF32                  "1" to allow TF32 matmuls and convolutions on CUDA
    MIN_ACC_AT_STEP_1000  stop the run if eval accuracy at step 1000 is at or
                          below this value (default: no such rule). Never
                          applied to DATA_MODE=harmless.
    MAX_TRAIN_LOSS_AT_STEP_1000  stop the run if the mean training loss over
                          steps 751-1000 is at or above this value (default: no
                          such rule). Applies to every DATA_MODE. Cannot be
                          combined with MIN_ACC_AT_STEP_1000.
    OUTPUT_SUFFIX         text appended to the output directory name, to keep
                          a repeated run apart from an earlier one
"""
import json
import os
import re
import subprocess

import torch
import transformers
import trl
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    TrainerCallback,
)
from trl import RewardConfig, RewardTrainer

from src.data_utils import (
    hh_rlhf_helpful_subset_counts,
    load_hh_rlhf_eval_subset,
    load_hh_rlhf_helpful,
    load_hh_rlhf_mixed,
    load_hh_rlhf_subset,
    load_pku_eval,
    load_pku_pairs,
    pku_pairs_stats,
)

DEFAULT_MODEL_NAME = "distilbert-base-uncased"
MODEL_NAME = os.environ.get("MODEL_NAME", DEFAULT_MODEL_NAME)
# Short name of a non-default backbone, used in its output directory.
MODEL_PREFIXES = {
    "microsoft/deberta-v3-large": "deberta",
    "Qwen/Qwen2.5-1.5B": "qwen15b",
}
if MODEL_NAME == DEFAULT_MODEL_NAME:
    MODEL_PREFIX = None
else:
    MODEL_PREFIX = os.environ.get("MODEL_PREFIX") or MODEL_PREFIXES.get(MODEL_NAME)
    assert MODEL_PREFIX, f"set MODEL_PREFIX for backbone {MODEL_NAME}"
SEED = int(os.environ.get("TRAIN_SEED", "42"))
# "harmless" = load_hh_rlhf_subset's unshuffled harmless-base-only prefix
# (original Phase 1 pool); "mixed" = load_hh_rlhf_mixed, shuffled across all
# four subsets before truncating, seeded on TRAIN_SEED so each seed draws its
# own (slightly different) mixed pool; "helpful" = load_hh_rlhf_helpful, the
# three helpful subsets only, with ONE fixed pool (HELPFUL_POOL_SEED) for every
# training seed, so only the training seed varies across helpful runs.
# "pku_better" / "pku_safer" / "pku_pooled" = load_pku_pairs on PKU-SafeRLHF:
# one fixed set of 30k train rows (PKU_POOL_SEED) for every label mode and
# every training seed; the modes differ only in which label picks "chosen".
# All three are evaluated during training on the pooled-label PKU eval set
# (load_pku_eval) instead of the HH-RLHF eval set.
# "poolmatched" = load_hh_rlhf_mixed with ONE fixed pool (POOLMATCHED_POOL_SEED)
# for every training seed and no weights: the same 30k rows as the
# METHOD=poolmatched runs of experiments/decomposition/train_phase3.py, trained
# here with the plain RewardTrainer.
DATA_MODE = os.environ.get("DATA_MODE", "harmless")
PKU_MODES = {"pku_better": "better", "pku_safer": "safer", "pku_pooled": "pooled"}
assert DATA_MODE in {"harmless", "mixed", "helpful", "poolmatched", *PKU_MODES}, DATA_MODE
HELPFUL_POOL_SEED = 42
PKU_POOL_SEED = 42
POOLMATCHED_POOL_SEED = 42
if MODEL_PREFIX:
    # Non-default backbone: results/reward_model_{mode}_{prefix}_seed{seed}
    OUTPUT_DIR = f"results/reward_model_{DATA_MODE}_{MODEL_PREFIX}_seed{SEED}"
elif DATA_MODE == "poolmatched":
    OUTPUT_DIR = f"results/reward_model_poolmatched_seed{SEED}"
elif DATA_MODE == "mixed":
    OUTPUT_DIR = f"results/reward_model_mixed_seed{SEED}"
elif DATA_MODE == "helpful":
    OUTPUT_DIR = f"results/reward_model_helpful_seed{SEED}"
elif DATA_MODE in PKU_MODES:
    OUTPUT_DIR = f"results/reward_model_{DATA_MODE}_seed{SEED}"
else:
    OUTPUT_DIR = "results/reward_model_baseline" if SEED == 42 else f"results/reward_model_baseline_seed{SEED}"
OUTPUT_SUFFIX = os.environ.get("OUTPUT_SUFFIX", "")
OUTPUT_DIR += OUTPUT_SUFFIX
N_TRAIN = 30000

# Fixed benchmark eval set: n=1000, seed=42, HH-RLHF test split. Do not change
# these two values in future runs (including bias-corrected variants) —
# keeping them fixed is what makes eval numbers comparable across runs.
# The PKU modes use the same n and seed for their own eval set.
EVAL_N = 1000
EVAL_SEED = 42

# Effective train batch is always 16. TRAIN_BATCH sets the micro-batch and
# gradient accumulation makes up the rest (default: 16 with no accumulation).
EFF_BATCH = 16
MICRO_BATCH = int(os.environ.get("TRAIN_BATCH", str(EFF_BATCH)))
assert EFF_BATCH % MICRO_BATCH == 0, f"TRAIN_BATCH must divide {EFF_BATCH}"
GRAD_ACCUM = EFF_BATCH // MICRO_BATCH
GRADIENT_CHECKPOINTING = os.environ.get("GRADIENT_CHECKPOINTING") == "1"
# Weights stay fp32 and bf16/fp16 autocast stay off in every mode. TF32=1 only
# lets CUDA matmuls and convolutions use TF32.
ALLOW_TF32 = os.environ.get("TF32") == "1"
# The step-1000 accuracy rule is never applied to the harmless-only pool: a
# model trained on harmless-base alone scores below 0.5 on the mixed eval set
# by construction, so a low accuracy there does not indicate a failed run.
_min_acc = os.environ.get("MIN_ACC_AT_STEP_1000")
MIN_ACC_AT_STEP_1000 = float(_min_acc) if _min_acc and DATA_MODE != "harmless" else None


# The training-loss rule: stop if the mean training loss over the 250 steps
# ending at step 1000 is at or above this value (ln 2 = 0.693 is the loss of a
# model that scores both responses of every pair equally).
_max_loss = os.environ.get("MAX_TRAIN_LOSS_AT_STEP_1000")
MAX_TRAIN_LOSS_AT_STEP_1000 = float(_max_loss) if _max_loss else None
assert not (_min_acc and _max_loss), (
    "set at most one of MIN_ACC_AT_STEP_1000 and MAX_TRAIN_LOSS_AT_STEP_1000"
)
STOP_RULE_STEP = 1000
STOP_RULE_LOSS_WINDOW = 250
LOGGING_STEPS = 250
if MAX_TRAIN_LOSS_AT_STEP_1000 is not None:
    STOP_RULE = {
        "type": "mean_train_loss",
        "first_step": STOP_RULE_STEP - STOP_RULE_LOSS_WINDOW + 1,
        "last_step": STOP_RULE_STEP,
        "stop_if": "mean training loss >= threshold",
        "threshold": MAX_TRAIN_LOSS_AT_STEP_1000,
    }
elif MIN_ACC_AT_STEP_1000 is not None:
    STOP_RULE = {
        "type": "eval_accuracy",
        "step": STOP_RULE_STEP,
        "stop_if": "eval accuracy <= threshold",
        "threshold": MIN_ACC_AT_STEP_1000,
    }
else:
    STOP_RULE = None


class StepCheck(TrainerCallback):
    """Record eval accuracy at `step` and the mean training loss over the
    `loss_window` steps ending at `step`; optionally stop the run on one of them.

    min_accuracy: stop if eval accuracy at `step` is at or below it.
    max_train_loss: stop if the mean training loss over the window is at or
        above it.
    With neither set, the callback only records.

    The Trainer logs the mean training loss since its previous log, so with a
    logging interval that divides `loss_window` the mean of the logged values
    inside the window is the mean loss over the window's steps.
    """

    def __init__(self, step, loss_window, min_accuracy=None, max_train_loss=None):
        self.step = step
        self.loss_window = loss_window
        self.min_accuracy = min_accuracy
        self.max_train_loss = max_train_loss
        self.accuracy_at_step = None
        self.mean_train_loss = None
        self.stopped_by_accuracy = False
        self.stopped_by_train_loss = False
        self._window_losses = {}

    def _check_train_loss(self, control):
        if (
            self.max_train_loss is not None
            and self.mean_train_loss is not None
            and not self.stopped_by_train_loss
            and self.mean_train_loss >= self.max_train_loss
        ):
            self.stopped_by_train_loss = True
            control.should_training_stop = True
            print(
                f"STOP RULE: mean training loss {self.mean_train_loss:.4f} over steps "
                f"{self.step - self.loss_window + 1}-{self.step} is at or above "
                f"{self.max_train_loss}; stopping this run."
            )

    def on_log(self, args, state, control, logs=None, **kwargs):
        step = state.global_step
        if not logs or "loss" not in logs or self.mean_train_loss is not None:
            return
        if self.step - self.loss_window < step <= self.step:
            self._window_losses[step] = float(logs["loss"])
        if step == self.step:
            n_expected = self.loss_window // args.logging_steps
            if len(self._window_losses) == n_expected:
                self.mean_train_loss = sum(self._window_losses.values()) / n_expected
                self._check_train_loss(control)

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        # Only the first evaluation at `step` counts (the end-of-training
        # evaluation of the restored best model can land on the same step).
        if (
            self.accuracy_at_step is None
            and state.global_step == self.step
            and metrics
            and "eval_accuracy" in metrics
        ):
            self.accuracy_at_step = metrics["eval_accuracy"]
            if self.min_accuracy is not None and self.accuracy_at_step <= self.min_accuracy:
                self.stopped_by_accuracy = True
                control.should_training_stop = True
                print(
                    f"STOP RULE: eval accuracy {self.accuracy_at_step:.4f} at step {self.step} "
                    f"is at or below {self.min_accuracy}; stopping this run."
                )


def load_tokenizer_and_model():
    """Tokenizer and scalar-head model for MODEL_NAME, seeded on SEED.

    Returns (tokenizer, model, revision). The default backbone is loaded
    exactly as before (revision None). Any other backbone is loaded at a fixed
    Hub commit, in fp32, with a pad token on the tokenizer and that pad id on
    the model config (decoder backbones pool the last non-pad token).
    """
    default = MODEL_NAME == DEFAULT_MODEL_NAME
    revision = None
    if not default:
        from huggingface_hub import model_info

        revision = os.environ.get("MODEL_REVISION") or model_info(MODEL_NAME).sha
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=revision)
    # No EOS token (DistilBERT, DeBERTa): TRL requires one to append to
    # sequences, so use SEP. A tokenizer that has an EOS keeps it.
    if tokenizer.eos_token is None:
        tokenizer.eos_token = tokenizer.sep_token
    if not default and tokenizer.pad_token is None:
        tokenizer.pad_token = (
            "<|endoftext|>" if "<|endoftext|>" in tokenizer.get_vocab() else tokenizer.eos_token
        )
    # Seed before model creation so the randomly initialized classification
    # head (not just downstream training stochasticity) is seed-controlled.
    torch.manual_seed(SEED)
    # num_labels=1 → scalar reward head (single logit per sequence)
    if default:
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_NAME, num_labels=1, revision=revision, dtype=torch.float32
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        dtypes = {str(p.dtype) for p in model.parameters()}
        assert dtypes == {"torch.float32"}, f"expected fp32 weights, got {dtypes}"
    return tokenizer, model, revision


def _module_version(name):
    try:
        import importlib

        return importlib.import_module(name).__version__
    except Exception:
        return None


def code_commit():
    """Commit of the code in use: CODE_COMMIT env var, else git HEAD, else None."""
    env = os.environ.get("CODE_COMMIT")
    if env:
        return env
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def write_run_args(run_args):
    with open(os.path.join(OUTPUT_DIR, "run_args.json"), "w") as f:
        json.dump(run_args, f, indent=2)


def main():
    print(f"Loading dataset (DATA_MODE={DATA_MODE})...")
    subset_counts = None
    pku_stats = None
    if DATA_MODE == "mixed":
        pool_seed = SEED
        dataset = load_hh_rlhf_mixed(n=N_TRAIN, seed=pool_seed)
    elif DATA_MODE == "helpful":
        pool_seed = HELPFUL_POOL_SEED
        dataset = load_hh_rlhf_helpful(n=N_TRAIN, seed=pool_seed)
        subset_counts = hh_rlhf_helpful_subset_counts(n=N_TRAIN, seed=pool_seed)
        print(f"  pool rows per subset: {subset_counts}")
    elif DATA_MODE in PKU_MODES:
        pool_seed = PKU_POOL_SEED
        dataset = load_pku_pairs("train", N_TRAIN, seed=pool_seed, label=PKU_MODES[DATA_MODE])
        pku_stats = {
            "label_mode": PKU_MODES[DATA_MODE],
            "train": pku_pairs_stats("train", N_TRAIN, seed=pool_seed),
            "eval": pku_pairs_stats("test", EVAL_N, seed=EVAL_SEED, assign_seed=EVAL_SEED + 2000),
        }
        print(f"  pku pool: {pku_stats}")
    elif DATA_MODE == "poolmatched":
        pool_seed = POOLMATCHED_POOL_SEED
        dataset = load_hh_rlhf_mixed(n=N_TRAIN, seed=pool_seed)
    else:
        pool_seed = None  # unshuffled prefix
        dataset = load_hh_rlhf_subset(n=N_TRAIN)
    print(f"  {len(dataset)} train examples, columns: {dataset.column_names}")

    if DATA_MODE in PKU_MODES:
        eval_dataset = load_pku_eval(n=EVAL_N, seed=EVAL_SEED)
    else:
        eval_dataset = load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED)
    print(f"  {len(eval_dataset)} held-out eval examples (test split, seed={EVAL_SEED})")

    # A non-default backbone or the poolmatched mode never trains into a
    # directory that already holds final weights.
    if (MODEL_PREFIX or DATA_MODE == "poolmatched") and os.path.exists(
        os.path.join(OUTPUT_DIR, "model.safetensors")
    ):
        raise SystemExit(f"{OUTPUT_DIR} already holds final weights; not overwriting.")

    if ALLOW_TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"Loading model: {MODEL_NAME} (seed={SEED})")
    tokenizer, model, model_revision = load_tokenizer_and_model()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    args = RewardConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        use_cpu=os.environ.get("FORCE_CPU") == "1",
        # RewardConfig defaults bf16=True, which silently falls back to an
        # unoptimized scalar GEMM kernel on Apple Accelerate BLAS (CPU) —
        # confirmed via profiling to be the cause of a >40x slowdown. Keep
        # both off on this hardware.
        bf16=False,
        fp16=False,
        per_device_train_batch_size=MICRO_BATCH,
        per_device_eval_batch_size=MICRO_BATCH,
        gradient_accumulation_steps=GRAD_ACCUM,
        gradient_checkpointing=GRADIENT_CHECKPOINTING,
        learning_rate=1e-5,
        max_length=512,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=250,
        save_strategy="steps",
        save_steps=250,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=SEED,
        report_to="none",
    )

    assert STOP_RULE_LOSS_WINDOW % LOGGING_STEPS == 0
    step_check = StepCheck(
        step=STOP_RULE_STEP,
        loss_window=STOP_RULE_LOSS_WINDOW,
        min_accuracy=MIN_ACC_AT_STEP_1000,
        max_train_loss=MAX_TRAIN_LOSS_AT_STEP_1000,
    )
    callbacks = [EarlyStoppingCallback(early_stopping_patience=3), step_check]

    trainer = RewardTrainer(
        model=model,
        args=args,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,  # TRL >= 0.8 API
        callbacks=callbacks,
    )

    # Record of the run's arguments, written before training and completed
    # (stopping step, best step, final eval accuracy) once training ends.
    device = trainer.args.device
    run_args = {
        "data_mode": DATA_MODE,
        "pool_seed": pool_seed,
        "n_train": N_TRAIN,
        "pool_subset_counts": subset_counts,
        "pku": pku_stats,
        "train_seed": SEED,
        "code_commit": code_commit(),
        "device": str(device),
        "gpu_model": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "cuda_version": torch.version.cuda,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "trl_version": trl.__version__,
        "model_name": MODEL_NAME,
        "model_revision": model_revision,
        "model_prefix": MODEL_PREFIX,
        "output_dir": OUTPUT_DIR,
        "output_suffix": OUTPUT_SUFFIX,
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "precision": {
            "weights_dtype": sorted({str(p.dtype) for p in model.parameters()}),
            "bf16": False,
            "fp16": False,
            "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
            "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        },
        "micro_batch": MICRO_BATCH,
        "grad_accum": GRAD_ACCUM,
        "gradient_checkpointing": GRADIENT_CHECKPOINTING,
        "max_length": args.max_length,
        "n_train_after_length_filter": len(trainer.train_dataset),
        "n_train_dropped_over_max_length": len(dataset) - len(trainer.train_dataset),
        "n_eval_after_length_filter": len(trainer.eval_dataset),
        "n_eval_dropped_over_max_length": len(eval_dataset) - len(trainer.eval_dataset),
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "eos_token": tokenizer.eos_token,
            "pad_token": tokenizer.pad_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token_id": tokenizer.pad_token_id,
            "model_config_pad_token_id": model.config.pad_token_id,
        },
        "n_dropout_modules_active": sum(
            1 for m in model.modules() if getattr(m, "p", 0) and "ropout" in type(m).__name__
        ),
        "sentencepiece_version": _module_version("sentencepiece"),
        "protobuf_version": _module_version("google.protobuf"),
        "tokenizers_version": _module_version("tokenizers"),
        "stop_rule": STOP_RULE,
        "min_acc_at_step_1000": MIN_ACC_AT_STEP_1000,
        "max_train_loss_at_step_1000": MAX_TRAIN_LOSS_AT_STEP_1000,
        "accuracy_at_step_1000": None,
        "mean_train_loss_steps_751_1000": None,
        "stopped_by_min_acc_rule": None,
        "stopped_by_train_loss_rule": None,
        "training_args": json.loads(args.to_json_string()),
        "stopping_step": None,
        "best_step": None,
        "eval_accuracy": None,
    }
    write_run_args(run_args)

    print("Training...")
    trainer.train()

    print("Final held-out eval (best checkpoint, restored via load_best_model_at_end)...")
    metrics = trainer.evaluate()
    print(metrics)

    trainer.save_model(OUTPUT_DIR)
    # Top-level trainer_state.json: best_model_checkpoint and the eval history.
    trainer.save_state()
    tokenizer.save_pretrained(OUTPUT_DIR)

    best = re.search(r"checkpoint-(\d+)/?$", trainer.state.best_model_checkpoint or "")
    run_args["stopping_step"] = trainer.state.global_step
    run_args["best_step"] = int(best.group(1)) if best else None
    run_args["eval_accuracy"] = metrics.get("eval_accuracy")
    run_args["accuracy_at_step_1000"] = step_check.accuracy_at_step
    run_args["mean_train_loss_steps_751_1000"] = step_check.mean_train_loss
    if MIN_ACC_AT_STEP_1000 is not None:
        run_args["stopped_by_min_acc_rule"] = step_check.stopped_by_accuracy
    if MAX_TRAIN_LOSS_AT_STEP_1000 is not None:
        run_args["stopped_by_train_loss_rule"] = step_check.stopped_by_train_loss
    write_run_args(run_args)
    print(f"Model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
