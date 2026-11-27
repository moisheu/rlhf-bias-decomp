"""Export the saved training arguments and trainer state of the harmless-only and mixed runs.

These six runs predate the per-run run_args.json that later runs write. Their settings are
stored only in each model directory's training_args.bin (the pickled training config) and in
the trainer_state.json of the last saved checkpoint. This script reads both for every
harmless-only and mixed model in results/checkpoint_manifest.json and writes the settings
that describe the run to one JSON file, so they can be read without the checkpoints.

Nothing is trained or scored. Only listed keys are exported; paths, tokens and logging
options are left out.

Run from the repo root (needs the model directories):
    python -m scripts.train.export_run_args [--out PATH]
"""
import argparse
import glob
import hashlib
import json
import os

MANIFEST = "results/checkpoint_manifest.json"
OUT = "results/harmless_mixed_run_args.json"
ARMS = ("harmless", "mixed")

TRAINING_ARG_KEYS = [
    "learning_rate", "lr_scheduler_type", "warmup_steps", "warmup_ratio", "optim", "weight_decay",
    "adam_beta1", "adam_beta2", "adam_epsilon", "max_grad_norm",
    "per_device_train_batch_size", "per_device_eval_batch_size", "gradient_accumulation_steps",
    "num_train_epochs", "max_steps", "max_length",
    "eval_strategy", "eval_steps", "save_strategy", "save_steps", "save_total_limit",
    "load_best_model_at_end", "metric_for_best_model", "greater_is_better",
    "seed", "data_seed", "bf16", "fp16", "tf32", "use_cpu", "disable_dropout",
]
STATE_KEYS = ["global_step", "max_steps", "epoch", "best_global_step", "best_metric", "eval_steps",
              "num_train_epochs", "train_batch_size"]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_run(model_dir):
    import torch

    args_path = os.path.join(model_dir, "training_args.bin")
    # The file is a pickle of the run's own training config, written by the trainer.
    cfg = torch.load(args_path, weights_only=False).to_dict()
    checkpoints = sorted(glob.glob(os.path.join(model_dir, "checkpoint-*")),
                         key=lambda p: int(p.rsplit("-", 1)[1]))
    with open(os.path.join(checkpoints[-1], "trainer_state.json")) as f:
        state = json.load(f)
    stopping = state.get("stateful_callbacks", {}).get("EarlyStoppingCallback", {}).get("args", {})
    best = state.get("best_model_checkpoint")
    return {
        "model_dir": model_dir,
        "training_args_sha256": sha256_of(args_path),
        "training_args": {k: cfg.get(k) for k in TRAINING_ARG_KEYS},
        "trainer_state": {
            "source": os.path.join(os.path.basename(checkpoints[-1]), "trainer_state.json"),
            **{k: state.get(k) for k in STATE_KEYS},
            "best_model_checkpoint": os.path.basename(best) if best else None,
            "early_stopping_patience": stopping.get("early_stopping_patience"),
            "early_stopping_threshold": stopping.get("early_stopping_threshold"),
            "eval_accuracy_by_step": {str(h["step"]): h["eval_accuracy"]
                                      for h in state["log_history"] if "eval_accuracy" in h},
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT, metavar="PATH", help="JSON file to write")
    args = ap.parse_args()

    with open(MANIFEST) as f:
        manifest = json.load(f)["checkpoints"]
    runs = {}
    for label, entry in manifest.items():
        if entry.get("arm") in ARMS and entry.get("status") == "present":
            run = export_run(entry["path"])
            run["arm"], run["train_seed"] = entry["arm"], entry["seed"]
            run["weights_sha256"] = entry["sha256"]
            runs[label] = run
    out = {
        "description": "Training arguments and trainer state of the harmless-only and mixed "
                       "reward-model runs, read from each run's training_args.bin and the "
                       "trainer_state.json of its last saved checkpoint.",
        "training_arg_keys": TRAINING_ARG_KEYS,
        "runs": runs,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Wrote {args.out}: {len(runs)} runs")
    for label, run in runs.items():
        t, s = run["training_args"], run["trainer_state"]
        print(f"  {label}: lr {t['learning_rate']} batch {t['per_device_train_batch_size']}x"
              f"{t['gradient_accumulation_steps']} best step {s['best_global_step']} "
              f"stopped at {s['global_step']}")


if __name__ == "__main__":
    main()
