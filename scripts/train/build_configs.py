"""Build one training config per judge from the recorded run arguments.

Reads the run arguments, logs and manifest that the training runs left behind and writes

    configs/judges.json     one entry per trained judge: the module and environment that
                            trained it, its pool, backbone and seed, and what the run recorded
                            (GPU, training time, best and stopping step, eval accuracy, hash)
    docs/training.md        the same as tables: one command per judge, and compute per batch

Nothing here is typed in by hand. If a run's arguments were not recorded, the entry says so.

Sources:
    results/*_logs/run_args_*.json          arguments written by each run
    results/harmless_mixed_run_args.json    arguments exported from the six earliest runs
    results/*_logs/train_*.log              training time reported by the trainer
    results/*_logs/environment.txt          GPU of each batch
    results/*_logs/runner*.log, *.txt       start and finish time of each batch
    results/checkpoint_manifest.json        analysis label and weights hash of each judge

Run from the repo root:
    python -m scripts.train.build_configs
"""
import glob
import json
import os
import re
from datetime import datetime

MANIFEST = "results/checkpoint_manifest.json"
EXPORTED = "results/harmless_mixed_run_args.json"
OUT_JSON = "configs/judges.json"
OUT_DOC = "docs/training.md"
DISTILBERT = "distilbert-base-uncased"
# The training batches, in the order they ran. Each has a results/<batch>_logs folder.
BATCHES = ["retrain", "helpful", "poolmatched_extra", "pku", "deberta", "qwen15b"]

ARM_NAMES = {
    "harmless": "harmless-only", "helpful": "helpful-only", "mixed": "mixed",
    "poolmatched": "pool-matched", "reweight": "reweighted",
    "pku_better": "PKU helpfulness label", "pku_safer": "PKU safety label", "pku_pooled": "PKU pooled labels",
}
POOLS = {
    "harmless": "load_hh_rlhf_subset(n=30000): the first 30,000 harmless-base pairs in dataset order",
    "helpful": "load_hh_rlhf_helpful(n=30000, seed=42): the three helpful subsets, one fixed pool",
    "mixed": "load_hh_rlhf_mixed(n=30000, seed=<training seed>): all four subsets, one pool per seed",
    "poolmatched": "load_hh_rlhf_mixed(n=30000, seed=42): the fixed seed-42 mixed pool",
    "reweight": "load_hh_rlhf_mixed(n=30000, seed=42): the same pool, with per-pair weights from results/reweight_weights_seed42pool.json",
    "pku_better": "load_pku_pairs('train', 30000, seed=42, label='better')",
    "pku_safer": "load_pku_pairs('train', 30000, seed=42, label='safer')",
    "pku_pooled": "load_pku_pairs('train', 30000, seed=42, label='pooled'): safety label kept with probability 0.2638",
}


def load(path):
    with open(path) as f:
        return json.load(f)


def train_runtime(log_path):
    """Seconds of training reported by the trainer at the end of a run's log, or None."""
    if not os.path.isfile(log_path):
        return None
    with open(log_path, errors="replace") as f:
        found = re.findall(r"'train_runtime': '?([0-9.]+)", f.read())
    return float(found[-1]) if found else None


def batch_gpu(logs_dir):
    with open(os.path.join(logs_dir, "environment.txt")) as f:
        for line in f:
            if line.startswith("gpu "):
                return line[4:].strip()
    return None


def batch_span(logs_dir):
    """First and last TRAIN start/done timestamp in a batch's runner files."""
    stamps = []
    for path in glob.glob(os.path.join(logs_dir, "runner*")):
        with open(path, errors="replace") as f:
            for m in re.finditer(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] TRAIN (start|done|FAILED)", f.read(), re.M):
                stamps.append(datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    return (min(stamps), max(stamps)) if stamps else (None, None)


def env_from_run_args(d):
    """The module and environment of a recorded run."""
    if "method" in d:
        return "scripts.train.train_pooled_arm", {
            "METHOD": d["method"], "TRAIN_SEED": str(d["train_seed"]), "TRAIN_BATCH": str(d["micro_batch"])}
    env = {"DATA_MODE": d["data_mode"]}
    if d["model_name"] != DISTILBERT:
        env["MODEL_NAME"] = d["model_name"]
        env["MODEL_REVISION"] = d["model_revision"]
    env["TRAIN_SEED"] = str(d["train_seed"])
    if d["model_name"] != DISTILBERT:
        env["TRAIN_BATCH"] = str(d["micro_batch"])
        if (d.get("precision") or {}).get("tf32_matmul"):
            env["TF32"] = "1"
        if d.get("gradient_checkpointing"):
            env["GRADIENT_CHECKPOINTING"] = "1"
        rule = d.get("stop_rule") or {}
        if rule.get("type") == "mean_train_loss":
            env["MAX_TRAIN_LOSS_AT_STEP_1000"] = f"{rule['threshold']:g}"
        elif d.get("min_acc_at_step_1000") is not None:
            env["MIN_ACC_AT_STEP_1000"] = f"{d['min_acc_at_step_1000']:g}"
        if d.get("output_suffix"):
            env["OUTPUT_SUFFIX"] = d["output_suffix"]
    return "rlhf_bias.train", env


def command(module, env):
    return " ".join(f"{k}={v}" for k, v in env.items()) + f" python -m {module}"


def build():
    manifest = load(MANIFEST)["checkpoints"]
    by_dir = {os.path.basename(v["path"]): (label, v) for label, v in manifest.items() if v.get("path")}
    best_from_summary = {r["label"]: r for r in load("results/retrain_summary.json")}
    judges = []

    paths = [p for b in BATCHES for p in sorted(glob.glob(f"results/{b}_logs/run_args_*.json"))]
    for path in paths:
        d = load(path)
        logs_dir = os.path.dirname(path)
        run = os.path.basename(path)[len("run_args_"):-len(".json")]
        label, entry = by_dir[f"reward_model_{run}"]
        module, env = env_from_run_args(d)
        arm = d.get("method") or d["data_mode"]
        summary = best_from_summary.get(run, {})
        judges.append({
            "label": label,
            "run": run,
            "analysed": "rulestopped" not in label,
            "dataset": "PKU-SafeRLHF" if arm.startswith("pku") else "HH-RLHF",
            "arm": ARM_NAMES[arm],
            "backbone": d["model_name"],
            "backbone_revision": d.get("model_revision"),
            "train_seed": d["train_seed"],
            "pool": POOLS[arm],
            "module": module,
            "env": env,
            "command": command(module, env),
            "output_dir": entry["path"],
            "recorded": {
                "device": "cuda",
                "gpu": d.get("gpu_model") or batch_gpu(logs_dir),
                "train_runtime_s": train_runtime(os.path.join(logs_dir, f"train_{run}.log")),
                "best_step": d.get("best_step", summary.get("best_checkpoint_step")),
                "stopping_step": d.get("stopping_step", summary.get("stopping_step")),
                "eval_accuracy": d.get("eval_accuracy", summary.get("best_eval_accuracy")),
                "weights_sha256": entry["sha256"],
                "run_args": path,
                "train_log": os.path.join(logs_dir, f"train_{run}.log"),
            },
        })

    for label, run in load(EXPORTED)["runs"].items():
        t, s = run["training_args"], run["trainer_state"]
        env = {"DATA_MODE": run["arm"], "TRAIN_SEED": str(run["train_seed"])}
        if t["use_cpu"]:
            env["FORCE_CPU"] = "1"
        judges.append({
            "label": label,
            "run": os.path.basename(run["model_dir"])[len("reward_model_"):],
            "analysed": True,
            "dataset": "HH-RLHF",
            "arm": ARM_NAMES[run["arm"]],
            "backbone": DISTILBERT,
            "backbone_revision": None,
            "train_seed": run["train_seed"],
            "pool": POOLS[run["arm"]],
            "module": "rlhf_bias.train",
            "env": env,
            "command": command("rlhf_bias.train", env),
            "output_dir": run["model_dir"],
            "recorded": {
                "device": "cpu" if t["use_cpu"] else None,
                "gpu": None,
                "train_runtime_s": None,
                "best_step": s["best_global_step"],
                "stopping_step": s["global_step"],
                "eval_accuracy": s["best_metric"],
                "weights_sha256": run["weights_sha256"],
                "run_args": EXPORTED,
                "train_log": None,
            },
        })

    order = ["harmless-only", "helpful-only", "mixed", "pool-matched", "reweighted",
             "PKU helpfulness label", "PKU safety label", "PKU pooled labels"]
    backbones = [DISTILBERT, "microsoft/deberta-v3-large", "Qwen/Qwen2.5-1.5B"]
    seeds = [42, 0, 1, 2, 3, 4, 5, 6, 7, 8]
    judges.sort(key=lambda j: (backbones.index(j["backbone"]), order.index(j["arm"]), seeds.index(j["train_seed"]), not j["analysed"]))
    return judges


def batches():
    rows = []
    for logs_dir in (f"results/{b}_logs" for b in BATCHES):
        runtimes = {os.path.basename(p)[len("train_"):-len(".log")]: train_runtime(p)
                    for p in sorted(glob.glob(os.path.join(logs_dir, "train_*.log")))}
        first, last = batch_span(logs_dir)
        rows.append({
            "batch": os.path.basename(logs_dir)[:-len("_logs")],
            "gpu": batch_gpu(logs_dir),
            "runs": len(runtimes),
            "train_runtime_s": {k: v for k, v in runtimes.items()},
            "sum_train_runtime_h": sum(v for v in runtimes.values() if v) / 3600,
            "first_train_start": first.isoformat(sep=" ") if first else None,
            "last_train_end": last.isoformat(sep=" ") if last else None,
            "span_h": (last - first).total_seconds() / 3600 if first else None,
        })
    return rows


def hours(seconds):
    return "not recorded" if seconds is None else f"{seconds / 60:.0f} min"


def write_doc(judges, batch_rows):
    analysed = [j for j in judges if j["analysed"]]
    lines = [
        "# Training the judges",
        "",
        "Generated by `python -m scripts.train.build_configs` from the run arguments and logs under `results/`.",
        "The same information is in `configs/judges.json`.",
        "",
        "Nothing in this repository needs retraining to reproduce the paper's numbers. This page records how",
        f"each of the {len(analysed)} trained judges was produced and what it cost.",
        "",
        "A judge is a reward model. An arm is a kind of judge, defined by its training pool. These and other",
        "terms are defined in the [README](../README.md#terms). The headings below name each judge's base",
        "model, the pretrained model it was fine-tuned from.",
        "",
        "## Setup",
        "",
        "Training used the versions in `requirements-train.txt` (Python 3.12.3, torch 2.8.0 with CUDA 12.8).",
        "All commands run from the repository root with `src/` on the Python path:",
        "",
        "```bash",
        "pip install -r requirements-train.txt",
        "export PYTHONPATH=\"$PWD/src\"",
        "```",
        "",
        "## One command per judge",
        "",
        "`python -m scripts.train.train_judge <label>` looks the judge up in `configs/judges.json`, sets the",
        "environment below and starts the run. `--dry-run` prints the command without running it, and `--list`",
        "prints every label. The launcher refuses to start if the output folder already holds final weights.",
        "",
        "Settings shared by every run are fixed in the training code: Bradley-Terry loss, AdamW (fused), learning",
        "rate 1e-5 with linear decay and no warmup, effective batch 16, up to 3 epochs, evaluation every 250 steps",
        "with early stopping (patience 3) on eval accuracy, max length 512, fp32 weights.",
        "",
    ]
    for backbone in dict.fromkeys(j["backbone"] for j in judges):
        lines += [f"### {backbone}", "", "| Judge | Arm | Seed | Command |", "| --- | --- | --- | --- |"]
        for j in judges:
            if j["backbone"] == backbone:
                note = "" if j["analysed"] else " (not analysed)"
                lines.append(f"| `{j['label']}`{note} | {j['arm']} | {j['train_seed']} | `{j['command']}` |")
        lines.append("")
    lines += [
        "Notes:",
        "",
        "- Harmless-only and mixed DistilBERT judges were trained on CPU (`FORCE_CPU=1`). Every other judge was",
        "  trained on a GPU.",
        "- The reweighted arm needs `results/reweight_weights_seed42pool.json`, which is committed. To rebuild it,",
        "  run `python -m scripts.pools.build_subset_tags` and then `python -m scripts.pools.compute_weights`.",
        "- The two stop rules of the larger runs are part of the recorded commands. `MIN_ACC_AT_STEP_1000=0.52`",
        "  stops a run whose eval accuracy at step 1,000 is at or below 0.52, and is never applied to a",
        "  harmless-only pool. `MAX_TRAIN_LOSS_AT_STEP_1000=0.69` stops a run whose mean training loss over steps",
        "  751 to 1,000 is at or above 0.69. Neither rule stopped a judge that the analysis uses.",
        "- `deberta_harmless_rulestopped` is the first DeBERTa harmless run. It was stopped at step 1,000 by the",
        "  accuracy rule and is kept as a record. `deberta_harmless_seed42` is its rerun and is the judge analysed.",
        "  The training code now exempts harmless-only pools from the accuracy rule, so the recorded command of",
        "  the first run would no longer stop early.",
        "- The batch runners in `scripts/train/` (`run_retrain_runpod.sh`, `run_helpful_runpod.sh`,",
        "  `run_batch_runpod.sh`) are the scripts that launched these commands on the GPU machines, several runs",
        "  at a time, with logging, retries and hashing.",
        "",
        "## Pools",
        "",
        "| Arm | Pool |",
        "| --- | --- |",
    ]
    seen = {}
    for j in judges:
        seen.setdefault(j["arm"], j["pool"])
    lines += [f"| {arm} | `{pool.split(':')[0]}`{':' + pool.split(':', 1)[1] if ':' in pool else ''} |" for arm, pool in seen.items()]
    lines += [
        "",
        "Dataset revisions are pinned in `src/rlhf_bias/data.py`. `python -m scripts.pools.check_pools` rebuilds",
        "every pool and the eval set and compares them with the committed subset tags and recorded run arguments.",
        "Its last result is in `results/pool_checks.json`.",
        "",
        "## What each run recorded",
        "",
        "| Judge | Device | Training time | Best step | Stopping step | Eval accuracy | Arguments |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for j in judges:
        r = j["recorded"]
        device = r["gpu"] or ("CPU" if r["device"] == "cpu" else "not recorded")
        lines.append(f"| `{j['label']}` | {device} | {hours(r['train_runtime_s'])} | {r['best_step']} | {r['stopping_step']} | "
                     f"{r['eval_accuracy']:.3f} | `{r['run_args']}` |")
    lines += [
        "",
        "Eval accuracy is the best checkpoint's accuracy on the run's own eval set as the trainer reported it.",
        "",
        "## Compute",
        "",
        "Training time is the trainer's own `train_runtime`. On the A40, two or three runs shared one GPU at a",
        "time, so the summed training time of a batch is larger than the time the machine was busy.",
        "",
        "| Batch | GPU | Runs | Summed training time | First start to last finish |",
        "| --- | --- | --- | --- | --- |",
    ]
    total = {}
    for b in batch_rows:
        lines.append(f"| {b['batch']} | {b['gpu']} | {b['runs']} | {b['sum_train_runtime_h']:.2f} h | {b['span_h']:.2f} h |")
        total[b["gpu"]] = total.get(b["gpu"], 0) + b["sum_train_runtime_h"]
    lines += [
        "",
        "Summed training time by GPU: " + ", ".join(f"{gpu} {h:.1f} h" for gpu, h in total.items()) + ".",
        "The six CPU runs (harmless-only and mixed) did not record their training time.",
        "",
        "The deberta and qwen15b spans include the wait between the first three runs of each batch and the two",
        "harmless-pool reruns, and the deberta batch includes the run that the accuracy rule stopped.",
        "",
        "## Smoke test",
        "",
        "`python -m scripts.train.smoke_test` trains a tiny randomly initialised model on synthetic pairs for a",
        "few steps on CPU, with the plain trainer and with the weighted trainer, then scores pairs with the",
        "saved model. It downloads nothing and takes a few seconds.",
        "",
    ]
    os.makedirs(os.path.dirname(OUT_DOC), exist_ok=True)
    with open(OUT_DOC, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    judges = build()
    batch_rows = batches()
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump({"description": "One entry per trained judge, built from the recorded run arguments and logs.",
                   "judges": judges, "batches": batch_rows}, f, indent=2)
        f.write("\n")
    write_doc(judges, batch_rows)
    analysed = [j for j in judges if j["analysed"]]
    print(f"Wrote {OUT_JSON}: {len(judges)} judges ({len(analysed)} analysed)")
    print(f"Wrote {OUT_DOC}")
    for j in judges:
        print(f"  {j['label']:30s} {j['command']}")


if __name__ == "__main__":
    main()
