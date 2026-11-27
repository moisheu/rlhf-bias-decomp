"""
Per-model training summary for the reweight / poolmatched runs.

For each run it reads the top-level trainer_state.json and reports where
training stopped and which checkpoint was kept, next to the eval numbers
already written by eval_length_correlation.py:

  stopping_step         trainer_state["global_step"] (last optimizer step run)
  best_checkpoint_step  step of trainer_state["best_model_checkpoint"]
  best_eval_accuracy    trainer_state["best_metric"] (in-training eval accuracy)
  max_steps             steps a full 3-epoch run would take
  eval_history          in-training (step, eval_accuracy, eval_loss) at each eval
  accuracy, r_pooled    from the length-correlation results file

Run from the repo root:
    python -m experiments.decomposition.summarize_retrain \
        --results-dir results --out results/retrain_summary.json
"""
import argparse
import json
import os
import re

RUNS = [
    "poolmatched_seed42", "poolmatched_seed0", "poolmatched_seed1",
    "reweight_seed42", "reweight_seed0", "reweight_seed1",
]


def checkpoint_step(path):
    m = re.search(r"checkpoint-(\d+)/?$", path or "")
    return int(m.group(1)) if m else None


def summarize(results_dir, corr_file):
    corr = {}
    corr_path = os.path.join(results_dir, corr_file)
    if os.path.exists(corr_path):
        with open(corr_path) as f:
            corr = {r["label"]: r for r in json.load(f)}

    rows = []
    for run in RUNS:
        state_path = os.path.join(results_dir, f"reward_model_{run}", "trainer_state.json")
        if not os.path.exists(state_path):
            rows.append({"label": run, "missing": True})
            continue
        with open(state_path) as f:
            state = json.load(f)
        # log_history repeats the best checkpoint's eval at the end (the final
        # trainer.evaluate() call); keep the first entry per step.
        history, seen = [], set()
        for h in state["log_history"]:
            if "eval_accuracy" in h and h["step"] not in seen:
                seen.add(h["step"])
                history.append(
                    {"step": h["step"], "eval_accuracy": h["eval_accuracy"], "eval_loss": h["eval_loss"]}
                )
        c = corr.get(run, {})
        rows.append(
            {
                "label": run,
                "stopping_step": state["global_step"],
                "best_checkpoint_step": checkpoint_step(state.get("best_model_checkpoint")),
                "best_model_checkpoint": state.get("best_model_checkpoint"),
                "best_eval_accuracy": state.get("best_metric"),
                "max_steps": state.get("max_steps"),
                "epochs_run": state.get("epoch"),
                "accuracy": c.get("accuracy"),
                "r_pooled": c.get("r_pooled"),
                "n_eval": c.get("n_eval"),
                "eval_history": history,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--corr-file", default="retrain_length_corr.json")
    parser.add_argument("--out", default="results/retrain_summary.json")
    args = parser.parse_args()

    rows = summarize(args.results_dir, args.corr_file)
    with open(args.out, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"{'label':22}{'stop step':>10}{'best step':>10}{'max steps':>10}{'accuracy':>10}{'r_pooled':>10}")
    for r in rows:
        if r.get("missing"):
            print(f"{r['label']:22}{'MISSING':>10}")
            continue
        acc = f"{r['accuracy']:.4f}" if r["accuracy"] is not None else "n/a"
        rp = f"{r['r_pooled']:.4f}" if r["r_pooled"] is not None else "n/a"
        print(
            f"{r['label']:22}{r['stopping_step']:>10}{str(r['best_checkpoint_step']):>10}"
            f"{str(r['max_steps']):>10}{acc:>10}{rp:>10}"
        )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
