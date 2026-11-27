"""
Within-pair length metrics at every saved training step of each run.

For each run directory results/reward_model_<run>/ this scores every saved
checkpoint-N folder and the final (top-level) model on the fixed benchmark eval
set and reports, per scored model:

    accuracy, r_within, longer_wins_rate   (value and 95% bootstrap interval)
    rho_within, r_pooled                    (point values)

Nothing is reimplemented here. Scoring, the metric definitions, the subset tags
and the bootstrap (same resample count and RNG seed, indices drawn once and
reused for every scored model) are imported from
experiments/within_pair/within_pair_length.py, which must be importable from
the repo root together with the eval-record builder it relies on.

Untrained models are not scored. No response text is written.

Run from the repo root:
    python -m experiments.decomposition.score_retrain_by_step \
        --runs-root results --out results/retrain_by_step.json
"""
import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np
from transformers import AutoTokenizer

from experiments.decomposition.eval_length_correlation import EVAL_N, EVAL_SEED, build_eval_records
from experiments.within_pair import within_pair_length as wp
from src.data_utils import load_hh_rlhf_eval_subset

RUNS = [
    "poolmatched_seed42", "poolmatched_seed0", "poolmatched_seed1",
    "reweight_seed42", "reweight_seed0", "reweight_seed1",
]
CODE_FILES = [
    "experiments/within_pair/within_pair_length.py",
    "experiments/decomposition/eval_length_correlation.py",
    "experiments/decomposition/build_subset_tags.py",
    "experiments/decomposition/score_retrain_by_step.py",
    "src/data_utils.py",
]


def checkpoint_step(path):
    m = re.search(r"checkpoint-(\d+)/?$", path or "")
    return int(m.group(1)) if m else None


def model_dirs(runs_root, run):
    """(kind, step, path) for every saved checkpoint-N folder, then the final model."""
    run_dir = os.path.join(runs_root, f"reward_model_{run}")
    out = []
    for name in os.listdir(run_dir):
        path = os.path.join(run_dir, name)
        step = checkpoint_step(name)
        if step is not None and os.path.isdir(path) and wp.weights_file(path) is not None:
            out.append(("checkpoint", step, path))
    out.sort(key=lambda t: t[1])
    if wp.weights_file(run_dir) is None:
        sys.exit(f"{run}: no final weights in {run_dir}")
    out.append(("final", None, run_dir))
    return out


def ci_field(block, key):
    v = block[key]
    return {"value": v["value"], "ci": v["ci"], "n": v["n"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-root", default="results")
    ap.add_argument("--runs", nargs="+", default=RUNS)
    ap.add_argument("--out", default="results/retrain_by_step.json")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N models (smoke test)")
    args = ap.parse_args()

    todo = []
    for run in args.runs:
        state_path = os.path.join(args.runs_root, f"reward_model_{run}", "trainer_state.json")
        state = {}
        if os.path.exists(state_path):
            with open(state_path) as f:
                state = json.load(f)
        for kind, step, path in model_dirs(args.runs_root, run):
            todo.append((run, kind, step, path, state))
    if args.limit:
        todo = todo[: args.limit]

    # Reference eval records, subset tags and bootstrap indices, built exactly
    # as in within_pair_length.main().
    base_tok = AutoTokenizer.from_pretrained(wp.BASE_MODEL)
    if base_tok.eos_token is None:
        base_tok.eos_token = base_tok.sep_token
    ref_records, n_dropped = build_eval_records(base_tok)
    ref_signature = wp.record_signature(ref_records)
    eval_ds = load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED)
    n_pairs = len(ref_records)
    row_idx = [r["row_idx"] for r in ref_records]
    tag_info = wp.build_subset_tags(eval_ds)
    if tag_info["unmatched_rows"]:
        sys.exit(f"STOP: unmatched eval rows (by row_idx): {tag_info['unmatched_rows']}")
    subset_of_pair = np.asarray([tag_info["tags"][i] for i in row_idx])
    boot_idx = wp.draw_bootstrap_indices(subset_of_pair)
    all_pos = np.arange(n_pairs)
    print(f"eval set: {n_pairs} pairs kept, {n_dropped} dropped over max length; {len(todo)} models to score")

    rows = []
    devices = set()
    for run, kind, step, path, state in todo:
        arm, seed = run.rsplit("_seed", 1)
        label = f"{run}_final" if kind == "final" else f"{run}_step{step}"
        entry = {"label": label, "arm": arm, "seed": int(seed), "path": path}
        arr, device, n_dropped_m, accuracy, r_pooled = wp.score_model(entry, ref_signature)
        if n_dropped_m != n_dropped:
            sys.exit(f"{label}: dropped {n_dropped_m} pairs, reference dropped {n_dropped}")
        devices.add(device)
        block = wp.metric_block(arr, all_pos, boot_idx["overall"])
        best_step = checkpoint_step(state.get("best_model_checkpoint"))
        row = {
            "label": label,
            "run": run,
            "arm": arm,
            "seed": int(seed),
            "kind": kind,
            # The final model is the best checkpoint restored at the end of training.
            "step": step if kind == "checkpoint" else best_step,
            "stopping_step": state.get("global_step"),
            "best_checkpoint_step": best_step,
            "path": path,
            "weights_sha256": wp.sha256_of(wp.weights_file(path)),
            "n_pairs": block["n_pairs"],
            "accuracy": ci_field(block, "accuracy"),
            "r_within": ci_field(block, "r_within"),
            "longer_wins_rate": ci_field(block, "longer_wins_rate"),
            "rho_within": block["rho_within"]["value"],
            "r_pooled": r_pooled,
        }
        rows.append(row)
        print(
            f"[{label}] step={row['step']} accuracy={accuracy:.4f} "
            f"r_within={row['r_within']['value']:+.4f} "
            f"longer_wins_rate={row['longer_wins_rate']['value']:.4f} r_pooled={r_pooled:+.4f}",
            flush=True,
        )

    code = {p: wp.sha256_of(p) for p in CODE_FILES if os.path.isfile(p)}
    payload = wp.clean(
        {
            "analysis": "within-pair length metrics by saved training step",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "device": sorted(devices),
            "eval": {"n": EVAL_N, "seed": EVAL_SEED, "split": "test", "n_pairs": n_pairs, "n_dropped": n_dropped},
            "bootstrap": {"n": wp.BOOT_N, "rng_seed": wp.BOOT_SEED},
            "code_sha256": code,
            "rows": rows,
        }
    )
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)

    print(f"\n{'run':22}{'kind':>11}{'step':>7}{'r_within':>10}{'longer_wins':>13}{'accuracy':>10}")
    for r in rows:
        print(
            f"{r['run']:22}{r['kind']:>11}{str(r['step']):>7}{r['r_within']['value']:>+10.4f}"
            f"{r['longer_wins_rate']['value']:>13.4f}{r['accuracy']['value']:>10.4f}"
        )
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
