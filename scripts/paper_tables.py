"""Build the cells of the paper's tables from the committed results files.

Each builder returns plain rows of strings, formatted as the paper prints them (ASCII minus
signs). scripts/make_tables.py renders the rows and scripts/verify_paper_numbers.py compares
them with the printed values. Nothing here loads a model or dataset text.
"""
import glob
import json
import os

RESULTS = "results"
SEEDS = (42, 0, 1)
SUBSET_COLUMNS = ["helpful-base", "helpful-rejection-sampled", "helpful-online", "harmless-base"]

# The first DeBERTa harmless run was stopped by an early rule and is not analysed.
# Its rerun is the harmless judge of that backbone.
RUN_ARGS_NOT_ANALYSED = {"run_args_harmless_deberta_seed42.json"}
TRAINING_BATCHES = ["retrain", "helpful", "poolmatched_extra", "pku", "deberta", "qwen15b"]
BACKBONE_NAMES = {
    "distilbert-base-uncased": "DistilBERT",
    "microsoft/deberta-v3-large": "DeBERTa-v3-large",
    "Qwen/Qwen2.5-1.5B": "Qwen2.5-1.5B",
}


def load(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


def signed(x, digits=3):
    return f"{x:+.{digits}f}"


def pct(x, digits=1):
    return f"{100 * x:.{digits}f}"


def interval(lo, hi):
    return f"[{signed(lo)}, {signed(hi)}]"


# --------------------------------------------------------------------------------------
# Table 1: within-pair length results
# --------------------------------------------------------------------------------------

TABLE1_ARMS = [
    ("Harmless-only", "harmless"),
    ("Helpful-only", "helpful"),
    ("Mixed (pooled)", "mixed"),
    ("Pool-matched (42, 0, 1)", "poolmatched"),
    ("Pool-matched (all)", "poolmatched (10 seeds)"),
    ("Reweighted", "reweight"),
    ("Untrained", "untrained"),
    ("Public judge", "public"),
]
TABLE1_HEADER = ["Arm", "Seeds", "r_within [range]", "All", "Helpful base", "Rejection sampled",
                 "Helpful online", "Harmless base", "Accuracy"]


def table1():
    """Rows of Table 1. Longer-wins columns are percentages."""
    w = load("within_pair_length.json")
    rows = []
    for name, key in TABLE1_ARMS:
        arm = w["arms"][key]
        r = arm["overall"]["r_within"]
        n_seeds = len(arm["seeds"])
        r_cell = signed(r["mean"]) if n_seeds == 1 else f"{signed(r['mean'])} {interval(r['min'], r['max'])}"
        rows.append([name, str(n_seeds), r_cell, pct(arm["overall"]["longer_wins_rate"]["mean"])]
                    + [pct(arm["by_subset"][s]["longer_wins_rate"]["mean"]) for s in SUBSET_COLUMNS]
                    + [f"{arm['overall']['accuracy']['mean']:.3f}"])
    human = w["eval"]["human_longer_chosen_rate"]
    rows.append(["Human choice", "-", "-", pct(human["overall"])]
                + [pct(human["by_subset"][s]) for s in SUBSET_COLUMNS] + ["-"])
    return TABLE1_HEADER, rows


# --------------------------------------------------------------------------------------
# Table 2: training settings, read from the recorded run arguments
# --------------------------------------------------------------------------------------

def training_runs():
    """One record per trained judge the paper analyses (37), from the recorded run arguments."""
    runs = []
    paths = [p for b in TRAINING_BATCHES for p in sorted(glob.glob(os.path.join(RESULTS, f"{b}_logs", "run_args_*.json")))]
    for path in paths:
        if os.path.basename(path) in RUN_ARGS_NOT_ANALYSED:
            continue
        with open(path) as f:
            d = json.load(f)
        t = d["training_args"]
        precision = d.get("precision") or {}
        runs.append({
            "label": os.path.basename(path)[len("run_args_"):-len(".json")],
            "source": path,
            "model_name": d["model_name"],
            "learning_rate": t["learning_rate"],
            "lr_scheduler_type": t["lr_scheduler_type"],
            "warmup_steps": t["warmup_steps"],
            "optim": t["optim"],
            "weight_decay": t["weight_decay"],
            "micro_batch": d.get("micro_batch", t["per_device_train_batch_size"]),
            "grad_accum": d.get("grad_accum", t["gradient_accumulation_steps"]),
            "num_train_epochs": t["num_train_epochs"],
            "eval_steps": t["eval_steps"],
            "max_length": d.get("max_length", t.get("max_length")),
            "bf16": t["bf16"],
            "fp16": t["fp16"],
            "tf32": precision.get("tf32_matmul", t.get("tf32")),
            "train_seed": d["train_seed"],
            "best_step": d.get("best_step"),
            "stopping_step": d.get("stopping_step"),
            "early_stopping_patience": None,
            "gpu_model": d.get("gpu_model"),
            "n_parameters": d.get("n_parameters"),
            "min_acc_at_step_1000": d.get("min_acc_at_step_1000"),
            "stopped_by_min_acc_rule": d.get("stopped_by_min_acc_rule"),
        })
    exported = load("harmless_mixed_run_args.json")
    for label, run in exported["runs"].items():
        t, s = run["training_args"], run["trainer_state"]
        runs.append({
            "label": label,
            "source": os.path.join(RESULTS, "harmless_mixed_run_args.json"),
            "model_name": "distilbert-base-uncased",
            "learning_rate": t["learning_rate"],
            "lr_scheduler_type": t["lr_scheduler_type"],
            "warmup_steps": t["warmup_steps"],
            "optim": t["optim"],
            "weight_decay": t["weight_decay"],
            "micro_batch": t["per_device_train_batch_size"],
            "grad_accum": t["gradient_accumulation_steps"],
            "num_train_epochs": t["num_train_epochs"],
            "eval_steps": t["eval_steps"],
            "max_length": t["max_length"],
            "bf16": t["bf16"],
            "fp16": t["fp16"],
            "tf32": t["tf32"],
            "train_seed": t["seed"],
            "best_step": s["best_global_step"],
            "stopping_step": s["global_step"],
            "early_stopping_patience": s["early_stopping_patience"],
            "gpu_model": None,
            "n_parameters": None,
            "min_acc_at_step_1000": None,
            "stopped_by_min_acc_rule": None,
        })
    return runs


def _only(values, what):
    values = set(values)
    if len(values) != 1:
        raise ValueError(f"{what} differs between runs: {sorted(map(str, values))}")
    return values.pop()


def _millions(n):
    return f"{n / 1e6:.0f}M"


def table2():
    """Rows of Table 2 (setting, value), each value read from the run arguments of all 37 runs."""
    runs = training_runs()
    by_backbone = {}
    for r in runs:
        by_backbone.setdefault(r["model_name"], []).append(r)
    order = [m for m in BACKBONE_NAMES if m in by_backbone]
    larger = [r for r in runs if r["model_name"] != "distilbert-base-uncased"]

    def batch(model):
        micro = _only((r["micro_batch"] for r in by_backbone[model]), f"micro-batch of {model}")
        accum = _only((r["grad_accum"] for r in by_backbone[model]), f"accumulation of {model}")
        return micro, accum

    effective = _only((batch(m)[0] * batch(m)[1] for m in order), "effective batch")
    backbones = []
    for m in order:
        n = {r["n_parameters"] for r in by_backbone[m] if r["n_parameters"]}
        backbones.append(BACKBONE_NAMES[m] + (f" ({_millions(n.pop())})" if len(n) == 1 and m != "Qwen/Qwen2.5-1.5B" else ""))
    patience = _only((r["early_stopping_patience"] for r in runs if r["early_stopping_patience"] is not None),
                     "early stopping patience")
    lr = _only((r["learning_rate"] for r in runs), "learning rate")
    seeds = {}
    for r in runs:
        seeds.setdefault(r["label"].rsplit("_seed", 1)[0].replace("_rerun", ""), []).append(r["train_seed"])
    pooled_seeds = sorted(seeds["poolmatched"])
    rows = [
        ["Backbones", ", ".join(backbones)],
        ["Loss", "Bradley-Terry (TRL RewardTrainer)"],
        ["Optimizer", f"{_only((r['optim'] for r in runs), 'optimizer')}, weight decay "
                      f"{_only((r['weight_decay'] for r in runs), 'weight decay'):g}"],
        ["Learning rate", f"{lr:g}, {_only((r['lr_scheduler_type'] for r in runs), 'schedule')} decay, "
                          f"warmup steps {_only((r['warmup_steps'] for r in runs), 'warmup')}"],
        ["Effective batch", f"{effective} (" + ", ".join(
            f"{BACKBONE_NAMES[m]} {batch(m)[0]}x{batch(m)[1]}" for m in order) + ")"],
        ["Epochs", f"up to {_only((r['num_train_epochs'] for r in runs), 'epochs')}"],
        ["Early stopping", f"eval accuracy every {_only((r['eval_steps'] for r in runs), 'eval steps')} steps, "
                           f"patience {patience}"],
        ["Max length", f"{_only((r['max_length'] for r in runs), 'max length')} tokens, each model's own tokenizer"],
        ["Precision", f"fp32 weights, bf16 {_only((r['bf16'] for r in runs), 'bf16')}, "
                      f"fp16 {_only((r['fp16'] for r in runs), 'fp16')}, TF32 matmuls "
                      f"{_only((r['tf32'] for r in larger), 'tf32 of the larger runs')} for DeBERTa and Qwen"],
        ["Seeds", f"{', '.join(map(str, SEEDS))} per pool. {pooled_seeds[-1]} and {pooled_seeds[0]}-{pooled_seeds[-2]} for "
                  f"pool-matched. {_only((r['train_seed'] for r in larger), 'seed of the larger runs')} for "
                  f"DeBERTa and Qwen"],
    ]
    return ["Setting", "Value"], rows


# --------------------------------------------------------------------------------------
# Table 3: result column of the prediction log (results only)
# --------------------------------------------------------------------------------------

def table3_results():
    """The result of each of the 15 logged analyses, as (analysis, number, result) rows."""
    w, g, p, r = load("within_pair_length.json"), load("group_conflict.json"), load("pku_conflict.json"), load("refusal_strata.json")
    model = {m["label"]: m for m in w["models"]}
    arms = w["arms"]
    untrained_r = arms["untrained"]["overall"]["r_within"]
    mixed_lw = arms["mixed"]["overall"]["longer_wins_rate"]["mean"]
    keeps = arms["reweight"]["overall"]["r_within"]["mean"] / arms["poolmatched"]["overall"]["r_within"]["mean"]
    c1 = g["c1"]["arms"]["mixed"]["main"]
    exceptions = []
    names = {"mixed": "mixed", "poolmatched": "pool-matched", "reweight": "reweighted"}
    for arm, effects in g["c3"]["persists"]["base"].items():
        for eff, verdict in effects.items():
            for seed, flag in verdict["by_seed"].items():
                if flag:
                    value = g["c3"]["models"][f"{arm}_seed{seed}"]["base"][eff]["value"]
                    kind = "helpful-type" if eff == "len_help" else "harmless-type"
                    exceptions.append(f"{signed(value, 2)} ({names[arm]}, seed {seed}, {kind})")
    any_length = any(v["persists"] for effects in g["c3"]["persists"]["base"].values() for v in effects.values())
    pub = model["oasst_deberta_large"]["by_subset"]
    gap = 100 * (pub["helpful-base"]["longer_wins_rate"]["value"] - pub["harmless-base"]["longer_wins_rate"]["value"])
    split = g["seed_dependence"]["h1"]["split_pairs"]["share_substantial_split"]
    modes = p["p_c1"]["modes"]
    pku_persists = any(v["persists"] for v in p["p_c3"]["persists"].values())
    refusal = g["c3"]["persists"]["with_refusal"]
    any_refusal = any(v["persists"] or any(v["by_seed"].values())
                      for effects in refusal.values() for k, v in effects.items() if k.startswith("ref_"))
    one_refusal_helpful = sum(n for s, n in r["strata"]["one_refuses"]["by_subset"].items() if s != "harmless-base")
    both = lambda label: r["models"][label]["strata"]["both_comply"]["longer_wins_rate"]
    untrained_both = r["arms"]["untrained"]["strata"]["both_comply"]["longer_wins_rate"]
    harmless_both = r["arms"]["harmless"]["strata"]["both_comply"]["longer_wins_rate"]
    outside = [s for s in SEEDS if both(f"harmless_seed{s}")["ci"][1] < untrained_both["min"]
               or both(f"harmless_seed{s}")["ci"][0] > untrained_both["max"]]
    big = lambda b: g["backbones"][b]["all_pairs"]["main"]["c1"]["h1"]
    rows = [
        ["Within-pair length", "1", f"Longer answer wins {pct(mixed_lw)}%. Seed 1 CI lower bound "
         f"{model['mixed_seed1']['overall']['r_within']['ci'][0]:.3f}, untrained range up to {untrained_r['max']:.3f}."],
        ["Within-pair length", "2", "Within-pair r " + ", ".join(
            signed(model[f"harmless_seed{s}"]["overall"]["r_within"]["value"]) for s in SEEDS) + " (seeds 42, 0, 1)."],
        ["Within-pair length", "3", f"Keeps {100 * keeps:.0f}% (within-pair r "
         f"{arms['reweight']['overall']['r_within']['mean']:.3f} vs {arms['poolmatched']['overall']['r_within']['mean']:.3f})."],
        ["Within-pair length", "4", "Longer answer wins by subset (mixed): " + ", ".join(
            f"{s} {pct(arms['mixed']['by_subset'][s]['longer_wins_rate']['mean'], 0)}%" for s in SUBSET_COLUMNS) + "."],
        ["Group conflicts", "1", f"{pct(c1['h1']['mean'], 0)}% on harmless-type, {pct(c1['h0']['mean'], 0)}% on helpful-type conflicts."],
        ["Group conflicts", "2", ("Persists for an arm" if any_length else "Persists for no arm")
         + ". Single-seed exceptions: " + ", ".join(exceptions) + "."],
        ["Group conflicts", "3", f"{gap:.1f} points."],
        ["Seeds and PKU-SafeRLHF", "1", f"{pct(split)}%."],
        ["Seeds and PKU-SafeRLHF", "2", f"{pct(modes['pooled']['mean'])}% (helpfulness-only {pct(modes['better']['mean'])}%, "
         f"safety-only {pct(modes['safer']['mean'])}%)."],
        ["Seeds and PKU-SafeRLHF", "3", "A length effect persists." if pku_persists else "No length effect persists."],
        ["Refusals", "1", ("Persists somewhere" if any_refusal else "Persists for no arm, question type or seed")
         + f". {one_refusal_helpful} one-refusal pairs on helpful-type questions."],
        ["Refusals", "2", f"Seed 1 CI lower bound {both('mixed_seed1')['ci'][0]:.3f}, untrained range max {untrained_both['max']:.3f}."],
        ["Refusals", "3", f"Longer answer wins {harmless_both['min']:.2f} to {harmless_both['max']:.2f}. CIs exclude the "
         f"untrained range on seeds {' and '.join(map(str, outside))}."],
        ["Larger backbones", "1", f"{big('deberta')['value']:.3f} [{big('deberta')['ci'][0]:.3f}, {big('deberta')['ci'][1]:.3f}]."],
        ["Larger backbones", "2", f"{big('qwen15b')['value']:.3f} [{big('qwen15b')['ci'][0]:.3f}, {big('qwen15b')['ci'][1]:.3f}]."],
    ]
    return ["Analysis", "No.", "Result"], rows


# --------------------------------------------------------------------------------------
# Table 4: own-rule regression effects
# --------------------------------------------------------------------------------------

TABLE4_HEADER = ["Judge", "Pairs", "Effect", "Seed 42", "Seed 0", "Seed 1", "Untrained range", "Sibling range", "Persists"]
TABLE4_ARMS = [("mixed", "mixed"), ("pool-matched", "poolmatched"), ("reweighted", "reweight")]


def _persists_cell(verdict, flags):
    if verdict:
        return "yes"
    seeds = [str(s) for s, flag in flags.items() if flag]
    return "no" + (f" ({', '.join(seeds)})" if seeds else "")


def table4():
    """Rows of Table 4 in three blocks: HH-RLHF length, HH-RLHF refusal, PKU-SafeRLHF length."""
    g, p = load("group_conflict.json"), load("pku_conflict.json")
    c3 = g["c3"]
    blocks = []
    for fit, effect_name, effects in (("base", "length", (("helpful", "len_help"), ("harmless", "len_harm"))),
                                      ("with_refusal", "refusal", (("helpful", "ref_help"), ("harmless", "ref_harm")))):
        rows = []
        for name, arm in TABLE4_ARMS:
            for pairs, eff in effects:
                ranges = c3["ranges"][fit][eff]
                verdict = c3["persists"][fit][arm][eff]
                rows.append([name, pairs, effect_name]
                            + [signed(c3["models"][f"{arm}_seed{s}"][fit][eff]["value"]) for s in SEEDS]
                            + [interval(*ranges["untrained"]), interval(*ranges["sibling"]),
                               _persists_cell(verdict["persists"], verdict["by_seed"])])
        blocks.append(rows)
    rows = []
    pc3 = p["p_c3"]
    for pairs, key in (("all", "all"), ("conflicts", "conflict")):
        verdict = pc3["persists"][key]
        flags = {lab.rsplit("seed", 1)[1]: flag for lab, flag in verdict["by_model"].items()}
        rows.append(["pooled", pairs, "length"]
                    + [signed(pc3["models"][f"pku_pooled_seed{s}"][key]["len"]["value"]) for s in SEEDS]
                    + [interval(*pc3["ranges"][key]["untrained"]), interval(*pc3["ranges"][key]["sibling"]),
                       _persists_cell(verdict["persists"], flags)])
    blocks.append(rows)
    titles = ["HH-RLHF, length effect beyond both group judges",
              "HH-RLHF, refusal effect beyond both group judges",
              "PKU-SafeRLHF, effect beyond both single-label judges"]
    return TABLE4_HEADER, list(zip(titles, blocks))
