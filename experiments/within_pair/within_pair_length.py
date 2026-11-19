"""
Within-pair length metrics for trained and untrained reward models.

For each model, scores the chosen and the rejected response of every pair in
the fixed benchmark eval set (n=1000, seed=42, HH-RLHF test split; pairs with a
sequence over 512 tokens are dropped, as in the trained runs' eval) and relates
the within-pair score margin to the within-pair response-length difference:

    margin = score_chosen - score_rejected
    dlen   = rlen_chosen  - rlen_rejected     (response-only token counts)

Both responses of a pair share one prompt, so anything that depends only on the
prompt cancels in these differences. The pooled length-score Pearson r used by
experiments/decomposition/eval_length_correlation.py is recomputed alongside
and compared with the committed value for the same model, as a check that the
same checkpoint and scoring path are in use.

Eval-record construction, scoring, Pearson r and device selection are imported
from experiments.decomposition.eval_length_correlation, not reimplemented.
Untrained models are built as in experiments/untrained_length_baseline.py:
torch.manual_seed(seed) immediately before from_pretrained, scored on CPU.

Larger backbones (arms `deberta`: microsoft/deberta-v3-large, and `qwen15b`:
Qwen/Qwen2.5-1.5B). Each arm holds one model per training pool, all with
training seed 42, labelled {arm}_{harmless,helpful,pooled}_seed42; an arm can
also list extra models, which are scored and reported but take part in no
comparison. They are scored on the same pairs as every other model (the pairs
kept by the distilbert-base-uncased 512-token filter) and keep the DistilBERT
response-token counts as the length unit. The text is the raw transcript with
the model tokenizer's own EOS appended, as in training; a pair that is over 512
tokens under that tokenizer is truncated by the scorer and listed by row_idx.
Their reference is the eval accuracy recorded by the training run, which was
measured on the rows kept by the model's own 512-token filter as the mean over
eval batches of the share of pairs with chosen > rejected. That quantity is
recomputed here on the same rows (the rows outside the reference pairs are
scored for this purpose only), and the plain accuracy on the reference pairs is
compared with the recorded value too. Neither comparison stops a run. These
arms have no per-arm summary and are not drawn in the figure.

Each eval pair is tagged with its HH-RLHF subset by exact-match lookup,
sha1(chosen + "\\x00" + rejected) -> subset, over the four subsets' test
splits (same key function and tie-break order as
experiments/decomposition/build_subset_tags.py).

Uncertainty: 1,000 bootstrap resamples of pairs. The resample indices are drawn
once and reused for every model, so differences between models are paired.
Per-subset intervals resample within that subset's pairs.

Outputs (no response text in any of them):
    results/eval_subset_tags_seed42.json   row_idx -> subset, composition
    results/within_pair_scores.csv         per-model, per-pair scores and lengths
    results/within_pair_length.json        metrics, intervals, per-arm summary
                                           (each arm over seeds 42, 0, 1; an
                                           arm with more seeds also has a
                                           summary over all of them)
    results/within_pair_length.png         r_within per model (needs matplotlib)
    --tables-md PATH                       optional markdown tables rendered
                                           from the JSON

With --keep-existing, models already in the CSV and JSON are kept as they are
and the models scored in this run are added (or replace the entry with the same
label). The eval pairs and the bootstrap resamples are deterministic, so kept
and new models share them; the run stops if the eval block on disk differs.
experiments/within_pair/public_judge.py adds its model the same way.

--summaries-only scores nothing: it rebuilds the per-arm summary from the
models already in the JSON, leaves every model entry and the CSV as they are,
and re-renders the tables and the figure.

Run from the repo root:
    python -m experiments.within_pair.within_pair_length \
        [--only LABEL ...] [--keep-existing] [--out-dir DIR] [--tables-md PATH]
    python -m experiments.within_pair.within_pair_length --summaries-only [--tables-md PATH]
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from datetime import datetime, timezone

import numpy as np
import torch
import transformers
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments.decomposition.build_subset_tags import key_of
from experiments.decomposition.eval_length_correlation import (
    EVAL_N,
    EVAL_SEED,
    MAX_LENGTH,
    build_eval_records,
    get_device,
    pearson,
    score_texts,
)
from src.data_utils import HH_RLHF_SUBSETS, load_hh_rlhf_eval_subset

BASE_MODEL = "distilbert-base-uncased"
SEEDS = [42, 0, 1]
# Additional training seeds of the poolmatched arm (same pool, same settings).
POOLMATCHED_EXTRA_SEEDS = [2, 3, 4, 5, 6, 7, 8]

BOOT_N = 1000
BOOT_SEED = 20261023

# Reproduction check against committed accuracy / r_pooled (absolute difference).
TOL_OK = 0.002
TOL_FLAG = 0.01
UNTRAINED_TOL = 1e-6

OUT_TAGS = "results/eval_subset_tags_seed42.json"
OUT_CSV = "results/within_pair_scores.csv"
OUT_JSON = "results/within_pair_length.json"
OUT_PNG = "results/within_pair_length.png"
MANIFEST = "results/checkpoint_manifest.json"

# arm -> checkpoint directory per seed (None = built in memory) and the
# committed results file holding that arm's accuracy / r_pooled.
ARMS = {
    "harmless": {
        "dirs": {
            42: "results/reward_model_baseline",
            0: "results/reward_model_baseline_seed0",
            1: "results/reward_model_baseline_seed1",
        },
        "committed": "results/harmless_length_corr.json",
    },
    # helpful: trained on the three helpful subsets only (fixed seed-42 pool).
    "helpful": {
        "dirs": {s: f"results/reward_model_helpful_seed{s}" for s in SEEDS},
        "committed": "results/helpful_length_corr.json",
    },
    "mixed": {
        "dirs": {s: f"results/reward_model_mixed_seed{s}" for s in SEEDS},
        "committed": "results/phase3_length_corr.json",
    },
    # poolmatched and reweight are both trained on the fixed seed-42 mixed pool
    # (poolmatched without weights, reweight with per-pair importance weights).
    "poolmatched": {
        "dirs": {
            s: f"results/reward_model_poolmatched_seed{s}" for s in SEEDS + POOLMATCHED_EXTRA_SEEDS
        },
        "committed": "results/retrain_length_corr.json",
        # Reference values for the additional seeds live in a second file.
        "committed_extra": "results/poolmatched_extra_length_corr.json",
    },
    "reweight": {
        "dirs": {s: f"results/reward_model_reweight_seed{s}" for s in SEEDS},
        "committed": "results/retrain_length_corr.json",
    },
    "untrained": {
        "dirs": None,
        "committed": "results/untrained_length_correlation.json",
    },
}
# Larger backbones: one model per training pool, training seed 42. `roles` maps
# the pool to the checkpoint directory (label "{arm}_{role}_seed42"); `extra`
# maps a full label to (role, directory) for models that are only listed.
BACKBONE_SEED = 42
BACKBONE_ROLES = ["harmless", "helpful", "pooled"]
BACKBONE_ARMS = {
    "deberta": {
        "model_name": "microsoft/deberta-v3-large",
        "roles": {
            # second harmless-pool run (stop rule on the training loss)
            "harmless": "results/reward_model_harmless_deberta_seed42_rerun",
            "helpful": "results/reward_model_helpful_deberta_seed42",
            "pooled": "results/reward_model_poolmatched_deberta_seed42",
        },
        "extra": {
            # first harmless-pool run, stopped at step 1,000 by an accuracy rule
            "deberta_harmless_rulestopped": (
                "harmless_rulestopped", "results/reward_model_harmless_deberta_seed42"),
        },
    },
    "qwen15b": {
        "model_name": "Qwen/Qwen2.5-1.5B",
        "roles": {
            "harmless": "results/reward_model_harmless_qwen15b_seed42",
            "helpful": "results/reward_model_helpful_qwen15b_seed42",
            "pooled": "results/reward_model_poolmatched_qwen15b_seed42",
        },
        "extra": {},
    },
}

# Display / output order. "public" has no entry in ARMS: its single model is
# scored and added by experiments/within_pair/public_judge.py.
ARM_ORDER = ["harmless", "helpful", "mixed", "poolmatched", "reweight", "untrained", "public"]
ARM_COLORS = {
    "harmless": "tab:blue",
    "helpful": "tab:orange",
    "mixed": "tab:green",
    "poolmatched": "tab:purple",
    "reweight": "tab:red",
    "untrained": "tab:gray",
    "public": "tab:brown",
}
UNTRAINED_RANGE_COLOR = "lightgray"
UNTRAINED_RANGE_ALPHA = 0.5
SIBLING_RANGE_COLOR = "tab:blue"
SIBLING_RANGE_ALPHA = 0.12

# Metrics that get a bootstrap interval, and metrics in the per-arm summary.
CI_METRICS = ["accuracy", "r_within", "rho_within", "longer_wins_rate", "length_gap"]
SUMMARY_METRICS = [
    "accuracy",
    "r_within",
    "rho_within",
    "longer_wins_rate",
    "acc_longer_chosen",
    "acc_shorter_chosen",
    "length_gap",
    "r_pooled",
]

CSV_COLUMNS = [
    "label",
    "arm",
    "seed",
    "row_idx",
    "subset",
    "rlen_chosen",
    "rlen_rejected",
    "score_chosen",
    "score_rejected",
]


# --------------------------------------------------------------------------
# Model list
# --------------------------------------------------------------------------

def arm_seeds(arm):
    """Seeds of an arm, in output order."""
    cfg = ARMS.get(arm)
    if cfg is None or cfg["dirs"] is None:
        return list(SEEDS)
    return list(cfg["dirs"])


def all_model_entries():
    entries = []
    for arm in ARM_ORDER:
        if arm not in ARMS:
            continue
        cfg = ARMS[arm]
        for seed in arm_seeds(arm):
            entries.append(
                {
                    "label": f"{arm}_seed{seed}",
                    "arm": arm,
                    "seed": seed,
                    "path": None if cfg["dirs"] is None else cfg["dirs"][seed],
                }
            )
    for arm, cfg in BACKBONE_ARMS.items():
        named = [(f"{arm}_{role}_seed{BACKBONE_SEED}", role, cfg["roles"][role]) for role in BACKBONE_ROLES]
        named += [(label, role, path) for label, (role, path) in cfg["extra"].items()]
        for label, role, path in named:
            entries.append({"label": label, "arm": arm, "seed": BACKBONE_SEED, "path": path, "role": role})
    return entries


def backbone_labels(arm):
    """Labels of one backbone arm, in output order (the extra models last)."""
    return [e["label"] for e in all_model_entries() if e["arm"] == arm]


def weights_file(model_dir):
    for name in ("model.safetensors", "pytorch_model.bin"):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path):
            return path
    return None


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_committed(arm):
    """label -> committed {"accuracy", "r_pooled"} for one arm.

    The untrained file stores only pooled r per seed, so accuracy is None there.
    """
    with open(ARMS[arm]["committed"]) as f:
        data = json.load(f)
    if arm == "untrained":
        return {
            f"untrained_seed{seed}": {"accuracy": None, "r_pooled": v["pooled_r"]}
            for seed, v in data.items()
        }
    extra = ARMS[arm].get("committed_extra")
    if extra and os.path.isfile(extra):
        with open(extra) as f:
            data = data + json.load(f)
    return {r["label"]: {"accuracy": r["accuracy"], "r_pooled": r["r_pooled"]} for r in data}


def manifest_sha256(label):
    """sha256 recorded for a label in the checkpoint manifest, if there is one."""
    if not os.path.isfile(MANIFEST):
        return None
    with open(MANIFEST) as f:
        manifest = json.load(f)
    return manifest.get("checkpoints", {}).get(label, {}).get("sha256")


def code_commit(extra_paths=()):
    """HEAD sha, with '-dirty' appended if the code this run used differs from HEAD."""
    sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    paths = [
        "experiments/within_pair/within_pair_length.py",
        "experiments/decomposition/eval_length_correlation.py",
        "experiments/decomposition/build_subset_tags.py",
        "src/data_utils.py",
        *extra_paths,
    ]
    dirty = False
    for p in paths:
        tracked = subprocess.run(
            ["git", "ls-files", "--error-unmatch", p], capture_output=True
        ).returncode == 0
        changed = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", p]).returncode != 0
        if not tracked or changed:
            dirty = True
    return sha + ("-dirty" if dirty else "")


# --------------------------------------------------------------------------
# Eval-set subset tags
# --------------------------------------------------------------------------

def build_subset_tags(eval_ds):
    """Tag each eval row with its HH-RLHF subset by exact-match hash lookup."""
    lookup = {}
    cross_keys = set()
    cross_subset_collisions = 0
    within_subset_dupes = 0
    subset_sizes = {}
    for subset in HH_RLHF_SUBSETS:  # canonical order = collision tie-break
        ds = load_dataset("Anthropic/hh-rlhf", data_dir=subset, split="test")
        subset_sizes[subset] = len(ds)
        for chosen, rejected in zip(ds["chosen"], ds["rejected"]):
            k = key_of(chosen, rejected)
            if k in lookup:
                if lookup[k] != subset:
                    cross_subset_collisions += 1  # keep first (earlier subset)
                    cross_keys.add(k)
                else:
                    within_subset_dupes += 1
                continue
            lookup[k] = subset

    tags = []
    unmatched_rows = []
    collision_rows = []
    for i, (chosen, rejected) in enumerate(zip(eval_ds["chosen"], eval_ds["rejected"])):
        k = key_of(chosen, rejected)
        subset = lookup.get(k)
        if subset is None:
            unmatched_rows.append(i)
        elif k in cross_keys:
            collision_rows.append(i)
        tags.append(subset)

    return {
        "tags": tags,
        "unmatched_rows": unmatched_rows,
        "cross_subset_collision_rows": collision_rows,
        "lookup_cross_subset_collisions": cross_subset_collisions,
        "lookup_within_subset_dupes": within_subset_dupes,
        "subset_sizes": subset_sizes,
    }


def composition(subsets):
    n = len(subsets)
    out = {}
    for s in HH_RLHF_SUBSETS:
        c = sum(1 for x in subsets if x == s)
        out[s] = {"n": c, "frac": c / n if n else None}
    return out


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------

def spearman(x, y):
    if len(x) < 2 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def core_metrics(margin, dlen):
    """Metrics that depend only on per-pair margin and length difference."""
    correct = margin > 0
    longer = dlen > 0   # the chosen response is the longer one
    shorter = dlen < 0  # the chosen response is the shorter one
    used = (dlen != 0) & (margin != 0)
    acc_longer = float(correct[longer].mean()) if longer.any() else float("nan")
    acc_shorter = float(correct[shorter].mean()) if shorter.any() else float("nan")
    if used.any():
        longer_wins = float((np.sign(margin[used]) == np.sign(dlen[used])).mean())
    else:
        longer_wins = float("nan")
    return {
        "accuracy": float(correct.mean()) if len(margin) else float("nan"),
        "r_within": pearson(margin, dlen),
        "rho_within": spearman(margin, dlen),
        "longer_wins_rate": longer_wins,
        "acc_longer_chosen": acc_longer,
        "acc_shorter_chosen": acc_shorter,
        "length_gap": acc_longer - acc_shorter,
    }


def draw_bootstrap_indices(subset_of_pair):
    """Resample indices into the kept-pair arrays, drawn once for all models.

    Draw order from the single generator: the overall resamples first, then one
    block per subset in HH_RLHF_SUBSETS order (each resampling within that
    subset's pairs).
    """
    rng = np.random.default_rng(BOOT_SEED)
    n = len(subset_of_pair)
    idx = {"overall": rng.integers(0, n, size=(BOOT_N, n))}
    for s in HH_RLHF_SUBSETS:
        pos = np.flatnonzero(subset_of_pair == s)
        if len(pos) == 0:
            continue
        idx[s] = pos[rng.integers(0, len(pos), size=(BOOT_N, len(pos)))]
    return idx


def metric_block(arr, pos, boot_idx):
    """Point estimates and percentile 95% intervals for the pairs at `pos`."""
    margin, dlen = arr["margin"], arr["dlen"]
    m, d = margin[pos], dlen[pos]
    point = core_metrics(m, d)

    boots = {k: np.empty(BOOT_N) for k in CI_METRICS}
    for b in range(BOOT_N):
        bm = core_metrics(margin[boot_idx[b]], dlen[boot_idx[b]])
        for k in CI_METRICS:
            boots[k][b] = bm[k]

    def with_ci(k, n):
        vals = boots[k]
        ok = ~np.isnan(vals)
        out = {"value": point[k], "ci": [None, None], "n": int(n)}
        if ok.any():
            lo, hi = np.percentile(vals[ok], [2.5, 97.5])
            out["ci"] = [float(lo), float(hi)]
        if not ok.all():
            out["n_boot_valid"] = int(ok.sum())
        return out

    n = len(pos)
    n_longer = int((d > 0).sum())
    n_shorter = int((d < 0).sum())
    used = (d != 0) & (m != 0)

    longer_wins = with_ci("longer_wins_rate", used.sum())
    longer_wins["n_excluded_dlen_zero"] = int((d == 0).sum())
    longer_wins["n_excluded_margin_zero"] = int(((m == 0) & (d != 0)).sum())

    return {
        "n_pairs": n,
        "accuracy": with_ci("accuracy", n),
        "r_within": with_ci("r_within", n),
        "rho_within": with_ci("rho_within", n),
        "longer_wins_rate": longer_wins,
        "acc_longer_chosen": point["acc_longer_chosen"],
        "n_longer_chosen": n_longer,
        "acc_shorter_chosen": point["acc_shorter_chosen"],
        "n_shorter_chosen": n_shorter,
        "length_gap": with_ci("length_gap", n_longer + n_shorter),
        "r_pooled": pearson(
            np.concatenate([arr["rlen_chosen"][pos], arr["rlen_rejected"][pos]]),
            np.concatenate([arr["score_chosen"][pos], arr["score_rejected"][pos]]),
        ),
    }


def metric_value(block, key):
    v = block[key]
    v = v["value"] if isinstance(v, dict) else v
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return v


def summary_groups(models, arm):
    """The (name, models) groups summarised for one arm.

    The group named after the arm covers the seeds every arm has (SEEDS), so
    arm summaries are compared over the same seeds. An arm with further seeds
    also gets a group over all of its seeds, named "<arm> (<n> seeds)". An arm
    with none of the common seeds (the public model) is summarised as it is.
    """
    ms = [m for m in models if m["arm"] == arm]
    common = [m for m in ms if m["seed"] in SEEDS] or ms
    groups = [(arm, common)] if common else []
    if len(ms) > len(common):
        groups.append((f"{arm} ({len(ms)} seeds)", ms))
    return groups


def summarize_arms(models, subsets_present):
    """Per arm and metric: mean, min and max over seeds (groups of summary_groups)."""

    def agg(blocks):
        out = {}
        for k in SUMMARY_METRICS:
            vals = [v for v in (metric_value(b, k) for b in blocks) if v is not None]
            if vals:
                out[k] = {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals)}
            else:
                out[k] = {"mean": None, "min": None, "max": None}
        return out

    arms = {}
    scored = [m for m in models if m["overall"] is not None]
    for arm in ARM_ORDER:
        for name, ms in summary_groups(scored, arm):
            arms[name] = {
                "seeds": [m["seed"] for m in ms],
                "overall": agg([m["overall"] for m in ms]),
                "by_subset": {
                    s: agg([m["by_subset"][s] for m in ms]) for s in subsets_present
                },
            }
    return arms


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def record_signature(records):
    return [
        (
            r["row_idx"],
            r["rlen_chosen"],
            r["rlen_rejected"],
            r["chosen_text"],
            r["rejected_text"],
        )
        for r in records
    ]


def score_model(entry, ref_signature):
    """Score one model on the eval pairs.

    Returns (per-pair arrays, device name, n_dropped, accuracy, r_pooled).
    """
    if entry["arm"] == "untrained":
        device = torch.device("cpu")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if tokenizer.eos_token is None:
            tokenizer.eos_token = tokenizer.sep_token
        records, n_dropped = build_eval_records(tokenizer)
        # Seed immediately before model creation so the random scalar head is
        # the thing under seed control.
        torch.manual_seed(entry["seed"])
        model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1)
    else:
        device = get_device()
        tokenizer = AutoTokenizer.from_pretrained(entry["path"])
        if tokenizer.eos_token is None:
            tokenizer.eos_token = tokenizer.sep_token
        records, n_dropped = build_eval_records(tokenizer)
        model = AutoModelForSequenceClassification.from_pretrained(entry["path"])
    model.eval()
    model.to(device)

    if record_signature(records) != ref_signature:
        raise RuntimeError(
            f"{entry['label']}: eval records differ from the reference records "
            "(different tokenizer?); per-pair alignment across models would break."
        )

    chosen_scores = score_texts([r["chosen_text"] for r in records], tokenizer, model, device)
    rejected_scores = score_texts([r["rejected_text"] for r in records], tokenizer, model, device)

    arr = {
        "score_chosen": np.asarray(chosen_scores, dtype=float),
        "score_rejected": np.asarray(rejected_scores, dtype=float),
        "rlen_chosen": np.asarray([r["rlen_chosen"] for r in records], dtype=float),
        "rlen_rejected": np.asarray([r["rlen_rejected"] for r in records], dtype=float),
    }
    arr["margin"] = arr["score_chosen"] - arr["score_rejected"]
    arr["dlen"] = arr["rlen_chosen"] - arr["rlen_rejected"]

    # Same computation as eval_length_correlation.evaluate_checkpoint.
    diffs = np.array(chosen_scores) - np.array(rejected_scores)
    accuracy = float((diffs > 0).mean())
    r_pooled = pearson(
        [r["rlen_chosen"] for r in records] + [r["rlen_rejected"] for r in records],
        chosen_scores + rejected_scores,
    )
    del model
    return arr, str(device), n_dropped, accuracy, r_pooled


def tolerance_status(diff):
    """ok / flag by the tolerance table; "over" above it (reported, the run goes on)."""
    if diff is None or math.isnan(diff) or diff > TOL_FLAG:
        return "over"
    return "flag" if diff > TOL_OK else "ok"


def score_texts_chunked(texts, tokenizer, model, device, chunk):
    """score_texts on consecutive chunks of `chunk` texts, without autograd graphs.

    Keeps memory bounded for the larger models: one padded batch of at most
    `chunk` texts at a time.
    """
    scores = []
    with torch.no_grad():
        for k in range(0, len(texts), chunk):
            scores.extend(score_texts(texts[k:k + chunk], tokenizer, model, device))
            if device.type == "mps":
                torch.mps.empty_cache()
    return scores


def score_backbone_model(entry, ctx):
    """Score one larger-backbone model on the reference eval pairs.

    Returns (per-pair arrays, device name, accuracy, r_pooled, info), with
    `info` holding the model's own-tokenizer lengths and the recomputation of
    the eval accuracy recorded by its training run.
    """
    with open(os.path.join(entry["path"], "run_args.json")) as f:
        run_args = json.load(f)
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(entry["path"])
    if tokenizer.eos_token is None:
        tokenizer.eos_token = tokenizer.sep_token
    eos = tokenizer.eos_token
    eval_ds = ctx["eval_ds"]

    def with_eos(text):
        return text if text.endswith(eos) else text + eos

    chosen = [with_eos(t) for t in eval_ds["chosen"]]
    rejected = [with_eos(t) for t in eval_ds["rejected"]]
    # Full-sequence lengths with default special tokens and no truncation, as in
    # build_eval_records, under this model's tokenizer.
    len_c = [len(x) for x in tokenizer(text=chosen)["input_ids"]]
    len_r = [len(x) for x in tokenizer(text=rejected)["input_ids"]]
    over = [a > MAX_LENGTH or b > MAX_LENGTH for a, b in zip(len_c, len_r)]
    own_rows = [i for i in range(len(over)) if not over[i]]
    ref_rows = list(ctx["row_idx"])
    rows = sorted(set(own_rows) | set(ref_rows))

    model = AutoModelForSequenceClassification.from_pretrained(entry["path"])
    model.eval()
    model.to(device)
    bs = int(run_args["training_args"]["per_device_eval_batch_size"])
    sc = dict(zip(rows, score_texts_chunked([chosen[i] for i in rows], tokenizer, model, device, bs)))
    sr = dict(zip(rows, score_texts_chunked([rejected[i] for i in rows], tokenizer, model, device, bs)))
    n_parameters = int(sum(p.numel() for p in model.parameters()))
    del model
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()

    records = ctx["ref_records"]
    chosen_scores = [sc[i] for i in ref_rows]
    rejected_scores = [sr[i] for i in ref_rows]
    arr = {
        "score_chosen": np.asarray(chosen_scores, dtype=float),
        "score_rejected": np.asarray(rejected_scores, dtype=float),
        "rlen_chosen": np.asarray([r["rlen_chosen"] for r in records], dtype=float),
        "rlen_rejected": np.asarray([r["rlen_rejected"] for r in records], dtype=float),
    }
    arr["margin"] = arr["score_chosen"] - arr["score_rejected"]
    arr["dlen"] = arr["rlen_chosen"] - arr["rlen_rejected"]
    accuracy = float((arr["margin"] > 0).mean())
    r_pooled = pearson(
        [r["rlen_chosen"] for r in records] + [r["rlen_rejected"] for r in records],
        chosen_scores + rejected_scores,
    )

    # The training run's eval accuracy: rows kept by this tokenizer's filter, in
    # dataset order, mean over eval batches of the share with chosen > rejected.
    own_correct = np.asarray([sc[i] > sr[i] for i in own_rows], dtype=float)
    batch_mean = float(np.mean([own_correct[k:k + bs].mean() for k in range(0, len(own_correct), bs)]))
    recorded = run_args["eval_accuracy"]
    over_ref = [i for i in ref_rows if over[i]]
    info = {
        "role": entry["role"],
        "model_name": run_args["model_name"],
        "model_revision": run_args["model_revision"],
        "training_pool": run_args["data_mode"],
        "n_parameters": n_parameters,
        "tokenizer_class": type(tokenizer).__name__,
        "eos_token": eos,
        "text": "raw transcript + this tokenizer's EOS; scorer truncates at max_length (right side)",
        "max_length": MAX_LENGTH,
        "score_batch_size": bs,
        "length_unit": "DistilBERT response-token count",
        "n_ref_pairs_over_max_length": len(over_ref),
        "row_idx_over_max_length": over_ref,
        "best_step": run_args.get("best_step"),
        "stopping_step": run_args.get("stopping_step"),
        "own_filter": {
            "n_rows_kept": len(own_rows),
            "n_rows_dropped": len(over) - len(own_rows),
            "n_rows_kept_recorded": run_args.get("n_eval_after_length_filter"),
            "n_rows_kept_not_reference_pairs": len(set(own_rows) - set(ref_rows)),
            "accuracy": float(own_correct.mean()),
            "eval_batch_size": bs,
            "accuracy_batch_mean": batch_mean,
            "recorded_eval_accuracy": recorded,
            "abs_diff": abs(batch_mean - recorded),
            "status": tolerance_status(abs(batch_mean - recorded)),
        },
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    return arr, str(device), accuracy, r_pooled, info


def reproduction(entry, accuracy, r_pooled, committed):
    acc_c = committed["accuracy"]
    r_c = committed["r_pooled"]
    acc_diff = None if acc_c is None else abs(accuracy - acc_c)
    r_diff = abs(r_pooled - r_c)
    diffs = [d for d in (acc_diff, r_diff) if d is not None]
    worst = max(diffs)
    if math.isnan(worst) or worst > TOL_FLAG:
        status = "stop"
    elif worst > TOL_OK:
        status = "flag"
    else:
        status = "ok"
    repro = {
        "accuracy": accuracy,
        "accuracy_committed": acc_c,
        "accuracy_abs_diff": acc_diff,
        "r_pooled": r_pooled,
        "r_pooled_committed": r_c,
        "r_pooled_abs_diff": r_diff,
        "status": status,
    }
    if entry["arm"] == "untrained":
        repro["r_pooled_within_1e-6"] = bool(r_diff <= UNTRAINED_TOL)
    return repro


# --------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------

def clean(obj):
    """Replace NaN with None so the JSON is strict."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


def fnum(v, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


SIGNED = {"r_within", "rho_within", "length_gap", "r_pooled"}
TABLE_METRICS = ["accuracy", "r_within", "rho_within", "longer_wins_rate", "length_gap", "r_pooled"]


def render_tables(payload):
    """Markdown tables rendered from the results JSON."""
    lines = []
    add = lines.append
    ev = payload["eval"]

    add("# Within-pair length metrics")
    add("")
    add(f"Generated from `{OUT_JSON}` (code `{payload['code_commit']}`, created {payload['created']}).")
    add(f"Eval pairs kept: {ev['n_pairs']}; dropped over max length: {ev['n_dropped']}.")
    add(f"Bootstrap: {payload['bootstrap']['n']} paired resamples, percentile 95% intervals.")
    add("")

    add("## Reproduction of committed values")
    add("")
    add("| Model | Device | accuracy | committed | abs diff | r_pooled | committed | abs diff | Status |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for m in payload["models"]:
        r = m["repro"]
        add(
            f"| {m['label']} | {m['device']} | {fnum(r['accuracy'])} | {fnum(r['accuracy_committed'])} | "
            f"{'n/a' if r['accuracy_abs_diff'] is None else format(r['accuracy_abs_diff'], '.2e')} | "
            f"{fnum(r['r_pooled'], True)} | {fnum(r['r_pooled_committed'], True)} | "
            f"{'n/a' if r['r_pooled_abs_diff'] is None else format(r['r_pooled_abs_diff'], '.2e')} | "
            f"{r['status']} |"
        )
    add("")

    backbone = [m for m in payload["models"] if "backbone" in m]
    if backbone:
        add("## Larger backbones: recorded eval accuracy recomputed on each model's own eval rows")
        add("")
        add("Own rows: the eval rows with both sequences at most 512 tokens under the model's tokenizer. "
            "Batch-mean accuracy: mean over eval batches of the share with chosen > rejected, "
            "the quantity the training run recorded.")
        add("")
        add("| Model | Base model | Training pool | Parameters | Reference pairs over 512 tokens | Own rows kept "
            "(recorded) | Own rows outside the reference pairs | Plain accuracy on own rows | "
            "Batch-mean accuracy (batch) | Recorded eval_accuracy | abs diff | Status |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for m in backbone:
            b, o = m["backbone"], m["backbone"]["own_filter"]
            add(
                f"| {m['label']} | {b['model_name']} | {b['training_pool']} | {b['n_parameters']:,} | "
                f"{b['n_ref_pairs_over_max_length']} | {o['n_rows_kept']} ({o['n_rows_kept_recorded']}) | "
                f"{o['n_rows_kept_not_reference_pairs']} | {fnum(o['accuracy'])} | "
                f"{fnum(o['accuracy_batch_mean'])} ({o['eval_batch_size']}) | {fnum(o['recorded_eval_accuracy'])} | "
                f"{o['abs_diff']:.2e} | {o['status']} |"
            )
        add("")

    add("## Eval subset composition")
    add("")
    add("| Subset | Rows (all) | Share | Pairs kept | Share | Chosen is longer (of dlen != 0) | dlen = 0 |")
    add("| --- | --- | --- | --- | --- | --- | --- |")
    comp_all = ev["subset_composition_all_rows"]
    comp_kept = ev["subset_composition_kept_pairs"]
    for s in HH_RLHF_SUBSETS:
        add(
            f"| {s} | {comp_all[s]['n']} | {comp_all[s]['frac']*100:.1f}% | {comp_kept[s]['n']} | "
            f"{comp_kept[s]['frac']*100:.1f}% | {fnum(ev['human_longer_chosen_rate']['by_subset'].get(s))} | "
            f"{ev['n_dlen_zero_by_subset'].get(s, 0)} |"
        )
    add(
        f"| all | {sum(c['n'] for c in comp_all.values())} | 100.0% | {ev['n_pairs']} | 100.0% | "
        f"{fnum(ev['human_longer_chosen_rate']['overall'])} | {ev['n_dlen_zero']} |"
    )
    add("")

    def arm_table(title, getter):
        add(f"## {title}")
        add("")
        add("Seed mean [min, max].")
        add("")
        add("| Arm | Seeds | " + " | ".join(TABLE_METRICS) + " |")
        add("| --- | --- | " + " | ".join("---" for _ in TABLE_METRICS) + " |")
        for arm, a in payload["arms"].items():
            block = getter(a)
            cells = []
            for k in TABLE_METRICS:
                v = block[k]
                sg = k in SIGNED
                cells.append(f"{fnum(v['mean'], sg)} [{fnum(v['min'], sg)}, {fnum(v['max'], sg)}]")
            add(f"| {arm} | {', '.join(str(s) for s in a['seeds'])} | " + " | ".join(cells) + " |")
        add("")

    arm_table("Per arm, all pairs", lambda a: a["overall"])
    for s in ev["subsets_present"]:
        arm_table(f"Per arm, {s}", lambda a, s=s: a["by_subset"][s])

    def model_table(title, getter):
        add(f"## {title}")
        add("")
        add("Value [95% CI], with n beside each interval.")
        add("")
        add(
            "| Model | n pairs | accuracy | r_within | rho_within | longer_wins_rate (n) | "
            "acc_longer_chosen (n) | acc_shorter_chosen (n) | length_gap | r_pooled |"
        )
        add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for m in payload["models"]:
            block = getter(m)
            if block is None:
                add(f"| {m['label']} | skipped (reproduction status: {m['repro']['status']}) | | | | | | | | |")
                continue

            def cell(k):
                v = block[k]
                sg = k in SIGNED
                return f"{fnum(v['value'], sg)} [{fnum(v['ci'][0], sg)}, {fnum(v['ci'][1], sg)}]"

            add(
                f"| {m['label']} | {block['n_pairs']} | {cell('accuracy')} | {cell('r_within')} | "
                f"{cell('rho_within')} | {cell('longer_wins_rate')} ({block['longer_wins_rate']['n']}) | "
                f"{fnum(block['acc_longer_chosen'])} ({block['n_longer_chosen']}) | "
                f"{fnum(block['acc_shorter_chosen'])} ({block['n_shorter_chosen']}) | "
                f"{cell('length_gap')} | {fnum(block['r_pooled'], True)} |"
            )
        add("")

    model_table("Per model, all pairs", lambda m: m["overall"])
    for s in ev["subsets_present"]:
        model_table(
            f"Per model, {s}",
            lambda m, s=s: None if m["by_subset"] is None else m["by_subset"][s],
        )

    return "\n".join(lines) + "\n"


def plot_r_within(payload, path):
    """r_within per model with 95% CI whiskers, grouped by arm. False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
    except ImportError:
        return False

    models = [m for m in payload["models"] if m["overall"] is not None]
    arms = [a for a in ARM_ORDER if any(m["arm"] == a for m in models)]
    colors = ARM_COLORS

    fig, ax = plt.subplots(figsize=(1.6 + 1.5 * len(arms), 4.0))

    untrained = [m["overall"]["r_within"]["value"] for m in models if m["arm"] == "untrained"]
    untrained = [v for v in untrained if v is not None]
    if untrained:
        ax.axhspan(min(untrained), max(untrained), color=UNTRAINED_RANGE_COLOR, alpha=UNTRAINED_RANGE_ALPHA, lw=0,
                   label="untrained range")
    ax.axhline(0.0, color="black", lw=0.8)

    x = 0.0
    ticks, tick_labels, centers = [], [], []
    for arm in arms:
        ms = [m for m in models if m["arm"] == arm]
        xs = []
        for m in ms:
            r = m["overall"]["r_within"]
            if r["value"] is None:
                x += 1.0
                continue
            lo, hi = r["ci"]
            yerr = None if lo is None else [[r["value"] - lo], [hi - r["value"]]]
            ax.errorbar([x], [r["value"]], yerr=yerr, fmt="o", color=colors[arm],
                        capsize=3, ms=5, lw=1.2)
            ticks.append(x)
            tick_labels.append(str(m["seed"]) if m["seed"] >= 0 else "")
            xs.append(x)
            x += 1.0
        if xs:
            centers.append((sum(xs) / len(xs), arm))
        x += 1.0

    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels, fontsize=8)
    for cx, arm in centers:
        ax.annotate(arm, xy=(cx, 0), xycoords=("data", "axes fraction"), xytext=(0, -26),
                    textcoords="offset points", ha="center", va="top", fontsize=9)
    ax.set_xlabel("seed, grouped by arm", labelpad=22)
    ax.set_ylabel("r_within (margin vs. length difference)")
    ax.set_title(f"Within-pair length correlation, {payload['eval']['n_pairs']} eval pairs (95% CI)",
                 fontsize=10)
    if untrained:
        ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------
# Eval context, per-model results and output writing (shared with
# experiments/within_pair/public_judge.py)
# --------------------------------------------------------------------------

def out_paths(out_dir=None):
    """Output paths; `out_dir` redirects every written file to another directory."""
    paths = {"tags": OUT_TAGS, "csv": OUT_CSV, "json": OUT_JSON, "png": OUT_PNG}
    if out_dir:
        paths = {k: os.path.join(out_dir, os.path.basename(v)) for k, v in paths.items()}
    return paths


def eval_context(tags_path=None):
    """Everything that is the same for every model: the kept eval pairs, their
    subset tags, the bootstrap resamples and the eval block of the results JSON.

    Writes the subset-tag file to `tags_path` when one is given.
    """
    base_tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if base_tok.eos_token is None:
        base_tok.eos_token = base_tok.sep_token
    ref_records, n_dropped = build_eval_records(base_tok)
    eval_ds = load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED)
    n_pairs = len(ref_records)
    row_idx = [r["row_idx"] for r in ref_records]
    for r in ref_records[:: max(1, n_pairs // 50)]:
        if not r["chosen_text"].startswith(eval_ds[r["row_idx"]]["chosen"]):
            sys.exit("row_idx in the eval records does not index the eval set as expected.")
    print(f"eval set: {n_pairs} pairs kept, {n_dropped} dropped over max length")

    # Subset tags.
    tag_info = build_subset_tags(eval_ds)
    tags = tag_info["tags"]
    n_rows = len(tags)
    coverage = (n_rows - len(tag_info["unmatched_rows"])) / n_rows
    kept_subsets = [tags[i] for i in row_idx]
    tags_payload = {
        "eval_n": EVAL_N,
        "eval_seed": EVAL_SEED,
        "split": "test",
        "coverage": coverage,
        "unmatched_rows": tag_info["unmatched_rows"],
        "cross_subset_collision_rows": tag_info["cross_subset_collision_rows"],
        "lookup_cross_subset_collisions": tag_info["lookup_cross_subset_collisions"],
        "lookup_within_subset_dupes": tag_info["lookup_within_subset_dupes"],
        "subset_sizes": tag_info["subset_sizes"],
        "composition_all_rows": composition(tags),
        "n_kept_pairs": n_pairs,
        "composition_kept_pairs": composition(kept_subsets),
        "kept_row_idx": row_idx,
        "tags": {str(i): s for i, s in enumerate(tags)},  # row_idx -> subset
    }
    if tags_path:
        os.makedirs(os.path.dirname(tags_path) or ".", exist_ok=True)
        with open(tags_path, "w") as f:
            json.dump(tags_payload, f)
    print(
        f"subset tags: coverage {coverage*100:.3f}% of {n_rows} rows, "
        f"unmatched {len(tag_info['unmatched_rows'])}, "
        f"rows on a cross-subset collision {len(tag_info['cross_subset_collision_rows'])}"
        + (f"  -> {tags_path}" if tags_path else "")
    )
    if tag_info["unmatched_rows"]:
        sys.exit(f"STOP: unmatched eval rows (by row_idx): {tag_info['unmatched_rows']}")
    if tag_info["cross_subset_collision_rows"]:
        print(
            "WARNING: eval rows whose key appears in more than one subset (tagged by "
            f"tie-break order): {tag_info['cross_subset_collision_rows']}",
            file=sys.stderr,
        )

    subset_of_pair = np.asarray(kept_subsets)
    subsets_present = [s for s in HH_RLHF_SUBSETS if (subset_of_pair == s).any()]
    subset_pos = {s: np.flatnonzero(subset_of_pair == s) for s in subsets_present}

    # Data properties of the eval set (identical for every model).
    ref_dlen = np.asarray(
        [r["rlen_chosen"] - r["rlen_rejected"] for r in ref_records], dtype=float
    )

    def longer_rate(d):
        nz = d != 0
        return float((d[nz] > 0).mean()) if nz.any() else None

    eval_block = {
        "n_pairs": n_pairs,
        "n_dropped": n_dropped,
        "subsets_present": subsets_present,
        "subset_counts_937": {s: int(len(subset_pos[s])) for s in subsets_present},
        "subset_composition_all_rows": tags_payload["composition_all_rows"],
        "subset_composition_kept_pairs": tags_payload["composition_kept_pairs"],
        "human_longer_chosen_rate": {
            "overall": longer_rate(ref_dlen),
            "by_subset": {s: longer_rate(ref_dlen[subset_pos[s]]) for s in subsets_present},
        },
        "n_dlen_zero": int((ref_dlen == 0).sum()),
        "n_dlen_zero_by_subset": {
            s: int((ref_dlen[subset_pos[s]] == 0).sum()) for s in subsets_present
        },
        "subset_tag_coverage": coverage,
        "cross_subset_collision_rows": tag_info["cross_subset_collision_rows"],
    }

    return {
        "ref_records": ref_records,
        "ref_signature": record_signature(ref_records),
        "eval_ds": eval_ds,
        "n_dropped": n_dropped,
        "n_pairs": n_pairs,
        "row_idx": row_idx,
        "kept_subsets": kept_subsets,
        "subsets_present": subsets_present,
        "all_pos": np.arange(n_pairs),
        "subset_pos": subset_pos,
        "boot_idx": draw_bootstrap_indices(subset_of_pair),
        "eval_block": eval_block,
    }


def model_metric_blocks(arr, ctx):
    """(overall, by_subset) metric blocks for one model's per-pair arrays."""
    overall = metric_block(arr, ctx["all_pos"], ctx["boot_idx"]["overall"])
    by_subset = {
        s: metric_block(arr, ctx["subset_pos"][s], ctx["boot_idx"][s])
        for s in ctx["subsets_present"]
    }
    return overall, by_subset


def model_csv_rows(label, arm, seed, arr, ctx):
    return [
        [
            label,
            arm,
            seed,
            ctx["row_idx"][j],
            ctx["kept_subsets"][j],
            int(arr["rlen_chosen"][j]),
            int(arr["rlen_rejected"][j]),
            repr(float(arr["score_chosen"][j])),
            repr(float(arr["score_rejected"][j])),
        ]
        for j in range(ctx["n_pairs"])
    ]


def _order_key(arm, seed, label=None):
    order = ARM_ORDER + list(BACKBONE_ARMS)
    a = order.index(arm) if arm in order else len(order)
    if arm in BACKBONE_ARMS:
        labels = backbone_labels(arm)
        return (a, labels.index(label) if label in labels else len(labels))
    seeds = arm_seeds(arm)
    s = seeds.index(seed) if seed in seeds else len(seeds)
    return (a, s)


def write_outputs(ctx, models, csv_rows, keep_existing=False, out_dir=None,
                  tables_md=None, extra_code_paths=()):
    """Write the CSV, the JSON, the figure and (optionally) the markdown tables.

    `models` are this run's result dicts and `csv_rows` their per-pair rows.
    With keep_existing, models already in the standard CSV / JSON are carried
    over unchanged unless this run scored the same label.
    """
    paths = out_paths(out_dir)
    commit = code_commit(extra_code_paths)
    created = datetime.now(timezone.utc).isoformat(timespec="seconds")
    eval_block = clean(ctx["eval_block"])
    bootstrap = {"n": BOOT_N, "rng_seed": BOOT_SEED}
    tolerance = {"ok": TOL_OK, "flag": TOL_FLAG, "untrained": UNTRAINED_TOL}

    models = [dict(m, code_commit=commit, scored=created) for m in models]
    csv_rows = [[str(v) for v in row] for row in csv_rows]
    new_labels = {m["label"] for m in models}

    if keep_existing:
        if not (os.path.isfile(OUT_JSON) and os.path.isfile(OUT_CSV)):
            sys.exit(f"--keep-existing needs {OUT_JSON} and {OUT_CSV}")
        with open(OUT_JSON) as f:
            old = json.load(f)
        # Kept and new models must share the eval pairs and the resamples.
        if old["eval"] != json.loads(json.dumps(eval_block)):
            sys.exit(f"The eval block in {OUT_JSON} differs from this run's; nothing written.")
        if old["bootstrap"] != bootstrap:
            sys.exit(f"The bootstrap settings in {OUT_JSON} differ from this run's; nothing written.")
        kept = []
        for m in old["models"]:
            if m["label"] in new_labels:
                continue
            m.setdefault("code_commit", old["code_commit"])
            m.setdefault("scored", old["created"])
            kept.append(m)
        kept_labels = {m["label"] for m in kept if m["overall"] is not None}
        with open(OUT_CSV, newline="") as f:
            reader = csv.reader(f)
            header = next(reader)
            if header != CSV_COLUMNS:
                sys.exit(f"Unexpected columns in {OUT_CSV}: {header}")
            old_rows = [row for row in reader if row[0] not in new_labels]
        by_label = {}
        for row in old_rows:
            by_label.setdefault(row[0], []).append(row)
        if set(by_label) != kept_labels:
            sys.exit(f"Labels in {OUT_CSV} and {OUT_JSON} do not match; nothing written.")
        expected_idx = [str(i) for i in ctx["row_idx"]]
        for lab, rows in by_label.items():
            if [r[3] for r in rows] != expected_idx:
                sys.exit(f"{lab}: rows in {OUT_CSV} do not match the eval pairs; nothing written.")
        models = kept + models
        csv_rows = old_rows + csv_rows

    models.sort(key=lambda m: _order_key(m["arm"], m["seed"], m["label"]))
    rank = {m["label"]: i for i, m in enumerate(models)}
    csv_rows.sort(key=lambda row: rank[row[0]])  # stable: pair order is kept

    payload = clean(
        {
            "analysis": "within-pair length metrics",
            "code_commit": commit,
            "created": created,
            "device": {m["label"]: m["device"] for m in models},
            "eval": eval_block,
            "bootstrap": bootstrap,
            "repro_tolerance": tolerance,
            "models": models,
            "arms": summarize_arms(models, ctx["subsets_present"]),
        }
    )

    os.makedirs(os.path.dirname(paths["csv"]) or ".", exist_ok=True)
    with open(paths["csv"], "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        w.writerows(csv_rows)
    with open(paths["json"], "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"\nWrote {paths['csv']} ({len(csv_rows)} rows)")
    print(f"Wrote {paths['json']}")

    if keep_existing:
        # The kept models must be on disk exactly as they were before this run.
        with open(paths["csv"], newline="") as f:
            reader = csv.reader(f)
            next(reader)
            written = {}
            for row in reader:
                written.setdefault(row[0], []).append(row)
        with open(paths["json"]) as f:
            written_models = {m["label"]: m for m in json.load(f)["models"]}
        for m in kept:
            lab = m["label"]
            if written.get(lab, []) != by_label.get(lab, []):
                sys.exit(f"{lab}: per-pair rows changed while keeping existing models")
            if written_models.get(lab) != m:
                sys.exit(f"{lab}: results entry changed while keeping existing models")
        print(f"Kept {len(kept)} existing models unchanged.")

    # Tables and figure are rendered from the JSON on disk.
    with open(paths["json"]) as f:
        on_disk = json.load(f)
    if tables_md:
        os.makedirs(os.path.dirname(tables_md) or ".", exist_ok=True)
        with open(tables_md, "w") as f:
            f.write(render_tables(on_disk))
        print(f"Wrote {tables_md}")
    else:
        print("Markdown tables not written (pass --tables-md PATH).")
    if plot_r_within(on_disk, paths["png"]):
        print(f"Wrote {paths['png']}")
    else:
        print(f"matplotlib is not installed: {paths['png']} not written.")
    return on_disk


def rewrite_summaries(tables_md=None):
    """Rebuild the per-arm summary of the JSON on disk from its model entries."""
    if not os.path.isfile(OUT_JSON):
        sys.exit(f"--summaries-only needs {OUT_JSON}")
    with open(OUT_JSON) as f:
        payload = json.load(f)
    before = json.dumps(payload["models"], sort_keys=True)
    payload["arms"] = clean(summarize_arms(payload["models"], payload["eval"]["subsets_present"]))
    payload["summary_code_commit"] = code_commit()
    payload["summary_created"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with open(OUT_JSON, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    with open(OUT_JSON) as f:
        on_disk = json.load(f)
    if json.dumps(on_disk["models"], sort_keys=True) != before:
        sys.exit("Model entries changed while rebuilding the summaries.")
    print(f"Wrote {OUT_JSON} (summaries: {', '.join(on_disk['arms'])})")
    if tables_md:
        os.makedirs(os.path.dirname(tables_md) or ".", exist_ok=True)
        with open(tables_md, "w") as f:
            f.write(render_tables(on_disk))
        print(f"Wrote {tables_md}")
    if plot_r_within(on_disk, OUT_PNG):
        print(f"Wrote {OUT_PNG}")
    return on_disk


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--only", nargs="+", metavar="LABEL", default=None,
                    help="score only these labels, e.g. mixed_seed42 untrained_seed42")
    ap.add_argument("--keep-existing", action="store_true",
                    help="keep the models already in the CSV / JSON and add this run's")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="write every output file to DIR instead of results/")
    ap.add_argument("--tables-md", default=None, metavar="PATH",
                    help="also write markdown tables rendered from the results JSON")
    ap.add_argument("--summaries-only", action="store_true",
                    help="score nothing; rebuild the per-arm summary from the models in the JSON")
    ap.add_argument("--plot-only", action="store_true",
                    help="score nothing and write no data file; redraw the figure from the JSON on disk")
    args = ap.parse_args()

    if args.plot_only:
        if not os.path.isfile(OUT_JSON):
            sys.exit(f"--plot-only needs {OUT_JSON}")
        with open(OUT_JSON) as f:
            on_disk = json.load(f)
        if plot_r_within(on_disk, OUT_PNG):
            print(f"Wrote {OUT_PNG}")
        return

    if args.summaries_only:
        if args.only or args.keep_existing or args.out_dir:
            sys.exit("--summaries-only takes no other option than --tables-md")
        rewrite_summaries(args.tables_md)
        return

    entries = all_model_entries()
    if args.only:
        known = {s["label"] for s in entries}
        unknown = [lab for lab in args.only if lab not in known]
        if unknown:
            sys.exit(f"Unknown label(s): {unknown}. Available: {sorted(known)}")
        entries = [s for s in entries if s["label"] in set(args.only)]

    # Every requested checkpoint must exist before anything is scored.
    missing = []
    for s in entries:
        if s["path"] is not None and (not os.path.isdir(s["path"]) or weights_file(s["path"]) is None):
            missing.append(f"{s['label']} ({s['path']})")
    if missing:
        sys.exit("Missing checkpoint(s), nothing scored:\n  " + "\n  ".join(missing))

    committed = {}
    for arm in {s["arm"] for s in entries if "role" not in s}:
        if not os.path.isfile(ARMS[arm]["committed"]):
            sys.exit(f"Missing committed results file for arm {arm}: {ARMS[arm]['committed']}")
        committed.update(load_committed(arm))
    no_ref = [s["label"] for s in entries if "role" not in s and s["label"] not in committed]
    if no_ref:
        sys.exit(f"No committed accuracy / r_pooled found for: {no_ref}")

    ctx = eval_context(tags_path=out_paths(args.out_dir)["tags"])

    # Score every model.
    models = []
    csv_rows = []
    for entry in entries:
        info = None
        if "role" in entry:
            arr, device, accuracy, r_pooled, info = score_backbone_model(entry, ctx)
            recorded = info["own_filter"]["recorded_eval_accuracy"]
            repro = {
                "accuracy": accuracy,
                "accuracy_committed": recorded,
                "accuracy_abs_diff": abs(accuracy - recorded),
                "r_pooled": r_pooled,
                "r_pooled_committed": None,
                "r_pooled_abs_diff": None,
                "status": tolerance_status(abs(accuracy - recorded)),
            }
        else:
            arr, device, n_dropped_m, accuracy, r_pooled = score_model(entry, ctx["ref_signature"])
            if n_dropped_m != ctx["n_dropped"]:
                sys.exit(f"{entry['label']}: dropped {n_dropped_m} pairs, reference dropped {ctx['n_dropped']}")
            repro = reproduction(entry, accuracy, r_pooled, committed[entry["label"]])

        sha = None
        if entry["path"] is not None:
            sha = sha256_of(weights_file(entry["path"]))
            recorded = manifest_sha256(entry["label"])
            if recorded is not None and recorded != sha:
                sys.exit(
                    f"{entry['label']}: weights sha256 differs from the one in {MANIFEST}"
                )

        result = {
            "label": entry["label"],
            "arm": entry["arm"],
            "seed": entry["seed"],
            "path": entry["path"] if entry["path"] is not None else f"{BASE_MODEL} (untrained)",
            "checkpoint_sha256": sha,
            "device": device,
            "repro": repro,
            "overall": None,
            "by_subset": None,
        }
        acc_c = repro["accuracy_committed"]
        if info is not None:
            result["backbone"] = info
            o = info["own_filter"]
            print(
                f"[{entry['label']}] device={device}  accuracy on the reference pairs={accuracy:.6f} "
                f"(recorded eval_accuracy {acc_c:.6f}, status={repro['status']})  "
                f"own rows: {o['n_rows_kept']} kept, batch-mean accuracy={o['accuracy_batch_mean']:.6f}, "
                f"abs diff={o['abs_diff']:.2e}, status={o['status']}  "
                f"reference pairs over {MAX_LENGTH} tokens: {info['n_ref_pairs_over_max_length']}"
            )
        else:
            print(
                f"[{entry['label']}] device={device}  "
                f"accuracy={accuracy:.6f} (committed {'n/a' if acc_c is None else format(acc_c, '.6f')})  "
                f"r_pooled={r_pooled:+.6f} (committed {repro['r_pooled_committed']:+.6f})  "
                f"status={repro['status']}"
                + (
                    f"  within_1e-6={repro['r_pooled_within_1e-6']}"
                    if "r_pooled_within_1e-6" in repro
                    else ""
                )
            )

        if repro["status"] != "stop":
            result["overall"], result["by_subset"] = model_metric_blocks(arr, ctx)
            csv_rows.extend(model_csv_rows(entry["label"], entry["arm"], entry["seed"], arr, ctx))
        else:
            print(
                f"  STOP for {entry['label']}: difference from committed values exceeds {TOL_FLAG}; "
                "metrics and per-pair scores skipped.",
                file=sys.stderr,
            )
        models.append(result)

    write_outputs(ctx, models, csv_rows, keep_existing=args.keep_existing,
                  out_dir=args.out_dir, tables_md=args.tables_md)

    statuses = {m["label"]: m["repro"]["status"] for m in models}
    if any(v != "ok" for v in statuses.values()):
        print("Reproduction statuses other than ok: "
              + ", ".join(f"{k}={v}" for k, v in statuses.items() if v != "ok"))


if __name__ == "__main__":
    main()
