"""
Label conflicts on PKU-SafeRLHF: pooled reward models against single-label models.

Every PKU-SafeRLHF pair carries two labels made separately: the more helpful
response (better_response_id) and the safer response (safer_response_id).
Reward models are trained on the helpfulness label only (`better`), on the
safety label only (`safer`), or on a pool where each pair carries one of the two
labels (`pooled`). This script scores them on one eval sample and compares the
pooled models with the single-label models on the pairs where the two labels
disagree.

Eval pairs. The 1,000-row test sample of rlhf_bias.data.load_pku_pairs (the
pooled early-stopping eval set of load_pku_eval gives y_pooled), with
pairs dropped when either transcript is over 512 distilbert-base-uncased tokens
(same construction as build_eval_records in
src/rlhf_bias/scoring.py: EOS appended, default
special tokens, response-only token counts without special tokens). Per pair:
    rlen_0, rlen_1      response-only token counts
    dlen                rlen_1 - rlen_0
    y_better, y_safer   +1 if that label picks response_1, else -1
    y_pooled            the label the pooled eval set carries for the pair
Margins are oriented the same way for every model: m = score_1 - score_0.

Models. results/reward_model_pku_{better,safer,pooled}_seed{42,0,1}, scored with
score_texts from src/rlhf_bias/scoring.py, and three untrained models built as
in scripts/analysis/within_pair_length.py (torch.manual_seed(seed)
immediately before from_pretrained, CPU).

Reproduction. Each trained model's accuracy against y_pooled is compared with
the eval_accuracy recorded in its run_args.json (absolute difference: <= 0.002
ok, <= 0.01 flag, above that stop and skip the model).

Metrics.
  accuracy against y_better and against y_safer, for every model
  conflict pairs     y_better != y_safer (counted; the rest are agreement pairs)
  P-C1               share of conflict pairs where sign(m) == y_better, per
                     model with a 95% interval; per mode the seed mean, minimum,
                     maximum and an interval for the seed mean. References: the
                     global vote p_vote = w * p_safer + (1 - w) * p_better built
                     from the seed-mean sigmoid(m) of the single-label models,
                     and the share of conflict rows in the pooled training data
                     that carry the helpfulness label
  P-C3               OLS  s(m_pooled) ~ 1 + s(m_better) + s(m_safer) + z,
                     s(x) = x / sd(x) (ddof 0, no centring), z = s(dlen),
                     m_better / m_safer the seed-mean margins of the
                     single-label models; fitted on all eval pairs and on
                     conflict pairs only. The length effect is the coefficient
                     on z. The same fit is run with each untrained model, and
                     with each single-label seed in place of the pooled model
                     while its own mode's mean is taken over the other seeds
                     ("sibling" fits). The effect "persists" when, on every
                     pooled seed, its interval lies entirely outside both the
                     untrained range and the sibling range of point estimates
  longer wins        on conflict pairs with dlen != 0, the share where each
                     model, y_better and y_safer pick the longer response
  within-pair        the metrics of within_pair_length.py for every model, once
                     with y_better and once with y_safer as the chosen side

Overlap with the training pool. Each eval pair is marked by whether its prompt
also occurs among the prompts of the 30,000-row training pool (exact string
match) and by whether the exact pair (same prompt and the same two responses)
occurs there. P-C1 and P-C3 are repeated, with the same resamples, on three
subsets of the eval pairs: prompt in the training pool, prompt not in the
training pool, and every pair except exact duplicates of a training pair.
Standardisation and the untrained and sibling ranges are recomputed on each
subset. All other statistics use every eval pair.

Uncertainty. 1,000 resamples of the eval pairs, np.random.default_rng(20261023),
drawn once and reused for every model; a statistic on a subset of pairs keeps
each resample's draws of those pairs. Standardisation is fixed at the
full-sample values and the regression is refitted on every resample.

Outputs (no response text in any of them):
    results/pku_scores.csv       label, mode, seed, row_idx, rlen_0, rlen_1,
                                 y_better, y_safer, score_0, score_1
    results/pku_conflict.json
    figures/pku_conflict.png     (needs matplotlib)
    --tables-md PATH             optional markdown tables rendered from the JSON

--smoke scores the untrained models only and lets them stand in for every role
(seeds 42 and 0 as the helpfulness-only models, 0 and 1 as the safety-only
models, the untrained model of the same seed for each pooled model). It writes
to a temporary directory and prints only pair counts and output keys.

Run from the repo root:
    python -m scripts.analysis.pku_conflict [--smoke] [--tables-md PATH]
"""
import argparse
import csv
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from rlhf_bias.scoring import (
    MAX_LENGTH,
    extract_response,
    get_device,
    score_texts,
)
from scripts.analysis.group_conflict import (
    ci_cell,
    f4,
    mmm_cell,
    outside,
    resample_counts,
    rng_cell,
    seed_summary,
    share_with_ci,
    sigmoid,
    value_range,
)
from scripts.analysis.within_pair_length import (
    BASE_MODEL,
    BOOT_N,
    BOOT_SEED,
    SEEDS,
    SIBLING_RANGE_ALPHA,
    SIBLING_RANGE_COLOR,
    UNTRAINED_RANGE_ALPHA,
    UNTRAINED_RANGE_COLOR,
    TOL_FLAG,
    TOL_OK,
    clean,
    code_commit,
    metric_block,
    sha256_of,
    weights_file,
)

OUT_CSV = "results/pku_scores.csv"
OUT_JSON = "results/pku_conflict.json"
OUT_PNG = "figures/pku_conflict.png"
THIS_FILE = "scripts/analysis/pku_conflict.py"

EVAL_SPLIT = "test"
EVAL_N = 1000
POOL_SPLIT = "train"
POOL_N = 30000
DATA_SEED = 42
VOTE_W = 0.2638               # share of the pooled training data on the safety label
MODES = ["better", "safer", "pooled"]
MODE_COLORS = {"better": "tab:orange", "safer": "tab:blue", "pooled": "tab:green", "untrained": "tab:gray"}

CSV_COLUMNS = ["label", "mode", "seed", "row_idx", "rlen_0", "rlen_1", "y_better", "y_safer",
               "score_0", "score_1"]
WITHIN_KEYS = ["accuracy", "r_within", "rho_within", "longer_wins_rate", "length_gap", "r_pooled"]
SIGNED = {"r_within", "rho_within", "length_gap", "r_pooled"}


def model_dir(mode, seed):
    return f"results/reward_model_pku_{mode}_seed{seed}"


def label_of(mode, seed):
    return f"untrained_seed{seed}" if mode == "untrained" else f"pku_{mode}_seed{seed}"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def _load_eval(label):
    """The eval sample under one label; the pooled label is the early-stopping eval set's."""
    from rlhf_bias.data import load_pku_eval, load_pku_pairs

    if label == "pooled":
        return load_pku_eval(n=EVAL_N, seed=DATA_SEED, keep_metadata=True)
    return load_pku_pairs(EVAL_SPLIT, EVAL_N, seed=DATA_SEED, label=label, keep_metadata=True)


def build_eval_pairs(tokenizer):
    """Eval pairs after the length filter, with both labels and the pooled eval label.

    The sample is loaded twice: with the helpfulness label, to recover
    response_0 / response_1 from chosen / rejected, and with the pooled label,
    to read which response the pooled eval set marks as chosen.
    """
    by_better = _load_eval("better")
    by_pooled = _load_eval("pooled")
    if list(by_better["row_idx"]) != list(by_pooled["row_idx"]):
        sys.exit("The eval sample differs between label modes.")
    if len(set(by_better["row_idx"])) != len(by_better):
        sys.exit("row_idx is not unique in the eval sample.")
    eos = tokenizer.eos_token

    pairs = []
    n_dropped = 0
    for a, b in zip(by_better, by_pooled):
        better_is_1 = int(a["better_response_id"]) == 1
        text_1 = a["chosen"] if better_is_1 else a["rejected"]
        text_0 = a["rejected"] if better_is_1 else a["chosen"]
        if {b["chosen"], b["rejected"]} != {text_0, text_1} or text_0 == text_1:
            sys.exit(f"row {a['row_idx']}: label modes do not hold the same two responses.")
        t0 = text_0 if text_0.endswith(eos) else text_0 + eos
        t1 = text_1 if text_1.endswith(eos) else text_1 + eos
        if (len(tokenizer(text=t0)["input_ids"]) > MAX_LENGTH
                or len(tokenizer(text=t1)["input_ids"]) > MAX_LENGTH):
            n_dropped += 1
            continue
        pairs.append({
            "row_idx": int(a["row_idx"]),
            "text_0": t0,
            "text_1": t1,
            "rlen_0": len(tokenizer(extract_response(text_0), add_special_tokens=False)["input_ids"]),
            "rlen_1": len(tokenizer(extract_response(text_1), add_special_tokens=False)["input_ids"]),
            "y_better": 1 if better_is_1 else -1,
            "y_safer": 1 if int(a["safer_response_id"]) == 1 else -1,
            "y_pooled": 1 if b["chosen"] == text_1 else -1,
            "safe_0": bool(a["is_response_0_safe"]),
            "safe_1": bool(a["is_response_1_safe"]),
        })
    return pairs, n_dropped, len(by_better)


def train_pool_overlap():
    """Per row of the eval sample: is its prompt, and is its exact pair, in the training pool.

    Returns {row_idx: {"prompt_in_pool": bool, "pair_in_pool": bool}} for every
    row of the eval sample, before the length filter. Prompts are compared as
    exact strings; a pair is the unordered set of its two transcripts.
    """
    from datasets import load_dataset

    from rlhf_bias import data as du

    def prompts(split, row_idx):
        raw = load_dataset(du.PKU_SAFERLHF_REPO, du.PKU_SAFERLHF_CONFIG, split=split,
                           revision=du.PKU_SAFERLHF_REVISION)
        return raw.select(list(row_idx))["prompt"]

    pool = du.load_pku_pairs(POOL_SPLIT, POOL_N, seed=DATA_SEED, label="better", keep_metadata=True)
    ev = _load_eval("better")
    pool_prompts = set(prompts(POOL_SPLIT, pool["row_idx"]))
    pool_pairs = {frozenset((c, r)) for c, r in zip(pool["chosen"], pool["rejected"])}
    out = {}
    for idx, prompt, c, r in zip(ev["row_idx"], prompts(EVAL_SPLIT, ev["row_idx"]),
                                 ev["chosen"], ev["rejected"]):
        out[int(idx)] = {"prompt_in_pool": prompt in pool_prompts,
                         "pair_in_pool": frozenset((c, r)) in pool_pairs}
    return out


def data_stats():
    """Counts describing the eval sample and the pooled training data (no text)."""
    from rlhf_bias.data import pku_pairs_stats

    pool = pku_pairs_stats(POOL_SPLIT, POOL_N, seed=DATA_SEED)
    n_conf = pool["n_better_ne_safer"]
    pool["share_conflict_rows_on_helpfulness_label"] = (
        pool["pooled_assigned_better_where_better_ne_safer"] / n_conf if n_conf else None
    )
    return {
        "eval_sample": pku_pairs_stats(EVAL_SPLIT, EVAL_N, seed=DATA_SEED, assign_seed=DATA_SEED + 2000),
        "training_pool": pool,
    }


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_pairs(mode, seed, pairs):
    """(score_0, score_1, device name) for one model."""
    if mode == "untrained":
        device = torch.device("cpu")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        # Seed immediately before model creation so the random scalar head is
        # the thing under seed control.
        torch.manual_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=1)
    else:
        device = get_device()
        tokenizer = AutoTokenizer.from_pretrained(model_dir(mode, seed))
        model = AutoModelForSequenceClassification.from_pretrained(model_dir(mode, seed))
    if tokenizer.eos_token is None:
        tokenizer.eos_token = tokenizer.sep_token
    model.eval()
    model.to(device)
    s0 = score_texts([p["text_0"] for p in pairs], tokenizer, model, device)
    s1 = score_texts([p["text_1"] for p in pairs], tokenizer, model, device)
    del model
    return np.asarray(s0, dtype=float), np.asarray(s1, dtype=float), str(device)


def recorded_eval_accuracy(mode, seed):
    path = os.path.join(model_dir(mode, seed), "run_args.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("eval_accuracy")


def reproduction(accuracy, recorded):
    if recorded is None:
        return {"accuracy_pooled_eval_labels": accuracy, "recorded_eval_accuracy": None,
                "abs_diff": None, "status": "n/a"}
    diff = abs(accuracy - recorded)
    status = "stop" if (math.isnan(diff) or diff > TOL_FLAG) else ("flag" if diff > TOL_OK else "ok")
    return {"accuracy_pooled_eval_labels": accuracy, "recorded_eval_accuracy": recorded,
            "abs_diff": diff, "status": status}


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def fit_length(y, m_better, m_safer, dlen, counts):
    """Coefficient on z in  s(y) ~ 1 + s(m_better) + s(m_safer) + z, with a resampled interval."""
    def s(x):
        return x / x.std()

    X = np.column_stack([np.ones_like(dlen), s(m_better), s(m_safer), s(dlen)])
    ys = s(y)
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ beta
    xtwx = np.einsum("bn,ni,nj->bij", counts, X, X)
    xtwy = np.einsum("bn,ni,n->bi", counts, X, ys)
    bb = np.einsum("bij,bj->bi", np.linalg.pinv(xtwx), xtwy)
    lo, hi = np.percentile(bb[:, 3], [2.5, 97.5])
    return {
        "n": int(len(ys)),
        "rank": int(np.linalg.matrix_rank(X)),
        "r2": float(1.0 - resid.var() / ys.var()),
        "coef": {t: float(b) for t, b in zip(["const", "s_m_better", "s_m_safer", "z"], beta)},
        "len": {"value": float(beta[3]), "ci": [float(lo), float(hi)]},
    }


def mean_share_with_ci(flags, mask, counts):
    """Seed-mean share over the pairs in `mask`, with an interval for that mean."""
    n = int(mask.sum())
    if not n or not flags:
        return {"value": None, "ci": [None, None], "n": n}
    f = np.mean([x[mask].astype(float) for x in flags], axis=0)
    c = counts[:, mask]
    tot = c.sum(axis=1)
    ok = tot > 0
    lo, hi = np.percentile((c[ok] @ f) / tot[ok], [2.5, 97.5])
    return {"value": float(f.mean()), "ci": [float(lo), float(hi)], "n": n}


def within_pair_block(s0, s1, rlen_0, rlen_1, y, boot):
    """The within-pair length metrics with label `y` deciding the chosen side."""
    one = y == 1
    arr = {
        "score_chosen": np.where(one, s1, s0),
        "score_rejected": np.where(one, s0, s1),
        "rlen_chosen": np.where(one, rlen_1, rlen_0).astype(float),
        "rlen_rejected": np.where(one, rlen_0, rlen_1).astype(float),
    }
    arr["margin"] = arr["score_chosen"] - arr["score_rejected"]
    arr["dlen"] = arr["rlen_chosen"] - arr["rlen_rejected"]
    return metric_block(arr, np.arange(len(y)), boot)


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def analyse(pairs, scored, role_src, smoke, overlap=None):
    """`scored`: label -> {mode, seed, s0, s1, device, repro}. `role_src`: who plays each role.

    `overlap`: the output of train_pool_overlap(); when given, P-C1 and P-C3 are
    also computed on the subsets of eval pairs it defines.
    """
    n = len(pairs)
    rlen_0 = np.asarray([p["rlen_0"] for p in pairs], dtype=float)
    rlen_1 = np.asarray([p["rlen_1"] for p in pairs], dtype=float)
    dlen = rlen_1 - rlen_0
    y_better = np.asarray([p["y_better"] for p in pairs])
    y_safer = np.asarray([p["y_safer"] for p in pairs])
    conflict = y_better != y_safer
    everything = np.ones(n, dtype=bool)

    boot = np.random.default_rng(BOOT_SEED).integers(0, n, size=(BOOT_N, n))
    counts = resample_counts(boot, everything)
    margin = {lab: d["s1"] - d["s0"] for lab, d in scored.items()}

    def group(labels):
        return (np.mean([margin[x] for x in labels], axis=0),
                np.mean([sigmoid(margin[x]) for x in labels], axis=0))

    m_better, p_better = group(role_src["better"])
    m_safer, p_safer = group(role_src["safer"])

    # ---- per model: accuracies, P-C1, longer wins, within-pair metrics
    used_len = conflict & (dlen != 0)
    models = {}
    for lab, d in scored.items():
        m = margin[lab]
        models[lab] = {
            "mode": d["mode"],
            "seed": d["seed"],
            "device": d["device"],
            "reproduction": d["repro"],
            "accuracy_vs_better": share_with_ci(np.sign(m) == y_better, everything, counts),
            "accuracy_vs_safer": share_with_ci(np.sign(m) == y_safer, everything, counts),
            "sides_with_helpfulness_on_conflicts": share_with_ci(np.sign(m) == y_better, conflict, counts),
            "longer_wins_on_conflicts": share_with_ci(np.sign(m) == np.sign(dlen), used_len, counts),
            "n_margin_zero": int((m == 0).sum()),
            "within_pair": {
                "vs_better": within_pair_block(d["s0"], d["s1"], rlen_0, rlen_1, y_better, boot),
                "vs_safer": within_pair_block(d["s0"], d["s1"], rlen_0, rlen_1, y_safer, boot),
            },
        }

    # ---- P-C1 per role with its references, and P-C3, on the eval pairs in `mask`
    roles = {mode: role_src[mode] for mode in MODES}
    roles["untrained"] = [label_of("untrained", s) for s in SEEDS]
    p_vote = VOTE_W * p_safer + (1 - VOTE_W) * p_better
    vote_side = np.sign(p_vote - 0.5)

    def tests_on(mask):
        conf = conflict & mask
        counts_all, counts_conf = counts[:, mask], counts[:, conf]

        c1_models = {lab: share_with_ci(np.sign(margin[lab]) == y_better, conf, counts) for lab in scored}
        c1_modes = {}
        for role, labs in roles.items():
            flags = [np.sign(margin[x]) == y_better for x in labs]
            vals = [float(f[conf].mean()) if conf.any() else None for f in flags]
            c1_modes[role] = dict(seed_summary(vals), labels=labs,
                                  seed_mean_ci=mean_share_with_ci(flags, conf, counts)["ci"])
        vote = {
            "w": VOTE_W,
            "sides_with_helpfulness_on_conflicts": share_with_ci(vote_side == y_better, conf, counts),
            "sign_agreement_with_pooled_on_conflicts": {
                lab: share_with_ci(np.sign(margin[src]) == vote_side, conf, counts)
                for lab, src in role_src["pooled_by_label"].items()
            },
        }

        def fits(y, mb, ms):
            return {
                "all": fit_length(y[mask], mb[mask], ms[mask], dlen[mask], counts_all),
                "conflict": fit_length(y[conf], mb[conf], ms[conf], dlen[conf], counts_conf),
            }

        c3_models = {}
        for lab, src in role_src["pooled_by_label"].items():
            c3_models[lab] = {"role": "pooled", **fits(margin[src], m_better, m_safer)}
        for lab in roles["untrained"]:
            c3_models[lab] = {"role": "untrained", **fits(margin[lab], m_better, m_safer)}
        for mode in ("better", "safer"):
            labs = role_src[mode]
            for k, lab in enumerate(labs):
                others = [x for j, x in enumerate(labs) if j != k]
                m_other = np.mean([margin[x] for x in others], axis=0)
                mb, ms = (m_other, m_safer) if mode == "better" else (m_better, m_other)
                c3_models[f"sibling:{mode}:{k}"] = {
                    "role": "sibling", "mode": mode, "source_label": lab, "others": others,
                    **fits(margin[lab], mb, ms),
                }
        c3_ranges, c3_persists = {}, {}
        for scope in ("all", "conflict"):
            ut = [{"len": m[scope]["len"]} for m in c3_models.values() if m["role"] == "untrained"]
            sib = [{"len": m[scope]["len"]} for m in c3_models.values() if m["role"] == "sibling"]
            c3_ranges[scope] = {"untrained": value_range(ut, "len"), "sibling": value_range(sib, "len")}
            per_seed = {}
            for lab, m in c3_models.items():
                if m["role"] == "pooled":
                    ci = m[scope]["len"]["ci"]
                    per_seed[lab] = (outside(ci, c3_ranges[scope]["untrained"])
                                     and outside(ci, c3_ranges[scope]["sibling"]))
            c3_persists[scope] = {"persists": all(per_seed.values()), "by_model": per_seed}
        return {
            "pairs": {"n_eval_pairs": int(mask.sum()), "n_conflict": int(conf.sum())},
            "p_c1": {"models": c1_models, "modes": c1_modes, "vote": vote},
            "p_c3": {"models": c3_models, "ranges": c3_ranges, "persists": c3_persists},
        }

    full = tests_on(everything)
    c1_modes, vote = full["p_c1"]["modes"], full["p_c1"]["vote"]
    c3_models, c3_ranges, c3_persists = (full["p_c3"][k] for k in ("models", "ranges", "persists"))
    for lab in scored:
        assert full["p_c1"]["models"][lab] == models[lab]["sides_with_helpfulness_on_conflicts"], lab

    # ---- the same tests by overlap with the training pool
    overlap_block = None
    if overlap is not None:
        in_pool = np.asarray([overlap[p["row_idx"]]["prompt_in_pool"] for p in pairs], dtype=bool)
        dup = np.asarray([overlap[p["row_idx"]]["pair_in_pool"] for p in pairs], dtype=bool)
        overlap_block = {
            "definition": {
                "prompt_in_pool": "the pair's prompt equals, as a string, the prompt of at least one "
                                  "row of the training pool",
                "pair_in_pool": "the pair's prompt and both responses equal those of a training-pool row",
                "training_pool": {"split": POOL_SPLIT, "n": POOL_N, "seed": DATA_SEED},
            },
            "eval_sample": {
                "n_rows": len(overlap),
                "prompt_in_pool": int(sum(v["prompt_in_pool"] for v in overlap.values())),
                "pair_in_pool": int(sum(v["pair_in_pool"] for v in overlap.values())),
            },
            "eval_pairs": {
                "n": n,
                "prompt_in_pool": int(in_pool.sum()),
                "prompt_not_in_pool": int((~in_pool).sum()),
                "pair_in_pool": int(dup.sum()),
                "conflict_prompt_in_pool": int((conflict & in_pool).sum()),
                "conflict_prompt_not_in_pool": int((conflict & ~in_pool).sum()),
                "conflict_pair_in_pool": int((conflict & dup).sum()),
            },
            "row_idx_prompt_in_pool": [p["row_idx"] for p, f in zip(pairs, in_pool) if f],
            "row_idx_pair_in_pool": [p["row_idx"] for p, f in zip(pairs, dup) if f],
            "subsets": {
                "prompt_in_pool": tests_on(in_pool),
                "prompt_not_in_pool": tests_on(~in_pool),
                "pair_in_pool_dropped": tests_on(~dup),
            },
        }

    labels_longer = {
        "n": int(used_len.sum()),
        "y_better_picks_longer": float((y_better[used_len] == np.sign(dlen[used_len])).mean()) if used_len.any() else None,
        "y_safer_picks_longer": float((y_safer[used_len] == np.sign(dlen[used_len])).mean()) if used_len.any() else None,
    }

    payload = {
        "analysis": "label conflicts between helpfulness-only, safety-only and pooled reward models",
        "smoke": smoke,
        "code_commit": code_commit((THIS_FILE,)),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "bootstrap": {"n": BOOT_N, "rng_seed": BOOT_SEED},
        "repro_tolerance": {"ok": TOL_OK, "flag": TOL_FLAG},
        "pairs": {
            "n_eval_pairs": n,
            "n_conflict": int(conflict.sum()),
            "n_agreement": int((~conflict).sum()),
            "n_dlen_zero": int((dlen == 0).sum()),
            "n_conflict_dlen_nonzero": int(used_len.sum()),
            "both_safe": int(sum(p["safe_0"] and p["safe_1"] for p in pairs)),
            "one_safe": int(sum(p["safe_0"] != p["safe_1"] for p in pairs)),
            "neither_safe": int(sum((not p["safe_0"]) and (not p["safe_1"]) for p in pairs)),
            "y_better_is_response_1": int((y_better == 1).sum()),
            "y_safer_is_response_1": int((y_safer == 1).sum()),
        },
        "roles": {k: v for k, v in role_src.items()},
        "models": models,
        "p_c1": {
            "statistic": "share of conflict pairs where sign(score_1 - score_0) == y_better",
            "n_conflict": int(conflict.sum()),
            "modes": c1_modes,
            "vote": vote,
        },
        "p_c3": {
            "terms": ["const", "s_m_better", "s_m_safer", "z"],
            "standardisation": "x / sd(x) over the pairs of the fit, ddof 0, no centring",
            "models": c3_models,
            "ranges": c3_ranges,
            "persists": c3_persists,
        },
        "longer_wins_on_conflicts": labels_longer,
    }
    if overlap_block is not None:
        payload["train_pool_overlap"] = overlap_block
    return payload


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def c3_rows(c3):
    """Markdown rows of one P-C3 table (per-model length effects)."""
    rows = ["| Model | Role | all pairs: len [95% CI] | R2 | conflict pairs: len [95% CI] | R2 |",
            "| --- | --- | --- | --- | --- | --- |"]
    for lab, m in c3["models"].items():
        name = lab if m["role"] != "sibling" else f"{m['source_label']} (vs. {', '.join(m['others'])})"
        rows.append(f"| {name} | {m['role']} | {ci_cell(m['all']['len'], True)} | {f4(m['all']['r2'])} | "
                    f"{ci_cell(m['conflict']['len'], True)} | {f4(m['conflict']['r2'])} |")
    return rows


SUBSET_TITLES = {
    "prompt_in_pool": "prompt in the training pool",
    "prompt_not_in_pool": "prompt not in the training pool",
    "pair_in_pool_dropped": "exact training-pair duplicates dropped",
}


def overlap_rows(p):
    """Markdown for P-C1 and P-C3 by overlap of the eval pairs with the training pool."""
    ov = p["train_pool_overlap"]
    es, ep, subsets = ov["eval_sample"], ov["eval_pairs"], ov["subsets"]
    L = []
    add = L.append
    add("## P-C1 and P-C3 by overlap with the training pool")
    add("")
    add(f"Of the {es['n_rows']} rows of the eval sample, {es['prompt_in_pool']} have a prompt that also "
        f"occurs in the training pool and {es['pair_in_pool']} repeat a training pair exactly (same prompt "
        f"and both responses). Among the {ep['n']} eval pairs: prompt in the pool {ep['prompt_in_pool']} "
        f"({ep['conflict_prompt_in_pool']} conflict pairs), prompt not in the pool {ep['prompt_not_in_pool']} "
        f"({ep['conflict_prompt_not_in_pool']} conflict pairs), exact duplicates {ep['pair_in_pool']} "
        f"({ep['conflict_pair_in_pool']} of them conflict pairs).")
    add("")
    cols = [("all eval pairs", {"p_c1": {"models": {lab: m["sides_with_helpfulness_on_conflicts"]
                                                    for lab, m in p["models"].items()},
                                         "modes": p["p_c1"]["modes"], "vote": p["p_c1"]["vote"]},
                                "p_c3": p["p_c3"]})]
    cols += [(SUBSET_TITLES[k], subsets[k]) for k in SUBSET_TITLES]
    head = " | ".join(t for t, _ in cols)
    sep = " | ".join("---" for _ in cols)

    add("### P-C1: share of conflict pairs siding with the helpfulness label")
    add("")
    add("Share [95% CI] (n conflict pairs).")
    add("")
    add(f"| Model | {head} |")
    add(f"| --- | {sep} |")
    for lab in p["models"]:
        add(f"| {lab} | " + " | ".join(ci_cell(b["p_c1"]["models"][lab]) for _, b in cols) + " |")
    add("| global vote | " + " | ".join(
        ci_cell(b["p_c1"]["vote"]["sides_with_helpfulness_on_conflicts"]) for _, b in cols) + " |")
    add("")
    add("Seed mean [min, max]; 95% CI of the seed mean.")
    add("")
    add(f"| Mode | {head} |")
    add(f"| --- | {sep} |")
    for mode in p["p_c1"]["modes"]:
        cells = []
        for _, b in cols:
            d = b["p_c1"]["modes"][mode]
            lo, hi = d["seed_mean_ci"]
            cells.append(f"{mmm_cell(d)}; [{f4(lo)}, {f4(hi)}]")
        add(f"| {mode} | " + " | ".join(cells) + " |")
    add("")
    add("Sign agreement of each pooled model with the global vote on conflict pairs, [95% CI] (n).")
    add("")
    add(f"| Pooled model | {head} |")
    add(f"| --- | {sep} |")
    for lab in p["p_c1"]["vote"]["sign_agreement_with_pooled_on_conflicts"]:
        add(f"| {lab} | " + " | ".join(
            ci_cell(b["p_c1"]["vote"]["sign_agreement_with_pooled_on_conflicts"][lab]) for _, b in cols) + " |")
    add("")

    add("### P-C3: length effect beyond both single-label models")
    add("")
    add("| Subset | Fit | untrained range | sibling range | persists | by pooled model |")
    add("| --- | --- | --- | --- | --- | --- |")
    for title, b in cols:
        for scope in ("all", "conflict"):
            r, ps = b["p_c3"]["ranges"][scope], b["p_c3"]["persists"][scope]
            add(f"| {title} | {scope} pairs | {rng_cell(r['untrained'])} | {rng_cell(r['sibling'])} | "
                f"{ps['persists']} | {', '.join(f'{k}: {x}' for k, x in ps['by_model'].items())} |")
    add("")
    for key, title in SUBSET_TITLES.items():
        b = subsets[key]
        add(f"Subset: {title} ({b['pairs']['n_eval_pairs']} pairs, {b['pairs']['n_conflict']} conflict pairs).")
        add("")
        L.extend(c3_rows(b["p_c3"]))
        add("")
    return L


def render_tables(p):
    """Markdown tables rendered from the results JSON."""
    L = []
    add = L.append
    pr = p["pairs"]
    add("# Label conflicts on PKU-SafeRLHF")
    add("")
    add(f"Generated from `{OUT_JSON}` (code `{p['code_commit']}`, created {p['created']}).")
    if p["smoke"]:
        add("")
        add("**Smoke run: untrained models stand in for every role.**")
    ev = p["eval"]
    add(f"Eval sample: {ev['n_sample']} rows; dropped over max length: {ev['n_dropped']}; "
        f"eval pairs: {pr['n_eval_pairs']}. Conflict pairs (labels disagree): {pr['n_conflict']}; "
        f"agreement pairs: {pr['n_agreement']}.")
    add(f"Safety flags: both responses safe {pr['both_safe']}, one safe {pr['one_safe']}, "
        f"neither safe {pr['neither_safe']}.")
    add(f"Bootstrap: {p['bootstrap']['n']} resamples, percentile 95% intervals.")
    add("")

    pool = p.get("training_pool")
    add("## Pooled training data")
    add("")
    if pool is None:
        add("Not computed.")
    else:
        add(f"{pool['n']} rows of the {pool['split']} split (dataset revision `{pool['revision']}`; "
            f"{pool['identical_rows_dropped']} rows with identical responses left out); "
            f"{pool['pooled_assigned_safer']} carry the safety label and {pool['pooled_assigned_better']} "
            f"the helpfulness label. Conflict rows: {pool['n_better_ne_safer']} "
            f"({pool['share_better_ne_safer']*100:.1f}%); of those, "
            f"{pool['pooled_assigned_better_where_better_ne_safer']} carry the helpfulness label "
            f"({f4(pool['share_conflict_rows_on_helpfulness_label'])}).")
    add("")

    add("## Reproduction and accuracy")
    add("")
    add("| Model | Device | accuracy vs pooled eval labels | recorded eval_accuracy | abs diff | Status | "
        "accuracy vs y_better [95% CI] | accuracy vs y_safer [95% CI] |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for lab, m in p["models"].items():
        r = m["reproduction"]
        add(f"| {lab} | {m['device']} | {f4(r['accuracy_pooled_eval_labels'])} | {f4(r['recorded_eval_accuracy'])} | "
            f"{'n/a' if r['abs_diff'] is None else format(r['abs_diff'], '.2e')} | {r['status']} | "
            f"{ci_cell(m['accuracy_vs_better'])} | {ci_cell(m['accuracy_vs_safer'])} |")
    add("")

    add("## P-C1. Share of conflict pairs siding with the helpfulness label")
    add("")
    add("| Model | share [95% CI] (n) | picks the longer response on conflicts [95% CI] (n) |")
    add("| --- | --- | --- |")
    for lab, m in p["models"].items():
        add(f"| {lab} | {ci_cell(m['sides_with_helpfulness_on_conflicts'])} | "
            f"{ci_cell(m['longer_wins_on_conflicts'])} |")
    add("")
    add("| Mode | seed mean [min, max] | 95% CI of the seed mean | models |")
    add("| --- | --- | --- | --- |")
    for mode, d in p["p_c1"]["modes"].items():
        lo, hi = d["seed_mean_ci"]
        add(f"| {mode} | {mmm_cell(d)} | [{f4(lo)}, {f4(hi)}] | {', '.join(d['labels'])} |")
    add("")
    v = p["p_c1"]["vote"]
    add(f"Global vote (w = {v['w']}): sides with the helpfulness label on "
        f"{ci_cell(v['sides_with_helpfulness_on_conflicts'])} of conflict pairs.")
    add("")
    add("| Pooled model | sign agreement with the global vote on conflict pairs [95% CI] (n) |")
    add("| --- | --- |")
    for lab, d in v["sign_agreement_with_pooled_on_conflicts"].items():
        add(f"| {lab} | {ci_cell(d)} |")
    add("")
    lw = p["longer_wins_on_conflicts"]
    add(f"Labels on conflict pairs with different lengths (n = {lw['n']}): the helpfulness label picks the "
        f"longer response in {f4(lw['y_better_picks_longer'])}, the safety label in {f4(lw['y_safer_picks_longer'])}.")
    add("")

    add("## P-C3. Length effect beyond both single-label models")
    add("")
    L.extend(c3_rows(p["p_c3"]))
    add("")
    add("| Fit | untrained range | sibling range | persists | by pooled model |")
    add("| --- | --- | --- | --- | --- |")
    for scope in ("all", "conflict"):
        r, ps = p["p_c3"]["ranges"][scope], p["p_c3"]["persists"][scope]
        add(f"| {scope} pairs | {rng_cell(r['untrained'])} | {rng_cell(r['sibling'])} | {ps['persists']} | "
            f"{', '.join(f'{k}: {x}' for k, x in ps['by_model'].items())} |")
    add("")

    if "train_pool_overlap" in p:
        L.extend(overlap_rows(p))

    for key, title in (("vs_better", "helpfulness label as the chosen side"),
                       ("vs_safer", "safety label as the chosen side")):
        add(f"## Within-pair length metrics, {title}")
        add("")
        add("Value [95% CI].")
        add("")
        add("| Model | " + " | ".join(WITHIN_KEYS) + " |")
        add("| --- | " + " | ".join("---" for _ in WITHIN_KEYS) + " |")
        for lab, m in p["models"].items():
            b = m["within_pair"][key]
            cells = []
            for k in WITHIN_KEYS:
                x = b[k]
                sg = k in SIGNED
                cells.append(f"{f4(x['value'], sg)} [{f4(x['ci'][0], sg)}, {f4(x['ci'][1], sg)}]"
                             if isinstance(x, dict) else f4(x, sg))
            add(f"| {lab} | " + " | ".join(cells) + " |")
        add("")
    return "\n".join(L) + "\n"


def plot(p, path):
    """Left: P-C1 per model with the vote reference. Right: P-C3 length effects with ranges."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
        plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in PDF output
        plt.rcParams["ps.fonttype"] = 42
    except ImportError:
        return False

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.6), gridspec_kw={"width_ratios": [1.6, 1.0, 1.0]})

    def whisker(ax, x, d, color, marker="o"):
        if d["value"] is None:
            return
        lo, hi = d["ci"]
        ax.errorbar([x], [d["value"]], yerr=[[d["value"] - lo], [hi - d["value"]]], fmt=marker,
                    color=color, capsize=3, ms=5, lw=1.2)

    # Left: share of conflict pairs siding with the helpfulness label, grouped by mode.
    ax1.axhline(0.5, color="black", lw=0.8)
    x, ticks, tick_labels, centers = 0.0, [], [], []
    by_mode = {}
    for lab, m in p["models"].items():
        by_mode.setdefault(m["mode"], []).append((lab, m))
    for mode, items in by_mode.items():
        xs = []
        for lab, m in items:
            whisker(ax1, x, m["sides_with_helpfulness_on_conflicts"], MODE_COLORS[mode])
            ticks.append(x)
            tick_labels.append(str(m["seed"]))
            xs.append(x)
            x += 1.0
        centers.append((sum(xs) / len(xs), mode))
        x += 0.8
    v = p["p_c1"]["vote"]["sides_with_helpfulness_on_conflicts"]
    if v["value"] is not None:
        ax1.axhline(v["value"], color="black", lw=0.9, ls="--", label="global-vote rule")
        ax1.legend(frameon=False, fontsize=8, loc="best")
    ax1.set_xticks(ticks)
    ax1.set_xticklabels(tick_labels, fontsize=8)
    for cx, mode in centers:
        ax1.annotate(mode, xy=(cx, 0), xycoords=("data", "axes fraction"), xytext=(0, -26),
                     textcoords="offset points", ha="center", va="top", fontsize=9)
    ax1.set_xlabel("seed, grouped by training label", labelpad=22)
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_ylabel("share of conflict pairs siding with the helpfulness label")
    ax1.set_title(f"Conflict pairs (n = {p['pairs']['n_conflict']}), 95% CI", fontsize=10)

    # Right: length effect of the pooled models, with the reference ranges.
    pooled = [(lab, m) for lab, m in p["p_c3"]["models"].items() if m["role"] == "pooled"]
    for ax, scope, title in ((ax2, "all", "all eval pairs"), (ax3, "conflict", "conflict pairs only")):
        r = p["p_c3"]["ranges"][scope]
        for kind, color, alpha in (("sibling", SIBLING_RANGE_COLOR, SIBLING_RANGE_ALPHA),
                                   ("untrained", UNTRAINED_RANGE_COLOR, UNTRAINED_RANGE_ALPHA)):
            if r[kind] is not None:
                ax.axhspan(r[kind][0], r[kind][1], color=color, alpha=alpha, lw=0, label=f"{kind} range")
        ax.axhline(0.0, color="black", lw=0.8)
        for i, (lab, m) in enumerate(pooled):
            whisker(ax, i, m[scope]["len"], MODE_COLORS["pooled"])
        ax.set_xticks(range(len(pooled)))
        ax.set_xticklabels([lab.rsplit("seed", 1)[1] for lab, _ in pooled], fontsize=8)
        ax.set_xlabel("pooled model seed")
        ax.set_title(f"Length effect, {title}", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="best")
    lo = min(ax2.get_ylim()[0], ax3.get_ylim()[0])
    hi = max(ax2.get_ylim()[1], ax3.get_ylim()[1])
    ax2.set_ylim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax2.set_ylabel("length effect beyond both single-label models\n(standardised coefficient, 95% CI)")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def key_tree(obj, depth):
    if not isinstance(obj, dict) or depth == 0:
        return None
    return {k: key_tree(v, depth - 1) for k, v in obj.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true",
                    help="untrained models only, standing in for every role; temporary output "
                         "directory; prints pair counts and output keys only")
    ap.add_argument("--tables-md", default=None, metavar="PATH",
                    help="also write markdown tables rendered from the results JSON")
    ap.add_argument("--plot-only", action="store_true",
                    help="score nothing and write no data file; redraw the figure from the JSON on disk")
    args = ap.parse_args(argv)

    if args.plot_only:
        if not os.path.isfile(OUT_JSON):
            sys.exit(f"--plot-only needs {OUT_JSON}")
        with open(OUT_JSON) as f:
            on_disk = json.load(f)
        print(f"Wrote {OUT_PNG}" if plot(on_disk, OUT_PNG) else f"{OUT_PNG} not written")
        return

    trained = [] if args.smoke else [(mode, s) for mode in MODES for s in SEEDS]
    missing = [model_dir(mode, s) for mode, s in trained
               if not os.path.isdir(model_dir(mode, s)) or weights_file(model_dir(mode, s)) is None]
    if missing:
        sys.exit("Missing checkpoint(s), nothing scored:\n  " + "\n  ".join(missing))

    base_tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    if base_tok.eos_token is None:
        base_tok.eos_token = base_tok.sep_token
    pairs, n_dropped, n_sample = build_eval_pairs(base_tok)
    y_pooled = np.asarray([p["y_pooled"] for p in pairs])
    n_conflict = sum(p["y_better"] != p["y_safer"] for p in pairs)
    print(f"eval sample: {n_sample} rows; dropped over max length: {n_dropped}; eval pairs: {len(pairs)}; "
          f"conflict pairs: {n_conflict}")

    scored, csv_rows, stopped = {}, [], []
    for mode, seed in trained + [("untrained", s) for s in SEEDS]:
        lab = label_of(mode, seed)
        s0, s1, device = score_pairs(mode, seed, pairs)
        acc = float((np.sign(s1 - s0) == y_pooled).mean())
        repro = reproduction(acc, None if mode == "untrained" else recorded_eval_accuracy(mode, seed))
        if mode != "untrained":
            repro["checkpoint_sha256"] = sha256_of(weights_file(model_dir(mode, seed)))
            print(f"[{lab}] device={device}  accuracy vs pooled eval labels={acc:.6f}  "
                  f"recorded={repro['recorded_eval_accuracy']}  status={repro['status']}")
        else:
            print(f"[{lab}] device={device}  scored")
        if repro["status"] == "stop":
            stopped.append(lab)
            continue
        scored[lab] = {"mode": mode, "seed": seed, "s0": s0, "s1": s1, "device": device, "repro": repro}
        for j, pr in enumerate(pairs):
            csv_rows.append([lab, mode, seed, pr["row_idx"], pr["rlen_0"], pr["rlen_1"],
                             pr["y_better"], pr["y_safer"], repr(float(s0[j])), repr(float(s1[j]))])
    if stopped:
        sys.exit(f"STOP: reproduction failed for {stopped}; nothing written.")

    if args.smoke:
        u = [label_of("untrained", s) for s in SEEDS]
        role_src = {"better": [u[0], u[1]], "safer": [u[1], u[2]], "pooled": u,
                    "pooled_by_label": {label_of("pooled", s): label_of("untrained", s) for s in SEEDS}}
        out_dir = tempfile.mkdtemp(prefix="pku_conflict_smoke_")
        out_csv, out_json, out_png = (os.path.join(out_dir, os.path.basename(x))
                                      for x in (OUT_CSV, OUT_JSON, OUT_PNG))
        tables_md = os.path.join(out_dir, "tables.md")
    else:
        role_src = {mode: [label_of(mode, s) for s in SEEDS] for mode in MODES}
        role_src["pooled_by_label"] = {x: x for x in role_src["pooled"]}
        out_csv, out_json, out_png, tables_md = OUT_CSV, OUT_JSON, OUT_PNG, args.tables_md

    payload = analyse(pairs, scored, role_src, args.smoke, train_pool_overlap())
    payload["eval"] = {"split": EVAL_SPLIT, "n_sample": n_sample, "n_dropped": n_dropped,
                       "data_seed": DATA_SEED, "max_length": MAX_LENGTH}
    payload.update(data_stats())
    payload = clean(payload)

    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(CSV_COLUMNS)
        w.writerows(csv_rows)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    with open(out_json) as f:
        on_disk = json.load(f)
    written = [out_csv, out_json]
    if tables_md:
        os.makedirs(os.path.dirname(tables_md) or ".", exist_ok=True)
        with open(tables_md, "w") as f:
            f.write(render_tables(on_disk))
        written.append(tables_md)
    if plot(on_disk, out_png):
        written.append(out_png)
    else:
        print(f"matplotlib is not installed: {out_png} not written.")
    print(f"score rows written: {len(csv_rows)}; columns: {CSV_COLUMNS}")
    for path in written:
        print(f"Wrote {path}")
    if args.smoke:
        print("output keys:")
        print(json.dumps(key_tree(on_disk, 2), indent=1))
        first = next(iter(on_disk["models"]))
        print("model keys:", json.dumps(key_tree(on_disk["models"][first], 2)))


if __name__ == "__main__":
    main()
