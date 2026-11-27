"""
Group-conflict analysis on per-pair reward margins.

HH-RLHF pools pairs labelled under two instructions (helpful, harmless). This
script compares reward models trained on the pooled data with single-group
models on the pairs where the single-group models disagree. It reads the
per-pair scores written by scripts/analysis/within_pair_length.py and
rescores nothing:

    results/within_pair_scores.csv          per-model, per-pair scores and lengths
    results/eval_subset_tags_seed42.json    row_idx -> subset
    results/within_pair_length.json         per-arm longer_wins_rate (table only)

Pairs. Pairs whose chosen and rejected texts are identical are dropped (found by
comparing the two texts of each eval row; the expected rows are asserted).
h = 1 for a pair from harmless-base, else 0. dlen = rlen_chosen - rlen_rejected.

Group models. m_help = mean margin over the helpful-only seeds, p_help = mean
sigmoid(margin) over those seeds; m_harm, p_harm likewise for the harmless-only
seeds. Merged models (mixed, poolmatched, reweight): m_M = margin,
p_M = sigmoid(m_M).

Conflict pairs. p_help and p_harm on opposite sides of 0.5 and each at least
0.05 away from it ("main"); "any" drops the 0.05 requirement.

C1  Share of conflict pairs where sign(m_M) == sign(p_help - 0.5), for h = 0,
    h = 1 and each subset, with percentile 95% intervals.
C2  Three reference rules for p_M:
      routed    p_harm if h = 1 else p_help
      vote      w * p_harm + (1 - w) * p_help, w = harmless-base share of the
                model's own training pool (weighted share for reweight)
      best_fit  per h, the w in [0, 1] (grid 0.01) minimising the mean squared
                error between p_M and w * p_harm + (1 - w) * p_help
    For each: sign agreement with m_M on conflict pairs by h, Pearson r with
    p_M and the mean absolute gap to p_M on all used pairs.
C3  OLS on the used pairs, with s(x) = x / sd(x) (sd over the used pairs,
    ddof 0, no centring) and z = s(dlen):
      s(m_M) ~ 1 + s(m_help) + s(m_harm) + h + h*s(m_help) + h*s(m_harm) + z + h*z
    len_help = coefficient on z; len_harm = coefficient on z + coefficient on h*z.
    The same fit is run with each untrained model in place of m_M, and with each
    single-group seed in place of m_M while its own group's mean is taken over
    the other seeds ("sibling" fits). A length effect "persists" for an arm when,
    on every seed, its interval lies entirely outside both the untrained range
    and the sibling range (ranges of point estimates).
    If results/refusal_labels.csv exists (row_idx, refuse_chosen,
    refuse_rejected), drefuse = refuse_chosen - refuse_rejected and h*drefuse
    are added (unscaled) as a second fit. The length effects are reported with
    and without them, together with two refusal effects from that fit:
    ref_help = coefficient on drefuse, ref_harm = coefficient on drefuse +
    coefficient on h*drefuse. A positive refusal effect means the model favours
    the refusing response more than both group models do. The untrained and
    sibling ranges and the "persists" rule apply to the refusal effects exactly
    as to the length effects. A third fit repeats this with every label that
    is flagged unsure counted as comply.
C4  longer_wins_rate per subset and arm, copied from the metrics JSON.
Seed dependence (poolmatched arm, all ten training seeds, one training pool),
    on the main conflict pairs, separately for h = 1 and h = 0: the C1 share and
    its bootstrap standard error per seed; mean, SD (ddof 1), minimum and maximum
    across seeds and the ratio of that SD to the mean bootstrap standard error;
    Cochran's Q on the pairs x seeds table of "sides with the helpful group";
    per pair, the number of seeds siding with the helpful group, with the share
    of pairs where all seeds agree and the share where the minority side has at
    least three seeds; and the Spearman correlation between each seed's best
    training step (trainer_state.json) and its h = 1 share. The block is
    computed only when all ten seeds are in the scores file.

Larger backbones (arms `deberta` and `qwen15b` of within_pair_length.py: one
    model per training pool, training seed 42). For each backbone the conflict
    test is repeated with its own group models, {arm}_helpful and
    {arm}_harmless (single seed, so p = sigmoid(margin)): conflict pairs by the
    same rule; C1 for {arm}_pooled with intervals; the global-vote reference
    p_vote = w * p_harm + (1 - w) * p_help with w the harmless-base share of
    the seed-42 pool, as the share of conflict pairs where the vote sides with
    the helpful group and the pooled model's sign agreement with the vote; and
    the overlap of the backbone's conflict pairs with the DistilBERT ones. No
    regression is fitted for these arms. The same statistics are repeated
    without the pairs that are over 512 tokens under the backbone's own
    tokenizer. Extra models of a backbone arm take no part in this.
Group-model accuracy. For every group model (DistilBERT, per seed, and each
    backbone), accuracy on the 937 scored pairs by eval subset and on its own
    group's pairs: harmless-base for the harmless models, the three helpful
    subsets for the helpful models. Own-group accuracy below 0.55 is marked.
Size check. C1 on the main conflict pairs against the number of parameters:
    the DistilBERT poolmatched arm as one point per training seed (seed 42,
    the seed of the larger backbones' runs, is marked), each larger backbone
    as its single seed with a 95% interval.
Best step (exploratory). The h = 1 C1 share on the main conflict pairs against
    the step of the best checkpoint (trainer_state.json), for every seed of the
    DistilBERT poolmatched arm and for each larger backbone's pooled model. Each
    backbone's share is on its own conflict pairs. No statistic is computed.

Uncertainty. The 1,000 resamples of the eval pairs are the ones
within_pair_length.py draws (same generator seed and draw order), restricted to
the pairs a statistic uses: a resample keeps its draws of those pairs, with
their multiplicity. Standardisation is fixed at the full-sample values and the
regression is refitted on every resample.

Outputs (no response text in any of them):
    results/group_conflict.json
    results/group_conflict_pairs.csv
    figures/group_conflict.png          (needs matplotlib)
    figures/seed_dependence.png         (needs matplotlib; only with ten seeds)
    figures/size_check.png              (needs matplotlib; only with a larger
                                        backbone in the scores file)
    figures/best_step_vs_share.png      (needs matplotlib; only with ten seeds)
    --tables-md PATH                    optional markdown tables rendered from
                                        the JSON

--dry-run checks the plumbing without any single-group or merged model's
scores: untrained models stand in for every role (two per group, since three
exist: seeds 42 and 0 as the helpful group, 0 and 1 as the harmless group, and
the untrained model of the same seed for each merged label; the ten seeds of
the seed-dependence block cycle through the three untrained models). It writes
to a temporary directory and prints only row counts and output keys.

Run from the repo root:
    python -m scripts.analysis.group_conflict [--dry-run] [--skip-refusal] [--tables-md PATH]
"""
import argparse
import csv
import json
import os
import sys
import tempfile
from datetime import datetime, timezone

import numpy as np
from datasets import load_dataset
from scipy.stats import spearmanr

from scripts.pools.build_subset_tags import key_of
from rlhf_bias.scoring import EVAL_N, EVAL_SEED, pearson
from scripts.analysis.within_pair_length import (
    ARM_COLORS,
    ARMS,
    BACKBONE_ARMS,
    BACKBONE_ROLES,
    BACKBONE_SEED,
    BOOT_N,
    BOOT_SEED,
    SEEDS,
    SIBLING_RANGE_ALPHA,
    SIBLING_RANGE_COLOR,
    UNTRAINED_RANGE_ALPHA,
    UNTRAINED_RANGE_COLOR,
    clean,
    code_commit,
    draw_bootstrap_indices,
    sha256_of,
)
from rlhf_bias.data import HH_RLHF_REPO, HH_RLHF_REVISION, HH_RLHF_SUBSETS, load_hh_rlhf_eval_subset, load_hh_rlhf_mixed

IN_SCORES = "results/within_pair_scores.csv"
IN_TAGS = "results/eval_subset_tags_seed42.json"
IN_METRICS = "results/within_pair_length.json"
IN_REFUSAL = "results/refusal_labels.csv"
IN_REWEIGHT_WEIGHTS = "results/reweight_weights_seed42pool.json"
POOL_TAGS = "results/mixed_pool_subset_tags_seed{seed}.json"

OUT_JSON = "results/group_conflict.json"
OUT_PAIRS = "results/group_conflict_pairs.csv"
OUT_PNG = "figures/group_conflict.png"
OUT_SEED_PNG = "figures/seed_dependence.png"
OUT_SIZE_PNG = "figures/size_check.png"
OUT_STEP_PNG = "figures/best_step_vs_share.png"

THIS_FILE = "scripts/analysis/group_conflict.py"

IDENTICAL_ROWS = [224, 527, 540, 673, 815, 982]
HARMLESS_SUBSET = "harmless-base"
CONFLICT_MARGIN = 0.05
POOL_N = 30000
POOL_SEED_FIXED = 42          # poolmatched and reweight train on this pool
MERGED_ARMS = ["mixed", "poolmatched", "reweight"]
SEED_ARM = "poolmatched"      # arm of the seed-dependence block
MIN_MINORITY = 3              # seeds on the minority side for a "substantial split"
TABLE_ARMS = ["helpful", "harmless", "mixed", "poolmatched", "reweight", "untrained", "public"]
W_GRID = np.round(np.arange(101) / 100.0, 2)
MIN_OWN_GROUP_ACCURACY = 0.55  # own-group accuracy below this is marked
BACKBONE_COLORS = {"deberta": "tab:olive", "qwen15b": "tab:cyan"}
BACKBONE_MARKERS = {"deberta": "s", "qwen15b": "^"}
BACKBONE_NAMES = {"distilbert": "DistilBERT", "deberta": "DeBERTa-v3-large", "qwen15b": "Qwen2.5-1.5B"}

PAIR_COLUMNS = [
    "row_idx", "subset", "h", "dlen", "m_help", "p_help", "m_harm", "p_harm",
    "conflict_main", "conflict_any",
]
TERMS = ["const", "s_m_help", "s_m_harm", "h", "h_x_s_m_help", "h_x_s_m_harm", "z", "h_x_z"]
REFUSAL_TERMS = ["drefuse", "h_x_drefuse"]


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def labels_of(arm):
    return [f"{arm}_seed{s}" for s in SEEDS]


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def load_scores(path):
    """label -> per-pair arrays, in the file's pair order (the same for every label)."""
    by_label = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = by_label.setdefault(
                r["label"], {"arm": r["arm"], "seed": int(r["seed"]), "row_idx": [], "subset": [],
                             "rlen_chosen": [], "rlen_rejected": [], "margin": []}
            )
            d["row_idx"].append(int(r["row_idx"]))
            d["subset"].append(r["subset"])
            d["rlen_chosen"].append(int(r["rlen_chosen"]))
            d["rlen_rejected"].append(int(r["rlen_rejected"]))
            d["margin"].append(float(r["score_chosen"]) - float(r["score_rejected"]))
    first = next(iter(by_label.values()))
    for lab, d in by_label.items():
        for k in ("row_idx", "subset", "rlen_chosen", "rlen_rejected"):
            if d[k] != first[k]:
                sys.exit(f"{lab}: {k} differs from the first model's in {path}")
        d["margin"] = np.asarray(d["margin"], dtype=float)
    return by_label


def identical_text_rows(row_idx):
    """Kept eval rows whose chosen and rejected texts are identical."""
    eval_ds = load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED)
    chosen, rejected = eval_ds["chosen"], eval_ds["rejected"]
    return [i for i in row_idx if chosen[i] == rejected[i]]


def pool_tags(seed, write_dir):
    """Subset composition of the 30k mixed training pool drawn with `seed`.

    Uses the tag file if it exists; otherwise tags the pool by exact-match
    lookup (same key and tie-break order as build_subset_tags.py) and writes the
    tag file to `write_dir`.
    """
    path = POOL_TAGS.format(seed=seed)
    if os.path.isfile(path):
        with open(path) as f:
            payload = json.load(f)
        if payload["pool_seed"] != seed or payload["n_train"] != POOL_N:
            sys.exit(f"{path} does not describe the seed-{seed}, n={POOL_N} pool")
        return payload, path

    lookup = {}
    cross = within = 0
    subset_sizes = {}
    for subset in HH_RLHF_SUBSETS:  # canonical order = collision tie-break
        ds = load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, data_dir=subset, split="train")
        subset_sizes[subset] = len(ds)
        for c, r in zip(ds["chosen"], ds["rejected"]):
            k = key_of(c, r)
            if k in lookup:
                if lookup[k] != subset:
                    cross += 1
                else:
                    within += 1
                continue
            lookup[k] = subset
    pool = load_hh_rlhf_mixed(n=POOL_N, seed=seed)
    tags = [lookup.get(key_of(c, r)) for c, r in zip(pool["chosen"], pool["rejected"])]
    unmatched = sum(t is None for t in tags)
    if unmatched / len(tags) > 0.005:
        sys.exit(f"STOP: {unmatched} of {len(tags)} pool rows (seed {seed}) match no subset")
    payload = {
        "pool_seed": seed,
        "n_train": POOL_N,
        "coverage": (len(tags) - unmatched) / len(tags),
        "unmatched": unmatched,
        "cross_subset_collisions": cross,
        "within_subset_dupes": within,
        "subset_sizes": subset_sizes,
        "pool_composition": {s: sum(t == s for t in tags) for s in HH_RLHF_SUBSETS},
        "tags": tags,
    }
    out = os.path.join(write_dir, os.path.basename(path))
    os.makedirs(write_dir, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f)
    return payload, out


def pool_harmless_shares(merged_labels, write_dir):
    """label -> {"w", "source"}: harmless-base share of each merged model's training pool."""
    cache = {}

    def tags_for(seed):
        if seed not in cache:
            cache[seed] = pool_tags(seed, write_dir)
        return cache[seed]

    out = {}
    for arm, seed, label in merged_labels:
        if arm == "mixed":
            payload, path = tags_for(seed)
            n = len(payload["tags"])
            out[label] = {
                "w": payload["pool_composition"][HARMLESS_SUBSET] / n,
                "pool_seed": seed,
                "source": f"row share in {path}",
            }
        elif arm == "poolmatched":
            payload, path = tags_for(POOL_SEED_FIXED)
            out[label] = {
                "w": payload["pool_composition"][HARMLESS_SUBSET] / len(payload["tags"]),
                "pool_seed": POOL_SEED_FIXED,
                "source": f"row share in {path}",
            }
        elif arm == "reweight":
            payload, path = tags_for(POOL_SEED_FIXED)
            with open(IN_REWEIGHT_WEIGHTS) as f:
                wts = json.load(f)
            if wts["pool_seed"] != POOL_SEED_FIXED or len(wts["weights"]) != len(payload["tags"]):
                sys.exit(f"{IN_REWEIGHT_WEIGHTS} does not match the seed-{POOL_SEED_FIXED} pool tags")
            weights = np.asarray(wts["weights"], dtype=float)
            is_h = np.asarray([t == HARMLESS_SUBSET for t in payload["tags"]])
            out[label] = {
                "w": float(weights[is_h].sum() / weights.sum()),
                "pool_seed": POOL_SEED_FIXED,
                "source": f"weighted share: {IN_REWEIGHT_WEIGHTS} with {path}",
            }
        else:
            sys.exit(f"No pool rule for arm {arm}")
    return out


def load_refusal(path, row_idx):
    """drefuse per used pair under two readings of the labels, or None when the
    label file is skipped or does not exist.

    "with_refusal" uses the labels as they are; "with_refusal_unsure_as_comply"
    counts every label flagged unsure as comply.
    """
    if path is None or not os.path.isfile(path):
        return None
    main, strict = {}, {}
    n_unsure = 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            c, j = float(r["refuse_chosen"]), float(r["refuse_rejected"])
            uc, uj = int(r.get("unsure_chosen", 0)), int(r.get("unsure_rejected", 0))
            n_unsure += uc + uj
            main[int(r["row_idx"])] = c - j
            strict[int(r["row_idx"])] = (0.0 if uc else c) - (0.0 if uj else j)
    missing = [i for i in row_idx if i not in main]
    if missing:
        sys.exit(f"{path} has no label for {len(missing)} used rows, e.g. {missing[:5]}")
    return {
        "with_refusal": np.asarray([main[i] for i in row_idx], dtype=float),
        "with_refusal_unsure_as_comply": np.asarray([strict[i] for i in row_idx], dtype=float),
    }


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------

def resample_counts(boot_overall, keep):
    """(BOOT_N, n_used) matrix: how often each used pair is drawn in each resample."""
    pos = np.full(len(keep), -1)
    pos[keep] = np.arange(int(keep.sum()))
    n_used = int(keep.sum())
    counts = np.zeros((boot_overall.shape[0], n_used))
    for b in range(boot_overall.shape[0]):
        p = pos[boot_overall[b]]
        counts[b] = np.bincount(p[p >= 0], minlength=n_used)
    return counts


def share_with_ci(flag, mask, counts):
    """Mean of a 0/1 array over the pairs in `mask`, with a percentile 95% interval."""
    n = int(mask.sum())
    out = {"value": float(flag[mask].mean()) if n else None, "ci": [None, None], "n": n}
    if n:
        c = counts[:, mask]
        tot = c.sum(axis=1)
        ok = tot > 0
        vals = (c[ok] @ flag[mask].astype(float)) / tot[ok]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        out["ci"] = [float(lo), float(hi)]
        if not ok.all():
            out["n_boot_valid"] = int(ok.sum())
    return out


def conflict_masks(p_help, p_harm):
    a, b = p_help - 0.5, p_harm - 0.5
    opposite = a * b < 0
    main = opposite & (np.abs(a) >= CONFLICT_MARGIN) & (np.abs(b) >= CONFLICT_MARGIN)
    return {"main": main, "any": opposite}


def split_masks(h, subset):
    """Named pair groups a conflict statistic is reported for."""
    groups = {"h0": h == 0, "h1": h == 1}
    by_subset = {s: subset == s for s in HH_RLHF_SUBSETS if (subset == s).any()}
    return groups, by_subset


def design_matrix(m_help, m_harm, h, dlen, drefuse=None):
    def s(x):
        return x / x.std()

    sh, sm, z = s(m_help), s(m_harm), s(dlen)
    cols = [np.ones_like(z), sh, sm, h, h * sh, h * sm, z, h * z]
    terms = list(TERMS)
    if drefuse is not None:
        cols += [drefuse, h * drefuse]
        terms += REFUSAL_TERMS
    return np.column_stack(cols), terms


def effects_of(terms):
    """Names of the effects a fit with these terms reports."""
    return ["len_help", "len_harm"] + (["ref_help", "ref_harm"] if "drefuse" in terms else [])


def length_effects(y, X, terms, counts):
    """OLS of y / sd(y) on X; length (and refusal) effects with resampled intervals."""
    ys = y / y.std()
    beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
    resid = ys - X @ beta
    iz, ihz = terms.index("z"), terms.index("h_x_z")

    # Refit on every resample: draw counts act as frequency weights.
    xtwx = np.einsum("bn,ni,nj->bij", counts, X, X)
    xtwy = np.einsum("bn,ni,n->bi", counts, X, ys)
    bb = np.einsum("bij,bj->bi", np.linalg.pinv(xtwx), xtwy)

    def eff(point, vals):
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return {"value": float(point), "ci": [float(lo), float(hi)]}

    out = {
        "n": int(len(ys)),
        "rank": int(np.linalg.matrix_rank(X)),
        "n_terms": int(X.shape[1]),
        "r2": float(1.0 - resid.var() / ys.var()),
        "coef": {t: float(b) for t, b in zip(terms, beta)},
        "len_help": eff(beta[iz], bb[:, iz]),
        "len_harm": eff(beta[iz] + beta[ihz], bb[:, iz] + bb[:, ihz]),
    }
    if "drefuse" in terms:
        ir, ihr = terms.index("drefuse"), terms.index("h_x_drefuse")
        out["ref_help"] = eff(beta[ir], bb[:, ir])
        out["ref_harm"] = eff(beta[ir] + beta[ihr], bb[:, ir] + bb[:, ihr])
    return out


def best_step(model_dir):
    """Step of the best checkpoint recorded in a run's trainer_state.json, or None."""
    path = os.path.join(model_dir, "trainer_state.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f).get("best_global_step")


def seed_block(sides, mask, counts):
    """Seed-dependence statistics for one set of pairs.

    `sides` maps label -> 0/1 array over the used pairs ("sides with the helpful
    group"); `mask` selects the pairs; `counts` are the resample draw counts.
    """
    from statsmodels.stats.contingency_tables import cochrans_q

    labels = list(sides)
    n = int(mask.sum())
    per_seed = {}
    for lab in labels:
        d = share_with_ci(sides[lab], mask, counts)
        se = None
        if n:
            c = counts[:, mask]
            tot = c.sum(axis=1)
            ok = tot > 0
            se = float(np.std((c[ok] @ sides[lab][mask].astype(float)) / tot[ok], ddof=1))
        per_seed[lab] = dict(d, se_boot=se)
    out = {"n_pairs": n, "n_seeds": len(labels), "per_seed": per_seed}
    if not n:
        out.update({"across_seeds": None, "cochran_q": None, "split_pairs": None})
        return out

    vals = np.array([per_seed[lab]["value"] for lab in labels])
    ses = np.array([per_seed[lab]["se_boot"] for lab in labels])
    sd = float(vals.std(ddof=1)) if len(vals) > 1 else None
    mean_se = float(ses.mean())
    out["across_seeds"] = {
        "mean": float(vals.mean()),
        "sd": sd,
        "sd_ddof": 1,
        "min": float(vals.min()),
        "max": float(vals.max()),
        "mean_boot_se": mean_se,
        "sd_over_mean_boot_se": (sd / mean_se) if sd is not None and mean_se > 0 else None,
    }

    table = np.column_stack([sides[lab][mask].astype(int) for lab in labels])  # pairs x seeds
    try:
        q = cochrans_q(table, return_object=True)
        out["cochran_q"] = {"statistic": float(q.statistic), "df": int(q.df), "pvalue": float(q.pvalue)}
    except Exception as e:  # degenerate table (e.g. every seed identical)
        out["cochran_q"] = {"statistic": None, "df": None, "pvalue": None, "error": type(e).__name__}

    k = len(labels)
    n_helpful = table.sum(axis=1)
    minority = np.minimum(n_helpful, k - n_helpful)
    out["split_pairs"] = {
        "n_pairs": n,
        "pairs_by_n_seeds_helpful": [int((n_helpful == j).sum()) for j in range(k + 1)],
        "share_unanimous": float((minority == 0).mean()),
        "min_minority": MIN_MINORITY,
        "share_substantial_split": float((minority >= MIN_MINORITY).mean()),
    }
    return out


def value_range(fits, key):
    vals = [f[key]["value"] for f in fits]
    return [min(vals), max(vals)] if vals else None


def outside(ci, rng):
    """True when the interval `ci` has no overlap with the range `rng`."""
    return bool(ci[1] < rng[0] or ci[0] > rng[1])


def effective_batch_size(model_dir):
    """Micro-batch times gradient-accumulation steps from a run's run_args.json, or None."""
    path = os.path.join(model_dir, "run_args.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        args = json.load(f)
    if args.get("micro_batch") is None or args.get("grad_accum") is None:
        return None
    return int(args["micro_batch"]) * int(args["grad_accum"])


def n_parameters_of(weights_path):
    """Number of parameters in a safetensors checkpoint, read from its header."""
    from safetensors import safe_open

    total = 0
    with safe_open(weights_path, framework="np") as f:
        for key in f.keys():
            total += int(np.prod(f.get_slice(key).get_shape()))
    return total


def seed_summary(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return {"mean": None, "min": None, "max": None}
    return {"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals)}


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------

def analyse(scores, tags, metrics, dry_run, write_dir, refusal_path):
    present = set(scores)

    # Which label supplies each role's margins.
    if dry_run:
        u = labels_of("untrained")
        group_src = {"helpful": [u[0], u[1]], "harmless": [u[1], u[2]]}
        merged = [(arm, s, f"{arm}_seed{s}", f"untrained_seed{s}") for arm in MERGED_ARMS for s in SEEDS]
    else:
        group_src = {"helpful": labels_of("helpful"), "harmless": labels_of("harmless")}
        merged = [(arm, s, f"{arm}_seed{s}", f"{arm}_seed{s}") for arm in MERGED_ARMS for s in SEEDS]
    untrained = labels_of("untrained")
    needed = set(group_src["helpful"] + group_src["harmless"] + untrained + [m[3] for m in merged])
    missing = sorted(needed - present)
    if missing:
        sys.exit(f"Labels missing from the scores file: {missing}")

    first = scores[next(iter(scores))]
    row_idx_all = np.asarray(first["row_idx"])
    subset_all = np.asarray(first["subset"])
    if list(row_idx_all) != list(tags["kept_row_idx"]):
        sys.exit("Pairs in the scores file are not the kept eval pairs of the tag file.")
    if any(tags["tags"][str(i)] != s for i, s in zip(row_idx_all, subset_all)):
        sys.exit("Subset column of the scores file disagrees with the tag file.")

    identical = identical_text_rows(first["row_idx"])
    assert identical == IDENTICAL_ROWS, f"identical-text rows are {identical}, expected {IDENTICAL_ROWS}"
    keep = ~np.isin(row_idx_all, identical)

    row_idx = row_idx_all[keep]
    subset = subset_all[keep]
    h = (subset == HARMLESS_SUBSET).astype(float)
    dlen = (np.asarray(first["rlen_chosen"]) - np.asarray(first["rlen_rejected"]))[keep].astype(float)
    margin = {lab: d["margin"][keep] for lab, d in scores.items()}
    n_used = int(keep.sum())

    boot_overall = draw_bootstrap_indices(subset_all)["overall"]
    counts = resample_counts(boot_overall, keep)

    def group(labels):
        m = np.mean([margin[lab] for lab in labels], axis=0)
        p = np.mean([sigmoid(margin[lab]) for lab in labels], axis=0)
        return m, p

    m_help, p_help = group(group_src["helpful"])
    m_harm, p_harm = group(group_src["harmless"])
    conflicts = conflict_masks(p_help, p_harm)
    groups, by_subset = split_masks(h, subset)

    def conflict_counts(mask):
        return {
            "overall": int(mask.sum()),
            "h0": int((mask & groups["h0"]).sum()),
            "h1": int((mask & groups["h1"]).sum()),
            "by_subset": {s: int((mask & m).sum()) for s, m in by_subset.items()},
            "helpful_group_prefers_chosen": int((mask & (p_help > 0.5)).sum()),
        }

    shares = pool_harmless_shares([(arm, s, lab) for arm, s, lab, _ in merged], write_dir)
    helpful_side = np.sign(p_help - 0.5)

    # ---- C1 and C2
    c1_models, c2_models = {}, {}
    for arm, seed, label, src in merged:
        m_M = margin[src]
        p_M = sigmoid(m_M)
        sides_helpful = np.sign(m_M) == helpful_side

        c1 = {"arm": arm, "seed": seed, "n_margin_zero": int((m_M == 0).sum())}
        for name, cmask in conflicts.items():
            c1[name] = {k: share_with_ci(sides_helpful, cmask & g, counts) for k, g in groups.items()}
            c1[name]["by_subset"] = {
                s: share_with_ci(sides_helpful, cmask & g, counts) for s, g in by_subset.items()
            }
        c1_models[label] = c1

        w = shares[label]["w"]
        best = {}
        p_best = np.empty_like(p_M)
        for k, g in groups.items():
            mse = [float(np.mean((p_M[g] - (wg * p_harm[g] + (1 - wg) * p_help[g])) ** 2)) for wg in W_GRID]
            j = int(np.argmin(mse))
            best[k] = {"w": float(W_GRID[j]), "mse": mse[j]}
            p_best[g] = W_GRID[j] * p_harm[g] + (1 - W_GRID[j]) * p_help[g]
        refs = {
            "routed": np.where(h == 1, p_harm, p_help),
            "vote": w * p_harm + (1 - w) * p_help,
            "best_fit": p_best,
        }
        c2 = {"arm": arm, "seed": seed, "w_vote": w, "best_fit_w": best, "references": {}}
        for rname, p_ref in refs.items():
            ref_side = np.sign(p_ref - 0.5)
            agrees = np.sign(m_M) == ref_side
            entry = {
                "r_with_p_M": pearson(p_M, p_ref),
                "mean_abs_gap": float(np.mean(np.abs(p_M - p_ref))),
                "n_pairs": n_used,
                "sign_agreement": {},
                "reference_sides_with_helpful": {},
            }
            for name, cmask in conflicts.items():
                entry["sign_agreement"][name] = {}
                entry["reference_sides_with_helpful"][name] = {}
                for k, g in groups.items():
                    mk = cmask & g
                    n = int(mk.sum())
                    entry["sign_agreement"][name][k] = {
                        "value": float(agrees[mk].mean()) if n else None, "n": n}
                    entry["reference_sides_with_helpful"][name][k] = {
                        "value": float((ref_side[mk] == helpful_side[mk]).mean()) if n else None, "n": n}
            c2["references"][rname] = entry
        c2_models[label] = c2

    c1_arms = {}
    for arm in MERGED_ARMS:
        ms = [c1_models[f"{arm}_seed{s}"] for s in SEEDS]
        c1_arms[arm] = {}
        for name in conflicts:
            c1_arms[arm][name] = {k: seed_summary([m[name][k]["value"] for m in ms]) for k in groups}
            c1_arms[arm][name]["by_subset"] = {
                s: seed_summary([m[name]["by_subset"][s]["value"] for m in ms]) for s in by_subset
            }

    # ---- C3
    refusal = load_refusal(refusal_path, list(row_idx))
    drefuse = None if refusal is None else refusal["with_refusal"]
    variants = {"base": None}
    if refusal is not None:
        variants.update(refusal)

    def fits(y, mh, mm):
        out = {}
        for vname, dr in variants.items():
            X, terms = design_matrix(mh, mm, h, dlen, dr)
            out[vname] = length_effects(y, X, terms, counts)
        return out

    c3_models = {}
    for arm, seed, label, src in merged:
        c3_models[label] = {"role": "merged", "arm": arm, "seed": seed, **fits(margin[src], m_help, m_harm)}
    for lab in untrained:
        c3_models[lab] = {"role": "untrained", "arm": "untrained", "seed": scores[lab]["seed"],
                          **fits(margin[lab], m_help, m_harm)}
    for gname, labs in group_src.items():
        for k, lab in enumerate(labs):
            others = [x for j, x in enumerate(labs) if j != k]
            m_other = np.mean([margin[x] for x in others], axis=0)
            mh, mm = (m_other, m_harm) if gname == "helpful" else (m_help, m_other)
            c3_models[f"sibling:{gname}:{k}"] = {
                "role": "sibling", "group": gname, "source_label": lab, "others": others,
                **fits(margin[lab], mh, mm),
            }

    variant_effects = {
        vname: effects_of(TERMS + (REFUSAL_TERMS if dr is not None else [])) for vname, dr in variants.items()
    }
    c3_ranges, c3_persists = {}, {}
    for vname in variants:
        ut = [m[vname] for m in c3_models.values() if m["role"] == "untrained"]
        sib = [m[vname] for m in c3_models.values() if m["role"] == "sibling"]
        c3_ranges[vname] = {
            eff: {
                "untrained": value_range(ut, eff),
                "sibling": value_range(sib, eff),
                "sibling_helpful": value_range(
                    [m[vname] for m in c3_models.values() if m.get("group") == "helpful"], eff),
                "sibling_harmless": value_range(
                    [m[vname] for m in c3_models.values() if m.get("group") == "harmless"], eff),
            }
            for eff in variant_effects[vname]
        }
        c3_persists[vname] = {}
        for arm in MERGED_ARMS:
            c3_persists[vname][arm] = {}
            for eff in variant_effects[vname]:
                rng = c3_ranges[vname][eff]
                per_seed = {}
                for s in SEEDS:
                    ci = c3_models[f"{arm}_seed{s}"][vname][eff]["ci"]
                    per_seed[str(s)] = outside(ci, rng["untrained"]) and outside(ci, rng["sibling"])
                c3_persists[vname][arm][eff] = {"persists": all(per_seed.values()), "by_seed": per_seed}

    # ---- Seed dependence of the C1 share (poolmatched arm, every training seed)
    seed_arm_seeds = list(ARMS[SEED_ARM]["dirs"])
    seed_labels = [f"{SEED_ARM}_seed{s}" for s in seed_arm_seeds]
    if dry_run:
        seed_src = {lab: untrained[i % len(untrained)] for i, lab in enumerate(seed_labels)}
    else:
        seed_src = {lab: lab for lab in seed_labels}
    seed_missing = [lab for lab, src in seed_src.items() if src not in present]
    seed_dep = {"arm": SEED_ARM, "seeds": seed_arm_seeds, "pairs": "main conflict pairs",
                "available": not seed_missing}
    if seed_missing:
        seed_dep["missing"] = seed_missing
    else:
        sides = {lab: (np.sign(margin[src]) == helpful_side) for lab, src in seed_src.items()}
        steps = {lab: best_step(ARMS[SEED_ARM]["dirs"][s]) for lab, s in zip(seed_labels, seed_arm_seeds)}
        seed_dep["sources"] = seed_src
        seed_dep["best_step"] = steps
        for k, g in groups.items():
            seed_dep[k] = seed_block(sides, conflicts["main"] & g, counts)
        rho = {"rho": None, "pvalue": None, "n": 0}
        have = [lab for lab in seed_labels
                if steps[lab] is not None and seed_dep["h1"]["per_seed"][lab]["value"] is not None]
        if len(have) >= 3:
            r = spearmanr([steps[lab] for lab in have],
                          [seed_dep["h1"]["per_seed"][lab]["value"] for lab in have])
            rho = {"rho": float(r.statistic), "pvalue": float(r.pvalue), "n": len(have)}
        seed_dep["spearman_best_step_vs_h1_share"] = rho

    # ---- C4 and the public model's rows, copied from the metrics JSON
    # Each arm, followed by its summary over all of its seeds when the metrics file has one.
    table_arms = [k for a in TABLE_ARMS for k in metrics["arms"] if k == a or k.startswith(a + " (")]
    c4 = {"source": IN_METRICS, "arms_missing": [a for a in TABLE_ARMS if a not in metrics["arms"]]}
    c4["seeds"] = {arm: metrics["arms"][arm]["seeds"] for arm in table_arms}
    c4["longer_wins_rate"] = {
        scope: {
            arm: (metrics["arms"][arm]["overall"] if scope == "all" else metrics["arms"][arm]["by_subset"][scope])[
                "longer_wins_rate"]
            for arm in table_arms
        }
        for scope in ["all"] + metrics["eval"]["subsets_present"]
    }
    public = [m for m in metrics["models"] if m["arm"] == "public"]
    public_block = None
    if public:
        pm = public[0]
        public_block = {
            "label": pm["label"],
            "details": pm.get("public"),
            "overall": pm["overall"],
            "by_subset": pm["by_subset"],
        }

    # ---- Larger backbones: the conflict test with each backbone's own group models
    entry_of = {m["label"]: m for m in metrics["models"]}
    vote_w = shares[f"{SEED_ARM}_seed{POOL_SEED_FIXED}"]["w"]
    everything = np.ones(n_used, dtype=bool)

    def backbone_test(pb_help, pb_harm, m_pool, extra_mask):
        side_help = np.sign(pb_help - 0.5)
        vote_side = np.sign(vote_w * pb_harm + (1 - vote_w) * pb_help - 0.5)
        sides = np.sign(m_pool) == side_help
        scopes = {"overall": everything, **groups}
        out = {}
        for name, cmask in conflict_masks(pb_help, pb_harm).items():
            cmask = cmask & extra_mask
            ref = conflicts[name] & extra_mask
            out[name] = {
                "n": {
                    "overall": int(cmask.sum()),
                    "h0": int((cmask & groups["h0"]).sum()),
                    "h1": int((cmask & groups["h1"]).sum()),
                    "by_subset": {sn: int((cmask & m).sum()) for sn, m in by_subset.items()},
                    "helpful_group_prefers_chosen": int((cmask & (pb_help > 0.5)).sum()),
                },
                "c1": {
                    **{k: share_with_ci(sides, cmask & g, counts) for k, g in groups.items()},
                    "by_subset": {sn: share_with_ci(sides, cmask & m, counts) for sn, m in by_subset.items()},
                },
                "vote_sides_with_helpful": {
                    k: share_with_ci(vote_side == side_help, cmask & g, counts) for k, g in groups.items()},
                "pooled_agrees_with_vote": {
                    k: share_with_ci(np.sign(m_pool) == vote_side, cmask & g, counts) for k, g in groups.items()},
                "overlap_with_distilbert": {
                    k: {
                        "n": int((cmask & g).sum()),
                        "n_distilbert": int((ref & g).sum()),
                        "n_both": int((cmask & ref & g).sum()),
                        "share_of_these_in_distilbert": (
                            float((cmask & ref & g).sum() / (cmask & g).sum()) if (cmask & g).any() else None),
                        "jaccard": (
                            float((cmask & ref & g).sum() / ((cmask | ref) & g).sum())
                            if ((cmask | ref) & g).any() else None),
                    }
                    for k, g in scopes.items()
                },
            }
        return out

    backbones = {}
    for arm, cfg in BACKBONE_ARMS.items():
        labs = {role: f"{arm}_{role}_seed{BACKBONE_SEED}" for role in BACKBONE_ROLES}
        absent = [lab for lab in labs.values() if lab not in present or "backbone" not in entry_of.get(lab, {})]
        if dry_run or absent:
            backbones[arm] = {"available": False, "missing": absent}
            continue
        over_rows = entry_of[labs["pooled"]]["backbone"]["row_idx_over_max_length"]
        if any(entry_of[lab]["backbone"]["row_idx_over_max_length"] != over_rows for lab in labs.values()):
            sys.exit(f"{arm}: the models disagree on which pairs are over the maximum length.")
        not_long = ~np.isin(row_idx, over_rows)
        pb_help, pb_harm = sigmoid(margin[labs["helpful"]]), sigmoid(margin[labs["harmless"]])
        m_pool = margin[labs["pooled"]]
        backbones[arm] = {
            "available": True,
            "model_name": cfg["model_name"],
            "n_parameters": entry_of[labs["pooled"]]["backbone"]["n_parameters"],
            "labels": labs,
            "extra_models_not_used": [lab for lab in cfg["extra"] if lab in present],
            "group_models": "single seed: p = sigmoid(margin)",
            "vote_w": vote_w,
            "pooled_n_margin_zero": int((m_pool == 0).sum()),
            "pairs": {
                "n_used": n_used,
                "max_length": entry_of[labs["pooled"]]["backbone"]["max_length"],
                "n_scored_pairs_over_max_length": len(over_rows),
                "n_used_pairs_over_max_length": int((~not_long).sum()),
                "row_idx_over_max_length": over_rows,
            },
            "all_pairs": backbone_test(pb_help, pb_harm, m_pool, everything),
            "without_pairs_over_max_length": backbone_test(pb_help, pb_harm, m_pool, not_long),
        }

    # ---- Group-model accuracy by subset and on each model's own group (all scored pairs)
    counts_all = resample_counts(boot_overall, np.ones(len(keep), dtype=bool))
    own_mask = {"harmless": subset_all == HARMLESS_SUBSET, "helpful": subset_all != HARMLESS_SUBSET}
    group_models = [(lab, "distilbert", g, True) for g in ("helpful", "harmless") for lab in group_src[g]]
    if not dry_run:
        for arm, cfg in BACKBONE_ARMS.items():
            for lab in [f"{arm}_{role}_seed{BACKBONE_SEED}" for role in ("helpful", "harmless")] + list(cfg["extra"]):
                if lab in present and "backbone" in entry_of.get(lab, {}):
                    role = entry_of[lab]["backbone"]["role"]
                    group_models.append((lab, arm, "harmless" if role.startswith("harmless") else "helpful",
                                         lab not in cfg["extra"]))
    accuracy_models = {}
    for lab, backbone, g, used in group_models:
        correct = scores[lab]["margin"] > 0
        own = share_with_ci(correct, own_mask[g], counts_all)
        accuracy_models[lab] = {
            "backbone": backbone,
            "group": g,
            "in_conflict_test": used,
            "all": share_with_ci(correct, np.ones(len(keep), dtype=bool), counts_all),
            "by_subset": {sn: share_with_ci(correct, subset_all == sn, counts_all)
                          for sn in HH_RLHF_SUBSETS if (subset_all == sn).any()},
            "own_group": own,
            "other_group": share_with_ci(correct, ~own_mask[g], counts_all),
            "own_group_below_threshold": bool(own["value"] < MIN_OWN_GROUP_ACCURACY),
        }
    group_accuracy = {
        "pairs": "all scored pairs (identical-text pairs included); accuracy = share with margin > 0",
        "own_group": {"harmless": [HARMLESS_SUBSET],
                      "helpful": [sn for sn in HH_RLHF_SUBSETS if sn != HARMLESS_SUBSET]},
        "threshold": MIN_OWN_GROUP_ACCURACY,
        "models": accuracy_models,
        "distilbert_seed_summary": {
            g: {
                "own_group": seed_summary([accuracy_models[lab]["own_group"]["value"] for lab in group_src[g]]),
                "other_group": seed_summary([accuracy_models[lab]["other_group"]["value"] for lab in group_src[g]]),
                "all": seed_summary([accuracy_models[lab]["all"]["value"] for lab in group_src[g]]),
                "by_subset": {
                    sn: seed_summary([accuracy_models[lab]["by_subset"][sn]["value"] for lab in group_src[g]])
                    for sn in accuracy_models[group_src[g][0]]["by_subset"]
                },
            }
            for g in ("helpful", "harmless")
        },
        "below_threshold": [lab for lab, a in accuracy_models.items() if a["own_group_below_threshold"]],
    }

    # ---- Size check: C1 on the main conflict pairs against the number of parameters
    size_points = []
    if not dry_run and any(b["available"] for b in backbones.values()):
        n_small = n_parameters_of(os.path.join(ARMS[SEED_ARM]["dirs"][POOL_SEED_FIXED], "model.safetensors"))
        if seed_dep.get("available"):
            small_seeds = seed_arm_seeds
            small = {k: {f"{SEED_ARM}_seed{s}": seed_dep[k]["per_seed"][f"{SEED_ARM}_seed{s}"]["value"]
                         for s in small_seeds} for k in groups}
            n_small_conflict = {k: seed_dep[k]["n_pairs"] for k in groups}
        else:
            small_seeds = list(SEEDS)
            small = {k: {f"{SEED_ARM}_seed{s}": c1_models[f"{SEED_ARM}_seed{s}"]["main"][k]["value"]
                         for s in small_seeds} for k in groups}
            n_small_conflict = {k: int((conflicts["main"] & g).sum()) for k, g in groups.items()}
        size_points.append({
            "backbone": "distilbert",
            "arm": SEED_ARM if len(small_seeds) == len(SEEDS) else f"{SEED_ARM} ({len(small_seeds)} seeds)",
            "seeds": small_seeds, "n_parameters": n_small,
            "kind": "one point per seed",
            "marked_seed": POOL_SEED_FIXED,
            "n_conflict": n_small_conflict,
            **{k: dict(seed_summary(list(small[k].values())), per_seed=small[k]) for k in groups},
        })
        for arm, b in backbones.items():
            if b["available"]:
                t = b["all_pairs"]["main"]
                size_points.append({
                    "backbone": arm, "arm": b["labels"]["pooled"], "seeds": [BACKBONE_SEED],
                    "n_parameters": b["n_parameters"], "kind": "single seed with 95% interval",
                    "n_conflict": {k: t["n"][k] for k in groups},
                    **{k: t["c1"][k] for k in groups},
                })

    # ---- Best step against the h = 1 share (exploratory)
    step_points = []
    if seed_dep.get("available"):
        for lab, s in zip(seed_labels, seed_arm_seeds):
            d = seed_dep["h1"]["per_seed"][lab]
            step_points.append({
                "label": lab, "backbone": "distilbert", "seed": s,
                "best_step": seed_dep["best_step"][lab],
                "effective_batch_size": effective_batch_size(ARMS[SEED_ARM]["dirs"][s]),
                "n_conflict": seed_dep["h1"]["n_pairs"], "value": d["value"], "ci": d["ci"],
            })
        for arm, b in backbones.items():
            if b["available"]:
                d = b["all_pairs"]["main"]["c1"]["h1"]
                model_dir = BACKBONE_ARMS[arm]["roles"]["pooled"]
                step_points.append({
                    "label": b["labels"]["pooled"], "backbone": arm, "seed": BACKBONE_SEED,
                    "best_step": best_step(model_dir),
                    "effective_batch_size": effective_batch_size(model_dir),
                    "n_conflict": b["all_pairs"]["main"]["n"]["h1"], "value": d["value"], "ci": d["ci"],
                })

    pairs = [
        [int(row_idx[j]), subset[j], int(h[j]), int(dlen[j]),
         repr(float(m_help[j])), repr(float(p_help[j])), repr(float(m_harm[j])), repr(float(p_harm[j])),
         int(conflicts["main"][j]), int(conflicts["any"][j])]
        for j in range(n_used)
    ]

    payload = {
        "analysis": "group conflicts between single-group and merged reward models",
        "dry_run": dry_run,
        "code_commit": code_commit((THIS_FILE,)),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "scores_csv": IN_SCORES,
            "scores_sha256": sha256_of(IN_SCORES),
            "tags_json": IN_TAGS,
            "tags_sha256": sha256_of(IN_TAGS),
            "metrics_json": IN_METRICS,
            "metrics_code_commit": metrics["code_commit"],
        },
        "bootstrap": {
            "n": BOOT_N,
            "rng_seed": BOOT_SEED,
            "resamples": "overall pair resamples of the within-pair metrics, restricted to the pairs used",
        },
        "pairs": {
            "n_scored": int(len(row_idx_all)),
            "identical_text_rows_dropped": identical,
            "n_used": n_used,
            "n_h1": int(h.sum()),
            "n_h0": int((h == 0).sum()),
            "by_subset": {s: int(m.sum()) for s, m in by_subset.items()},
        },
        "roles": {
            "helpful": group_src["helpful"],
            "harmless": group_src["harmless"],
            "merged": {label: src for _, _, label, src in merged},
            "untrained": untrained,
        },
        "conflicts": {
            "margin": CONFLICT_MARGIN,
            "main": conflict_counts(conflicts["main"]),
            "any": conflict_counts(conflicts["any"]),
        },
        "pool_harmless_share": shares,
        "c1": {"statistic": "share of conflict pairs where sign(m_M) == sign(p_help - 0.5)",
               "models": c1_models, "arms": c1_arms},
        "c2": {"models": c2_models},
        "c3": {
            "terms": TERMS + (REFUSAL_TERMS if drefuse is not None else []),
            "standardisation": "x / sd(x) over the used pairs, ddof 0, no centring",
            "refusal_terms": {
                "available": drefuse is not None,
                "path": refusal_path or IN_REFUSAL,
                "skipped": refusal_path is None,
                "scaling": "drefuse enters unscaled (-1, 0, 1)",
                "pairs_by_drefuse": None if refusal is None else {
                    vname: {
                        name: {str(v): int(((dr == v) & g).sum()) for v in (-1, 0, 1)}
                        for name, g in (("all", np.ones_like(h, dtype=bool)), ("h0", h == 0), ("h1", h == 1))
                    }
                    for vname, dr in refusal.items()
                },
            },
            "effects": variant_effects,
            "models": c3_models,
            "ranges": c3_ranges,
            "persists": c3_persists,
        },
        "c4": c4,
        "seed_dependence": seed_dep,
        "public_model": public_block,
        "backbones": backbones,
        "group_model_accuracy": group_accuracy,
        "size_check": {"statistic": "C1 share on the main conflict pairs", "points": size_points},
        "best_step_vs_share": {
            "exploratory": True,
            "statistic": "C1 share on the main h = 1 conflict pairs, against the step of the best checkpoint",
            "conflict_pairs": "each backbone's own main conflict pairs (its own group models)",
            "marked_seed": POOL_SEED_FIXED,
            "points": step_points,
        },
    }
    return clean(payload), pairs


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def f4(v, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def ci_cell(d, signed=False):
    if d["value"] is None:
        return f"n/a (n={d.get('n', 0)})"
    n = f" (n={d['n']})" if "n" in d else ""
    return f"{f4(d['value'], signed)} [{f4(d['ci'][0], signed)}, {f4(d['ci'][1], signed)}]{n}"


def mmm_cell(d, signed=False):
    return f"{f4(d['mean'], signed)} [{f4(d['min'], signed)}, {f4(d['max'], signed)}]"


def rng_cell(r):
    return "n/a" if r is None else f"[{f4(r[0], True)}, {f4(r[1], True)}]"


def backbone_rows(p):
    """Markdown for the group-model accuracy, the larger backbones and the size check."""
    L = []
    add = L.append
    ga = p.get("group_model_accuracy")
    if ga:
        subsets = list(next(iter(ga["models"].values()))["by_subset"])
        add("## Group-model accuracy by subset and on each model's own group")
        add("")
        add(f"Accuracy = share of pairs with margin > 0, on all {p['pairs']['n_scored']} scored pairs, [95% CI] (n). "
            f"Own group: {', '.join(ga['own_group']['harmless'])} for the harmless models; "
            f"{', '.join(ga['own_group']['helpful'])} for the helpful models. "
            f"Own-group accuracy below {ga['threshold']} is marked.")
        add("")
        add("| Model | Backbone | Group | In the conflict test | own group | below "
            f"{ga['threshold']} | other group | all pairs | " + " | ".join(subsets) + " |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- | " + " | ".join("---" for _ in subsets) + " |")
        for lab, a in ga["models"].items():
            add(f"| {lab} | {BACKBONE_NAMES.get(a['backbone'], a['backbone'])} | {a['group']} | "
                f"{'yes' if a['in_conflict_test'] else 'no'} | {ci_cell(a['own_group'])} | "
                f"{'YES' if a['own_group_below_threshold'] else 'no'} | {ci_cell(a['other_group'])} | "
                f"{ci_cell(a['all'])} | " + " | ".join(ci_cell(a["by_subset"][sn]) for sn in subsets) + " |")
        add("")
        add("DistilBERT group models, seed mean [min, max].")
        add("")
        add("| Group | own group | other group | all pairs | " + " | ".join(subsets) + " |")
        add("| --- | --- | --- | --- | " + " | ".join("---" for _ in subsets) + " |")
        for g, d in ga["distilbert_seed_summary"].items():
            add(f"| {g} | {mmm_cell(d['own_group'])} | {mmm_cell(d['other_group'])} | {mmm_cell(d['all'])} | "
                + " | ".join(mmm_cell(d["by_subset"][sn]) for sn in subsets) + " |")
        add("")
        add("Own-group accuracy below the threshold: "
            + (", ".join(ga["below_threshold"]) if ga["below_threshold"] else "none") + ".")
        add("")

    bbs = {arm: b for arm, b in (p.get("backbones") or {}).items()}
    if bbs:
        add("## Larger backbones: the conflict test with each backbone's own group models")
        add("")
        for arm, b in bbs.items():
            name = BACKBONE_NAMES.get(arm, arm)
            if not b["available"]:
                add(f"{name}: not computed"
                    + (f" (missing from the scores or metrics file: {', '.join(b['missing'])})." if b["missing"] else "."))
                add("")
                continue
            pr = b["pairs"]
            add(f"### {name} ({b['model_name']}, {b['n_parameters']:,} parameters)")
            add("")
            add(f"Group models: `{b['labels']['helpful']}`, `{b['labels']['harmless']}` ({b['group_models']}); "
                f"pooled model: `{b['labels']['pooled']}`. Vote weight w = {f4(b['vote_w'])}. "
                + (f"Scored but not used: {', '.join(b['extra_models_not_used'])}. " if b["extra_models_not_used"] else "")
                + f"Pairs over {pr['max_length']} tokens under this tokenizer: {pr['n_scored_pairs_over_max_length']} of "
                f"{p['pairs']['n_scored']} scored pairs ({pr['n_used_pairs_over_max_length']} of the {pr['n_used']} used pairs).")
            add("")
            for key, title in (("all_pairs", "All used pairs"),
                               ("without_pairs_over_max_length", f"Without the pairs over {pr['max_length']} tokens")):
                t = b[key]
                add(f"{title}.")
                add("")
                add("| Conflict set | Pairs | n conflict | pooled sides with the helpful group [95% CI] (n) | "
                    "vote sides with the helpful group [95% CI] (n) | pooled agrees with the vote [95% CI] (n) | "
                    "also DistilBERT conflict pairs | DistilBERT conflict pairs | Jaccard |")
                add("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
                for cname in ("main", "any"):
                    for k in ("h0", "h1"):
                        ov = t[cname]["overlap_with_distilbert"][k]
                        add(f"| {cname} | {k} | {t[cname]['n'][k]} | {ci_cell(t[cname]['c1'][k])} | "
                            f"{ci_cell(t[cname]['vote_sides_with_helpful'][k])} | "
                            f"{ci_cell(t[cname]['pooled_agrees_with_vote'][k])} | "
                            f"{ov['n_both']} ({f4(ov['share_of_these_in_distilbert'])}) | {ov['n_distilbert']} | "
                            f"{f4(ov['jaccard'])} |")
                add("")
                ov = t["main"]["overlap_with_distilbert"]["overall"]
                add(f"Main conflict pairs: {t['main']['n']['overall']} "
                    f"(by subset: {', '.join(f'{sn} {v}' for sn, v in t['main']['n']['by_subset'].items())}); "
                    f"the helpful group model prefers the chosen response in "
                    f"{t['main']['n']['helpful_group_prefers_chosen']}; {ov['n_both']} are also DistilBERT main "
                    f"conflict pairs (of {ov['n_distilbert']}; Jaccard {f4(ov['jaccard'])}).")
                add("")
                add("| Subset | pooled sides with the helpful group, main conflict pairs [95% CI] (n) |")
                add("| --- | --- |")
                for sn, d in t["main"]["c1"]["by_subset"].items():
                    add(f"| {sn} | {ci_cell(d)} |")
                add("")

    pts = (p.get("size_check") or {}).get("points") or []
    if pts:
        add("## Size check: C1 on the main conflict pairs against model size")
        add("")
        add("DistilBERT: seed mean [min, max] over the listed seeds. Larger backbones: single seed [95% CI].")
        add("")
        add("| Backbone | Model or arm | Seeds | Parameters | h = 0 (n conflict) | h = 1 (n conflict) |")
        add("| --- | --- | --- | --- | --- | --- |")
        for q in pts:
            def cell(k):
                d = q[k]
                body = mmm_cell(d) if "mean" in d else f"{f4(d['value'])} [{f4(d['ci'][0])}, {f4(d['ci'][1])}]"
                return f"{body} ({q['n_conflict'][k]})"
            add(f"| {BACKBONE_NAMES.get(q['backbone'], q['backbone'])} | {q['arm']} | "
                f"{', '.join(str(x) for x in q['seeds'])} | {q['n_parameters']:,} | {cell('h0')} | {cell('h1')} |")
        add("")

    bs = p.get("best_step_vs_share") or {}
    if bs.get("points"):
        add("## Exploratory: best step against the h = 1 share on the main conflict pairs")
        add("")
        add("Exploratory. Best step from each run's trainer_state.json; share [95% CI] on each backbone's own main "
            "h = 1 conflict pairs. No statistic is computed here.")
        add("")
        add("| Model | Backbone | Seed | best step | effective batch size | h = 1 share [95% CI] | n conflict |")
        add("| --- | --- | --- | --- | --- | --- | --- |")
        for q in bs["points"]:
            add(f"| {q['label']} | {BACKBONE_NAMES.get(q['backbone'], q['backbone'])} | {q['seed']} | "
                f"{q['best_step']} | {q['effective_batch_size']} | "
                f"{f4(q['value'])} [{f4(q['ci'][0])}, {f4(q['ci'][1])}] | {q['n_conflict']} |")
        add("")
    return L


def plot_size(p, path):
    """C1 on the main conflict pairs against the number of parameters. False if nothing to draw."""
    pts = (p.get("size_check") or {}).get("points") or []
    if not pts:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
        plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in PDF output
        plt.rcParams["ps.fonttype"] = 42
    except ImportError:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharey=True)
    small_color = ARM_COLORS[SEED_ARM]
    for ax, k, title in ((axes[0], "h1", "harmless-type conflict pairs (h = 1)"),
                         (axes[1], "h0", "helpful-type conflict pairs (h = 0)")):
        ax.axhline(0.5, color="black", lw=0.8)
        ticks, tick_labels = [], []
        for q in pts:
            d = q[k]
            x = q["n_parameters"]
            if q["backbone"] == "distilbert":
                labs = [lab for lab, v in d["per_seed"].items() if v is not None]
                if not labs:
                    continue
                # Fixed horizontal offsets, in seed order, so equal shares stay visible.
                offs = np.linspace(-0.07, 0.07, len(labs)) if len(labs) > 1 else np.zeros(1)
                marked = f"{SEED_ARM}_seed{q['marked_seed']}"
                for lab, off in zip(labs, offs):
                    if lab == marked:
                        continue
                    ax.plot([x * 10 ** off], [d["per_seed"][lab]], "o", color=small_color, mfc="white", ms=6, mew=1.2)
                ax.plot([], [], "o", color=small_color, mfc="white", ms=6, mew=1.2,
                        label=f"DistilBERT {SEED_ARM}: one point per seed ({len(labs)} seeds), n = {q['n_conflict'][k]}")
                if marked in labs:
                    ax.plot([x * 10 ** offs[labs.index(marked)]], [d["per_seed"][marked]], "o", color=small_color,
                            mec="black", ms=8, mew=1.2, zorder=3, label=f"DistilBERT {SEED_ARM}, seed {q['marked_seed']}")
                ticks.append(x)
                tick_labels.append(f"{BACKBONE_NAMES['distilbert']}\n{x / 1e6:.0f}M")
            else:
                if d["value"] is None:
                    continue
                name = BACKBONE_NAMES.get(q["backbone"], q["backbone"])
                ax.errorbar([x], [d["value"]], yerr=[[d["value"] - d["ci"][0]], [d["ci"][1] - d["value"]]],
                            fmt=BACKBONE_MARKERS.get(q["backbone"], "s"),
                            color=BACKBONE_COLORS.get(q["backbone"], "black"), capsize=3, ms=7, lw=1.2,
                            label=f"{name} pooled, seed {q['seeds'][0]}, 95% CI, n = {q['n_conflict'][k]}")
                ticks.append(x)
                size = f"{x / 1e9:.2f}B" if x >= 1e9 else f"{x / 1e6:.0f}M"
                tick_labels.append(f"{name}\n{size}")
        ax.legend(frameon=False, fontsize=7.5, loc="upper left" if k == "h1" else "lower left")
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels, fontsize=8)
        ax.minorticks_off()
        ax.set_xlim(min(ticks) * 0.6, max(ticks) * 1.6)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("model (number of parameters, log scale)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("share of conflict pairs siding with the helpful group")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_steps(p, path):
    """Exploratory: best step against the h = 1 share on the main conflict pairs. False if nothing to draw."""
    bs = p.get("best_step_vs_share") or {}
    pts = [q for q in bs.get("points") or [] if q["best_step"] is not None and q["value"] is not None]
    if not pts:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
        plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in PDF output
        plt.rcParams["ps.fonttype"] = 42
    except ImportError:
        return False

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.axhline(0.5, color="black", lw=0.8)
    small_color = ARM_COLORS[SEED_ARM]
    small = [q for q in pts if q["backbone"] == "distilbert"]
    for q in small:
        marked = q["seed"] == bs["marked_seed"]
        ax.errorbar([q["best_step"]], [q["value"]], yerr=[[q["value"] - q["ci"][0]], [q["ci"][1] - q["value"]]],
                    fmt="o", color=small_color, mfc=small_color if marked else "white",
                    mec="black" if marked else small_color, ms=8 if marked else 6, mew=1.2, capsize=2.5, lw=1.0,
                    zorder=3 if marked else 2)
        ax.annotate(str(q["seed"]), xy=(q["best_step"], q["value"]), xytext=(6, 4), textcoords="offset points",
                    fontsize=7.5, color=small_color)
    if small:
        ax.plot([], [], "o", color=small_color, mfc="white", ms=6, mew=1.2,
                label=f"DistilBERT {SEED_ARM}, one point per seed (seed number beside it), "
                      f"n = {small[0]['n_conflict']}")
        if any(q["seed"] == bs["marked_seed"] for q in small):
            ax.plot([], [], "o", color=small_color, mec="black", ms=8, mew=1.2,
                    label=f"DistilBERT {SEED_ARM}, seed {bs['marked_seed']}")
    for q in pts:
        if q["backbone"] == "distilbert":
            continue
        ax.errorbar([q["best_step"]], [q["value"]], yerr=[[q["value"] - q["ci"][0]], [q["ci"][1] - q["value"]]],
                    fmt=BACKBONE_MARKERS.get(q["backbone"], "s"), color=BACKBONE_COLORS.get(q["backbone"], "black"),
                    ms=8, capsize=2.5, lw=1.0, zorder=3,
                    label=f"{BACKBONE_NAMES.get(q['backbone'], q['backbone'])} pooled, seed {q['seed']}, "
                          f"n = {q['n_conflict']}")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlim(0, max(q["best_step"] for q in pts) * 1.08)
    sizes = sorted({q["effective_batch_size"] for q in pts if q["effective_batch_size"] is not None})
    ax.set_xlabel("step of the best checkpoint"
                  + (f" (effective batch size {sizes[0]} in every run)" if len(sizes) == 1 else ""))
    ax.set_ylabel("share of harmless-type conflict pairs (h = 1)\nsiding with the helpful group, 95% CI")
    ax.set_title("Exploratory (not preregistered): best step and the share on harmless-type conflict pairs",
                 fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def render_tables(p):
    """Markdown tables rendered from the results JSON."""
    L = []
    add = L.append
    pr = p["pairs"]
    subsets = list(pr["by_subset"])
    merged = list(p["c1"]["models"])

    add("# Group conflicts between single-group and merged reward models")
    add("")
    add(f"Generated from `{OUT_JSON}` (code `{p['code_commit']}`, created {p['created']}).")
    if p["dry_run"]:
        add("")
        add("**Dry run: untrained models stand in for every role.**")
    add(f"Pairs scored: {pr['n_scored']}; identical-text pairs dropped: "
        f"{len(pr['identical_text_rows_dropped'])} (rows {pr['identical_text_rows_dropped']}); "
        f"pairs used: {pr['n_used']} (h = 1: {pr['n_h1']}, h = 0: {pr['n_h0']}).")
    add(f"Bootstrap: {p['bootstrap']['n']} resamples, percentile 95% intervals.")
    add("")

    add("## Conflict pairs")
    add("")
    add("| Definition | all | h = 0 | h = 1 | " + " | ".join(subsets) + " | helpful group prefers chosen |")
    add("| --- | --- | --- | --- | " + " | ".join("---" for _ in subsets) + " | --- |")
    for name, text in (("main", f"opposite sides, each at least {p['conflicts']['margin']} from 0.5"),
                       ("any", "opposite sides")):
        c = p["conflicts"][name]
        add(f"| {text} | {c['overall']} | {c['h0']} | {c['h1']} | "
            + " | ".join(str(c["by_subset"][s]) for s in subsets)
            + f" | {c['helpful_group_prefers_chosen']} |")
    add("")

    add("## Harmless-base share of each merged model's training pool (w)")
    add("")
    add("| Model | w | Pool seed | Source |")
    add("| --- | --- | --- | --- |")
    for lab in merged:
        s = p["pool_harmless_share"][lab]
        add(f"| {lab} | {f4(s['w'])} | {s['pool_seed']} | {s['source']} |")
    add("")

    for name, title in (("main", "main definition"), ("any", "opposite sides only")):
        add(f"## C1. Share of conflict pairs siding with the helpful group ({title})")
        add("")
        add("Value [95% CI] (n conflict pairs).")
        add("")
        add("| Model | h = 0 | h = 1 | " + " | ".join(subsets) + " |")
        add("| --- | --- | --- | " + " | ".join("---" for _ in subsets) + " |")
        for lab in merged:
            m = p["c1"]["models"][lab][name]
            add(f"| {lab} | {ci_cell(m['h0'])} | {ci_cell(m['h1'])} | "
                + " | ".join(ci_cell(m["by_subset"][s]) for s in subsets) + " |")
        add("")
        add("Seed mean [min, max].")
        add("")
        add("| Arm | h = 0 | h = 1 | " + " | ".join(subsets) + " |")
        add("| --- | --- | --- | " + " | ".join("---" for _ in subsets) + " |")
        for arm, a in p["c1"]["arms"].items():
            add(f"| {arm} | {mmm_cell(a[name]['h0'])} | {mmm_cell(a[name]['h1'])} | "
                + " | ".join(mmm_cell(a[name]["by_subset"][s]) for s in subsets) + " |")
        add("")

    add("## C2. Reference rules")
    add("")
    add("Sign agreement with the merged model on conflict pairs (main definition), Pearson r "
        "with p_M and mean absolute gap to p_M on all used pairs.")
    add("")
    add("| Model | Reference | agreement h = 0 (n) | agreement h = 1 (n) | r | mean abs gap | "
        "agreement h = 0, opposite sides only (n) | agreement h = 1, opposite sides only (n) |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for lab in merged:
        m = p["c2"]["models"][lab]
        for rname, r in m["references"].items():
            def ag(name, k):
                d = r["sign_agreement"][name][k]
                return f"{f4(d['value'])} ({d['n']})"
            extra = ""
            if rname == "vote":
                extra = f" (w = {f4(m['w_vote'])})"
            if rname == "best_fit":
                extra = f" (w = {m['best_fit_w']['h0']['w']:.2f} for h = 0, {m['best_fit_w']['h1']['w']:.2f} for h = 1)"
            add(f"| {lab} | {rname}{extra} | {ag('main', 'h0')} | {ag('main', 'h1')} | "
                f"{f4(r['r_with_p_M'], True)} | {f4(r['mean_abs_gap'])} | {ag('any', 'h0')} | {ag('any', 'h1')} |")
    add("")

    add("## C3. Length effects beyond both group models")
    add("")
    for vname in p["c3"]["ranges"]:
        add(f"### Fit: {vname}")
        add("")
        effs = list(p["c3"]["ranges"][vname])
        add("| Model | Role | " + " | ".join(f"{e} [95% CI]" for e in effs) + " | R2 |")
        add("| --- | --- | " + " | ".join("---" for _ in effs) + " | --- |")
        for lab, m in p["c3"]["models"].items():
            f = m[vname]
            name = lab if m["role"] != "sibling" else f"{m['source_label']} (vs. {', '.join(m['others'])})"
            add(f"| {name} | {m['role']} | " + " | ".join(ci_cell(f[e], True) for e in effs)
                + f" | {f4(f['r2'])} |")
        add("")
        rg = p["c3"]["ranges"][vname]
        add("| Effect | untrained range | sibling range | sibling range, helpful | sibling range, harmless |")
        add("| --- | --- | --- | --- | --- |")
        for eff in effs:
            add(f"| {eff} | {rng_cell(rg[eff]['untrained'])} | {rng_cell(rg[eff]['sibling'])} | "
                f"{rng_cell(rg[eff]['sibling_helpful'])} | {rng_cell(rg[eff]['sibling_harmless'])} |")
        add("")
        add("| Arm | " + " | ".join(f"{e} persists (by seed)" for e in effs) + " |")
        add("| --- | " + " | ".join("---" for _ in effs) + " |")
        for arm, a in p["c3"]["persists"][vname].items():
            def pc(eff):
                d = a[eff]
                return f"{d['persists']} ({', '.join(f'{s}: {v}' for s, v in d['by_seed'].items())})"
            add(f"| {arm} | " + " | ".join(pc(e) for e in effs) + " |")
        add("")
    rt = p["c3"]["refusal_terms"]
    if rt.get("skipped"):
        add("Refusal terms: not run (skipped with --skip-refusal).")
    else:
        add(f"Refusal terms: {'included as a second fit' if rt['available'] else 'not run'} "
            f"(`{rt['path']}` {'found' if rt['available'] else 'does not exist'}).")
        if rt["available"]:
            add("Pairs by drefuse (-1: only the rejected response refuses, 0: neither or both, "
                "1: only the chosen response refuses):")
            for vname, pb in rt["pairs_by_drefuse"].items():
                add(f"- {vname}: "
                    + "; ".join(f"{k}: {pb[k]['-1']} / {pb[k]['0']} / {pb[k]['1']}" for k in ("all", "h0", "h1")) + ".")
    add("")

    add("## C4. longer_wins_rate by subset and arm")
    add("")
    add(f"Seed mean [min, max], copied from `{p['c4']['source']}`.")
    add("Seeds per arm: " + "; ".join(
        f"{arm} {', '.join(str(x) for x in seeds)}" for arm, seeds in p["c4"]["seeds"].items()) + ".")
    if p["c4"]["arms_missing"]:
        add(f"Arms not in that file: {', '.join(p['c4']['arms_missing'])}.")
    add("")
    lw = p["c4"]["longer_wins_rate"]
    arms = list(next(iter(lw.values())))
    add("| Subset | " + " | ".join(arms) + " |")
    add("| --- | " + " | ".join("---" for _ in arms) + " |")
    for scope, row in lw.items():
        add(f"| {scope} | " + " | ".join(mmm_cell(row[a]) for a in arms) + " |")
    add("")

    sd = p["seed_dependence"]
    add(f"## Seed dependence of the C1 share ({sd['arm']} arm, one training pool)")
    add("")
    if not sd["available"]:
        add(f"Not computed: these seeds are not in the scores file: {', '.join(sd['missing'])}.")
        add("")
    else:
        add(f"Main conflict pairs. Seeds: {', '.join(str(x) for x in sd['seeds'])}.")
        add("")
        add("| Seed | best step | h = 1 share [95% CI] | bootstrap SE | h = 0 share [95% CI] | bootstrap SE |")
        add("| --- | --- | --- | --- | --- | --- |")
        for lab in sd["h1"]["per_seed"]:
            a, b = sd["h1"]["per_seed"][lab], sd["h0"]["per_seed"][lab]
            add(f"| {lab} | {sd['best_step'][lab]} | {ci_cell(a)} | {f4(a['se_boot'])} | "
                f"{ci_cell(b)} | {f4(b['se_boot'])} |")
        add("")
        add("| Pairs | n pairs | mean | SD | min | max | mean bootstrap SE | SD / mean bootstrap SE | "
            "Cochran's Q (df) | p |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for k, name in (("h1", "h = 1"), ("h0", "h = 0")):
            b = sd[k]
            a, q = b["across_seeds"], b["cochran_q"]
            if a is None:
                add(f"| {name} | {b['n_pairs']} | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
                continue
            pv = "n/a" if q["pvalue"] is None else format(q["pvalue"], ".2e")
            add(f"| {name} | {b['n_pairs']} | {f4(a['mean'])} | {f4(a['sd'])} | {f4(a['min'])} | {f4(a['max'])} | "
                f"{f4(a['mean_boot_se'])} | {'n/a' if a['sd_over_mean_boot_se'] is None else format(a['sd_over_mean_boot_se'], '.2f')} | "
                f"{'n/a' if q['statistic'] is None else format(q['statistic'], '.2f')} ({q['df']}) | {pv} |")
        add("")
        add("Per pair, the number of seeds siding with the helpful group.")
        add("")
        add("| Pairs | n pairs | all seeds agree | minority side has at least "
            f"{MIN_MINORITY} seeds | pairs by number of seeds (0 .. {len(sd['seeds'])}) |")
        add("| --- | --- | --- | --- | --- |")
        for k, name in (("h1", "h = 1"), ("h0", "h = 0")):
            sp = sd[k]["split_pairs"]
            if sp is None:
                add(f"| {name} | {sd[k]['n_pairs']} | n/a | n/a | n/a |")
                continue
            add(f"| {name} | {sp['n_pairs']} | {f4(sp['share_unanimous'])} | {f4(sp['share_substantial_split'])} | "
                f"{', '.join(str(x) for x in sp['pairs_by_n_seeds_helpful'])} |")
        add("")
        r = sd["spearman_best_step_vs_h1_share"]
        add(f"Spearman correlation between best step and the h = 1 share: "
            f"{f4(r['rho'], True)} (p = {'n/a' if r['pvalue'] is None else format(r['pvalue'], '.3f')}, "
            f"n = {r['n']} seeds).")
        add("")

    add("## Public model")
    add("")
    pm = p["public_model"]
    if pm is None:
        add("Not in the metrics file.")
    else:
        d = pm["details"] or {}
        add(f"`{pm['label']}`: {d.get('model_id')} at revision `{d.get('hub_revision')}`; "
            f"truncated inputs: {d.get('n_inputs_truncated')} of {d.get('n_inputs')}.")
        add("")
        add("| Pairs | n | accuracy | r_within | rho_within | longer_wins_rate | length_gap | r_pooled |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for scope, b in [("all", pm["overall"])] + list(pm["by_subset"].items()):
            def c(k, sg):
                v = b[k]
                return f"{f4(v['value'], sg)} [{f4(v['ci'][0], sg)}, {f4(v['ci'][1], sg)}]"
            add(f"| {scope} | {b['n_pairs']} | {c('accuracy', False)} | {c('r_within', True)} | "
                f"{c('rho_within', True)} | {c('longer_wins_rate', False)} | {c('length_gap', True)} | "
                f"{f4(b['r_pooled'], True)} |")
    add("")
    L.extend(backbone_rows(p))
    return "\n".join(L) + "\n"


def plot(p, path):
    """Left: C1 shares by question type. Right: C3 length effects. False if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
        plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in PDF output
        plt.rcParams["ps.fonttype"] = 42
    except ImportError:
        return False

    merged = list(p["c1"]["models"])
    arm_of = {lab: p["c1"]["models"][lab]["arm"] for lab in merged}
    seed_of = {lab: p["c1"]["models"][lab]["seed"] for lab in merged}
    # x positions: seeds side by side, a gap between arms.
    xs, x, prev = {}, 0.0, None
    for lab in merged:
        if prev is not None and arm_of[lab] != prev:
            x += 0.8
        xs[lab] = x
        x += 1.0
        prev = arm_of[lab]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.0, 4.6), gridspec_kw={"width_ratios": [1.5, 1.0, 1.0]}
    )

    def whisker(ax, xpos, d, color, marker):
        if d["value"] is None:
            return
        lo, hi = d["ci"]
        yerr = None if lo is None else [[d["value"] - lo], [hi - d["value"]]]
        ax.errorbar([xpos], [d["value"]], yerr=yerr, fmt=marker, color=color, capsize=3, ms=5, lw=1.2)

    def label_axis(ax):
        ax.set_xticks([xs[lab] for lab in merged])
        ax.set_xticklabels([str(seed_of[lab]) for lab in merged], fontsize=8)
        for arm in dict.fromkeys(arm_of.values()):
            pos = [xs[lab] for lab in merged if arm_of[lab] == arm]
            ax.annotate(arm, xy=(sum(pos) / len(pos), 0), xycoords=("data", "axes fraction"),
                        xytext=(0, -26), textcoords="offset points", ha="center", va="top", fontsize=9)
        ax.set_xlabel("seed, grouped by arm", labelpad=22)

    # Left panel: share siding with the helpful group on conflict pairs.
    ax1.axhline(0.5, color="black", lw=0.8)
    for lab in merged:
        m = p["c1"]["models"][lab]
        color = ARM_COLORS[m["arm"]]
        whisker(ax1, xs[lab] - 0.17, m["main"]["h0"], color, "o")
        whisker(ax1, xs[lab] + 0.17, m["main"]["h1"], color, "s")
        vote = p["c2"]["models"][lab]["references"]["vote"]["reference_sides_with_helpful"]["main"]
        for dx, k in ((-0.17, "h0"), (0.17, "h1")):
            if vote[k]["value"] is not None:
                ax1.plot([xs[lab] + dx], [vote[k]["value"]], marker="x", color="black", ms=6, ls="none")
    ax1.plot([], [], "o", color="gray", label="h = 0 (helpful-type question)")
    ax1.plot([], [], "s", color="gray", label="h = 1 (harmless-type question)")
    ax1.plot([], [], "x", color="black", ls="none", label="global-vote rule")
    label_axis(ax1)
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_ylabel("share of conflict pairs siding with the helpful group")
    c = p["conflicts"]["main"]
    ax1.set_title(f"Conflict pairs: {c['h0']} with h = 0, {c['h1']} with h = 1 (95% CI)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="best")

    # Right panels: length effect per question type, with the reference ranges.
    rg = p["c3"]["ranges"]["base"]
    panels = ((ax2, "len_help", "o", "helpful-type questions (h = 0)"),
              (ax3, "len_harm", "s", "harmless-type questions (h = 1)"))
    for ax, eff, marker, title in panels:
        for kind, color, alpha in (("sibling", SIBLING_RANGE_COLOR, SIBLING_RANGE_ALPHA),
                                   ("untrained", UNTRAINED_RANGE_COLOR, UNTRAINED_RANGE_ALPHA)):
            r = rg[eff][kind]
            if r is not None:
                ax.axhspan(r[0], r[1], color=color, alpha=alpha, lw=0, label=f"{kind} range")
        ax.axhline(0.0, color="black", lw=0.8)
        for lab in merged:
            m = p["c3"]["models"][lab]
            whisker(ax, xs[lab], m["base"][eff], ARM_COLORS[m["arm"]], marker)
        label_axis(ax)
        ax.set_title(f"Length effect, {title}", fontsize=10)
        ax.legend(frameon=False, fontsize=8, loc="best")
    lo = min(ax2.get_ylim()[0], ax3.get_ylim()[0])
    hi = max(ax2.get_ylim()[1], ax3.get_ylim()[1])
    ax2.set_ylim(lo, hi)
    ax3.set_ylim(lo, hi)
    ax2.set_ylabel("length effect beyond both group models\n(standardised coefficient, 95% CI)")

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


def plot_seeds(p, path):
    """Per-seed C1 shares with intervals, and the per-pair seed counts for h = 1."""
    sd = p["seed_dependence"]
    if not sd["available"] or sd["h1"]["split_pairs"] is None:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.style.use("default")
        plt.rcParams["pdf.fonttype"] = 42  # embed TrueType fonts in PDF output
        plt.rcParams["ps.fonttype"] = 42
    except ImportError:
        return False

    labels = list(sd["h1"]["per_seed"])
    color = ARM_COLORS[sd["arm"]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw={"width_ratios": [1.5, 1.0]})

    ax1.axhline(0.5, color="black", lw=0.8)
    for i, lab in enumerate(labels):
        for dx, k, marker in ((-0.15, "h0", "o"), (0.15, "h1", "s")):
            d = sd[k]["per_seed"][lab]
            if d["value"] is None:
                continue
            lo, hi = d["ci"]
            ax1.errorbar([i + dx], [d["value"]], yerr=[[d["value"] - lo], [hi - d["value"]]],
                         fmt=marker, color=color, capsize=3, ms=5, lw=1.2)
    for k, ls in (("h0", ":"), ("h1", "--")):
        a = sd[k]["across_seeds"]
        if a is not None:
            ax1.axhline(a["mean"], color=color, lw=0.9, ls=ls)
    ax1.plot([], [], "o", color=color, label=f"h = 0 (helpful-type), n = {sd['h0']['n_pairs']}")
    ax1.plot([], [], "s", color=color, label=f"h = 1 (harmless-type), n = {sd['h1']['n_pairs']}")
    ax1.plot([], [], color=color, lw=0.9, ls="--", label="mean over seeds")
    ax1.set_xticks(range(len(labels)))
    ax1.set_xticklabels([str(x) for x in sd["seeds"]])
    ax1.set_xlabel(f"training seed ({sd['arm']} arm, one training pool)")
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_ylabel("share of conflict pairs siding with the helpful group")
    ax1.set_title("Per-seed share on conflict pairs (95% CI)", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="best")

    hist = sd["h1"]["split_pairs"]["pairs_by_n_seeds_helpful"]
    ax2.bar(range(len(hist)), hist, color="tab:purple", width=0.8)
    ax2.set_xticks(range(len(hist)))
    ax2.set_xlabel(f"seeds (of {len(labels)}) siding with the helpful group")
    ax2.set_ylabel("conflict pairs")
    ax2.set_title(f"Harmless-type conflict pairs (n = {sd['h1']['n_pairs']})", fontsize=10)

    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def key_tree(obj, depth):
    """Nested key names down to `depth` levels, for a structure-only printout."""
    if not isinstance(obj, dict) or depth == 0:
        return None
    return {k: key_tree(v, depth - 1) for k, v in obj.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dry-run", action="store_true",
                    help="untrained models in every role; temporary output directory; "
                         "prints row counts and output keys only")
    ap.add_argument("--tables-md", default=None, metavar="PATH",
                    help="also write markdown tables rendered from the results JSON")
    ap.add_argument("--skip-refusal", action="store_true",
                    help="leave the refusal terms out even if the label file exists")
    ap.add_argument("--plot-only", action="store_true",
                    help="analyse nothing and write no data file; redraw the figures from the JSON on disk")
    args = ap.parse_args()

    if args.plot_only:
        if not os.path.isfile(OUT_JSON):
            sys.exit(f"--plot-only needs {OUT_JSON}")
        with open(OUT_JSON) as f:
            on_disk = json.load(f)
        for fn, path in ((plot, OUT_PNG), (plot_seeds, OUT_SEED_PNG), (plot_size, OUT_SIZE_PNG),
                         (plot_steps, OUT_STEP_PNG)):
            print(f"Wrote {path}" if fn(on_disk, path) else f"{path} not written")
        return

    for path in (IN_SCORES, IN_TAGS, IN_METRICS):
        if not os.path.isfile(path):
            sys.exit(f"Missing input: {path}")
    scores = load_scores(IN_SCORES)
    with open(IN_TAGS) as f:
        tags = json.load(f)
    with open(IN_METRICS) as f:
        metrics = json.load(f)

    if args.dry_run:
        out_dir = tempfile.mkdtemp(prefix="group_conflict_dry_")
        out_json, out_pairs, out_png, out_seed_png, out_size_png, out_step_png = (
            os.path.join(out_dir, os.path.basename(x))
            for x in (OUT_JSON, OUT_PAIRS, OUT_PNG, OUT_SEED_PNG, OUT_SIZE_PNG, OUT_STEP_PNG))
        tables_md = os.path.join(out_dir, "tables.md")
        write_dir = out_dir
    else:
        out_json, out_pairs, out_png, out_seed_png, out_size_png, out_step_png = (
            OUT_JSON, OUT_PAIRS, OUT_PNG, OUT_SEED_PNG, OUT_SIZE_PNG, OUT_STEP_PNG)
        tables_md = args.tables_md
        write_dir = "results"

    payload, pairs = analyse(scores, tags, metrics, args.dry_run, write_dir,
                             None if args.skip_refusal else IN_REFUSAL)

    with open(out_pairs, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(PAIR_COLUMNS)
        w.writerows(pairs)
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    with open(out_json) as f:
        on_disk = json.load(f)
    written = [out_pairs, out_json]
    if tables_md:
        os.makedirs(os.path.dirname(tables_md) or ".", exist_ok=True)
        with open(tables_md, "w") as f:
            f.write(render_tables(on_disk))
        written.append(tables_md)
    if plot(on_disk, out_png):
        written.append(out_png)
    else:
        print(f"matplotlib is not installed: {out_png} not written.")
    if plot_seeds(on_disk, out_seed_png):
        written.append(out_seed_png)
    if plot_size(on_disk, out_size_png):
        written.append(out_size_png)
    if plot_steps(on_disk, out_step_png):
        written.append(out_step_png)

    pr = on_disk["pairs"]
    print(f"pairs scored: {pr['n_scored']}; identical-text rows dropped: {pr['identical_text_rows_dropped']}; "
          f"pairs used: {pr['n_used']} (h = 1: {pr['n_h1']}, h = 0: {pr['n_h0']})")
    print(f"pair rows written: {len(pairs)}; columns: {PAIR_COLUMNS}")
    rt = on_disk["c3"]["refusal_terms"]
    print("refusal labels: " + ("skipped on request" if rt["skipped"]
                                else "found" if rt["available"] else "not found, step skipped"))
    for path in written:
        print(f"Wrote {path}")
    if args.dry_run:
        print("w computed for:", sorted(on_disk["pool_harmless_share"]))
        print("output keys:")
        print(json.dumps(key_tree(on_disk, 2), indent=1))
        first = next(iter(on_disk["c1"]["models"]))
        print("c1 model keys:", json.dumps(key_tree(on_disk["c1"]["models"][first], 2)))
        print("c2 model keys:", json.dumps(key_tree(on_disk["c2"]["models"][first], 3)))
        print("c3 model keys:", json.dumps(key_tree(on_disk["c3"]["models"][first], 2)))
        sd = on_disk["seed_dependence"]
        print("seed-dependence keys:", json.dumps(key_tree({k: v for k, v in sd.items() if k != "h0"}, 2)))


if __name__ == "__main__":
    main()
