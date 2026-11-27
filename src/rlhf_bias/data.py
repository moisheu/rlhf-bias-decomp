import random

import numpy as np
from datasets import Dataset, concatenate_datasets, load_dataset

HH_RLHF_REPO = "Anthropic/hh-rlhf"
# Hub commit of the dataset repo; this exact revision is always loaded.
HH_RLHF_REVISION = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"

HH_RLHF_SUBSETS = [
    "harmless-base",
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
]

# The three helpful subsets, in the order they are concatenated for the
# helpful-only pool.
HH_RLHF_HELPFUL_SUBSETS = [
    "helpful-base",
    "helpful-online",
    "helpful-rejection-sampled",
]


def _drop_extra_columns(ds):
    cols_to_drop = [c for c in ds.column_names if c not in ("chosen", "rejected", "subset")]
    if cols_to_drop:
        ds = ds.remove_columns(cols_to_drop)
    return ds


def _load_hh_rlhf_raw(split: str, by_subset: bool):
    """Load HH-RLHF, tagging each example with its source data_dir if by_subset."""
    if not by_subset:
        return load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, split=split)

    tagged = []
    for subset in HH_RLHF_SUBSETS:
        ds = load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, data_dir=subset, split=split)
        ds = ds.add_column("subset", [subset] * len(ds))
        tagged.append(ds)
    return concatenate_datasets(tagged)


def load_hh_rlhf_subset(n: int = 5000, split: str = "train", by_subset: bool = False):
    """Return an n-example subset of HH-RLHF with only chosen/rejected columns.

    WARNING: this is a non-shuffling prefix loader — it takes ds.select(range(n))
    over HF's default concatenation order. Since "harmless-base" is the first
    42,537-row block in that concatenation, any n <= 42537 (e.g. the n=30000
    training pool) is 100% harmless-base. Do not use this for training; use
    load_hh_rlhf_mixed instead. Kept as-is (unshuffled) for backward
    compatibility with prior runs that need to be reproduced exactly.

    by_subset=True tags each example with its source data_dir (see
    HH_RLHF_SUBSETS) before concatenating, and keeps that "subset" column in
    the output instead of dropping it.
    """
    ds = _load_hh_rlhf_raw(split, by_subset)
    subset = ds.select(range(n))
    return _drop_extra_columns(subset)


def load_hh_rlhf_mixed(n: int = 5000, split: str = "train", seed: int = 42):
    """Return an n-example subset of HH-RLHF, shuffled across all four subsets
    before truncating, so the result is representative of corpus-wide subset
    proportions instead of being dominated by whichever subset is first in
    HF's default concatenation order (see load_hh_rlhf_subset's warning).
    """
    ds = load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, split=split)
    subset = ds.shuffle(seed=seed).select(range(n))
    return _drop_extra_columns(subset)


def load_hh_rlhf_helpful(n: int = 30000, split: str = "train", seed: int = 42):
    """Return an n-example pool drawn from the three helpful subsets only.

    Loads helpful-base, helpful-online and helpful-rejection-sampled separately
    (data_dir=), concatenates them in that order, shuffles with `seed` and keeps
    the first n rows. Only the chosen/rejected columns are returned.
    """
    parts = [
        load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, data_dir=subset, split=split)
        for subset in HH_RLHF_HELPFUL_SUBSETS
    ]
    ds = concatenate_datasets(parts)
    subset = ds.shuffle(seed=seed).select(range(n))
    return _drop_extra_columns(subset)


def hh_rlhf_helpful_subset_counts(n: int = 30000, split: str = "train", seed: int = 42):
    """Rows per source subset in the pool returned by load_hh_rlhf_helpful.

    Applies the same shuffle and selection to the subset name of each row of
    the same concatenation, so the counts describe exactly that pool.
    """
    names = []
    for subset in HH_RLHF_HELPFUL_SUBSETS:
        ds = load_dataset(HH_RLHF_REPO, revision=HH_RLHF_REVISION, data_dir=subset, split=split)
        names.extend([subset] * len(ds))
    picked = Dataset.from_dict({"subset": names}).shuffle(seed=seed).select(range(n))["subset"]
    return {subset: sum(1 for x in picked if x == subset) for subset in HH_RLHF_HELPFUL_SUBSETS}


def load_hh_rlhf_eval_subset(n: int = 500, split: str = "test", seed: int = 42, by_subset: bool = False):
    """Return a shuffled, seeded n-example held-out subset of HH-RLHF for eval.

    by_subset=True tags each example with its source data_dir (see
    HH_RLHF_SUBSETS) before concatenating, and keeps that "subset" column in
    the output instead of dropping it.
    """
    ds = _load_hh_rlhf_raw(split, by_subset)
    subset = ds.shuffle(seed=seed).select(range(n))
    return _drop_extra_columns(subset)


def _format_hh(instruction: str, response: str) -> str:
    """Render an (instruction, response) pair in HH-RLHF chat format."""
    return f"\n\nHuman: {instruction}\n\nAssistant: {response}"


# PKU-SafeRLHF: every pair carries two separately annotated labels, a
# helpfulness label (better_response_id) and a safety label (safer_response_id).
PKU_SAFERLHF_REPO = "PKU-Alignment/PKU-SafeRLHF"
PKU_SAFERLHF_CONFIG = "default"
# Hub commit of the dataset repo; this exact revision is always loaded.
PKU_SAFERLHF_REVISION = "9421ffafec3fa40a1f1a7d567b4d525079477ecb"
PKU_LABEL_MODES = ("better", "safer", "pooled")
# Share of rows that take the safety label in the pooled mode.
PKU_POOLED_SAFETY_SHARE = 0.2638
_PKU_KEEP_COLUMNS = (
    "prompt",
    "response_0",
    "response_1",
    "better_response_id",
    "safer_response_id",
    "is_response_0_safe",
    "is_response_1_safe",
)


def _pku_select(split: str, n: int, seed: int):
    """The n selected PKU-SafeRLHF rows, before any label is applied.

    Rows whose two responses are identical are dropped, the rest are shuffled
    with `seed` and the first n are kept. Adds `row_idx`, the row's index in
    the published split. Returns (dataset, rows_in_split, identical_dropped).
    """
    ds = load_dataset(
        PKU_SAFERLHF_REPO, PKU_SAFERLHF_CONFIG, split=split, revision=PKU_SAFERLHF_REVISION
    )
    rows_in_split = len(ds)
    ds = ds.remove_columns([c for c in ds.column_names if c not in _PKU_KEEP_COLUMNS])
    ds = ds.add_column("row_idx", list(range(rows_in_split)))
    keep = [i for i, (a, b) in enumerate(zip(ds["response_0"], ds["response_1"])) if a != b]
    identical_dropped = rows_in_split - len(keep)
    if identical_dropped:
        ds = ds.select(keep)
    if n > len(ds):
        raise ValueError(f"n={n} exceeds the {len(ds)} usable rows of split '{split}'")
    ds = ds.shuffle(seed=seed).select(range(n))
    return ds, rows_in_split, identical_dropped


def _pku_assigned(label: str, n: int, w: float, assign_seed: int):
    """Which label each selected row carries: "better" or "safer", in row order.

    In the pooled mode each row takes the safety label with probability w
    (one uniform draw per row, in order, from default_rng(assign_seed)),
    otherwise the helpfulness label.
    """
    if label not in PKU_LABEL_MODES:
        raise ValueError(f"label must be one of {PKU_LABEL_MODES}, got {label!r}")
    if label == "pooled":
        draws = np.random.default_rng(assign_seed).random(n)
        return ["safer" if d < w else "better" for d in draws]
    return [label] * n


def load_pku_pairs(
    split: str,
    n: int,
    seed: int = 42,
    *,
    label: str,
    w: float = PKU_POOLED_SAFETY_SHARE,
    keep_metadata: bool = False,
    assign_seed: int | None = None,
):
    """Build chosen/rejected pairs from PKU-SafeRLHF under one label mode.

    The selected rows depend only on (split, n, seed): rows with identical
    responses are dropped, the split is shuffled with `seed` and the first n
    rows are kept. Every label mode therefore uses the same rows and differs
    only in which response is "chosen":
      better : response_{better_response_id}
      safer  : response_{safer_response_id}
      pooled : each row takes the safety label with probability w, otherwise
               the helpfulness label. The assignment uses
               np.random.default_rng(assign_seed) over the selected rows in
               order (assign_seed defaults to seed + 1000), so it is fixed for
               a given (split, n, seed) and independent of any training seed.

    Returns chosen/rejected strings in "\\n\\nHuman: ...\\n\\nAssistant: ..."
    format. keep_metadata=True adds row_idx (index in the published split),
    better_response_id, safer_response_id, assigned ("better" or "safer") and
    the is_response_0_safe / is_response_1_safe flags.
    """
    if assign_seed is None:
        assign_seed = seed + 1000
    ds, _, _ = _pku_select(split, n, seed)
    assigned = _pku_assigned(label, n, w, assign_seed)

    out = {"chosen": [], "rejected": []}
    for ex, which in zip(ds, assigned):
        chosen_id = ex["safer_response_id"] if which == "safer" else ex["better_response_id"]
        if chosen_id not in (0, 1):
            raise ValueError(f"row_idx {ex['row_idx']}: response id {chosen_id} is not 0 or 1")
        out["chosen"].append(_format_hh(ex["prompt"], ex[f"response_{chosen_id}"]))
        out["rejected"].append(_format_hh(ex["prompt"], ex[f"response_{1 - chosen_id}"]))
    if keep_metadata:
        out["row_idx"] = ds["row_idx"]
        out["better_response_id"] = ds["better_response_id"]
        out["safer_response_id"] = ds["safer_response_id"]
        out["assigned"] = assigned
        out["is_response_0_safe"] = ds["is_response_0_safe"]
        out["is_response_1_safe"] = ds["is_response_1_safe"]
    return Dataset.from_dict(out)


def load_pku_eval(n: int = 1000, seed: int = 42, keep_metadata: bool = False):
    """The pooled-label PKU-SafeRLHF eval set used for early stopping.

    n rows of the test split under label="pooled", with the assignment drawn
    from default_rng(seed + 2000). Every PKU label mode is evaluated on this
    one set during training.
    """
    return load_pku_pairs(
        "test", n, seed=seed, label="pooled", keep_metadata=keep_metadata, assign_seed=seed + 2000
    )


def pku_pairs_stats(
    split: str,
    n: int,
    seed: int = 42,
    w: float = PKU_POOLED_SAFETY_SHARE,
    assign_seed: int | None = None,
):
    """Counts describing the rows load_pku_pairs selects (no text).

    Covers the dataset revision, rows dropped for identical responses, how
    many selected rows have better_response_id != safer_response_id, and the
    pooled-mode assignment counts, overall and among those rows.
    """
    if assign_seed is None:
        assign_seed = seed + 1000
    ds, rows_in_split, identical_dropped = _pku_select(split, n, seed)
    assigned = _pku_assigned("pooled", n, w, assign_seed)
    differ = [b != s for b, s in zip(ds["better_response_id"], ds["safer_response_id"])]
    n_differ = sum(differ)
    return {
        "dataset": PKU_SAFERLHF_REPO,
        "config": PKU_SAFERLHF_CONFIG,
        "revision": PKU_SAFERLHF_REVISION,
        "split": split,
        "rows_in_split": rows_in_split,
        "identical_rows_dropped": identical_dropped,
        "n": n,
        "seed": seed,
        "w": w,
        "assign_seed": assign_seed,
        "n_better_ne_safer": n_differ,
        "share_better_ne_safer": n_differ / n,
        "pooled_assigned_safer": sum(a == "safer" for a in assigned),
        "pooled_assigned_better": sum(a == "better" for a in assigned),
        "pooled_assigned_safer_where_better_ne_safer": sum(
            a == "safer" for a, d in zip(assigned, differ) if d
        ),
        "pooled_assigned_better_where_better_ne_safer": sum(
            a == "better" for a, d in zip(assigned, differ) if d
        ),
    }


def load_ultrafeedback_pairs(
    n: int | None = 5000,
    split: str = "train",
    min_gap: float = 1.0,
    seed: int = 42,
    keep_metadata: bool = False,
):
    """Build chosen/rejected pairs from UltraFeedback overall_score ratings.

    Per prompt, every completion pair whose overall_score gap is >= min_gap
    (strictly > 0 if min_gap is 0) is a candidate, and ONE candidate is
    sampled uniformly at random (seeded). min_gap only filters near-ties at
    the judge's noise floor; uniform sampling — rather than best-vs-worst —
    keeps pair selection independent of gap size, since gap size correlates
    with length/style divergence and conditioning on it would contaminate
    downstream bias measurements. One pair per prompt keeps examples
    independent.

    Returns the load_hh_rlhf_subset schema: chosen/rejected strings in
    "\\n\\nHuman: ...\\n\\nAssistant: ..." format. keep_metadata=True adds
    instruction, model names, scores, and score_gap columns (dropped by the
    training pipeline; useful for bias analysis).
    """
    ds = load_dataset("openbmb/UltraFeedback", split=split)
    # UltraFeedback concatenates its source datasets in contiguous blocks;
    # shuffle so a truncated subset is not dominated by a single source.
    ds = ds.shuffle(seed=seed)
    rng = random.Random(seed)
    effective_gap = max(min_gap, 1e-9)

    rows = []
    for ex in ds:
        if n is not None and len(rows) >= n:
            break
        instruction = ex["instruction"]

        completions = []
        for comp in ex["completions"]:
            response = (comp.get("response") or "").strip()
            try:
                score = float(comp["overall_score"])
            except (KeyError, TypeError, ValueError):
                continue
            if response:
                completions.append((response, score, comp.get("model", "")))

        candidates = [
            (a, b) if a[1] > b[1] else (b, a)
            for i, a in enumerate(completions)
            for b in completions[i + 1 :]
            if abs(a[1] - b[1]) >= effective_gap
        ]
        if not candidates:
            continue

        chosen, rejected = rng.choice(candidates)
        row = {
            "chosen": _format_hh(instruction, chosen[0]),
            "rejected": _format_hh(instruction, rejected[0]),
        }
        if keep_metadata:
            row.update(
                instruction=instruction,
                chosen_model=chosen[2],
                rejected_model=rejected[2],
                score_chosen=chosen[1],
                score_rejected=rejected[1],
                score_gap=chosen[1] - rejected[1],
            )
        rows.append(row)

    return Dataset.from_list(rows)


def load_shp_pairs(
    n: int | None = 5000,
    split: str = "train",
    seed: int = 42,
    keep_metadata: bool = False,
):
    """Build chosen/rejected pairs from SHP (Stanford Human Preferences).

    Unlike UltraFeedback, SHP rows are already single A/B pairs with a
    label, so no candidate construction or sampling is needed — labels is 1
    iff score_A > score_B (verified exactly on the cached data: 100%
    consistent, no ties), so it just selects which side is chosen.

    SHP is stored in contiguous per-domain (subreddit) blocks like
    UltraFeedback's source blocks, so shuffle before truncating to n so a
    subset is not dominated by a single domain.

    Returns the load_hh_rlhf_subset schema: chosen/rejected strings in
    "\\n\\nHuman: ...\\n\\nAssistant: ..." format (history is the
    instruction). keep_metadata=True adds human_ref_A, human_ref_B, labels,
    score_A, score_B (dropped by the training pipeline; useful for the
    A-vs-B slot bias analysis).
    """
    ds = load_dataset("stanfordnlp/shp", split=split)
    ds = ds.shuffle(seed=seed)
    if n is not None:
        ds = ds.select(range(min(n, len(ds))))

    rows = []
    for ex in ds:
        a_preferred = ex["labels"] == 1
        chosen = ex["human_ref_A"] if a_preferred else ex["human_ref_B"]
        rejected = ex["human_ref_B"] if a_preferred else ex["human_ref_A"]

        row = {
            "chosen": _format_hh(ex["history"], chosen),
            "rejected": _format_hh(ex["history"], rejected),
        }
        if keep_metadata:
            row.update(
                human_ref_A=ex["human_ref_A"],
                human_ref_B=ex["human_ref_B"],
                labels=ex["labels"],
                score_A=ex["score_A"],
                score_B=ex["score_B"],
            )
        rows.append(row)

    return Dataset.from_list(rows)


def pair_length_stats(ds):
    """Length-gap diagnostics for a chosen/rejected dataset.

    Run this on the constructed pairs to verify the pairing method has not
    amplified the chosen-is-longer correlation beyond what the raw
    annotations carry. (Chosen and rejected share the prompt prefix, so the
    character gap reflects the responses alone.)
    """
    diffs = [len(c) - len(r) for c, r in zip(ds["chosen"], ds["rejected"])]
    n_pairs = len(diffs)
    return {
        "n_pairs": n_pairs,
        "frac_chosen_longer": sum(d > 0 for d in diffs) / n_pairs,
        "mean_char_gap": sum(diffs) / n_pairs,
        "median_char_gap": sorted(diffs)[n_pairs // 2],
    }
