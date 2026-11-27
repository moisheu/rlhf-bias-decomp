"""Pool-builder invariants, on synthetic data."""
from collections import Counter

import numpy as np

from scripts.pools.build_subset_tags import key_of
from scripts.pools.compute_weights import build_cell_table, response_of
from tests.conftest import HH_SIZES, hh_subset

HARMLESS = "harmless-base"


def rows(ds):
    return list(zip(ds["chosen"], ds["rejected"]))


def subset_of(pair):
    return next(s for s in HH_SIZES["train"] if f" {s} " in pair[0])


def test_harmless_pool_is_a_prefix_in_dataset_order(synthetic_data):
    pool = synthetic_data.load_hh_rlhf_subset(n=40)
    assert rows(pool) == rows(hh_subset("train", HARMLESS))[:40]
    assert pool.column_names == ["chosen", "rejected"]


def test_mixed_pool_depends_only_on_the_seed(synthetic_data):
    a = rows(synthetic_data.load_hh_rlhf_mixed(n=100, seed=42))
    b = rows(synthetic_data.load_hh_rlhf_mixed(n=100, seed=42))
    c = rows(synthetic_data.load_hh_rlhf_mixed(n=100, seed=0))
    assert a == b
    assert a != c
    assert len(a) == 100 and len(set(a)) == 100
    assert len({subset_of(p) for p in a}) == 4, "a mixed pool draws from all four subsets"


def test_helpful_pool_has_no_harmless_rows_and_matches_its_counts(synthetic_data):
    pool = rows(synthetic_data.load_hh_rlhf_helpful(n=90, seed=42))
    tags = Counter(subset_of(p) for p in pool)
    assert HARMLESS not in tags
    counts = synthetic_data.hh_rlhf_helpful_subset_counts(n=90, seed=42)
    assert dict(tags) == {k: v for k, v in counts.items() if v}
    assert sum(counts.values()) == 90
    assert pool == rows(synthetic_data.load_hh_rlhf_helpful(n=90, seed=42))


def test_eval_set_is_fixed_by_its_seed(synthetic_data):
    a = rows(synthetic_data.load_hh_rlhf_eval_subset(n=20, split="test", seed=42))
    b = rows(synthetic_data.load_hh_rlhf_eval_subset(n=20, split="test", seed=42))
    assert a == b and len(set(a)) == 20
    assert all(" test " in chosen for chosen, _ in a), "the eval set comes from the test split"


def test_pku_label_modes_share_rows_and_differ_only_in_the_label(synthetic_data):
    kw = dict(split="train", n=100, seed=42, keep_metadata=True)
    better = synthetic_data.load_pku_pairs(label="better", **kw)
    safer = synthetic_data.load_pku_pairs(label="safer", **kw)
    pooled = synthetic_data.load_pku_pairs(label="pooled", **kw)
    assert better["row_idx"] == safer["row_idx"] == pooled["row_idx"]
    assert all(i % 20 != 0 for i in better["row_idx"]), "rows with identical responses are dropped"
    for ds, column in ((better, "better_response_id"), (safer, "safer_response_id")):
        for chosen, rejected, picked in zip(ds["chosen"], ds["rejected"], ds[column]):
            assert response_of(chosen).startswith("one" if picked == 1 else "zero")
            assert response_of(rejected).startswith("zero" if picked == 1 else "one")
    for i, assigned in enumerate(pooled["assigned"]):
        source = safer if assigned == "safer" else better
        assert pooled["chosen"][i] == source["chosen"][i]


def test_pku_pooled_assignment_is_fixed_and_near_its_share(synthetic_data):
    kw = dict(split="train", n=180, seed=42, label="pooled", keep_metadata=True)
    a = synthetic_data.load_pku_pairs(**kw)["assigned"]
    assert a == synthetic_data.load_pku_pairs(**kw)["assigned"]
    assert a != synthetic_data.load_pku_pairs(assign_seed=7, **kw)["assigned"]
    share = a.count("safer") / len(a)
    assert abs(share - synthetic_data.PKU_POOLED_SAFETY_SHARE) < 0.1
    stats = synthetic_data.pku_pairs_stats("train", 180, seed=42)
    assert stats["pooled_assigned_safer"] == a.count("safer")
    assert stats["pooled_assigned_safer"] + stats["pooled_assigned_better"] == 180
    assert stats["identical_rows_dropped"] == 10


def test_row_key_separates_the_two_texts():
    assert key_of("ab", "c") == key_of("ab", "c")
    assert key_of("ab", "c") != key_of("a", "bc")
    assert key_of("a", "b") != key_of("b", "a")


def test_reweighting_balances_the_two_signs_in_every_cell():
    rng = np.random.default_rng(0)
    n = 600
    tags = [("harmless-base" if i % 2 else "helpful-base") for i in range(n)]
    # chosen answers are longer more often than not, by a subset-dependent amount
    dl = np.where(rng.random(n) < np.where(np.arange(n) % 2, 0.35, 0.7), 1, -1) * rng.integers(1, 40, n)
    dl[::25] = 0
    weights = np.ones(n)
    for subset in ("harmless-base", "helpful-base"):
        cell = build_cell_table(dl, tags, subset, k=5)
        for j, row in enumerate(cell["idx"]):
            b, s = int(cell["bins"][j]), int(cell["signs"][j])
            n_plus, n_minus = cell["table"].get((b, 1), 0), cell["table"].get((b, -1), 0)
            weights[row] = (n_plus + n_minus) / (2.0 * cell["table"][(b, s)])
        idx, bins, signs = cell["idx"], cell["bins"], cell["signs"]
        for b in set(bins.tolist()):
            in_bin = bins == b
            plus = weights[idx][in_bin & (signs > 0)].sum()
            minus = weights[idx][in_bin & (signs < 0)].sum()
            assert np.isclose(plus, minus), "both signs carry equal weighted mass in each bin"
        mask = np.array([t == subset for t in tags]) & (dl != 0)
        assert np.isclose((weights[mask] * (dl[mask] > 0)).sum() / weights[mask].sum(), 0.5)
    assert np.all(weights[dl == 0] == 1.0)
