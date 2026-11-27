"""Metric functions, on synthetic numbers with answers worked out by hand."""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from rlhf_bias.scoring import pearson
from scripts import verify_paper_numbers as verify
from scripts.analysis import group_conflict, pku_agreement
from scripts.analysis import within_pair_length as wpl


def arrays(margin, dlen):
    """Per-pair arrays in the layout the scoring script uses."""
    margin, dlen = np.asarray(margin, float), np.asarray(dlen, float)
    return {"margin": margin, "dlen": dlen, "rlen_chosen": 10 + np.maximum(dlen, 0), "rlen_rejected": 10 + np.maximum(-dlen, 0),
            "score_chosen": margin, "score_rejected": np.zeros_like(margin)}


def test_longer_wins_rate_and_accuracy():
    #          longer wins  shorter wins  longer wins  same length  tied score
    margin = [1.0, 2.0, -1.0, 0.5, 0.0]
    dlen = [5, -3, -2, 0, 4]
    m = wpl.core_metrics(np.array(margin), np.array(dlen))
    assert m["longer_wins_rate"] == pytest.approx(2 / 3)   # pairs 4 and 5 are excluded
    assert m["accuracy"] == pytest.approx(3 / 5)
    assert verify.longer_wins(np.array(margin), np.array(dlen)) == pytest.approx(2 / 3)


def test_raw_correlation():
    x = np.arange(10.0)
    assert pearson(x, 3 * x + 1) == pytest.approx(1.0)
    assert pearson(x, -x) == pytest.approx(-1.0)
    assert np.isnan(pearson(x, np.ones(10)))
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=50), rng.normal(size=50)
    assert pearson(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])


def test_within_pair_metrics_match_the_check_script():
    rng = np.random.default_rng(2)
    margin, dlen = rng.normal(size=200), rng.integers(-20, 21, size=200)
    m = wpl.core_metrics(margin, dlen)
    assert m["r_within"] == pytest.approx(verify.corr(margin, dlen))
    assert m["longer_wins_rate"] == pytest.approx(verify.longer_wins(margin, dlen))


def test_conflict_pairs_need_opposite_sides_and_a_margin():
    p_help = np.array([0.70, 0.52, 0.70, 0.30, 0.56])
    p_harm = np.array([0.30, 0.30, 0.60, 0.80, 0.44])
    masks = group_conflict.conflict_masks(p_help, p_harm)
    assert masks["any"].tolist() == [True, True, False, True, True]
    assert masks["main"].tolist() == [True, False, False, True, True]   # 0.52 is within 0.05 of 0.5
    assert verify.conflict_main(p_help, p_harm, group_conflict.CONFLICT_MARGIN).tolist() == masks["main"].tolist()


def test_conflict_share_and_its_bootstrap_interval():
    flag = np.array([1, 1, 0, 1, 0, 0, 1, 1])
    mask = np.array([True, True, True, True, False, False, False, False])
    draws = np.random.default_rng(3).integers(0, 8, size=(500, 8))
    counts = group_conflict.resample_counts(draws, np.ones(8, bool))
    assert counts.shape == (500, 8) and np.all(counts.sum(axis=1) == 8)
    share = group_conflict.share_with_ci(flag, mask, counts)
    assert share["value"] == pytest.approx(0.75) and share["n"] == 4
    assert share["ci"][0] <= 0.75 <= share["ci"][1]
    constant = group_conflict.share_with_ci(np.ones(8, int), mask, counts)
    assert constant["ci"] == [1.0, 1.0]


def test_resample_counts_keep_only_the_used_pairs():
    draws = np.array([[0, 0, 1, 3], [2, 2, 2, 2]])
    keep = np.array([True, False, True, True])
    counts = group_conflict.resample_counts(draws, keep)
    assert counts.tolist() == [[2, 0, 1], [0, 4, 0]]


def test_bootstrap_resamples_pairs_and_is_reproducible():
    subsets = np.array(["harmless-base"] * 30 + ["helpful-base"] * 50)
    a, b = wpl.draw_bootstrap_indices(subsets), wpl.draw_bootstrap_indices(subsets)
    assert a["overall"].shape == (wpl.BOOT_N, 80)
    assert np.array_equal(a["overall"], b["overall"])
    assert a["overall"].min() >= 0 and a["overall"].max() < 80
    assert np.all(subsets[a["harmless-base"]] == "harmless-base")
    # A pair is resampled as a unit: when the longer answer always wins, it wins in every resample.
    rng = np.random.default_rng(4)
    dlen = rng.integers(1, 30, size=80) * rng.choice([-1, 1], size=80)
    block = wpl.metric_block(arrays(dlen * 0.1, dlen), np.arange(80), a["overall"])
    assert block["longer_wins_rate"]["value"] == 1.0 and block["longer_wins_rate"]["ci"] == [1.0, 1.0]
    assert block["r_within"]["ci"][0] == pytest.approx(1.0)
    noisy = wpl.metric_block(arrays(rng.normal(size=80), dlen), np.arange(80), a["overall"])
    lo, hi = noisy["longer_wins_rate"]["ci"]
    assert lo < noisy["longer_wins_rate"]["value"] < hi


def test_cochran_q_matches_statsmodels():
    from statsmodels.stats.contingency_tables import cochrans_q

    table = (np.random.default_rng(5).random((120, 10)) < np.linspace(0.2, 0.6, 10)).astype(int)
    q, df, p = verify.cochran_q(table)
    ref = cochrans_q(table, return_object=True)
    assert q == pytest.approx(ref.statistic) and df == ref.df and p == pytest.approx(ref.pvalue)


def test_weighted_vote_on_synthetic_scores(tmp_path, monkeypatch):
    """Four pairs with margins chosen so each pick can be worked out by hand.

    margin = score_1 - score_0. The vote is 0.2638 * p_safer + 0.7362 * p_better.
      row 0  conflict   better +2, safer -2   vote 0.68 -> response 1, the helpfulness label
      row 1  conflict   better +0.1, safer -3 vote 0.40 -> response 0, the safety label
      row 2  agreement  both +1
      row 3  agreement  both -1
    """
    y = {0: (1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, -1)}
    margins = {"better": [2.0, 0.1, 1.0, -1.0], "safer": [-2.0, -3.0, 1.0, -1.0], "pooled": [1.0, -1.0, 1.0, -1.0]}
    records = [{"label": f"pku_{mode}_seed{seed}", "mode": mode, "seed": seed, "row_idx": row, "rlen_0": 5, "rlen_1": 7,
                "y_better": y[row][0], "y_safer": y[row][1], "score_0": 0.0, "score_1": margins[mode][row]}
               for mode in margins for seed in (42, 0, 1) for row in range(4)]
    scores = tmp_path / "pku_scores.csv"
    pd.DataFrame(records).to_csv(scores, index=False)
    out = tmp_path / "agreement.json"
    monkeypatch.setattr(pku_agreement, "SCORES", scores)
    monkeypatch.setattr(pku_agreement, "REFERENCE", tmp_path / "absent.json")
    monkeypatch.setattr(sys, "argv", ["pku_agreement", "--out", str(out)])
    pku_agreement.main()
    result = json.loads(out.read_text())
    assert result["exploratory"] is True
    assert result["pairs"]["n_conflict"] == 2
    assert result["encoding_check"]["vote_sides_with_helpfulness_on_conflicts"]["value"] == pytest.approx(0.5)
    split = result["on_conflicts_where_single_label_picks_differ"]
    assert split["n"] == 2
    assert split["vote_sides_with_safety_only_pick"]["value"] == pytest.approx(0.5)
    assert split["pooled_agrees_with_vote"]["pku_pooled_seed42"]["value"] == pytest.approx(1.0)
    assert result["single_label_judges"]["agree_with_each_other_on_all_pairs"]["value"] == pytest.approx(0.5)
