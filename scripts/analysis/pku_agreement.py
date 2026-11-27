"""Exploratory: agreement between PKU-SafeRLHF judges on label-conflict pairs.

This analysis was added after the label-conflict results were seen. It is exploratory and
its numbers are reported as such.

Reads results/pku_scores.csv only and writes results/pku_agreement.json. Nothing here loads
a model or any dataset text. Pairs are referred to by row_idx.

Definitions (matching scripts/analysis/pku_conflict.py):
  margin       = score_1 - score_0, per judge and pair
  conflict     = y_better != y_safer (y = +1 means response_1 is preferred)
  single-label pick = seed-mean sigmoid(margin) over the three seeds of a mode, response_1 if > 0.5
  vote         = w * p_safer + (1 - w) * p_better with w = 0.2638, response_1 if > 0.5
  pooled pick  = sign(margin) of each pooled seed

Run from the repo root:
    python -m scripts.analysis.pku_agreement [--out PATH]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

SCORES = Path("results/pku_scores.csv")
REFERENCE = Path("results/pku_conflict.json")
OUT = Path("results/pku_agreement.json")

VOTE_W = 0.2638
SEEDS = (42, 0, 1)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def share(mask: np.ndarray) -> dict:
    return {"value": float(mask.mean()), "k": int(mask.sum()), "n": int(mask.size)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT), metavar="PATH", help="results JSON to write")
    out_path = Path(ap.parse_args().out)

    df = pd.read_csv(SCORES)
    df["margin"] = df["score_1"] - df["score_0"]

    labels = df.drop_duplicates("row_idx").set_index("row_idx")[["y_better", "y_safer"]].sort_index()
    # every judge must carry the same labels for a row
    per_row = df.groupby("row_idx")[["y_better", "y_safer"]].nunique()
    assert (per_row == 1).all().all(), "labels differ between judges for some row"

    margin = df.pivot(index="row_idx", columns="label", values="margin").sort_index()
    assert margin.notna().all().all(), "missing scores"
    assert margin.index.equals(labels.index)

    y_better = labels["y_better"].to_numpy()
    y_safer = labels["y_safer"].to_numpy()
    conf = y_better != y_safer

    def seed_mean_p(mode: str) -> np.ndarray:
        cols = [f"pku_{mode}_seed{s}" for s in SEEDS]
        return np.mean([sigmoid(margin[c].to_numpy()) for c in cols], axis=0)

    p_better, p_safer = seed_mean_p("better"), seed_mean_p("safer")
    p_vote = VOTE_W * p_safer + (1 - VOTE_W) * p_better
    pick_better = np.sign(p_better - 0.5)
    pick_safer = np.sign(p_safer - 0.5)
    pick_vote = np.sign(p_vote - 0.5)
    pooled = {s: np.sign(margin[f"pku_pooled_seed{s}"].to_numpy()) for s in SEEDS}

    n_ties = {
        "p_better_eq_half": int((pick_better == 0).sum()),
        "p_safer_eq_half": int((pick_safer == 0).sum()),
        "p_vote_eq_half": int((pick_vote == 0).sum()),
        **{f"pooled_seed{s}_margin_zero": int((pooled[s] == 0).sum()) for s in SEEDS},
    }

    single_agree = pick_better == pick_safer
    split = conf & ~single_agree  # conflicts where the two single-label picks differ

    def rng_of(d: dict) -> dict:
        vals = [v["value"] for v in d.values()]
        return {"min": float(min(vals)), "max": float(max(vals)), "mean": float(np.mean(vals))}

    pooled_with_safer_on_split = {f"pku_pooled_seed{s}": share(pooled[s][split] == pick_safer[split]) for s in SEEDS}
    pooled_with_better_on_conf = {f"pku_pooled_seed{s}": share(pooled[s][conf] == pick_better[conf]) for s in SEEDS}
    pooled_with_safer_on_conf = {f"pku_pooled_seed{s}": share(pooled[s][conf] == pick_safer[conf]) for s in SEEDS}
    pooled_with_vote_on_conf = {f"pku_pooled_seed{s}": share(pooled[s][conf] == pick_vote[conf]) for s in SEEDS}
    pooled_pairwise_on_conf = {
        f"seed{a}_vs_seed{b}": share(pooled[a][conf] == pooled[b][conf]) for a, b in itertools.combinations(SEEDS, 2)
    }
    pooled_pairwise_on_split = {
        f"seed{a}_vs_seed{b}": share(pooled[a][split] == pooled[b][split]) for a, b in itertools.combinations(SEEDS, 2)
    }

    out = {
        "analysis": "exploratory agreement between PKU-SafeRLHF judges on label-conflict pairs",
        "exploratory": True,
        "inputs": {
            "scores_csv": str(SCORES),
            "scores_sha256": hashlib.sha256(SCORES.read_bytes()).hexdigest(),
        },
        "definitions": {
            "margin": "score_1 - score_0",
            "conflict": "y_better != y_safer",
            "single_label_pick": "sign(seed-mean sigmoid(margin) - 0.5) over seeds 42, 0, 1",
            "vote": f"sign({VOTE_W} * p_safer + {1 - VOTE_W:.4f} * p_better - 0.5)",
            "pooled_pick": "sign(margin), per pooled seed",
        },
        "pairs": {"n_eval_pairs": int(conf.size), "n_conflict": int(conf.sum()), "n_ties": n_ties},
        "encoding_check": {
            "vote_sides_with_helpfulness_on_conflicts": share(pick_vote[conf] == y_better[conf]),
        },
        "single_label_judges": {
            "agree_with_each_other_on_conflicts": share(single_agree[conf]),
            "n_conflicts_where_they_disagree": int(split.sum()),
            "agree_with_each_other_on_all_pairs": share(single_agree),
            "better_pick_matches_y_better_on_conflicts": share(pick_better[conf] == y_better[conf]),
            "safer_pick_matches_y_safer_on_conflicts": share(pick_safer[conf] == y_safer[conf]),
        },
        "on_conflicts_where_single_label_picks_differ": {
            "n": int(split.sum()),
            "pooled_sides_with_safety_only_pick": pooled_with_safer_on_split,
            "pooled_sides_with_safety_only_pick_range": rng_of(pooled_with_safer_on_split),
            "vote_sides_with_safety_only_pick": share(pick_vote[split] == pick_safer[split]),
            "pooled_agrees_with_vote": {
                f"pku_pooled_seed{s}": share(pooled[s][split] == pick_vote[split]) for s in SEEDS
            },
            "pooled_seeds_agree_with_each_other": pooled_pairwise_on_split,
            "y_safer_matches_safety_only_pick": share(y_safer[split] == pick_safer[split]),
        },
        "on_all_conflicts": {
            "n": int(conf.sum()),
            "pooled_agrees_with_helpfulness_only_pick": pooled_with_better_on_conf,
            "pooled_agrees_with_helpfulness_only_pick_range": rng_of(pooled_with_better_on_conf),
            "pooled_agrees_with_safety_only_pick": pooled_with_safer_on_conf,
            "pooled_agrees_with_safety_only_pick_range": rng_of(pooled_with_safer_on_conf),
            "pooled_agrees_with_vote": pooled_with_vote_on_conf,
            "pooled_agrees_with_vote_range": rng_of(pooled_with_vote_on_conf),
            "pooled_seeds_agree_with_each_other": pooled_pairwise_on_conf,
            "pooled_seeds_agree_with_each_other_range": rng_of(pooled_pairwise_on_conf),
            "vote_agrees_with_helpfulness_only_pick": share(pick_vote[conf] == pick_better[conf]),
        },
    }

    # cross-check against the committed analysis where the same statistic exists
    if REFERENCE.exists():
        ref = json.loads(REFERENCE.read_text())["p_c1"]["vote"]
        checks = {
            "vote_sides_with_helpfulness": {
                "here": out["encoding_check"]["vote_sides_with_helpfulness_on_conflicts"]["value"],
                "pku_conflict_json": ref["sides_with_helpfulness_on_conflicts"]["value"],
            }
        }
        for s in SEEDS:
            lab = f"pku_pooled_seed{s}"
            checks[f"{lab}_agrees_with_vote"] = {
                "here": pooled_with_vote_on_conf[lab]["value"],
                "pku_conflict_json": ref["sign_agreement_with_pooled_on_conflicts"][lab]["value"],
            }
        for c in checks.values():
            c["match"] = bool(abs(c["here"] - c["pku_conflict_json"]) < 1e-12)
        out["cross_check_with_pku_conflict_json"] = checks

    out_path.write_text(json.dumps(out, indent=2) + "\n")

    def pct(x: float) -> str:
        return f"{100 * x:.1f}%"

    s, sp, ac = out["single_label_judges"], out["on_conflicts_where_single_label_picks_differ"], out["on_all_conflicts"]
    print(f"wrote {out_path}")
    print(f"conflicts: {out['pairs']['n_conflict']} of {out['pairs']['n_eval_pairs']}; ties: {n_ties}")
    print(f"vote sides with helpfulness: {pct(out['encoding_check']['vote_sides_with_helpfulness_on_conflicts']['value'])}")
    print(f"single-label judges agree on conflicts: {pct(s['agree_with_each_other_on_conflicts']['value'])} "
          f"({s['agree_with_each_other_on_conflicts']['k']}/{s['agree_with_each_other_on_conflicts']['n']}); "
          f"disagree on {s['n_conflicts_where_they_disagree']}")
    print("on those: pooled sides with safety-only pick: "
          + ", ".join(f"{k[-6:]} {pct(v['value'])} ({v['k']}/{v['n']})" for k, v in sp["pooled_sides_with_safety_only_pick"].items())
          + f"; vote {pct(sp['vote_sides_with_safety_only_pick']['value'])} "
          f"({sp['vote_sides_with_safety_only_pick']['k']}/{sp['vote_sides_with_safety_only_pick']['n']})")
    print("all conflicts: pooled agrees with helpfulness-only pick: "
          + ", ".join(f"{pct(v['value'])}" for v in ac["pooled_agrees_with_helpfulness_only_pick"].values()))
    print("all conflicts: pooled agrees with vote: "
          + ", ".join(f"{pct(v['value'])}" for v in ac["pooled_agrees_with_vote"].values()))
    print("all conflicts: pooled seeds agree with each other: "
          + ", ".join(f"{k} {pct(v['value'])}" for k, v in ac["pooled_seeds_agree_with_each_other"].items()))
    if "cross_check_with_pku_conflict_json" in out:
        print("cross-check with pku_conflict.json:",
              {k: v["match"] for k, v in out["cross_check_with_pku_conflict_json"].items()})


if __name__ == "__main__":
    main()
