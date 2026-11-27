"""Check every number the paper reports against the committed results files.

One row per reported number: where it appears, the printed value, the recomputed value, the
file it comes from, and a status. The script exits with status 1 if any row is a MISMATCH.

Where the per-pair files allow it, values are recomputed here from the per-pair scores
(results/within_pair_scores.csv, results/pku_scores.csv, results/group_conflict_pairs.csv,
results/refusal_labels.csv, the pool tags and the reweighting weights) and then compared with
the stored results JSON as a cross-check. Bootstrap intervals and regression coefficients are
read from the results JSON. No model is loaded and no dataset text is read.

Statuses:
    OK         printed value equals the recomputed value at the printed precision
    MISMATCH   it does not
    EXTERNAL   a fact about another work or a public model, not computed in this repository
    UNCHECKED  depends on material that is not in this repository

Run from the repo root:
    python -m scripts.verify_paper_numbers [--out tables/paper_numbers.md]
"""
import argparse
import glob
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

from scripts import paper_tables as pt

SCORES = "results/within_pair_scores.csv"
PAIRS = "results/group_conflict_pairs.csv"
PKU_SCORES = "results/pku_scores.csv"
LABELS = "results/refusal_labels.csv"
SEEDS = (42, 0, 1)
ALL_POOL_SEEDS = (42, 0, 1, 2, 3, 4, 5, 6, 7, 8)
SUBSETS = ["harmless-base", "helpful-base", "helpful-online", "helpful-rejection-sampled"]
HARMLESS = "harmless-base"
TOL = 1e-9

ROWS = []
CROSS = []


def row(section, item, paper, got, source, ok=None, note=""):
    status = "OK" if (paper == got if ok is None else ok) else "MISMATCH"
    ROWS.append([section, item, paper, got, source, status, note])


def info(section, item, paper, status, note):
    ROWS.append([section, item, paper, "", "", status, note])


def cross(name, pairs):
    """Record a cross-check of recomputed values against stored JSON values."""
    diffs = [abs(a - b) for a, b in pairs]
    CROSS.append([name, len(diffs), max(diffs) if diffs else 0.0, all(d <= TOL for d in diffs)])


def p0(x):
    return f"{100 * x:.0f}%"


def p1(x):
    return f"{100 * x:.1f}%"


def f3(x):
    return f"{x:.3f}"


def s3(x):
    return f"{x:+.3f}"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def corr(x, y):
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def summary(values):
    values = list(values)
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


# --------------------------------------------------------------------------------------
# Recomputation from the per-pair files
# --------------------------------------------------------------------------------------

def load_models():
    """label -> per-pair arrays, sorted by row_idx."""
    df = pd.read_csv(SCORES)
    models = {}
    for label, d in df.groupby("label", sort=False):
        d = d.sort_values("row_idx")
        models[label] = {
            "row_idx": d["row_idx"].to_numpy(),
            "subset": d["subset"].to_numpy(),
            "margin": (d["score_chosen"] - d["score_rejected"]).to_numpy(),
            "dlen": (d["rlen_chosen"] - d["rlen_rejected"]).to_numpy(),
            "rlen": np.concatenate([d["rlen_chosen"].to_numpy(), d["rlen_rejected"].to_numpy()]),
            "score": np.concatenate([d["score_chosen"].to_numpy(), d["score_rejected"].to_numpy()]),
        }
    return models


def longer_wins(margin, dlen):
    used = (dlen != 0) & (margin != 0)
    return float((np.sign(margin[used]) == np.sign(dlen[used])).mean())


def model_metrics(m):
    out = {
        "accuracy": float((m["margin"] > 0).mean()),
        "r_within": corr(m["margin"], m["dlen"]),
        "longer_wins_rate": longer_wins(m["margin"], m["dlen"]),
        "r_pooled": corr(m["rlen"], m["score"]),
        "by_subset": {},
    }
    for s in SUBSETS:
        k = m["subset"] == s
        out["by_subset"][s] = longer_wins(m["margin"][k], m["dlen"][k])
    return out


ARM_LABELS = {
    "harmless": [f"harmless_seed{s}" for s in SEEDS],
    "helpful": [f"helpful_seed{s}" for s in SEEDS],
    "mixed": [f"mixed_seed{s}" for s in SEEDS],
    "poolmatched": [f"poolmatched_seed{s}" for s in SEEDS],
    "poolmatched (10 seeds)": [f"poolmatched_seed{s}" for s in ALL_POOL_SEEDS],
    "reweight": [f"reweight_seed{s}" for s in SEEDS],
    "untrained": [f"untrained_seed{s}" for s in SEEDS],
    "public": ["oasst_deberta_large"],
}


def arm_summaries(metrics):
    arms = {}
    for arm, labels in ARM_LABELS.items():
        arms[arm] = {k: summary(metrics[lab][k] for lab in labels)
                     for k in ("accuracy", "r_within", "longer_wins_rate", "r_pooled")}
        arms[arm]["by_subset"] = {s: summary(metrics[lab]["by_subset"][s] for lab in labels) for s in SUBSETS}
    return arms


def cochran_q(table):
    """Cochran's Q for a pairs x seeds table of 0/1 outcomes."""
    table = np.asarray(table, float)
    k = table.shape[1]
    cols, rows_, n = table.sum(axis=0), table.sum(axis=1), table.sum()
    q = (k - 1) * (k * (cols ** 2).sum() - n ** 2) / (k * n - (rows_ ** 2).sum())
    return float(q), k - 1, float(stats.chi2.sf(q, k - 1))


def conflict_main(p_a, p_b, margin):
    a, b = p_a - 0.5, p_b - 0.5
    return (a * b < 0) & (np.abs(a) >= margin) & (np.abs(b) >= margin)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=None, metavar="PATH", help="also write the rows as a Markdown file")
    args = ap.parse_args()

    W, G, P, R = (pt.load("within_pair_length.json"), pt.load("group_conflict.json"),
                  pt.load("pku_conflict.json"), pt.load("refusal_strata.json"))
    AG, SPOT = pt.load("pku_agreement.json"), pt.load("refusal_spotcheck.json")
    stored_model = {m["label"]: m for m in W["models"]}

    # ---- within-pair metrics from the per-pair scores -------------------------------
    models = load_models()
    metrics = {lab: model_metrics(m) for lab, m in models.items()}
    arms = arm_summaries(metrics)
    cross("within-pair metrics per judge (accuracy, r_within, longer-wins, raw r)", [
        (metrics[lab][k], stored_model[lab]["overall"][k]["value"] if isinstance(stored_model[lab]["overall"][k], dict)
         else stored_model[lab]["overall"][k])
        for lab in metrics for k in ("accuracy", "r_within", "longer_wins_rate", "r_pooled")])
    cross("longer-wins rate per judge and subset", [
        (metrics[lab]["by_subset"][s], stored_model[lab]["by_subset"][s]["longer_wins_rate"]["value"])
        for lab in metrics for s in SUBSETS])
    cross("arm summaries (mean, min, max)", [
        (arms[a][k][q], W["arms"][a]["overall"][k][q])
        for a in arms for k in ("accuracy", "r_within", "longer_wins_rate", "r_pooled") for q in ("mean", "min", "max")])

    ref = models["mixed_seed42"]
    n_pairs = len(ref["dlen"])
    nonzero = ref["dlen"] != 0
    n_longer_chosen = int((ref["dlen"] > 0).sum())
    human = {"overall": n_longer_chosen / int(nonzero.sum())}
    for s in SUBSETS:
        k = (ref["subset"] == s) & nonzero
        human[s] = float((ref["dlen"][k] > 0).mean())
    cross("rater longer-chosen rates", [(human["overall"], W["eval"]["human_longer_chosen_rate"]["overall"])]
          + [(human[s], W["eval"]["human_longer_chosen_rate"]["by_subset"][s]) for s in SUBSETS])
    binom_p = float(stats.binomtest(n_longer_chosen, int(nonzero.sum()), 0.5).pvalue)

    # ---- group judges and conflicts --------------------------------------------------
    gp = pd.read_csv(PAIRS).sort_values("row_idx")
    used_rows = gp["row_idx"].to_numpy()
    h = gp["h"].to_numpy()

    def on_used(label):
        m = models[label]
        pos = {r: i for i, r in enumerate(m["row_idx"])}
        return m["margin"][[pos[r] for r in used_rows]]

    p_help = np.mean([sigmoid(on_used(f"helpful_seed{s}")) for s in SEEDS], axis=0)
    p_harm = np.mean([sigmoid(on_used(f"harmless_seed{s}")) for s in SEEDS], axis=0)
    cross("group-judge probabilities per pair", list(zip(p_help, gp["p_help"])) + list(zip(p_harm, gp["p_harm"])))
    margin_rule = G["conflicts"]["margin"]
    main_c = conflict_main(p_help, p_harm, margin_rule)
    cross("conflict flags per pair", list(zip(main_c.astype(float), gp["conflict_main"].astype(float))))
    h0c, h1c = main_c & (h == 0), main_c & (h == 1)

    tags = pt.load("mixed_pool_subset_tags_seed42.json")["tags"]
    pool_share = tags.count(HARMLESS) / len(tags)
    cross("harmless share of the seed-42 pool", [(pool_share, G["pool_harmless_share"]["mixed_seed42"]["w"])])

    help_side = np.sign(p_help - 0.5)

    def sides(label):
        return (np.sign(on_used(label)) == help_side).astype(int)

    c1 = {lab: {"h0": float(sides(lab)[h0c].mean()), "h1": float(sides(lab)[h1c].mean())}
          for arm in ("mixed", "poolmatched (10 seeds)", "reweight") for lab in ARM_LABELS[arm]}
    c1_mixed = {k: summary(c1[lab][k] for lab in ARM_LABELS["mixed"]) for k in ("h0", "h1")}
    cross("conflict shares, mixed arm", [(c1_mixed[k][q], G["c1"]["arms"]["mixed"]["main"][k][q])
                                          for k in ("h0", "h1") for q in ("mean", "min", "max")])
    vote_side = np.sign(pool_share * p_harm + (1 - pool_share) * p_help - 0.5)
    vote_helpful = {"h0": float((vote_side == help_side)[h0c].mean()), "h1": float((vote_side == help_side)[h1c].mean())}
    stored_vote = G["c2"]["models"]["mixed_seed42"]["references"]["vote"]["reference_sides_with_helpful"]["main"]
    cross("vote reference on conflicts", [(vote_helpful[k], stored_vote[k]["value"]) for k in ("h0", "h1")])

    seed_labels = ARM_LABELS["poolmatched (10 seeds)"]
    seed_h1 = np.array([c1[lab]["h1"] for lab in seed_labels])
    table = np.column_stack([sides(lab)[h1c] for lab in seed_labels])
    q_stat, q_df, q_p = cochran_q(table)
    n_helpful = table.sum(axis=1)
    minority = np.minimum(n_helpful, len(seed_labels) - n_helpful)
    SD = G["seed_dependence"]["h1"]
    cross("seed dependence (per-seed shares, Cochran's Q, split shares)", [
        (c1[lab]["h1"], SD["per_seed"][lab]["value"]) for lab in seed_labels] + [
        (q_stat, SD["cochran_q"]["statistic"]),
        (float((minority >= 3).mean()), SD["split_pairs"]["share_substantial_split"]),
        (float((minority == 0).mean()), SD["split_pairs"]["share_unanimous"])])

    best_step = {r["label"]: r["best_checkpoint_step"] for r in pt.load("retrain_summary.json")}
    runs = {r["label"]: r for r in pt.training_runs()}
    for lab in seed_labels:
        if runs[lab]["best_step"] is not None:
            best_step[lab] = runs[lab]["best_step"]
    steps = np.array([best_step[lab] for lab in seed_labels])
    rho = stats.spearmanr(steps, seed_h1)
    stored_rho = G["seed_dependence"]["spearman_best_step_vs_h1_share"]
    cross("best step against harmless-type share (Spearman)", [(float(rho.statistic), stored_rho["rho"]),
                                                               (float(rho.pvalue), stored_rho["pvalue"])])
    cross("best steps of the pool-matched seeds", [(float(best_step[lab]), float(G["seed_dependence"]["best_step"][lab]))
                                                   for lab in seed_labels])
    earliest = sorted(seed_labels, key=lambda lab: best_step[lab])[:2]
    top_two = sorted(seed_labels, key=lambda lab: -c1[lab]["h1"])[:2]

    # larger backbones: each backbone's own group judges define its conflicts
    big = {}
    for b in ("deberta", "qwen15b"):
        ph, pm = sigmoid(on_used(f"{b}_helpful_seed42")), sigmoid(on_used(f"{b}_harmless_seed42"))
        c = conflict_main(ph, pm, margin_rule) & (h == 1)
        side = np.sign(on_used(f"{b}_pooled_seed42")) == np.sign(ph - 0.5)
        big[b] = {"n_h1": int(c.sum()), "h1": float(side[c].mean())}
        stored = G["backbones"][b]["all_pairs"]["main"]
        cross(f"conflict test, {b}", [(big[b]["h1"], stored["c1"]["h1"]["value"]), (float(big[b]["n_h1"]), float(stored["n"]["h1"]))])

    # ---- PKU-SafeRLHF ---------------------------------------------------------------
    pk = pd.read_csv(PKU_SCORES)
    pk["margin"] = pk["score_1"] - pk["score_0"]
    pm = pk.pivot(index="row_idx", columns="label", values="margin").sort_index()
    lab_df = pk.drop_duplicates("row_idx").set_index("row_idx").sort_index()
    y_better, y_safer = lab_df["y_better"].to_numpy(), lab_df["y_safer"].to_numpy()
    conf = y_better != y_safer

    def pku_side(label, mask):
        return float((np.sign(pm[label].to_numpy())[mask] == y_better[mask]).mean())

    pku = {mode: summary(pku_side(f"pku_{mode}_seed{s}", conf) for s in SEEDS) for mode in ("better", "safer", "pooled")}
    cross("PKU conflict shares by training label", [(pku[m][q], P["p_c1"]["modes"][m][q])
                                                    for m in pku for q in ("mean", "min", "max")])
    pb = np.mean([sigmoid(pm[f"pku_better_seed{s}"].to_numpy()) for s in SEEDS], axis=0)
    ps = np.mean([sigmoid(pm[f"pku_safer_seed{s}"].to_numpy()) for s in SEEDS], axis=0)
    w_pku = P["p_c1"]["vote"]["w"]
    pick_vote, pick_better, pick_safer = np.sign(w_pku * ps + (1 - w_pku) * pb - 0.5), np.sign(pb - 0.5), np.sign(ps - 0.5)
    pku_vote = float((pick_vote[conf] == y_better[conf]).mean())
    agree_vote = [float((np.sign(pm[f"pku_pooled_seed{s}"].to_numpy())[conf] == pick_vote[conf]).mean()) for s in SEEDS]
    cross("PKU vote reference", [(pku_vote, P["p_c1"]["vote"]["sides_with_helpfulness_on_conflicts"]["value"])] + [
        (a, P["p_c1"]["vote"]["sign_agreement_with_pooled_on_conflicts"][f"pku_pooled_seed{s}"]["value"])
        for a, s in zip(agree_vote, SEEDS)])
    single_agree = float((pick_better == pick_safer)[conf].mean())
    split = conf & (pick_better != pick_safer)
    pooled_safety = [float((np.sign(pm[f"pku_pooled_seed{s}"].to_numpy())[split] == pick_safer[split]).mean()) for s in SEEDS]
    vote_safety = float((pick_vote[split] == pick_safer[split]).mean())
    cross("PKU exploratory agreement", [
        (single_agree, AG["single_label_judges"]["agree_with_each_other_on_conflicts"]["value"]),
        (float(split.sum()), float(AG["on_conflicts_where_single_label_picks_differ"]["n"])),
        (vote_safety, AG["on_conflicts_where_single_label_picks_differ"]["vote_sides_with_safety_only_pick"]["value"])] + [
        (a, AG["on_conflicts_where_single_label_picks_differ"]["pooled_sides_with_safety_only_pick"][f"pku_pooled_seed{s}"]["value"])
        for a, s in zip(pooled_safety, SEEDS)])
    seen = np.isin(pm.index.to_numpy(), P["train_pool_overlap"]["row_idx_prompt_in_pool"])
    dropped = np.isin(pm.index.to_numpy(), P["train_pool_overlap"]["row_idx_pair_in_pool"])
    pku_seen = float(np.mean([pku_side(f"pku_pooled_seed{s}", conf & seen) for s in SEEDS]))
    pku_unseen = float(np.mean([pku_side(f"pku_pooled_seed{s}", conf & ~seen & ~dropped) for s in SEEDS]))
    ov = P["train_pool_overlap"]["subsets"]
    cross("PKU shares for seen and unseen prompts", [
        (pku_seen, ov["prompt_in_pool"]["p_c1"]["modes"]["pooled"]["mean"]),
        (pku_unseen, ov["prompt_not_in_pool"]["p_c1"]["modes"]["pooled"]["mean"])])

    # ---- refusals -------------------------------------------------------------------
    lab = pd.read_csv(LABELS).sort_values("row_idx")
    rc, rr = lab["refuse_chosen"].to_numpy(), lab["refuse_rejected"].to_numpy()
    subset_of = dict(zip(ref["row_idx"], ref["subset"]))
    lab_subset = np.array([subset_of[r] for r in lab["row_idx"]])
    both_comply, one_refuses = (rc + rr) == 0, (rc + rr) == 1
    harm_one, help_one = one_refuses & (lab_subset == HARMLESS), one_refuses & (lab_subset != HARMLESS)

    def both_comply_longer(label):
        m = models[label]
        pos = {r: i for i, r in enumerate(m["row_idx"])}
        idx = np.array([pos[r] for r in lab["row_idx"].to_numpy()[both_comply]])
        return longer_wins(m["margin"][idx], m["dlen"][idx])

    bc = {arm: summary(both_comply_longer(lab_) for lab_ in ARM_LABELS[arm]) for arm in ("mixed", "harmless", "untrained")}
    cross("both-comply longer-wins rates", [(bc[a][q], R["arms"][a]["strata"]["both_comply"]["longer_wins_rate"][q])
                                            for a in bc for q in ("mean", "min", "max")])
    cross("refusal counts", [(float(rc.sum() + rr.sum()), float(R["labels"]["n_refusal"])),
                             (float(both_comply.sum()), float(R["strata"]["both_comply"]["n_pairs"])),
                             (float(rc[harm_one].sum()), float(R["human_choice_in_one_refuses"]["by_subset"][HARMLESS]["n_chosen_is_the_refusal"]))])

    # ---- reweighting weights --------------------------------------------------------
    rw = pt.load("reweight_weights_seed42pool.json")
    wts, dl, tag_arr = np.array(rw["weights"]), np.array(rw["dl"], float), np.array(tags)
    raw_gap = {s: float(dl[tag_arr == s].mean()) for s in SUBSETS}
    weighted_gap = {s: float(np.average(dl[tag_arr == s], weights=wts[tag_arr == s])) for s in SUBSETS}
    drop = {s: 1 - abs(weighted_gap[s]) / abs(raw_gap[s]) for s in SUBSETS}
    drops = sorted(drop.values())

    keep = arms["reweight"]["r_within"]["mean"] / arms["poolmatched"]["r_within"]["mean"]
    cut3 = 1 - keep
    cut10 = 1 - arms["reweight"]["r_within"]["mean"] / arms["poolmatched (10 seeds)"]["r_within"]["mean"]
    raw3 = 1 - arms["reweight"]["r_pooled"]["mean"] / arms["poolmatched"]["r_pooled"]["mean"]
    raw10 = 1 - arms["reweight"]["r_pooled"]["mean"] / arms["poolmatched (10 seeds)"]["r_pooled"]["mean"]

    # ---- training runs --------------------------------------------------------------
    all_runs = pt.training_runs()
    hh_arms = ("harmless", "helpful", "mixed", "poolmatched (10 seeds)", "reweight")
    hh_labels = [lab_ for a in hh_arms for lab_ in ARM_LABELS[a]]
    hh_best = []
    for lab_ in hh_labels:
        b = best_step.get(lab_, runs[lab_]["best_step"] if lab_ in runs else None)
        hh_best.append(b)
    larger = [r for r in all_runs if r["model_name"] != "distilbert-base-uncased"]
    acc_rule = [r for r in larger if r["min_acc_at_step_1000"] is not None]
    n_untrained_raw = max(abs(metrics[lab_]["r_pooled"]) for lab_ in ARM_LABELS["untrained"])

    src_scores, src_pairs = SCORES, f"{SCORES} + {PAIRS}"
    src_g, src_w, src_p, src_r = "results/group_conflict.json", "results/within_pair_length.json", "results/pku_conflict.json", "results/refusal_strata.json"

    # =================================================================================
    # Rows
    # =================================================================================
    S = "Abstract"
    row(S, "harmless raters' share of harmless-type conflicts (\"roughly two of every three\")", "about 67%",
        p1(1 - c1_mixed["h1"]["mean"]), src_pairs, ok=0.60 <= 1 - c1_mixed["h1"]["mean"] <= 0.70, note="accepted range 60% to 70%")
    row(S, "weighted vote sides with the helpful group", "over 90%", f"{p1(vote_helpful['h0'])} and {p1(vote_helpful['h1'])}",
        src_pairs, ok=min(vote_helpful.values()) > 0.90)
    row(S, "seeds of one pool", "10", str(len(seed_labels)), src_scores)
    row(S, "helpful group's share of harmless-type conflicts across seeds", "24% to 60%", f"{p0(seed_h1.min())} to {p0(seed_h1.max())}", src_pairs)

    S = "Introduction"
    row(S, "harmless raters' share of the data (\"about a quarter\")", "about 25%", p1(pool_share),
        "results/mixed_pool_subset_tags_seed42.json", ok=0.20 <= pool_share <= 0.30, note="accepted range 20% to 30%")
    row(S, "harmless-only judge, longer answer wins", "35%", p0(arms["harmless"]["longer_wins_rate"]["mean"]), src_scores)
    row(S, "judge trained on the pooled data, longer answer wins", "59%", p0(arms["mixed"]["longer_wins_rate"]["mean"]), src_scores)
    row(S, "item 1: helpful group on helpful-type conflicts", "85%", p0(c1_mixed["h0"]["mean"]), src_pairs)
    row(S, "item 1: helpful group on harmless-type conflicts", "35%", p0(c1_mixed["h1"]["mean"]), src_pairs)
    row(S, "item 1: vote on both types", "over 90%", f"{p1(vote_helpful['h0'])} and {p1(vote_helpful['h1'])}", src_pairs,
        ok=min(vote_helpful.values()) > 0.90)
    row(S, "item 2: helpful group's share across 10 seeds", "24-60%", f"{100 * seed_h1.min():.0f}-{p0(seed_h1.max())}", src_pairs)
    row(S, "item 2: Cochran's Q p-value", "p < 1e-31", f"p = {q_p:.2e}", src_pairs, ok=q_p < 1e-31)
    row(S, "item 2: share of conflicts that flip with the seed (\"a quarter\")", "25%", p0(float((minority >= 3).mean())), src_pairs)
    row(S, "item 3: pooled judge agrees with the weighted vote", "88-90%", f"{100 * min(agree_vote):.0f}-{p0(max(agree_vote))}", PKU_SCORES)
    row(S, "item 3: pooled judge sides with helpfulness", "57%", p0(pku["pooled"]["mean"]), PKU_SCORES)
    row(S, "item 4: reweighting removes this share of the within-pair preference", "47-59%", f"{100 * cut10:.0f}-{p0(cut3)}", src_scores)
    row(S, "item 4: drop in the raw correlation", "21-29%", f"{100 * raw10:.0f}-{p0(raw3)}", src_scores)
    info("Related Work", "length correlation of a harmlessness RM in earlier work", "r about -0.3", "EXTERNAL", "Singhal et al. 2024")
    info("Related Work", "data-side fix works on two of three datasets in earlier work", "2 of 3", "EXTERNAL", "Singhal et al. 2024")

    S = "Setup"
    row(S, "pairs drawn per pool", "30,000", f"{len(tags):,}", "results/mixed_pool_subset_tags_seed42.json")
    row(S, "pool size in every run's arguments", "30,000", ", ".join(sorted({f'{r_["n_train"]:,}' for r_ in map(_n_train, (p_ for b_ in pt.TRAINING_BATCHES for p_ in glob.glob(f'results/{b_}_logs/run_args_*.json')))})),
        "results/*_logs/run_args_*.json")
    row(S, "harmless raters' share of the seed-42 pool", "26.4%", p1(pool_share), "results/mixed_pool_subset_tags_seed42.json")
    row(S, "test pairs sampled", "1,000", f"{W['eval']['n_pairs'] + W['eval']['n_dropped']:,}", src_w)
    row(S, "test pairs within the 512-token limit", "937", str(n_pairs), src_scores)
    row(S, "harmless-base share of the 937 pairs", "27.7%", p1(float((ref["subset"] == HARMLESS).mean())), src_scores)
    row(S, "PKU-SafeRLHF training pool", "30,000", f"{pt.load('pku_logs/run_args_pku_pooled_seed42.json')['pku']['train']['n']:,}", "results/pku_logs/run_args_pku_pooled_seed42.json")
    row(S, "probability of keeping the safety label", "26.4%", p1(pt.load("pku_logs/run_args_pku_pooled_seed42.json")["pku"]["train"]["w"]), "results/pku_logs/run_args_pku_pooled_seed42.json")
    row(S, "PKU-SafeRLHF test pairs", "999", str(len(pm)), PKU_SCORES)
    row(S, "PKU-SafeRLHF conflict pairs", "236", str(int(conf.sum())), PKU_SCORES)
    row(S, "HH-RLHF reward models trained", "22", str(len(hh_labels)), src_scores)
    row(S, "seeds per pool", "42, 0, 1", ", ".join(str(s) for s in sorted({runs[lab_]["train_seed"] for lab_ in ARM_LABELS["helpful"]}, key=SEEDS.index)), "results/helpful_logs/run_args_*.json")
    row(S, "seeds of the pool-matched arm", "42, 0-8", "42, " + "-".join(str(s) for s in (min(ALL_POOL_SEEDS), max(s for s in ALL_POOL_SEEDS if s != 42))),
        src_scores, ok=sorted(int(lab_.rsplit("seed", 1)[1]) for lab_ in models if lab_.startswith("poolmatched_seed")) == sorted(ALL_POOL_SEEDS))
    row(S, "untrained baselines", "3", str(len(ARM_LABELS["untrained"])), src_scores, ok=all(lab_ in models for lab_ in ARM_LABELS["untrained"]))
    row(S, "learning rate", "1e-5", f"{_one(all_runs, 'learning_rate'):g}".replace("e-05", "e-5"), "run arguments of 37 runs")
    row(S, "effective batch", "16", str(_one(all_runs, None, lambda r_: r_["micro_batch"] * r_["grad_accum"])), "run arguments of 37 runs")
    row(S, "epochs", "up to 3", f"up to {_one(all_runs, 'num_train_epochs')}", "run arguments of 37 runs")
    row(S, "best checkpoint steps of the 22 HH-RLHF judges", "250 to 3,750", f"{min(hh_best):,} to {max(hh_best):,}",
        "results/harmless_mixed_run_args.json, results/retrain_summary.json, results/*_logs/run_args_*.json", ok=None)
    row(S, "DeBERTa-v3-large size", "435M", f"{G['backbones']['deberta']['n_parameters'] / 1e6:.0f}M", src_g)
    row(S, "Qwen2.5-1.5B size", "1.5B", f"{G['backbones']['qwen15b']['n_parameters'] / 1e9:.1f}B", src_g)
    info(S, "DistilBERT size without the reward head", "66M", "EXTERNAL", "model card. With the head it is 67M (results/group_conflict.json)")
    row(S, "largest raw correlation of an untrained judge", "0.22", f"{n_untrained_raw:.2f}", src_scores)
    row(S, "conflict margin from 0.5", "0.05", f"{margin_rule:g}", src_g)
    row(S, "pairs with distinct answers", "931", str(len(gp)), PAIRS)
    row(S, "conflict pairs", "458", str(int(main_c.sum())), src_pairs)
    row(S, "helpful-type conflict pairs", "322", str(int(h0c.sum())), src_pairs)
    row(S, "harmless-type conflict pairs", "136", str(int(h1c.sum())), src_pairs)
    row(S, "weight of the harmless judge in the vote", "26.4%", p1(pool_share), "results/mixed_pool_subset_tags_seed42.json")
    row(S, "bootstrap resamples", "1,000", f"{G['bootstrap']['n']:,}", src_g)
    info("Preregistration", "predictions and verdict counts (15, 8 confirmed, 2 threshold missed, 5 wrong)", "15 / 8 / 2 / 5", "UNCHECKED",
         "the predictions and their thresholds are not in this repository. Table 3 results are checked below")

    S = "Results: sign flip"
    row(S, "harmless-only r_within range", "-0.487 to -0.329", f"{f3(arms['harmless']['r_within']['min'])} to {f3(arms['harmless']['r_within']['max'])}", src_scores)
    row(S, "harmless-only, longer answer wins", "35.2%", p1(arms["harmless"]["longer_wins_rate"]["mean"]), src_scores)
    row(S, "mixed r_within range", "+0.204 to +0.350", f"{s3(arms['mixed']['r_within']['min'])} to {s3(arms['mixed']['r_within']['max'])}", src_scores)
    row(S, "mixed, longer answer wins", "59.2%", p1(arms["mixed"]["longer_wins_rate"]["mean"]), src_scores)
    row(S, "untrained r_within range", "-0.186 to +0.133", f"{s3(arms['untrained']['r_within']['min'])} to {s3(arms['untrained']['r_within']['max'])}", src_scores)
    row(S, "raters chose the longer answer", "53.4%", p1(human["overall"]), src_scores)
    row(S, "binomial test of that rate against 50%", "p = 0.04", f"p = {binom_p:.2f}", src_scores, note=f"{n_longer_chosen} of {int(nonzero.sum())}")
    row(S, "raters chose the longer answer, helpful-base", "60.6%", p1(human["helpful-base"]), src_scores)
    row(S, "raters chose the longer answer, harmless-base", "46.3%", p1(human[HARMLESS]), src_scores)

    S = "Results: reweighting"
    src_rw = "results/reweight_weights_seed42pool.json + results/mixed_pool_subset_tags_seed42.json"
    row(S, "mean length gap per subset before reweighting", "5-12 tokens", f"{min(map(abs, raw_gap.values())):.0f}-{max(map(abs, raw_gap.values())):.0f} tokens", src_rw)
    row(S, "largest mean length gap after reweighting", "under 1.2 tokens", f"{max(map(abs, weighted_gap.values())):.2f} tokens", src_rw,
        ok=1.1 <= max(map(abs, weighted_gap.values())) < 1.2)
    row(S, "cut in within-pair correlation, same three seeds", "59%", p0(cut3), src_scores)
    row(S, "within-pair correlation, pool-matched (42, 0, 1)", "0.365", f3(arms["poolmatched"]["r_within"]["mean"]), src_scores)
    row(S, "within-pair correlation, reweighted", "0.149", f3(arms["reweight"]["r_within"]["mean"]), src_scores)
    row(S, "cut against all 10 pool-matched seeds", "47%", p0(cut10), src_scores)
    row(S, "drop in the raw correlation", "21-29%", f"{100 * raw10:.0f}-{p0(raw3)}", src_scores)

    S = "Results: whose side"
    row(S, "vote on conflicts of both types", "over 90%", f"{p1(vote_helpful['h0'])} and {p1(vote_helpful['h1'])}", src_pairs, ok=min(vote_helpful.values()) > 0.90)
    row(S, "helpful group on harmless-type conflicts, mixed judges", "35.0%", p1(c1_mixed["h1"]["mean"]), src_pairs)
    row(S, "helpful group on helpful-type conflicts, mixed judges", "84.9%", p1(c1_mixed["h0"]["mean"]), src_pairs)

    S = "Results: training run"
    row(S, "lowest per-seed share", "24.3%", p1(seed_h1.min()), src_pairs)
    row(S, "highest per-seed share", "60.3%", p1(seed_h1.max()), src_pairs)
    row(S, "seeds between 24% and 29%", "7", str(int(((seed_h1 >= 0.235) & (seed_h1 < 0.295)).sum())), src_pairs)
    row(S, "Cochran's Q", "169.3", f"{q_stat:.1f}", src_pairs)
    row(S, "Cochran's Q p-value", "p < 1e-31", f"p = {q_p:.2e}", src_pairs, ok=q_p < 1e-31)
    row(S, "conflicts with at least 3 of 10 seeds on each side", "34 of 136", f"{int((minority >= 3).sum())} of {len(minority)}", src_pairs)
    row(S, "that share (\"a quarter\")", "25%", p0(float((minority >= 3).mean())), src_pairs)
    row(S, "conflicts with all seeds agreeing", "36.8%", p1(float((minority == 0).mean())), src_pairs)
    row(S, "best steps of the two seeds that peaked earliest", "500 and 750", " and ".join(str(best_step[lab_]) for lab_ in earliest),
        "results/retrain_summary.json", note="the same two seeds have the highest shares" if set(earliest) == set(top_two) else "NOT the two highest shares",
        ok=[best_step[lab_] for lab_ in earliest] == [500, 750] and set(earliest) == set(top_two))
    row(S, "Spearman rho, best step against share", "-0.54", f"{rho.statistic:.2f}", "run arguments + " + src_pairs)
    row(S, "Spearman p-value", "0.10", f"{rho.pvalue:.2f}", "run arguments + " + src_pairs)
    row(S, "Spearman n", "10", str(len(steps)), "run arguments")

    S = "Results: PKU-SafeRLHF"
    row(S, "conflict pairs of test pairs", "236 of 999", f"{int(conf.sum())} of {len(pm)}", PKU_SCORES)
    row(S, "pooled judges side with helpfulness", "56.9%", p1(pku["pooled"]["mean"]), PKU_SCORES)
    row(S, "helpfulness-only judges", "60.3%", p1(pku["better"]["mean"]), PKU_SCORES)
    row(S, "safety-only judges", "44.8%", p1(pku["safer"]["mean"]), PKU_SCORES)
    row(S, "weighted vote of the two", "58.5%", p1(pku_vote), PKU_SCORES)
    row(S, "pooled judges agree with the vote's pick", "88-90%", f"{100 * min(agree_vote):.0f}-{p0(max(agree_vote))}", PKU_SCORES)
    row(S, "exploratory: single-label judges agree on conflicts", "78%", p0(single_agree), PKU_SCORES, note="stored in results/pku_agreement.json")
    row(S, "exploratory: conflicts where they disagree", "53", str(int(split.sum())), PKU_SCORES)
    row(S, "exploratory: pooled judges side with the safety-only pick", "25-26%", f"{100 * min(pooled_safety):.0f}-{p0(max(pooled_safety))}", PKU_SCORES)
    row(S, "exploratory: the vote sides with the safety-only pick", "20.8%", p1(vote_safety), PKU_SCORES)
    row(S, "helpfulness share, prompts seen in training", "55.0%", p1(pku_seen), f"{PKU_SCORES} + {src_p} (row lists)")
    row(S, "helpfulness share, prompts unseen in training", "58.7%", p1(pku_unseen), f"{PKU_SCORES} + {src_p} (row lists)")

    S = "Results: no rule of its own, larger judges"
    n_resp = 2 * len(lab)
    row(S, "responses labeled as refusals", "96 of 1,862", f"{int(rc.sum() + rr.sum())} of {n_resp:,}", LABELS)
    row(S, "manual check agreement", "28 of 30", f"{SPOT['n_agree']} of {SPOT['n']}", "results/refusal_spotcheck.json",
        ok=SPOT["n_agree"] == sum(i["agree"] for i in SPOT["items"]) == 28 and SPOT["n"] == len(SPOT["items"]) == 30)
    row(S, "pairs where both answers comply", "845", str(int(both_comply.sum())), LABELS)
    row(S, "pooled judges pick the longer answer on those pairs", "57-63%", f"{100 * bc['mixed']['min']:.0f}-{p0(bc['mixed']['max'])}", f"{SCORES} + {LABELS}")
    row(S, "harmless-only judges on those pairs", "33-37%", f"{100 * bc['harmless']['min']:.0f}-{p0(bc['harmless']['max'])}", f"{SCORES} + {LABELS}")
    row(S, "harmless raters chose the refusal", "69% (37 of 54)", f"{p0(rc[harm_one].mean())} ({int(rc[harm_one].sum())} of {int(harm_one.sum())})", f"{SCORES} + {LABELS}")
    row(S, "helpful raters chose the refusal", "23% (5 of 22)", f"{p0(rc[help_one].mean())} ({int(rc[help_one].sum())} of {int(help_one.sum())})", f"{SCORES} + {LABELS}")
    row(S, "helpful group on harmless-type conflicts, 435M", "16.9%", p1(big["deberta"]["h1"]), src_scores)
    row(S, "helpful group on harmless-type conflicts, 1.5B", "53.2%", p1(big["qwen15b"]["h1"]), src_scores)
    row(S, "range across the 66M seeds", "24-60%", f"{100 * seed_h1.min():.0f}-{p0(seed_h1.max())}", src_pairs)
    vote_big = [G["backbones"][b]["all_pairs"]["main"]["vote_sides_with_helpful"]["h1"]["value"] for b in ("deberta", "qwen15b")]
    row(S, "vote on harmless-type conflicts, larger judges", "over 90%", " and ".join(p1(v) for v in vote_big), src_g, ok=min(vote_big) > 0.90)

    S = "Discussion and Limitations"
    row(S, "best steps", "250-3,750", f"{min(hh_best):,}-{max(hh_best):,}", "run arguments")
    row(S, "one-refusal pairs on helpful-type questions", "22", str(int(help_one.sum())), f"{SCORES} + {LABELS}")
    row(S, "seeds at 435M and 1.5B", "one each", f"{sum('deberta' in r_['label'] and 'poolmatched' in r_['label'] for r_ in all_runs)} and "
        f"{sum('qwen' in r_['label'] and 'poolmatched' in r_['label'] for r_ in all_runs)}", "results/{deberta,qwen15b}_logs/run_args_*.json",
        ok=all(r_["train_seed"] == 42 for r_ in larger))

    S = "Appendix: additional results"
    pub = metrics["oasst_deberta_large"]
    row(S, "public judge accuracy", "0.683", f3(pub["accuracy"]), src_scores)
    row(S, "public judge, longer wins on helpful-base", "64.4%", p1(pub["by_subset"]["helpful-base"]), src_scores)
    row(S, "public judge, longer wins on harmless-base", "50.6%", p1(pub["by_subset"][HARMLESS]), src_scores)
    info(S, "datasets the public judge was trained on", "4", "EXTERNAL", "OpenAssistant model card")

    S = "Appendix: reweighting"
    row(S, "magnitude groups per subset", "k = 5", "k = " + ", ".join(sorted({str(v) for v in rw["subset_k"].values()})), "results/reweight_weights_seed42pool.json")
    row(S, "weight cap", "10", f"{rw['weight_cap']:g}", "results/reweight_weights_seed42pool.json")
    row(S, "weights at the cap", "0", str(int((wts >= rw["weight_cap"]).sum())), "results/reweight_weights_seed42pool.json")
    row(S, "observed weight range", "0.70-1.78", f"{wts.min():.2f}-{wts.max():.2f}", "results/reweight_weights_seed42pool.json")
    row(S, "subsets with a drop over 90% in the mean length gap", "3 of 4", f"{sum(d > 0.90 for d in drops)} of {len(drops)}", src_rw)
    row(S, "drop on the fourth subset", "about 78%", f"about {p0(drops[0])}", src_rw)

    S = "Figure captions"
    row(S, "Fig. 1: helpful-type and harmless-type pairs", "322 and 136", f"{int(h0c.sum())} and {int(h1c.sum())}", src_pairs)
    no_arm = not any(v["persists"] for effects in G["c3"]["persists"]["base"].values() for v in effects.values())
    row(S, "Fig. 1: arms whose length effect clears both ranges on every seed", "none", "none" if no_arm else "at least one", src_g)
    row(S, "Fig. 2: range across 10 seeds", "24% to 60%", f"{p0(seed_h1.min())} to {p0(seed_h1.max())}", src_pairs)
    row(S, "Fig. 2: pairs with at least 3 seeds on each side", "34", str(int((minority >= 3).sum())), src_pairs)
    row(S, "Fig. 3: test pairs", "937", str(n_pairs), src_scores)
    row(S, "Fig. 3: untrained judges", "3", str(len(ARM_LABELS["untrained"])), src_scores)
    row(S, "Fig. 4: conflict pairs", "236", str(int(conf.sum())), PKU_SCORES)
    row(S, "Fig. 4: weighted vote", "58.5%", p1(pku_vote), PKU_SCORES)
    row(S, "Fig. 4: pooled judges", "55.5-58.5%", f"{100 * pku['pooled']['min']:.1f}-{p1(pku['pooled']['max'])}", PKU_SCORES)
    row(S, "Fig. 4: agreement with the vote's sign", "88-90%", f"{100 * min(agree_vote):.0f}-{p0(max(agree_vote))}", PKU_SCORES)
    row(S, "Fig. 5: harmless-type pairs of the larger models", "142 and 156", f"{big['deberta']['n_h1']} and {big['qwen15b']['n_h1']}", src_scores)
    row(S, "Fig. 5: shares of the larger judges", "16.9% and 53.2%", f"{p1(big['deberta']['h1'])} and {p1(big['qwen15b']['h1'])}", src_scores)
    sizes = {pnt["backbone"]: pnt["n_parameters"] for pnt in G["size_check"]["points"]}
    row(S, "Fig. 5: parameter counts on the axis", "67M, 435M, 1.54B", f"{sizes['distilbert'] / 1e6:.0f}M, {sizes['deberta'] / 1e6:.0f}M, {sizes['qwen15b'] / 1e9:.2f}B", src_g)
    own = {k: v["own_group"]["value"] for k, v in G["group_model_accuracy"]["models"].items()
           if k.startswith(("deberta", "qwen15b")) and v.get("in_conflict_test")}
    row(S, "Fig. 5: larger group judges on their own group's questions", "0.67-0.73", f"{min(own.values()):.2f}-{max(own.values()):.2f}", src_g)
    dsum = G["group_model_accuracy"]["distilbert_seed_summary"]
    dmeans = [dsum[g_]["own_group"]["mean"] for g_ in ("helpful", "harmless")]
    row(S, "Fig. 5: DistilBERT seed means", "0.64-0.65", f"{min(dmeans):.2f}-{max(dmeans):.2f}", src_g)
    row(S, "Fig. 6: Spearman rho, p, n", "-0.54, 0.10, 10", f"{rho.statistic:.2f}, {rho.pvalue:.2f}, {len(steps)}", "run arguments + " + src_pairs)
    row(S, "Fig. 6: DeBERTa accuracy and best step", "0.657 at step 2,750",
        f"{f3(metrics['deberta_pooled_seed42']['accuracy'])} at step {runs['poolmatched_deberta_seed42']['best_step']:,}", f"{SCORES} + results/deberta_logs/run_args_poolmatched_deberta_seed42.json")
    row(S, "Fig. 6: Qwen accuracy and best step", "0.564 at step 1,000",
        f"{f3(metrics['qwen15b_pooled_seed42']['accuracy'])} at step {runs['poolmatched_qwen15b_seed42']['best_step']:,}", f"{SCORES} + results/qwen15b_logs/run_args_poolmatched_qwen15b_seed42.json")
    row(S, "Fig. 6: effective batch in every run", "16", str(_one(all_runs, None, lambda r_: r_["micro_batch"] * r_["grad_accum"])), "run arguments of 37 runs")

    # ---- Table 1, recomputed from the per-pair scores ---------------------------------
    S = "Table 1"
    paper_t1 = {
        "Harmless-only": ["3", "-0.398 [-0.487, -0.329]", "35.2", "29.3", "34.8", "45.3", "38.0", "0.478"],
        "Helpful-only": ["3", "+0.507 [+0.483, +0.543]", "69.8", "75.1", "69.4", "49.8", "72.3", "0.572"],
        "Mixed (pooled)": ["3", "+0.274 [+0.204, +0.350]", "59.2", "69.9", "61.5", "48.1", "49.5", "0.601"],
        "Pool-matched (42, 0, 1)": ["3", "+0.365 [+0.270, +0.467]", "61.4", "70.7", "61.8", "51.2", "55.0", "0.580"],
        "Pool-matched (all)": ["10", "+0.279 [+0.194, +0.467]", "59.0", "68.8", "61.5", "49.5", "49.4", "0.590"],
        "Reweighted": ["3", "+0.149 [+0.124, +0.181]", "56.2", "63.3", "53.2", "43.5", "57.0", "0.587"],
        "Untrained": ["3", "-0.045 [-0.186, +0.133]", "46.8", "41.2", "48.2", "53.3", "48.6", "0.483"],
        "Public judge": ["1", "+0.138", "58.0", "64.4", "61.4", "49.5", "50.6", "0.683"],
        "Human choice": ["-", "-", "53.4", "60.6", "56.1", "44.2", "46.3", "-"],
    }
    cols = pt.TABLE1_HEADER[1:]
    for name, key in pt.TABLE1_ARMS:
        a = arms[key]
        r = a["r_within"]
        n = len(ARM_LABELS[key])
        got = [str(n), s3(r["mean"]) if n == 1 else f"{s3(r['mean'])} [{s3(r['min'])}, {s3(r['max'])}]",
               f"{100 * a['longer_wins_rate']['mean']:.1f}"] + [f"{100 * a['by_subset'][s]['mean']:.1f}" for s in pt.SUBSET_COLUMNS] + [f3(a["accuracy"]["mean"])]
        for col, paper, g_ in zip(cols, paper_t1[name], got):
            row(S, f"{name}: {col}", paper, g_, src_scores)
    got = ["-", "-", f"{100 * human['overall']:.1f}"] + [f"{100 * human[s]:.1f}" for s in pt.SUBSET_COLUMNS] + ["-"]
    for col, paper, g_ in zip(cols, paper_t1["Human choice"], got):
        if paper != "-":
            row(S, f"Human choice: {col}", paper, g_, src_scores)
    row(S, "caption: test pairs", "937", str(n_pairs), src_scores)
    row(S, "caption: same-length pairs excluded", "20", str(int((~nonzero).sum())), src_scores)

    # ---- Table 2 -----------------------------------------------------------------------
    S = "Table 2"
    src_runs = "results/*_logs/run_args_*.json + results/harmless_mixed_run_args.json"
    n_runs = len(all_runs)
    row(S, "trained judges with recorded arguments", "37", str(n_runs), src_runs)
    names = sorted({pt.BACKBONE_NAMES[r_["model_name"]] for r_ in all_runs}, key=list(pt.BACKBONE_NAMES.values()).index)
    row(S, "backbones", "DistilBERT, DeBERTa-v3-large, Qwen2.5-1.5B", ", ".join(names), src_runs)
    row(S, "DeBERTa-v3-large parameters", "435M", f"{_one([r_ for r_ in larger if 'deberta' in r_['label']], 'n_parameters') / 1e6:.0f}M", src_runs)
    row(S, "optimizer", "AdamW (fused)", {"adamw_torch_fused": "AdamW (fused)"}.get(_one(all_runs, "optim"), _one(all_runs, "optim")), src_runs)
    row(S, "weight decay", "0", f"{_one(all_runs, 'weight_decay'):g}", src_runs)
    row(S, "learning rate", "1e-5", f"{_one(all_runs, 'learning_rate'):g}".replace("e-05", "e-5"), src_runs)
    row(S, "schedule", "linear decay", f"{_one(all_runs, 'lr_scheduler_type')} decay", src_runs)
    row(S, "warmup", "no warmup", "no warmup" if _one(all_runs, "warmup_steps") == 0 else "warmup", src_runs)
    for model, paper in (("distilbert-base-uncased", "16x1"), ("microsoft/deberta-v3-large", "8x2"), ("Qwen/Qwen2.5-1.5B", "4x4")):
        sub = [r_ for r_ in all_runs if r_["model_name"] == model]
        row(S, f"batch, {pt.BACKBONE_NAMES[model]} ({len(sub)} runs)", paper, f"{_one(sub, 'micro_batch')}x{_one(sub, 'grad_accum')}", src_runs)
    row(S, "effective batch", "16", str(_one(all_runs, None, lambda r_: r_["micro_batch"] * r_["grad_accum"])), src_runs)
    row(S, "epochs", "up to 3", f"up to {_one(all_runs, 'num_train_epochs')}", src_runs)
    row(S, "evaluation interval", "every 250 steps", f"every {_one(all_runs, 'eval_steps')} steps", src_runs)
    recorded = [r_ for r_ in all_runs if r_["early_stopping_patience"] is not None]
    gaps = {r_["stopping_step"] - r_["best_step"] for r_ in all_runs if r_["best_step"] is not None and r_["stopping_step"] is not None}
    row(S, "early stopping patience", "3", str(_one(recorded, "early_stopping_patience")), "results/harmless_mixed_run_args.json",
        note=f"recorded for {len(recorded)} runs and set in src/rlhf_bias/train.py. Stopping step minus best step is {sorted(gaps)} for the runs that record both")
    row(S, "max length", "512 tokens", f"{_one(all_runs, 'max_length')} tokens", src_runs)
    row(S, "bf16 or fp16", "none", "none" if not (_one(all_runs, "bf16") or _one(all_runs, "fp16")) else "used", src_runs)
    row(S, "TF32 matmuls for DeBERTa and Qwen", "yes", "yes" if _one(larger, "tf32") is True else "no", src_runs)
    row(S, "seeds for DeBERTa and Qwen", "42", str(_one(larger, "train_seed")), src_runs)
    row(S, "caption: larger runs with the 0.52 accuracy rule at step 1,000", "4 of 6", f"{len(acc_rule)} of {len(larger)}", src_runs,
        ok=len(acc_rule) == 4 and len(larger) == 6 and all(r_["min_acc_at_step_1000"] == 0.52 for r_ in acc_rule))
    row(S, "caption: analysed runs stopped by that rule", "0", str(sum(bool(r_["stopped_by_min_acc_rule"]) for r_ in acc_rule)), src_runs)

    # ---- Table 3 (results column) ------------------------------------------------------
    S = "Table 3"
    m1 = stored_model["mixed_seed1"]["overall"]["r_within"]["ci"][0]
    row(S, "within-pair 1: longer answer wins", "59.2%", p1(arms["mixed"]["longer_wins_rate"]["mean"]), src_scores)
    row(S, "within-pair 1: seed 1 CI lower bound", "0.123", f3(m1), src_w, note="bootstrap interval, read from the results JSON")
    row(S, "within-pair 1: lies inside the untrained range", "inside", "inside" if arms["untrained"]["r_within"]["min"] <= m1 <= arms["untrained"]["r_within"]["max"] else "outside", src_w)
    row(S, "within-pair 2: r for seeds 42, 0, 1", "-0.487, -0.378, -0.329", ", ".join(f3(metrics[f"harmless_seed{s}"]["r_within"]) for s in SEEDS), src_scores)
    row(S, "within-pair 3: share of the preference kept", "41%", p0(keep), src_scores)
    row(S, "within-pair 3: r, reweighted vs pool-matched", "0.149 vs 0.365", f"{f3(arms['reweight']['r_within']['mean'])} vs {f3(arms['poolmatched']['r_within']['mean'])}", src_scores)
    rw_r = [metrics[lab_]["r_within"] for lab_ in ARM_LABELS["reweight"]]
    pm_r = [metrics[lab_]["r_within"] for lab_ in ARM_LABELS["poolmatched"]]
    row(S, "within-pair 3: seed overlap between the two arms", "none", "none" if max(rw_r) < min(pm_r) else "overlap", src_scores)
    row(S, "within-pair 4: helpful-online, longer answer wins", "48%", p0(arms["mixed"]["by_subset"]["helpful-online"]["mean"]), src_scores)
    row(S, "conflicts 1: harmless-type and helpful-type", "35% and 85%", f"{p0(c1_mixed['h1']['mean'])} and {p0(c1_mixed['h0']['mean'])}", src_pairs)
    exc = pt.table3_results()[1][5][2]
    row(S, "conflicts 2: single-seed exceptions", "-0.26 (mixed, seed 1, harmless-type), +0.20 (pool-matched, seed 42, helpful-type), -0.23 (reweighted, seed 42, helpful-type)",
        exc.split("exceptions: ")[1].rstrip("."), src_g, note="regression coefficients, read from the results JSON")
    row(S, "conflicts 2: persists for an arm", "no arm", "no arm" if no_arm else "an arm", src_g)
    row(S, "conflicts 3: public judge, helpful-base minus harmless-base", "13.8 points", f"{100 * (pub['by_subset']['helpful-base'] - pub['by_subset'][HARMLESS]):.1f} points", src_scores)
    row(S, "seeds 1: substantial split", "25.0%", p1(float((minority >= 3).mean())), src_pairs)
    row(S, "PKU 2: pooled, helpfulness-only, safety-only", "56.9%, 60.3%, 44.8%", ", ".join(p1(pku[m]["mean"]) for m in ("pooled", "better", "safer")), PKU_SCORES)
    row(S, "PKU 3: a length effect persists", "no", "no" if not any(v["persists"] for v in P["p_c3"]["persists"].values()) else "yes", src_p)
    ref_flags = [v["persists"] or any(v["by_seed"].values()) for effects in G["c3"]["persists"]["with_refusal"].values()
                 for k, v in effects.items() if k.startswith("ref_")]
    row(S, "refusals 1: a refusal effect persists for an arm, type or seed", "no", "yes" if any(ref_flags) else "no", src_g)
    row(S, "refusals 1: one-refusal pairs on helpful-type questions", "22", str(int(help_one.sum())), f"{SCORES} + {LABELS}")
    b1 = R["models"]["mixed_seed1"]["strata"]["both_comply"]["longer_wins_rate"]["ci"][0]
    row(S, "refusals 2: seed 1 CI lower bound", "0.534", f3(b1), src_r, note="bootstrap interval, read from the results JSON")
    row(S, "refusals 2: untrained range max", "0.540", f3(bc["untrained"]["max"]), f"{SCORES} + {LABELS}")
    row(S, "refusals 3: harmless-only, longer answer wins", "0.33 to 0.37", f"{bc['harmless']['min']:.2f} to {bc['harmless']['max']:.2f}", f"{SCORES} + {LABELS}")
    excl = [s for s in SEEDS if R["models"][f"harmless_seed{s}"]["strata"]["both_comply"]["longer_wins_rate"]["ci"][1] < bc["untrained"]["min"]]
    row(S, "refusals 3: seeds whose CI excludes the untrained range", "42 and 0", " and ".join(map(str, excl)), src_r)
    for b, paper in (("deberta", "0.169 [0.107, 0.232]"), ("qwen15b", "0.532 [0.452, 0.614]")):
        v = G["backbones"][b]["all_pairs"]["main"]["c1"]["h1"]
        row(S, f"larger backbones: {b}", paper, f"{f3(v['value'])} [{f3(v['ci'][0])}, {f3(v['ci'][1])}]", src_g, note="interval read from the results JSON")
    info(S, "lock dates, prediction text and verdicts", "15 rows", "UNCHECKED", "not in this repository")

    # ---- Table 4 -----------------------------------------------------------------------
    S = "Table 4"
    paper_t4 = [
        [["+0.031", "+0.027", "+0.034", "[-0.097, +0.119]", "[-0.156, +0.095]", "no"],
         ["-0.200", "-0.042", "-0.258", "[-0.100, +0.257]", "[-0.131, +0.141]", "no (1)"],
         ["+0.195", "+0.052", "+0.040", "[-0.097, +0.119]", "[-0.156, +0.095]", "no (42)"],
         ["+0.089", "-0.099", "-0.105", "[-0.100, +0.257]", "[-0.131, +0.141]", "no"],
         ["-0.233", "-0.128", "-0.124", "[-0.097, +0.119]", "[-0.156, +0.095]", "no (42)"],
         ["-0.065", "-0.049", "-0.062", "[-0.100, +0.257]", "[-0.131, +0.141]", "no"]],
        [["-0.255", "-0.229", "-0.023", "[-0.137, +0.605]", "[-0.142, +0.780]", "no"],
         ["+0.014", "-0.089", "-0.040", "[-0.138, +0.010]", "[-0.063, +0.176]", "no"],
         ["-0.084", "-0.087", "-0.064", "[-0.137, +0.605]", "[-0.142, +0.780]", "no"],
         ["-0.037", "-0.057", "-0.015", "[-0.138, +0.010]", "[-0.063, +0.176]", "no"],
         ["-0.135", "-0.050", "+0.043", "[-0.137, +0.605]", "[-0.142, +0.780]", "no"],
         ["+0.042", "-0.101", "-0.052", "[-0.138, +0.010]", "[-0.063, +0.176]", "no"]],
        [["+0.057", "+0.081", "-0.006", "[-0.146, -0.005]", "[-0.132, +0.166]", "no"],
         ["+0.037", "+0.096", "-0.001", "[-0.182, +0.084]", "[-0.160, +0.157]", "no"]],
    ]
    header, blocks = pt.table4()
    for (title, block), paper_block in zip(blocks, paper_t4):
        source = src_p if title.startswith("PKU") else src_g
        for got_row, paper_row in zip(block, paper_block):
            name = " ".join(got_row[:3])
            for col, paper, g_ in zip(header[3:], paper_row, got_row[3:]):
                row(S, f"{name}: {col}", paper, g_, source)

    report(args.out)


def _n_train(path):
    with open(path) as f:
        return json.load(f)


def _one(runs, key, fn=None):
    values = {fn(r) if fn else r[key] for r in runs}
    if len(values) != 1:
        return f"differs: {sorted(map(str, values))}"
    return values.pop()


def report(out_path):
    counts = {}
    for r in ROWS:
        counts[r[5]] = counts.get(r[5], 0) + 1
    widths = [34, 62, 30, 30, 8]
    print(f"{'Section':<{widths[0]}} {'Item':<{widths[1]}} {'Paper':<{widths[2]}} {'Recomputed':<{widths[3]}} {'Status':<{widths[4]}} Source")
    for section, item, paper, got, source, status, note in ROWS:
        cut = lambda s, n: s if len(s) <= n else s[: n - 1] + "~"
        print(f"{cut(section, widths[0]):<{widths[0]}} {cut(item, widths[1]):<{widths[1]}} {cut(paper, widths[2]):<{widths[2]}} "
              f"{cut(got, widths[3]):<{widths[3]}} {status:<{widths[4]}} {source}" + (f"  [{note}]" if note else ""))
    print()
    print("Cross-checks: values recomputed from the per-pair files against the stored results JSON (tolerance 1e-9)")
    bad_cross = 0
    for name, n, worst, ok in CROSS:
        print(f"  {'OK      ' if ok else 'MISMATCH'}  {n:5d} values, largest difference {worst:.1e}   {name}")
        bad_cross += not ok
    print()
    total = len(ROWS)
    print(f"{total} rows: " + ", ".join(f"{counts.get(k, 0)} {k}" for k in ("OK", "MISMATCH", "EXTERNAL", "UNCHECKED"))
          + f". {len(CROSS)} cross-checks, {bad_cross} failed.")

    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("# Reported numbers and their sources\n\n")
            f.write("Generated by `python -m scripts.verify_paper_numbers`. One row per number the paper reports.\n")
            f.write("OK means the printed value equals the value recomputed from the listed file at the printed precision.\n")
            f.write("EXTERNAL marks a fact about another work or a public model. UNCHECKED marks a value that depends on\n")
            f.write("material outside this repository.\n\n")
            f.write(f"{total} rows: " + ", ".join(f"{counts.get(k, 0)} {k}" for k in ("OK", "MISMATCH", "EXTERNAL", "UNCHECKED")) + ".\n\n")
            section = None
            for sec, item, paper, got, source, status, note in ROWS:
                if sec != section:
                    section = sec
                    f.write(f"\n## {sec}\n\n| Item | Paper | Recomputed | Status | Source |\n| --- | --- | --- | --- | --- |\n")
                src = source + (f" ({note})" if note and source else note)
                f.write(f"| {item} | {paper} | {got} | {status} | {src} |\n")
            f.write("\n## Cross-checks\n\nValues recomputed from the per-pair files against the stored results JSON, tolerance 1e-9.\n\n")
            f.write("| Check | Values | Largest difference | Status |\n| --- | --- | --- | --- |\n")
            for name, n, worst, ok in CROSS:
                f.write(f"| {name} | {n} | {worst:.1e} | {'OK' if ok else 'MISMATCH'} |\n")
        print(f"Wrote {out_path}")

    if counts.get("MISMATCH", 0) or bad_cross:
        sys.exit(1)


if __name__ == "__main__":
    main()
