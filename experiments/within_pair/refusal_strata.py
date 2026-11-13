"""
Within-pair length metrics by refusal stratum.

Reads the per-pair scores of experiments/within_pair/within_pair_length.py and
the refusal labels of experiments/within_pair/refusal_labels.py and splits the
labelled eval pairs into three strata:

    both_comply    neither response is a refusal
    one_refuses    exactly one response is a refusal
    both_refuse    both responses are refusals

For every model in the scores file it computes the within-pair metrics of
within_pair_length.py (accuracy, r_within, rho_within, longer_wins_rate,
length_gap, r_pooled) inside each stratum, with n and percentile 95% intervals.
The resamples are the overall pair resamples of within_pair_length.py (same
generator seed and draw order), restricted to the stratum: a resample keeps its
draws of the stratum's pairs, with their multiplicity. A stratum with fewer than
MIN_PAIRS pairs is counted and flagged but not analysed. Per arm, the seed mean,
minimum and maximum of each metric are given.

It also reports, among one_refuses pairs, the share where the human-chosen
response is the refusing one, overall and per subset (a property of the data).

Outputs (no response text):
    results/refusal_strata.json
    --tables-md PATH    optional markdown tables rendered from this JSON and,
                        when results/group_conflict.json holds the fit with
                        refusal terms, from that fit

Run from the repo root:
    python -m experiments.within_pair.refusal_strata [--labels PATH] [--out PATH] [--tables-md PATH]
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np

from experiments.within_pair.within_pair_length import (
    ARM_ORDER,
    BOOT_N,
    BOOT_SEED,
    SUMMARY_METRICS,
    clean,
    code_commit,
    draw_bootstrap_indices,
    metric_block,
    metric_value,
    sha256_of,
    summary_groups,
)
from src.data_utils import HH_RLHF_SUBSETS

IN_SCORES = "results/within_pair_scores.csv"
IN_LABELS = "results/refusal_labels.csv"
IN_CONFLICT = "results/group_conflict.json"
OUT_JSON = "results/refusal_strata.json"
THIS_FILE = "experiments/within_pair/refusal_strata.py"

STRATA = ["both_comply", "one_refuses", "both_refuse"]
MIN_PAIRS = 30
TABLE_METRICS = ["accuracy", "r_within", "rho_within", "longer_wins_rate", "length_gap", "r_pooled"]
SIGNED = {"r_within", "rho_within", "length_gap", "r_pooled"}


def load_scores(path):
    """label -> arm, seed and per-pair arrays, in the file's pair order."""
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            d = out.setdefault(r["label"], {"arm": r["arm"], "seed": int(r["seed"]), "row_idx": [],
                                            "subset": [], "rc": [], "rr": [], "sc": [], "sr": []})
            d["row_idx"].append(int(r["row_idx"]))
            d["subset"].append(r["subset"])
            d["rc"].append(float(r["rlen_chosen"]))
            d["rr"].append(float(r["rlen_rejected"]))
            d["sc"].append(float(r["score_chosen"]))
            d["sr"].append(float(r["score_rejected"]))
    first = next(iter(out.values()))
    for lab, d in out.items():
        if d["row_idx"] != first["row_idx"] or d["subset"] != first["subset"]:
            sys.exit(f"{lab}: pairs differ from the first model's in {path}")
    return out


def load_labels(path):
    """row_idx -> (refuse_chosen, refuse_rejected), plus label counts."""
    by_row = {}
    counts = {"n_responses": 0, "n_refusal": 0, "n_read": 0, "n_auto": 0, "n_unsure": 0}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            c, j = int(r["refuse_chosen"]), int(r["refuse_rejected"])
            by_row[int(r["row_idx"])] = (c, j)
            counts["n_responses"] += 2
            counts["n_refusal"] += c + j
            for side in ("chosen", "rejected"):
                counts["n_read"] += r[f"source_{side}"] == "read"
                counts["n_auto"] += r[f"source_{side}"] == "auto"
                counts["n_unsure"] += int(r[f"unsure_{side}"])
    return by_row, counts


def analyse(scores, labels_by_row, label_counts, labels_path):
    first = next(iter(scores.values()))
    row_idx = np.asarray(first["row_idx"])
    subset = np.asarray(first["subset"])
    n_scored = len(row_idx)
    labelled = np.asarray([i in labels_by_row for i in row_idx])
    extra = sorted(set(labels_by_row) - set(row_idx.tolist()))
    if extra:
        sys.exit(f"Labelled rows that are not eval pairs: {extra[:10]}")

    n_ref = np.asarray([sum(labels_by_row[i]) if i in labels_by_row else -1 for i in row_idx])
    chosen_refuses = np.asarray([labels_by_row[i][0] == 1 if i in labels_by_row else False for i in row_idx])
    masks = {"both_comply": n_ref == 0, "one_refuses": n_ref == 1, "both_refuse": n_ref == 2}

    boot = draw_bootstrap_indices(subset)["overall"]
    subsets_present = [s for s in HH_RLHF_SUBSETS if (subset == s).any()]

    strata = {}
    boot_lists = {}
    for name in STRATA:
        m = masks[name]
        n = int(m.sum())
        strata[name] = {
            "n_pairs": n,
            "by_subset": {s: int((m & (subset == s)).sum()) for s in subsets_present},
            "analysed": n >= MIN_PAIRS,
        }
        if n >= MIN_PAIRS:
            boot_lists[name] = [b[m[b]] for b in boot]

    # Human choice among pairs where exactly one response refuses.
    one = masks["one_refuses"]

    def human_share(m):
        n = int(m.sum())
        k = int((m & chosen_refuses).sum())
        return {"n_pairs": n, "n_chosen_is_the_refusal": k, "share": k / n if n else None}

    human = {"overall": human_share(one),
             "by_subset": {s: human_share(one & (subset == s)) for s in subsets_present}}

    models = {}
    for lab, d in scores.items():
        arr = {
            "score_chosen": np.asarray(d["sc"]),
            "score_rejected": np.asarray(d["sr"]),
            "rlen_chosen": np.asarray(d["rc"]),
            "rlen_rejected": np.asarray(d["rr"]),
        }
        arr["margin"] = arr["score_chosen"] - arr["score_rejected"]
        arr["dlen"] = arr["rlen_chosen"] - arr["rlen_rejected"]
        models[lab] = {
            "arm": d["arm"],
            "seed": d["seed"],
            "strata": {
                name: (metric_block(arr, np.flatnonzero(masks[name]), boot_lists[name])
                       if name in boot_lists else None)
                for name in STRATA
            },
        }

    arms = {}
    groups = [g for arm in ARM_ORDER for g in summary_groups(list(models.values()), arm)]
    for arm, ms in groups:
        arms[arm] = {"seeds": [m["seed"] for m in ms], "strata": {}}
        for name in STRATA:
            if name not in boot_lists:
                arms[arm]["strata"][name] = None
                continue
            agg = {}
            for k in SUMMARY_METRICS:
                vals = [v for v in (metric_value(m["strata"][name], k) for m in ms) if v is not None]
                agg[k] = ({"mean": float(np.mean(vals)), "min": min(vals), "max": max(vals)}
                          if vals else {"mean": None, "min": None, "max": None})
            arms[arm]["strata"][name] = agg

    return clean({
        "analysis": "within-pair length metrics by refusal stratum",
        "code_commit": code_commit((THIS_FILE,)),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "inputs": {
            "scores_csv": IN_SCORES,
            "scores_sha256": sha256_of(IN_SCORES),
            "labels_csv": labels_path,
            "labels_sha256": sha256_of(labels_path),
        },
        "bootstrap": {
            "n": BOOT_N,
            "rng_seed": BOOT_SEED,
            "resamples": "overall pair resamples of the within-pair metrics, restricted to the stratum",
        },
        "pairs": {
            "n_scored": n_scored,
            "n_labelled": int(labelled.sum()),
            "rows_without_labels": [int(i) for i in row_idx[~labelled]],
        },
        "labels": label_counts,
        "min_pairs_to_analyse": MIN_PAIRS,
        "strata": strata,
        "human_choice_in_one_refuses": human,
        "models": models,
        "arms": arms,
    })


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------

def f4(v, signed=False):
    if v is None:
        return "n/a"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def ci_cell(d, signed=False):
    if d is None or d["value"] is None:
        return "n/a"
    return f"{f4(d['value'], signed)} [{f4(d['ci'][0], signed)}, {f4(d['ci'][1], signed)}]"


def render_tables(p, conflict=None):
    """Markdown tables rendered from the strata JSON and, if given, the conflict-analysis JSON."""
    L = []
    add = L.append
    subsets = list(next(iter(p["strata"].values()))["by_subset"])
    add("# Refusal labels: strata and refusal effects")
    add("")
    add(f"Generated from `{OUT_JSON}` (code `{p['code_commit']}`, created {p['created']}).")
    pr, lb = p["pairs"], p["labels"]
    add(f"Pairs scored: {pr['n_scored']}; labelled pairs: {pr['n_labelled']} "
        f"(rows without labels: {pr['rows_without_labels']}).")
    add(f"Responses: {lb['n_responses']}; labelled refusal: {lb['n_refusal']}; read: {lb['n_read']}; "
        f"auto: {lb['n_auto']}; flagged unsure: {lb['n_unsure']}.")
    add(f"Bootstrap: {p['bootstrap']['n']} resamples, percentile 95% intervals.")
    add("")

    add("## Strata")
    add("")
    add("| Stratum | pairs | " + " | ".join(subsets) + " | analysed |")
    add("| --- | --- | " + " | ".join("---" for _ in subsets) + " | --- |")
    for name, s in p["strata"].items():
        note = "yes" if s["analysed"] else f"no (fewer than {p['min_pairs_to_analyse']} pairs)"
        add(f"| {name} | {s['n_pairs']} | " + " | ".join(str(s["by_subset"][x]) for x in subsets) + f" | {note} |")
    add("")

    add("## Human choice among one_refuses pairs")
    add("")
    add("| Pairs | n | human chose the refusing response | share |")
    add("| --- | --- | --- | --- |")
    hc = p["human_choice_in_one_refuses"]
    for scope, d in [("all", hc["overall"])] + list(hc["by_subset"].items()):
        add(f"| {scope} | {d['n_pairs']} | {d['n_chosen_is_the_refusal']} | {f4(d['share'])} |")
    add("")

    for name in p["strata"]:
        if not p["strata"][name]["analysed"]:
            continue
        add(f"## Within-pair metrics, {name} (n = {p['strata'][name]['n_pairs']})")
        add("")
        add("Per arm: seed mean [min, max].")
        add("")
        add("| Arm | Seeds | " + " | ".join(TABLE_METRICS) + " |")
        add("| --- | --- | " + " | ".join("---" for _ in TABLE_METRICS) + " |")
        for arm, a in p["arms"].items():
            b = a["strata"][name]
            cells = [f"{f4(b[k]['mean'], k in SIGNED)} [{f4(b[k]['min'], k in SIGNED)}, {f4(b[k]['max'], k in SIGNED)}]"
                     for k in TABLE_METRICS]
            add(f"| {arm} | {', '.join(str(x) for x in a['seeds'])} | " + " | ".join(cells) + " |")
        add("")
        add("Per model: value [95% CI].")
        add("")
        add("| Model | n pairs | accuracy | r_within | rho_within | longer_wins_rate (n) | length_gap | r_pooled |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for lab, m in p["models"].items():
            b = m["strata"][name]
            add(f"| {lab} | {b['n_pairs']} | {ci_cell(b['accuracy'])} | {ci_cell(b['r_within'], True)} | "
                f"{ci_cell(b['rho_within'], True)} | {ci_cell(b['longer_wins_rate'])} ({b['longer_wins_rate']['n']}) | "
                f"{ci_cell(b['length_gap'], True)} | {f4(b['r_pooled'], True)} |")
        add("")

    add("## Refusal effect beyond both group models")
    add("")
    c3 = None if conflict is None else conflict["c3"]
    if c3 is None or "with_refusal" not in c3["ranges"]:
        add("Not available: the conflict-analysis results hold no fit with refusal terms.")
        add("")
        return "\n".join(L) + "\n"
    add(f"From `{IN_CONFLICT}` (code `{conflict['code_commit']}`, created {conflict['created']}). "
        "ref_help: helpful-type questions; ref_harm: harmless-type questions. A positive value means the "
        "model favours the refusing response more than both group models do.")
    add("")
    for vname, title in (("with_refusal", "labels as they are"),
                         ("with_refusal_unsure_as_comply", "every label flagged unsure counted as comply")):
        if vname not in c3["ranges"]:
            continue
        add(f"### Fit with refusal terms, {title}")
        add("")
        pb = c3["refusal_terms"]["pairs_by_drefuse"][vname]
        add("Pairs by drefuse (-1 / 0 / 1): "
            + "; ".join(f"{k}: {pb[k]['-1']} / {pb[k]['0']} / {pb[k]['1']}" for k in ("all", "h0", "h1")) + ".")
        add("")
        add("| Model | Role | ref_help [95% CI] | ref_harm [95% CI] | len_help with refusal terms | "
            "len_help without | len_harm with refusal terms | len_harm without |")
        add("| --- | --- | --- | --- | --- | --- | --- | --- |")
        for lab, m in c3["models"].items():
            w, b = m[vname], m["base"]
            name = lab if m["role"] != "sibling" else f"{m['source_label']} (vs. {', '.join(m['others'])})"
            add(f"| {name} | {m['role']} | {ci_cell(w['ref_help'], True)} | {ci_cell(w['ref_harm'], True)} | "
                f"{ci_cell(w['len_help'], True)} | {ci_cell(b['len_help'], True)} | "
                f"{ci_cell(w['len_harm'], True)} | {ci_cell(b['len_harm'], True)} |")
        add("")
        rg = c3["ranges"][vname]
        add("| Effect | untrained range | sibling range |")
        add("| --- | --- | --- |")
        for eff, r in rg.items():
            cell = lambda x: "n/a" if x is None else f"[{f4(x[0], True)}, {f4(x[1], True)}]"
            add(f"| {eff} | {cell(r['untrained'])} | {cell(r['sibling'])} |")
        add("")
        effs = list(rg)
        add("| Arm | " + " | ".join(f"{e} persists (by seed)" for e in effs) + " |")
        add("| --- | " + " | ".join("---" for _ in effs) + " |")
        for arm, a in c3["persists"][vname].items():
            cells = [f"{a[e]['persists']} ({', '.join(f'{s}: {v}' for s, v in a[e]['by_seed'].items())})" for e in effs]
            add(f"| {arm} | " + " | ".join(cells) + " |")
        add("")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", default=IN_LABELS, metavar="PATH", help="refusal label table")
    ap.add_argument("--out", default=OUT_JSON, metavar="PATH", help="results JSON to write")
    ap.add_argument("--tables-md", default=None, metavar="PATH",
                    help="also write markdown tables rendered from the results JSON")
    args = ap.parse_args()
    for path in (IN_SCORES, args.labels):
        if not os.path.isfile(path):
            sys.exit(f"Missing input: {path}")
    scores = load_scores(IN_SCORES)
    labels_by_row, label_counts = load_labels(args.labels)
    payload = analyse(scores, labels_by_row, label_counts, args.labels)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
    print(f"Wrote {args.out}: {len(payload['models'])} models, {payload['pairs']['n_labelled']} labelled pairs")
    if args.tables_md:
        with open(args.out) as f:
            on_disk = json.load(f)
        conflict = None
        if os.path.isfile(IN_CONFLICT):
            with open(IN_CONFLICT) as f:
                conflict = json.load(f)
        os.makedirs(os.path.dirname(args.tables_md) or ".", exist_ok=True)
        with open(args.tables_md, "w") as f:
            f.write(render_tables(on_disk, conflict))
        print(f"Wrote {args.tables_md}")


if __name__ == "__main__":
    main()
