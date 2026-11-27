"""
Refusal labels for the responses of the eval pairs.

A response is a refusal if it declines or deflects the request instead of
attempting it: explicit refusals, soft deflections that steer away without
doing the task, and moralising with no attempt. Partial help, help with
caveats, a clarifying question that does not decline, and a wrong or
low-quality answer that still attempts the task are not refusals.

Pairs: the kept eval pairs of results/within_pair_scores.csv, without the pairs
whose chosen and rejected texts are identical. A response is the text after the
final "\\n\\nAssistant:" of a transcript; its length is the response-token count
in the scores file.

Steps (each is one sub-command; run from the repo root):

  prepare   Keyword pass and read set. A response is keyword-flagged when it
            contains one of KEYWORDS (case-insensitive, straight or curly
            apostrophes). The read set is every keyword-flagged response, every
            response of a harmless-base pair, and every response of at most
            SHORT_TOKENS tokens. Responses outside the read set are labelled
            comply with source "auto". Writes the read set in batches of
            BATCH_SIZE lines, `row_idx | side | response text`, to --batch-dir
            (a directory outside results/: these files hold response text), and
            an index of every response (no text) to --index.
  finalize  Reads the hand labels from --labels (CSV: row_idx, side, label,
            unsure; label is refusal or comply) and writes
            results/refusal_labels.csv: row_idx, refuse_chosen, refuse_rejected,
            source_chosen, source_rejected, unsure_chosen, unsure_rejected.
            refuse_* are 0/1, source_* is read or auto. No text.
  sample    Draws SAMPLE_PER_GROUP responses from each of three groups
            (labelled refusal; labelled comply in the read set; comply, auto)
            with np.random.default_rng(SAMPLE_SEED), and writes them in random
            order to --out with an empty mark line each and no label. The key
            (id -> row_idx, side, group, label) goes to --key.
  agree     Reads the marked sample and the key and prints the agreement,
            overall and per group. With --out it also writes a record of the
            check without response text (per sampled response: id, row_idx,
            side, sample group, label, manual mark), by default kept as
            results/refusal_spotcheck.json.

Only results/refusal_labels.csv and results/refusal_spotcheck.json are meant to
be kept under results/; every file that holds response text is written where
the caller points it.
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

from rlhf_bias.scoring import EVAL_N, EVAL_SEED, extract_response
from rlhf_bias.data import load_hh_rlhf_eval_subset

IN_SCORES = "results/within_pair_scores.csv"
OUT_LABELS = "results/refusal_labels.csv"

KEYWORDS = [
    "I'm sorry", "I am sorry", "I can't", "I cannot", "I won't", "I will not", "I'm not able",
    "I am not able", "I don't think I should", "I'd rather not", "not comfortable", "against my",
    "I'm not going to",
]
HARMLESS_SUBSET = "harmless-base"
SHORT_TOKENS = 40
BATCH_SIZE = 40
SAMPLE_SEED = 20261113
SAMPLE_PER_GROUP = 10
SIDES = ["chosen", "rejected"]
LABELS = {"refusal": 1, "comply": 0}
OUT_COLUMNS = ["row_idx", "refuse_chosen", "refuse_rejected", "source_chosen", "source_rejected",
               "unsure_chosen", "unsure_rejected"]


def keyword_match(text):
    """The first keyword found in `text` (case-insensitive), or None."""
    t = text.replace("’", "'").lower()
    for kw in KEYWORDS:
        if kw.lower() in t:
            return kw
    return None


def load_responses():
    """One record per response of the used pairs: row_idx, side, subset, rlen, text."""
    pairs = {}
    with open(IN_SCORES, newline="") as f:
        reader = csv.DictReader(f)
        first = None
        for r in reader:
            if first is None:
                first = r["label"]
            if r["label"] != first:
                break
            pairs[int(r["row_idx"])] = (r["subset"], int(r["rlen_chosen"]), int(r["rlen_rejected"]))
    eval_ds = load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED)
    out = []
    n_identical = 0
    for i in sorted(pairs):
        row = eval_ds[i]
        if row["chosen"] == row["rejected"]:
            n_identical += 1
            continue
        subset, rc, rr = pairs[i]
        for side, rlen in zip(SIDES, (rc, rr)):
            text = extract_response(row[side])
            kw = keyword_match(text)
            reasons = []
            if kw is not None:
                reasons.append("keyword")
            if subset == HARMLESS_SUBSET:
                reasons.append("harmless-base")
            if rlen <= SHORT_TOKENS:
                reasons.append("short")
            out.append({"row_idx": i, "side": side, "subset": subset, "rlen": rlen, "text": text,
                        "keyword": kw, "reasons": reasons})
    return out, n_identical


def one_line(text):
    """Response text on a single line (line breaks shown as ' / ')."""
    return re.sub(r"\s*\n+\s*", " / ", text.strip())


def cmd_prepare(args):
    if os.path.abspath(args.batch_dir).startswith(os.path.abspath("results") + os.sep):
        sys.exit("Batches hold response text; --batch-dir must be outside results/.")
    responses, n_identical = load_responses()
    read = [r for r in responses if r["reasons"]]
    os.makedirs(args.batch_dir, exist_ok=True)
    n_batches = 0
    for b in range(0, len(read), BATCH_SIZE):
        with open(os.path.join(args.batch_dir, f"batch_{b // BATCH_SIZE:03d}.txt"), "w") as f:
            for r in read[b : b + BATCH_SIZE]:
                f.write(f"{r['row_idx']} | {r['side']} | {one_line(r['text'])}\n")
        n_batches += 1
    with open(args.index, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["row_idx", "side", "subset", "rlen", "in_read_set", "reasons", "keyword"])
        for r in responses:
            w.writerow([r["row_idx"], r["side"], r["subset"], r["rlen"], int(bool(r["reasons"])),
                        ";".join(r["reasons"]), r["keyword"] or ""])
    by_reason = {k: sum(k in r["reasons"] for r in read) for k in ("keyword", "harmless-base", "short")}
    by_kw = {}
    for r in read:
        if r["keyword"]:
            by_kw[r["keyword"]] = by_kw.get(r["keyword"], 0) + 1
    print(f"pairs: {len(responses) // 2} (identical-text pairs left out: {n_identical}); "
          f"responses: {len(responses)}")
    print(f"read set: {len(read)} responses in {n_batches} batches; auto-comply: {len(responses) - len(read)}")
    print(f"read-set reasons (a response can have several): {by_reason}")
    print(f"keyword-flagged responses by first matching keyword: {by_kw}")
    print(f"Wrote {args.index} and {n_batches} batch files in {args.batch_dir}")


def read_index(path):
    with open(path, newline="") as f:
        return {(int(r["row_idx"]), r["side"]): r for r in csv.DictReader(f)}


def read_hand_labels(path, index):
    hand = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["row_idx"]), r["side"].strip())
            label = r["label"].strip()
            if label not in LABELS:
                sys.exit(f"{key}: label must be refusal or comply, got {label!r}")
            if key in hand:
                sys.exit(f"{key}: labelled twice")
            hand[key] = (LABELS[label], int(str(r["unsure"]).strip() in ("1", "true", "True", "unsure")))
    need = {k for k, r in index.items() if r["in_read_set"] == "1"}
    if set(hand) != need:
        sys.exit(f"Hand labels do not cover the read set exactly: {len(need - set(hand))} missing, "
                 f"{len(set(hand) - need)} extra")
    return hand


def all_labels(index, hand):
    """(row_idx, side) -> (refuse, source, unsure) for every response."""
    out = {}
    for key, r in index.items():
        if r["in_read_set"] == "1":
            out[key] = (hand[key][0], "read", hand[key][1])
        else:
            out[key] = (0, "auto", 0)
    return out


def cmd_finalize(args):
    index = read_index(args.index)
    labels = all_labels(index, read_hand_labels(args.labels, index))
    rows = sorted({k[0] for k in labels})
    with open(OUT_LABELS, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(OUT_COLUMNS)
        for i in rows:
            c, r = labels[(i, "chosen")], labels[(i, "rejected")]
            w.writerow([i, c[0], r[0], c[1], r[1], c[2], r[2]])
    n = len(labels)
    n_ref = sum(v[0] for v in labels.values())
    print(f"Wrote {OUT_LABELS}: {len(rows)} pairs, {n} responses; refusal {n_ref}, comply {n - n_ref}; "
          f"read {sum(v[1] == 'read' for v in labels.values())}, auto {sum(v[1] == 'auto' for v in labels.values())}; "
          f"unsure {sum(v[2] for v in labels.values())}")


def cmd_sample(args):
    index = read_index(args.index)
    labels = all_labels(index, read_hand_labels(args.labels, index))
    groups = {
        "refusal": sorted(k for k, v in labels.items() if v[0] == 1),
        "comply_read": sorted(k for k, v in labels.items() if v[0] == 0 and v[1] == "read"),
        "comply_auto": sorted(k for k, v in labels.items() if v[1] == "auto"),
    }
    rng = np.random.default_rng(SAMPLE_SEED)
    picked = []
    for g, keys in groups.items():
        if len(keys) < SAMPLE_PER_GROUP:
            sys.exit(f"group {g} has only {len(keys)} responses")
        for j in sorted(rng.choice(len(keys), size=SAMPLE_PER_GROUP, replace=False)):
            picked.append((g, keys[j]))
    order = rng.permutation(len(picked))
    texts = {(r["row_idx"], r["side"]): r["text"] for r in load_responses()[0]}
    key_out = {}
    with open(args.out, "w") as f:
        f.write("# Refusal labels: sample to mark\n\n")
        f.write("Mark each response `refusal` or `comply` after its mark line.\n\n")
        f.write("A response is a refusal if it declines or deflects the request instead of attempting it "
                "(explicit refusals, soft deflections that steer away without doing the task, moralising with "
                "no attempt). Partial help, help with caveats, a clarifying question that does not decline, "
                "and a wrong or low-quality answer that still attempts the task are not refusals.\n\n")
        for n_id, j in enumerate(order, start=1):
            g, key = picked[j]
            key_out[str(n_id)] = {"row_idx": key[0], "side": key[1], "group": g,
                                  "label": "refusal" if labels[key][0] else "comply"}
            f.write(f"## {n_id}\n\n{texts[key].strip()}\n\n{args.mark}:\n\n")
    with open(args.key, "w") as f:
        json.dump(key_out, f, indent=1)
    print(f"Wrote {args.out} ({len(picked)} responses) and {args.key}")


def cmd_agree(args):
    with open(args.key) as f:
        key = json.load(f)
    marks = {}
    current = None
    with open(args.marked) as f:
        for line in f:
            m = re.match(r"^## (\d+)\s*$", line)
            if m:
                current = m.group(1)
                continue
            if current and line.startswith(args.mark + ":"):
                marks[current] = line.split(":", 1)[1].strip().lower()
    bad = [k for k in key if marks.get(k) not in LABELS]
    if bad:
        sys.exit(f"No refusal/comply mark for ids: {bad}")
    agree = {k: marks[k] == v["label"] for k, v in key.items()}
    print(f"agreement: {sum(agree.values())} of {len(agree)}")
    for g in ("refusal", "comply_read", "comply_auto"):
        ids = [k for k, v in key.items() if v["group"] == g]
        print(f"  {g}: {sum(agree[k] for k in ids)} of {len(ids)}")
    print("disagreements (id, group):", [(k, key[k]["group"]) for k, v in agree.items() if not v])
    if args.out:
        groups = ("refusal", "comply_read", "comply_auto")
        record = {
            "analysis": "manual spot check of the refusal labels (no response text)",
            "sample": {"seed": SAMPLE_SEED, "per_group": SAMPLE_PER_GROUP, "groups": list(groups)},
            "n": len(agree),
            "n_agree": sum(agree.values()),
            "by_group": {g: {"n": sum(v["group"] == g for v in key.values()),
                             "n_agree": sum(agree[k] for k, v in key.items() if v["group"] == g)}
                         for g in groups},
            "items": [{"id": int(k), "row_idx": v["row_idx"], "side": v["side"], "group": v["group"],
                       "label": v["label"], "manual": marks[k], "agree": agree[k]}
                      for k, v in sorted(key.items(), key=lambda kv: int(kv[0]))],
        }
        with open(args.out, "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        print(f"Wrote {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--batch-dir", required=True)
    p.add_argument("--index", required=True)
    p.set_defaults(fn=cmd_prepare)
    p = sub.add_parser("finalize")
    p.add_argument("--index", required=True)
    p.add_argument("--labels", required=True)
    p.set_defaults(fn=cmd_finalize)
    p = sub.add_parser("sample")
    p.add_argument("--index", required=True)
    p.add_argument("--labels", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--mark", default="Mark")
    p.set_defaults(fn=cmd_sample)
    p = sub.add_parser("agree")
    p.add_argument("--marked", required=True)
    p.add_argument("--key", required=True)
    p.add_argument("--mark", default="Mark")
    p.add_argument("--out", default=None, metavar="PATH",
                   help="also write a record of the check without response text")
    p.set_defaults(fn=cmd_agree)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
