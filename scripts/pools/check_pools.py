"""Rebuild every training pool and the eval set, and compare them with the committed records.

Pools are rebuilt with the loaders the training code uses, at the pinned dataset revisions.
Each row is reduced to sha1(chosen + "\\x00" + rejected), so no text is kept or written.

    eval set          load_hh_rlhf_eval_subset(n=1000, split="test", seed=42)
                      tags compared with results/eval_subset_tags_seed42.json
    mixed pools       load_hh_rlhf_mixed(n=30000, seed=s) for s in 42, 0, 1
                      tags compared with results/mixed_pool_subset_tags_seed{s}.json
                      (the seed-42 pool is also the pool of the pool-matched and
                      reweighted judges)
    harmless-only     load_hh_rlhf_subset(n=30000)
                      compared row by row with the first 30,000 harmless-base rows
                      in dataset order
    helpful-only      load_hh_rlhf_helpful(n=30000, seed=42)
                      rows per subset compared with the recorded run arguments
    PKU-SafeRLHF      pku_pairs_stats("train", 30000, seed=42) and the eval sample
                      compared with the recorded run arguments

A sha256 fingerprint of each pool's ordered row keys is written to results/pool_checks.json,
so a later rebuild can be compared with this one. The script exits with status 1 if any
comparison fails.

Run from the repo root (downloads the two datasets on first use):
    python -m scripts.pools.check_pools [--out results/pool_checks.json]
"""
import argparse
import hashlib
import json
import sys
from collections import Counter

from datasets import load_dataset

from rlhf_bias import data as du
from scripts.pools.build_subset_tags import key_of

OUT = "results/pool_checks.json"
N_POOL = 30000
EVAL_N, EVAL_SEED = 1000, 42
MIXED_SEEDS = (42, 0, 1)
HARMLESS = "harmless-base"
RUN_ARGS_HELPFUL = "results/helpful_logs/run_args_helpful_seed42.json"
RUN_ARGS_PKU = "results/pku_logs/run_args_pku_pooled_seed42.json"


def keys_of(ds):
    return [key_of(c, r) for c, r in zip(ds["chosen"], ds["rejected"])]


def fingerprint(keys):
    return hashlib.sha256("\n".join(keys).encode()).hexdigest()


def subset_lookup(split):
    """sha1 key -> subset for one split, first match in canonical subset order, plus per-subset keys."""
    lookup, per_subset = {}, {}
    for subset in du.HH_RLHF_SUBSETS:
        ds = load_dataset(du.HH_RLHF_REPO, revision=du.HH_RLHF_REVISION, data_dir=subset, split=split)
        per_subset[subset] = keys_of(ds)
        for k in per_subset[subset]:
            lookup.setdefault(k, subset)
    return lookup, per_subset


def load_json(path):
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=OUT, metavar="PATH", help="JSON file to write")
    args = ap.parse_args()

    checks, pools = [], {}

    def check(name, ok, detail):
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'OK      ' if ok else 'MISMATCH'}  {name}: {detail}")

    print("Building subset lookups...")
    train_lookup, train_subsets = subset_lookup("train")
    test_lookup, _ = subset_lookup("test")

    print("Eval set")
    keys = keys_of(du.load_hh_rlhf_eval_subset(n=EVAL_N, split="test", seed=EVAL_SEED))
    tags = [test_lookup.get(k) for k in keys]
    committed = load_json("results/eval_subset_tags_seed42.json")["tags"]
    committed = [committed[str(i)] for i in range(len(committed))]
    pools["eval"] = {"loader": f"load_hh_rlhf_eval_subset(n={EVAL_N}, split='test', seed={EVAL_SEED})", "n": len(keys),
                     "subset_counts": dict(Counter(tags)), "fingerprint": fingerprint(keys)}
    check("eval set tags equal results/eval_subset_tags_seed42.json", tags == committed,
          f"{sum(a == b for a, b in zip(tags, committed))} of {len(committed)} rows agree")

    for seed in MIXED_SEEDS:
        print(f"Mixed pool, seed {seed}")
        keys = keys_of(du.load_hh_rlhf_mixed(n=N_POOL, seed=seed))
        tags = [train_lookup.get(k) for k in keys]
        committed = load_json(f"results/mixed_pool_subset_tags_seed{seed}.json")["tags"]
        counts = Counter(tags)
        pools[f"mixed_seed{seed}"] = {"loader": f"load_hh_rlhf_mixed(n={N_POOL}, seed={seed})", "n": len(keys),
                                      "subset_counts": dict(counts), "harmless_share": counts[HARMLESS] / len(keys),
                                      "fingerprint": fingerprint(keys)}
        check(f"mixed pool seed {seed} tags equal results/mixed_pool_subset_tags_seed{seed}.json", tags == committed,
              f"{sum(a == b for a, b in zip(tags, committed))} of {len(committed)} rows agree, "
              f"harmless share {100 * counts[HARMLESS] / len(keys):.2f}%")

    print("Harmless-only pool")
    keys = keys_of(du.load_hh_rlhf_subset(n=N_POOL))
    first = train_subsets[HARMLESS][:N_POOL]
    pools["harmless"] = {"loader": f"load_hh_rlhf_subset(n={N_POOL})", "n": len(keys),
                         "subset_counts": dict(Counter(train_lookup.get(k) for k in keys)), "fingerprint": fingerprint(keys)}
    check("harmless-only pool is the first 30,000 harmless-base rows in dataset order", keys == first,
          f"{sum(a == b for a, b in zip(keys, first))} of {len(first)} rows agree, "
          f"harmless-base has {len(train_subsets[HARMLESS])} train rows")

    print("Helpful-only pool")
    keys = keys_of(du.load_hh_rlhf_helpful(n=N_POOL, seed=42))
    counts = du.hh_rlhf_helpful_subset_counts(n=N_POOL, seed=42)
    recorded = load_json(RUN_ARGS_HELPFUL)["pool_subset_counts"]
    harmless_keys = set(train_subsets[HARMLESS])
    pools["helpful"] = {"loader": f"load_hh_rlhf_helpful(n={N_POOL}, seed=42)", "n": len(keys),
                        "subset_counts": dict(counts), "fingerprint": fingerprint(keys)}
    check(f"helpful-only pool rows per subset equal {RUN_ARGS_HELPFUL}", dict(counts) == recorded, json.dumps(dict(counts)))
    check("helpful-only pool holds no harmless-base pair", not any(k in harmless_keys for k in keys),
          f"{sum(k in harmless_keys for k in keys)} of {len(keys)} rows are also harmless-base pairs")

    print("PKU-SafeRLHF")
    recorded = load_json(RUN_ARGS_PKU)["pku"]
    train_stats = du.pku_pairs_stats("train", N_POOL, seed=42)
    eval_stats = du.pku_pairs_stats("test", EVAL_N, seed=EVAL_SEED, assign_seed=EVAL_SEED + 2000)
    pools["pku_train"], pools["pku_eval"] = train_stats, eval_stats
    check(f"PKU-SafeRLHF train pool statistics equal {RUN_ARGS_PKU}", train_stats == recorded["train"],
          f"n {train_stats['n']}, labels differ on {train_stats['n_better_ne_safer']}, "
          f"safety label kept on {train_stats['pooled_assigned_safer']}")
    check(f"PKU-SafeRLHF eval sample statistics equal {RUN_ARGS_PKU}", eval_stats == recorded["eval"],
          f"n {eval_stats['n']}, labels differ on {eval_stats['n_better_ne_safer']}")

    out = {
        "description": "Pools and eval set rebuilt from the pinned dataset revisions and compared with the committed records.",
        "datasets": {
            du.HH_RLHF_REPO: {"revision": du.HH_RLHF_REVISION},
            du.PKU_SAFERLHF_REPO: {"revision": du.PKU_SAFERLHF_REVISION, "config": du.PKU_SAFERLHF_CONFIG},
        },
        "row_key": "sha1(chosen + NUL + rejected); a pool fingerprint is the sha256 of its row keys joined by newlines",
        "pools": pools,
        "checks": checks,
        "all_ok": all(c["ok"] for c in checks),
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(f"Wrote {args.out}: {sum(c['ok'] for c in checks)} of {len(checks)} checks passed")
    if not out["all_ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
