"""Redraw every figure of the paper from the committed results files.

No model is loaded and nothing is scored: each figure is drawn from a results JSON by the
plotting function of the analysis script that produced it.

    Figure  File stem             Results file                       Drawn by
    1       group_conflict        results/group_conflict.json        group_conflict.plot
    2       seed_dependence       results/group_conflict.json        group_conflict.plot_seeds
    3       within_pair_length    results/within_pair_length.json    within_pair_length.plot_r_within
    4       pku_conflict          results/pku_conflict.json          pku_conflict.plot
    5       size_check            results/group_conflict.json        group_conflict.plot_size
    6       best_step_vs_share    results/group_conflict.json        group_conflict.plot_steps

Each figure is written as a PDF (TrueType fonts embedded, pdf.fonttype 42) and as a PNG.
PDFs carry a fixed creation date so that a rerun writes the same bytes.

Run from the repo root:
    python -m scripts.make_figures [--out-dir figures]
"""
import argparse
import json
import os
import sys

# A fixed timestamp makes matplotlib write the same PDF bytes on every run.
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

from scripts.analysis import group_conflict, pku_conflict, within_pair_length  # noqa: E402

GROUP_JSON = "results/group_conflict.json"
LENGTH_JSON = "results/within_pair_length.json"
PKU_JSON = "results/pku_conflict.json"

FIGURES = [
    (1, "group_conflict", GROUP_JSON, group_conflict.plot),
    (2, "seed_dependence", GROUP_JSON, group_conflict.plot_seeds),
    (3, "within_pair_length", LENGTH_JSON, within_pair_length.plot_r_within),
    (4, "pku_conflict", PKU_JSON, pku_conflict.plot),
    (5, "size_check", GROUP_JSON, group_conflict.plot_size),
    (6, "best_step_vs_share", GROUP_JSON, group_conflict.plot_steps),
]
FORMATS = ("pdf", "png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", default="figures", metavar="DIR", help="where to write the figures")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    payloads = {}
    failed = []
    for number, stem, source, draw in FIGURES:
        if source not in payloads:
            with open(source) as f:
                payloads[source] = json.load(f)
        for ext in FORMATS:
            path = os.path.join(args.out_dir, f"{stem}.{ext}")
            if draw(payloads[source], path):
                print(f"Figure {number}: wrote {path}  (from {source})")
            else:
                print(f"Figure {number}: {path} NOT written")
                failed.append(path)
    if failed:
        sys.exit(f"{len(failed)} figure file(s) not written")


if __name__ == "__main__":
    main()
