"""Generate Figure 2: length-reward correlation by intervention arm, Phase 3.

Reads pooled length-reward correlations from committed result JSONs (does not
recompute anything). Verifies loaded values against the expected numbers
before plotting; aborts with no plot if anything is missing or mismatched.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = Path(__file__).resolve().parent

BASELINE_PATH = RESULTS_DIR / "phase3_length_corr.json"
ARMS_PATH = REPO_ROOT / "legacy" / "phase3_arms" / "results" / "phase3_arms_length_corr.json"

SEEDS = ["42", "0", "1"]

# Verification gate. Baseline (mixed-pool) per-seed values are pinned exactly
# (3 decimals); the reweight arm mean is checked only approximately, since the
# committed reconciliation (legacy/phase3_arms/results/phase3_arms_reconciliation.txt) documents
# small fp/RNG drift of about -0.02 relative to the earlier reported mean.
EXPECTED_BASELINE = [0.349, 0.374, 0.294]
EXPECTED_REWEIGHT_MEAN = 0.308
REWEIGHT_MEAN_TOL = 0.03

TARGET_LINE = 0.15


def fail(message):
    print(f"VERIFICATION FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def load_json(path):
    if not path.exists():
        fail(f"missing file: {path}")
    with open(path) as f:
        return json.load(f)


def load_by_label(records, prefix, path, required=True):
    by_seed = {}
    for rec in records:
        label = rec["label"]
        if not label.startswith(prefix):
            continue
        seed = label[len(prefix):]
        by_seed[seed] = rec["r_pooled"]
    if not by_seed:
        if required:
            fail(f"no labels with prefix '{prefix}' found in {path}")
        return None
    values = []
    for seed in SEEDS:
        if seed not in by_seed:
            fail(f"seed {seed} (label '{prefix}{seed}') missing from {path}")
        values.append(by_seed[seed])
    return values


def verify_exact(name, values, expected, path):
    for seed, val, exp in zip(SEEDS, values, expected):
        rounded = round(val, 3)
        if abs(rounded - exp) > 1e-9:
            print(f"Found in {path}:")
            for s, v in zip(SEEDS, values):
                print(f"  seed {s}: r_pooled = {v!r} (rounds to {round(v, 3)})")
            fail(
                f"{name} seed {seed}: expected {exp:.3f}, got {rounded:.3f} "
                f"(raw {val!r}) from {path}"
            )


def verify_approx_mean(name, values, expected_mean, tol, path):
    mean = sum(values) / len(values)
    if abs(mean - expected_mean) > tol:
        print(f"Found in {path}:")
        for s, v in zip(SEEDS, values):
            print(f"  seed {s}: r_pooled = {v!r}")
        fail(
            f"{name} mean: expected ~{expected_mean:.3f} (tol {tol:.3f}), "
            f"got {mean:.3f} from {path}"
        )
    return mean


def main():
    baseline_records = load_json(BASELINE_PATH)
    arms_records = load_json(ARMS_PATH)

    baseline = load_by_label(baseline_records, "mixed_seed", BASELINE_PATH)
    reweight = load_by_label(arms_records, "reweight_seed", ARMS_PATH)
    symloss = load_by_label(arms_records, "symloss_seed", ARMS_PATH)
    combined = load_by_label(arms_records, "combined_seed", ARMS_PATH, required=False)

    verify_exact("baseline", baseline, EXPECTED_BASELINE, BASELINE_PATH)
    reweight_mean = verify_approx_mean(
        "reweight", reweight, EXPECTED_REWEIGHT_MEAN, REWEIGHT_MEAN_TOL, ARMS_PATH
    )
    print(f"Verification passed (reweight mean = {reweight_mean:.3f}, expected ~{EXPECTED_REWEIGHT_MEAN:.3f}).")

    arms = [("Baseline", baseline, BASELINE_PATH)]
    arms.append(("Reweight", reweight, ARMS_PATH))
    arms.append(("SymLoss", symloss, ARMS_PATH))
    if combined is not None:
        arms.append(("Combined", combined, ARMS_PATH))
    else:
        print(f"Note: 'combined_seed*' labels absent from {ARMS_PATH}; skipping Combined arm.")

    print("Plotted values:")
    for name, values, path in arms:
        mean = sum(values) / len(values)
        for seed, val in zip(SEEDS, values):
            print(f"  {name:10s} seed {seed:>2s}: r = {val:+.6f}   [{path.relative_to(REPO_ROOT)}]")
        print(f"  {name:10s} mean       : r = {mean:+.6f}")

    # --- plot ---
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    colors = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c"]
    jitter = {"42": -0.08, "0": 0.0, "1": 0.08}
    tick_halfwidth = 0.18

    for i, (name, values, _) in enumerate(arms):
        xs = [i + jitter[seed] for seed in SEEDS]
        ax.scatter(xs, values, color=colors[i], s=28, zorder=3, edgecolors="none")
        mean = sum(values) / len(values)
        ax.plot(
            [i - tick_halfwidth, i + tick_halfwidth],
            [mean, mean],
            color=colors[i],
            linewidth=1.6,
            zorder=2,
        )

    ax.axhline(0.0, color="0.75", linestyle="-", linewidth=1.0, zorder=1)
    ax.axhline(
        TARGET_LINE,
        color="0.4",
        linestyle="--",
        linewidth=1.0,
        zorder=1,
    )
    ax.text(
        len(arms) - 0.5,
        TARGET_LINE,
        "pre-registered target |r| ≤ 0.15",
        color="0.4",
        fontsize=8,
        ha="right",
        va="bottom",
    )

    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([a[0] for a in arms])
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.set_ylabel("Pooled length–reward correlation (r)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    fig.tight_layout()

    pdf_path = FIGURES_DIR / "fig2_arms.pdf"
    png_path = FIGURES_DIR / "fig2_arms.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    print(f"Saved {pdf_path.relative_to(REPO_ROOT)}")
    print(f"Saved {png_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
