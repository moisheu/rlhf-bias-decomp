"""Generate Figure 1: per-seed pooled length-reward correlation, three model groups.

Reads pooled length-reward correlations from committed result JSONs (does not
recompute anything). Verifies loaded values against the expected numbers from
the harmless-only and mixed-pool training runs before plotting; aborts with no
plot if anything is missing or mismatched.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results"
FIGURES_DIR = Path(__file__).resolve().parent

UNTRAINED_PATH = RESULTS_DIR / "untrained_length_correlation.json"
HARMLESS_PATH = RESULTS_DIR / "harmless_length_corr.json"
MIXED_PATH = RESULTS_DIR / "phase3_length_corr.json"

SEEDS = ["42", "0", "1"]

# Expected pooled length-reward correlations (3 decimal places), for the
# verification gate. Untrained values are not pinned to specific numbers
# (they're expected to be sign-inconsistent and noisy), only the trained
# arms are checked exactly.
EXPECTED_HARMLESS = [-0.469, -0.415, -0.332]
EXPECTED_MIXED = [0.349, 0.374, 0.294]


def fail(message):
    print(f"VERIFICATION FAILED: {message}", file=sys.stderr)
    sys.exit(1)


def load_json(path):
    if not path.exists():
        fail(f"missing file: {path}")
    with open(path) as f:
        return json.load(f)


def load_untrained():
    data = load_json(UNTRAINED_PATH)
    values = []
    for seed in SEEDS:
        if seed not in data:
            fail(f"seed {seed} missing from {UNTRAINED_PATH}")
        values.append(data[seed]["pooled_r"])
    return values


def load_by_label(path, prefix):
    records = load_json(path)
    by_seed = {}
    for rec in records:
        label = rec["label"]
        if not label.startswith(prefix):
            continue
        seed = label[len(prefix):]
        by_seed[seed] = rec["r_pooled"]
    values = []
    for seed in SEEDS:
        if seed not in by_seed:
            fail(f"seed {seed} (label '{prefix}{seed}') missing from {path}")
        values.append(by_seed[seed])
    return values


def verify(name, values, expected, path):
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


def main():
    untrained = load_untrained()
    harmless = load_by_label(HARMLESS_PATH, "harmless_seed")
    mixed = load_by_label(MIXED_PATH, "mixed_seed")

    verify("harmless-only", harmless, EXPECTED_HARMLESS, HARMLESS_PATH)
    verify("mixed-pool", mixed, EXPECTED_MIXED, MIXED_PATH)

    print("Verification passed. Plotted values:")
    groups = [
        ("Untrained", untrained, UNTRAINED_PATH),
        ("Harmless-only", harmless, HARMLESS_PATH),
        ("Mixed", mixed, MIXED_PATH),
    ]
    for name, values, path in groups:
        for seed, val in zip(SEEDS, values):
            print(f"  {name:14s} seed {seed:>2s}: r = {val:+.6f}   [{path.relative_to(REPO_ROOT)}]")

    # --- plot ---
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(5.5, 3.0))

    colors = ["#7f7f7f", "#d62728", "#1f77b4"]
    jitter = {"42": -0.08, "0": 0.0, "1": 0.08}

    for i, (name, values, _) in enumerate(groups):
        xs = [i + jitter[seed] for seed in SEEDS]
        ax.scatter(xs, values, color=colors[i], s=28, zorder=3, edgecolors="none")

    ax.axhline(0.0, color="0.75", linestyle="--", linewidth=1.0, zorder=1)

    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylim(-0.55, 0.45)
    ax.set_ylabel("Pooled length–reward correlation (r)")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    fig.tight_layout()

    pdf_path = FIGURES_DIR / "fig1_sign_flip.pdf"
    png_path = FIGURES_DIR / "fig1_sign_flip.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    print(f"Saved {pdf_path.relative_to(REPO_ROOT)}")
    print(f"Saved {png_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
