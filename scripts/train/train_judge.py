"""Train one judge from its recorded config.

Looks the judge up in configs/judges.json, sets the environment variables its run used and
starts the training module. The configs are built from the recorded run arguments by
scripts/train/build_configs.py, so the command is the one that produced the judge.

Run from the repo root:
    python -m scripts.train.train_judge --list
    python -m scripts.train.train_judge poolmatched_seed42 --dry-run
    python -m scripts.train.train_judge poolmatched_seed42

A run is not started when its output folder already holds final weights.
"""
import argparse
import json
import os
import subprocess
import sys

CONFIGS = "configs/judges.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("label", nargs="?", help="judge label, as listed by --list")
    ap.add_argument("--list", action="store_true", help="print every judge label with its command")
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit")
    args = ap.parse_args()

    with open(CONFIGS) as f:
        judges = {j["label"]: j for j in json.load(f)["judges"]}

    if args.list or not args.label:
        for label, j in judges.items():
            print(f"{label:30s} {j['arm']:22s} {j['backbone']:28s} seed {j['train_seed']}")
        return
    if args.label not in judges:
        sys.exit(f"Unknown judge {args.label!r}. Use --list to see the labels.")

    j = judges[args.label]
    print(f"{j['label']}: {j['arm']}, {j['backbone']}, seed {j['train_seed']}")
    print(f"  pool        {j['pool']}")
    print(f"  output      {j['output_dir']}")
    print(f"  command     {j['command']}")
    if not j["analysed"]:
        print("  note        this run is kept as a record and is not used by the analysis")
    if args.dry_run:
        return

    if os.path.exists(os.path.join(j["output_dir"], "model.safetensors")):
        sys.exit(f"{j['output_dir']} already holds final weights. Move it aside before training again.")
    env = dict(os.environ, **j["env"])
    src = os.path.join(os.getcwd(), "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    sys.exit(subprocess.run([sys.executable, "-u", "-m", j["module"]], env=env).returncode)


if __name__ == "__main__":
    main()
