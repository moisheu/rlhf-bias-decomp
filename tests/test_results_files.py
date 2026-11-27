"""Checks on the committed results files: no text, and every file documented."""
import csv
import json
import os
import re
import subprocess

import pytest

TEXT_COLUMNS = {"text", "prompt", "response", "chosen", "rejected", "chosen_text", "rejected_text", "question", "answer",
                "response_0", "response_1", "instruction", "completion", "generation"}
MAX_CSV_CELL = 40
MAX_JSON_STRING = 400
DIALOGUE = re.compile(r"\n\nHuman:|\n\nAssistant:|^\s*(Human|Assistant): ", re.M)
LOG_PATTERNS = [r"run_args_.*\.json", r"train_.*\.log", r"eval_.*\.log", r"runner.*", r"environment\.txt", r"max_parallel",
                r"by_step\.log", r"queue_remaining\.sh", r"padding_check.*", r"aborted_start_.*"]


def tracked_results(repo_root):
    """Committed files under results/. Falls back to every file there when git is not available."""
    try:
        out = subprocess.run(["git", "ls-files", "results"], cwd=repo_root, capture_output=True, text=True, check=True).stdout
        files = out.split()
    except (OSError, subprocess.CalledProcessError):
        files = []
    if not files:
        files = [os.path.relpath(os.path.join(d, f), repo_root) for d, _, fs in os.walk(os.path.join(repo_root, "results")) for f in fs]
    return sorted(files)


def long_strings(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from long_strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for v in obj:
            yield from long_strings(v, f"{path}[]")
    elif isinstance(obj, str) and len(obj) > MAX_JSON_STRING:
        yield path, len(obj)


def test_no_results_file_holds_dataset_text(repo_root):
    files = tracked_results(repo_root)
    assert len(files) > 100, "expected the committed results files"
    problems = []
    for rel in files:
        path = os.path.join(repo_root, rel)
        if rel.endswith(".csv"):
            with open(path, newline="") as f:
                reader = csv.reader(f)
                header = next(reader)
                bad = TEXT_COLUMNS & {h.lower() for h in header}
                if bad:
                    problems.append(f"{rel}: text column {sorted(bad)}")
                widest = max((len(cell) for row in reader for cell in row), default=0)
                if widest > MAX_CSV_CELL:
                    problems.append(f"{rel}: a cell of {widest} characters")
        elif rel.endswith(".json"):
            with open(path) as f:
                raw = f.read()
            if DIALOGUE.search(raw.replace("\\n", "\n")):
                problems.append(f"{rel}: dialogue marker")
            for where, n in long_strings(json.loads(raw)):
                problems.append(f"{rel}: string of {n} characters at {where}")
        elif rel.endswith((".log", ".txt", ".md", ".sh")):
            with open(path, errors="replace") as f:
                if DIALOGUE.search(f.read()):
                    problems.append(f"{rel}: dialogue marker")
    assert not problems, "\n".join(problems)


def test_every_results_file_is_described(repo_root):
    with open(os.path.join(repo_root, "results", "README.md")) as f:
        readme = f.read()
    families = ("best_checkpoint_check.json", "sha256.txt", "_seed0.json", "_seed1.json")
    missing = []
    for rel in tracked_results(repo_root):
        name = rel[len("results/"):]
        base = os.path.basename(name)
        if name in (".gitkeep", "README.md"):
            continue
        if "_logs/" in name:
            ok = name.split("/")[0] + "/" in readme and any(re.fullmatch(p, base) for p in LOG_PATTERNS)
        else:
            ok = base in readme or any(base.endswith(suffix) and suffix in readme for suffix in families)
        if not ok:
            missing.append(name)
    assert not missing, f"not described in results/README.md: {missing}"


def test_score_files_have_the_expected_shape(repo_root):
    pd = pytest.importorskip("pandas")
    scores = pd.read_csv(os.path.join(repo_root, "results", "within_pair_scores.csv"))
    assert scores["label"].nunique() == 33
    assert set(scores.groupby("label").size()) == {937}
    pku = pd.read_csv(os.path.join(repo_root, "results", "pku_scores.csv"))
    assert pku["label"].nunique() == 12 and set(pku.groupby("label").size()) == {999}
    assert set(pku["y_better"]) == {-1, 1} and set(pku["y_safer"]) == {-1, 1}
