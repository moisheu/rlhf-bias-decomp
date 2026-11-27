"""The tables and the number check run from the committed results files."""
import subprocess
import sys

from scripts import paper_tables


def test_tables_have_the_paper_layout(repo_root, monkeypatch):
    monkeypatch.chdir(repo_root)
    header, rows = paper_tables.table1()
    assert len(rows) == 9 and all(len(r) == len(header) == 9 for r in rows)
    header, rows = paper_tables.table2()
    assert [r[0] for r in rows][:3] == ["Backbones", "Loss", "Optimizer"]
    header, rows = paper_tables.table3_results()
    assert len(rows) == 15
    header, blocks = paper_tables.table4()
    assert [len(block) for _, block in blocks] == [6, 6, 2]


def test_every_reported_number_checks(repo_root):
    run = subprocess.run([sys.executable, "-m", "scripts.verify_paper_numbers"], cwd=repo_root, capture_output=True, text=True,
                         env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin", "MPLBACKEND": "Agg", "HF_HUB_OFFLINE": "1"})
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    assert " 0 MISMATCH" in run.stdout and "0 failed" in run.stdout
