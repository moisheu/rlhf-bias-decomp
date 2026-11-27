# rlhf-bias-decomp

<!-- OPENING SUMMARY. Skeleton draft, to be rewritten by the author. -->
Code and results for a study of what a reward model learns when its preference data pools
rater groups that followed different instructions.

A reward model trained on pooled data has to settle the groups' disagreements by some rule
that nobody chose. This repository trains judges on each group alone and on the pool, finds
the test pairs where the two group judges prefer different answers, and measures whose answer
the pooled judge picks. It does this on HH-RLHF, where each group rated its own kind of
question, and on PKU-SafeRLHF, where every pair carries both labels.
<!-- END OPENING SUMMARY -->

![Share of conflict pairs on which each pooled judge sides with the helpful group, and the length effect beyond both group judges](figures/group_conflict.png)

Left: share of conflict pairs on which each pooled judge sides with the helpful group, on
helpful-type (322 pairs) and harmless-type (136 pairs) questions, with 95% intervals. Crosses
mark a vote weighted by group size. Middle and right: length effect beyond both group judges,
with the untrained and sibling ranges shaded.

## Key results

1. **On HH-RLHF, pooled judges lean on question type and not on a vote.** The three mixed-pool
   judges side with the helpful group on 84.9% of helpful-type conflicts and on 35.0% of
   harmless-type conflicts. A vote weighted by group size would side with the helpful group
   on over 90% of both (99.1% and 94.9%).
2. **Who wins depends on the training run.** Across 10 training seeds on one fixed pool, the
   helpful group's share of harmless-type conflicts ranges from 24.3% to 60.3%
   (Cochran's Q = 169.3). On 34 of the 136 conflicts at least 3 of the 10 seeds are on each
   side.
3. **On PKU-SafeRLHF, where the question cannot tell which standard applies, a vote fits.**
   Pooled judges side with the helpfulness label on 56.9% of the 236 conflict pairs, against
   58.5% for a weighted vote of the two single-label judges, and agree with that vote's pick
   on 88% to 90% of them.

All of these numbers are checked by `scripts/verify_paper_numbers.py`, and the full list is in
[tables/paper_numbers.md](tables/paper_numbers.md).

## Quickstart

You can regenerate the figures and tables, and recheck every number the paper reports, from
the files in `results/`. A laptop CPU is enough and you don't need any checkpoints.

```bash
git clone https://github.com/moisheu/rlhf-bias-decomp.git
cd rlhf-bias-decomp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/reproduce_paper.sh
```

It takes about 10 seconds on a laptop. The first run is slower while matplotlib builds its
font cache. When it finishes you should see something like this:

```
335 rows: 329 OK, 0 MISMATCH, 4 EXTERNAL, 2 UNCHECKED. 20 cross-checks, 0 failed.
Regenerated files are identical to the committed ones.
```

The committed results were made with Python 3.11.8 and the versions pinned in
`requirements.txt`. If your versions differ, the numbers will still check out, but the PDF
figures may not match byte for byte.

## Repository map

```
src/rlhf_bias/      data loaders and pool builders, scoring, the trainer, the weighted trainer
scripts/
  analysis/         scoring and analysis of the judges
  pools/            subset tags, reweighting weights, pool checks
  train/            training entry points, batch runners, configs builder, smoke test
  make_figures.py   Figures 1 to 6 from the results files
  make_tables.py    Tables 1 to 4 from the results files
  verify_paper_numbers.py   every reported number against the results files
  reproduce_paper.sh        runs the three scripts above
configs/judges.json one entry per trained judge, built from the recorded run arguments
results/            per-pair scores, analysis outputs, pool tags, run arguments and logs
figures/            the six figures (PDF and PNG)
tables/             the four tables (LaTeX and Markdown) and the list of checked numbers
docs/               methods notes and the training guide
legacy/             earlier work that the analysis does not use
```

[results/README.md](results/README.md) goes through the results files one at a time.

## Pipeline

Run everything from the repository root. The entry points are Python modules and the
`rlhf_bias` package lives in `src/`, so put that on the path first:

```bash
export PYTHONPATH="$PWD/src"
```

Steps 1 and 2 download the datasets. Step 3 needs a GPU, and step 4 needs the checkpoints
that step 3 produces. Step 5 and the quickstart need neither.

### 1. Data

| Dataset | Revision | Loader |
| --- | --- | --- |
| [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) | `09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa` | `load_hh_rlhf_*` in `src/rlhf_bias/data.py` |
| [PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) | `9421ffafec3fa40a1f1a7d567b4d525079477ecb` | `load_pku_*` in `src/rlhf_bias/data.py` |

The eval set is `load_hh_rlhf_eval_subset(n=1000, split="test", seed=42)`. A pair is dropped
if either of its sequences runs over 512 DistilBERT tokens, which leaves 937.

### 2. Pools

Every pool has 30,000 pairs.

| Pool | Construction |
| --- | --- |
| harmless-only | the first 30,000 harmless-base pairs in dataset order |
| helpful-only | the three helpful subsets, shuffled once with seed 42 |
| mixed | all four subsets, shuffled with the judge's training seed |
| pool-matched, reweighted | the seed-42 mixed pool for every training seed |
| PKU-SafeRLHF | 30,000 train rows drawn once with seed 42. The pooled arm keeps the safety label with probability 0.2638 |

Harmless-base makes up 26.4% of the seed-42 mixed pool.

```bash
python -m scripts.pools.build_subset_tags   # subset of each row of the seed-42 pool
python -m scripts.pools.compute_weights     # per-pair weights of the reweighted arm
python -m scripts.pools.check_pools         # rebuild every pool and compare with the committed records
```

The definitions are written out in [docs/methods.md](docs/methods.md).

### 3. Training

```bash
pip install -r requirements-train.txt
python -m scripts.train.train_judge --list
python -m scripts.train.train_judge poolmatched_seed42 --dry-run
python -m scripts.train.train_judge poolmatched_seed42
```

[docs/training.md](docs/training.md) has the command for each of the 37 judges, along with
its pool, device, training time, best step and stopping step. If you only want to see the
training code run, there's a smoke test that trains a tiny model on synthetic pairs in a few
seconds on CPU:

```bash
python -m scripts.train.smoke_test
```

### 4. Scoring

These load the checkpoints listed in `results/checkpoint_manifest.json` and write the
per-pair score files.

```bash
python -m scripts.analysis.untrained_length_baseline   # three untrained judges
python -m scripts.analysis.within_pair_length          # every HH-RLHF judge on the 937 pairs
python -m scripts.analysis.public_judge                # the public reward model
python -m scripts.analysis.pku_conflict                # the PKU-SafeRLHF judges, and their analysis
```

### 5. Analysis

These only read the per-pair score files. They don't score anything.

```bash
python -m scripts.analysis.group_conflict     # conflicts, vote reference, own-rule test, seeds, larger backbones
python -m scripts.analysis.refusal_strata     # metrics by refusal stratum
python -m scripts.analysis.pku_agreement      # exploratory agreement between the PKU-SafeRLHF judges
bash scripts/reproduce_paper.sh               # figures, tables, and the check of every number
```

One catch: `group_conflict` also looks up each run's best step in its checkpoint folder, so
a full rerun needs the checkpoints. The refusal labels were made with
`scripts/analysis/refusal_labels.py` and are committed as `results/refusal_labels.csv`.

## Where each figure, table and number comes from

| Item | Files | Command | Source |
| --- | --- | --- | --- |
| Figure 1 | `figures/group_conflict.{pdf,png}` | `python -m scripts.make_figures` | `results/group_conflict.json` |
| Figure 2 | `figures/seed_dependence.{pdf,png}` | `python -m scripts.make_figures` | `results/group_conflict.json` |
| Figure 3 | `figures/within_pair_length.{pdf,png}` | `python -m scripts.make_figures` | `results/within_pair_length.json` |
| Figure 4 | `figures/pku_conflict.{pdf,png}` | `python -m scripts.make_figures` | `results/pku_conflict.json` |
| Figure 5 | `figures/size_check.{pdf,png}` | `python -m scripts.make_figures` | `results/group_conflict.json` |
| Figure 6 | `figures/best_step_vs_share.{pdf,png}` | `python -m scripts.make_figures` | `results/group_conflict.json` |
| Table 1 | `tables/table1_within_pair_length.tex` | `python -m scripts.make_tables` | `results/within_pair_length.json` |
| Table 2 | `tables/table2_training_settings.tex` | `python -m scripts.make_tables` | run arguments under `results/` |
| Table 3 | `tables/table3_results.tex` (result column only) | `python -m scripts.make_tables` | the four analysis JSON files |
| Table 4 | `tables/table4_own_rule.tex` | `python -m scripts.make_tables` | `results/group_conflict.json`, `results/pku_conflict.json` |
| Numbers in the text, captions and appendix | `tables/paper_numbers.md` | `python -m scripts.verify_paper_numbers` | per-pair CSV files and analysis JSON files |

`tables/tables.md` has all four tables on one page.

Where it can, `verify_paper_numbers.py` recomputes a number from the per-pair files instead
of reading it back from the analysis outputs. That covers Table 1, the conflict shares, the
vote reference, the seed-dependence statistics, the PKU-SafeRLHF shares, the refusal counts
and the reweighting figures. It then compares each one with what's stored. The exceptions are
the bootstrap intervals and the regression coefficients, which it reads from the analysis
outputs. It exits with status 1 if anything doesn't match.

## Compute

| Judges | Device | Summed training time |
| --- | --- | --- |
| 25 DistilBERT judges (helpful-only, pool-matched, reweighted, PKU-SafeRLHF) | NVIDIA A40 | 9.4 h |
| 6 larger judges (DeBERTa-v3-large, Qwen2.5-1.5B), plus one DeBERTa run that a stop rule ended early | NVIDIA A100 80GB | 4.3 h |
| 6 DistilBERT judges (harmless-only, mixed) | CPU | not recorded |

The times come from the runtime the trainer reports in each log. Two or three runs shared
the A40 at a time. [docs/training.md](docs/training.md) has the figures for each run. The
analysis itself runs on a laptop.

## Preregistration

The paper reports 15 predictions that were fixed before each analysis ran, along with how
each one turned out. Here is what this repository can back up, and what it can't.

- The predictions, their thresholds and their lock dates were written down outside this
  repository. They aren't in its history, so the repository can't show when they were written.
- What the history does show is the order of code and results. For each analysis, the code
  that fixes the decision rule was committed before the results it produced:

  | Analysis | Rule in code | First results commit |
  | --- | --- | --- |
  | Within-pair length | `cd69944`, 2026-11-12 11:17 | `8fb9a33`, 2026-11-12 11:30. Reweighted arm: `7ff00d9`, 17:15 |
  | Group conflicts | `3a05855`, 2026-11-12 18:23 | `778877c`, 2026-11-13 09:55 |
  | Seeds and PKU-SafeRLHF | `ce9e308`, 2026-11-13 11:02 | `5e20ec8` and `855762a`, 2026-11-13 14:46 |
  | Refusals | `957dad3` to `b3735a8`, 2026-11-13 11:09 to 12:17 | `11bbcc3`, 2026-11-13 12:19 |
  | Larger backbones | `5cd0944` and `c1038a2`, 2026-11-13 21:56 and 22:01 | `a4ef411`, 2026-11-13 22:40 |

  Times are commit times in UTC-6.
- Every analysis output records which commit wrote it (`code_commit`) and when.
- `tables/table3_results.tex` rebuilds the result of each of the 15 analyses from the results
  files. The prediction text and the verdicts are in the paper's appendix.
- Two analyses were added after results had been seen: `scripts/analysis/pku_agreement.py`
  and the best-step figure. Both are marked exploratory in the code and in their output.

## Data and model licenses

These are the licenses stated on each card on the Hugging Face Hub, as read on 2026-11-27.

| Asset | Used for | License on its card |
| --- | --- | --- |
| [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) | training pools and the eval set | MIT |
| [PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) | training pools and the eval sample | CC BY-NC 4.0 |
| [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased) | backbone of 31 judges | Apache-2.0 |
| [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) | backbone of 3 judges | MIT |
| [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | backbone of 3 judges | Apache-2.0 |
| [OpenAssistant/reward-model-deberta-v3-large-v2](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-large-v2) | the public judge, scored only | MIT |

Both dataset cards warn that the data include offensive or harmful content, and the
PKU-SafeRLHF card says the data are meant for research.

There's no prompt or response text from either dataset in this repository. The results files
hold row indices, subset names, token counts, labels and scores. One thing to be aware of:
`results/pku_scores.csv` includes the two labels of each PKU-SafeRLHF eval pair, and those
come from that dataset.

## Earlier work

[legacy/](legacy/README.md) has work that the analysis above doesn't use: downstream DPO
experiments on GPT-2, an earlier set of correction arms, two earlier figures, and summaries of
two probes. It's kept as a record and isn't maintained.

## License

<!-- LICENSE: to be filled in once the code license is chosen. -->

## Citation

<!-- CITATION: to be added. -->
