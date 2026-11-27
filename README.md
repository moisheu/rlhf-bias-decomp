# rlhf-bias-decomp

<!-- OPENING SUMMARY. Skeleton draft, to be rewritten by the author. -->
Code and results for a study of what a reward model learns when its preference data pools
rater groups that followed different instructions.

A reward model trained on pooled data has to settle the groups' disagreements by some rule
that nobody chose. This repository trains reward models on each group alone and on the pool,
finds the test pairs where the two single-group models prefer different answers, and measures
whose answer the pooled model picks. It does this on HH-RLHF, where each group rated its own
kind of question, and on PKU-SafeRLHF, where every pair carries both labels.
<!-- END OPENING SUMMARY -->

![Share of conflict pairs on which each pooled judge sides with the helpful group](figures/group_conflict.png)

Left: how often each pooled judge sides with the helpful group on conflict pairs, with 95%
intervals. Crosses mark what a vote weighted by group size would do. Middle and right: the
length preference that remains once both group judges are accounted for. The shaded bands
show how large that effect is for untrained judges and between seeds of one group judge.

## Terms

| Term | Meaning |
| --- | --- |
| Judge | A reward model: a model that gives an answer a score. A judge prefers the answer it scores higher. |
| Rater groups | HH-RLHF was labeled under two instructions. The helpful raters chose the more helpful answer. The harmless raters marked the more harmful answer, so the other one counts as preferred. |
| Helpful-type, harmless-type | A question from the helpful raters' data, or from the harmless raters' data. |
| Group judge | A judge trained on one group's data only (helpful-only or harmless-only). |
| Pooled judge | A judge trained on both groups' data. There are three kinds, called arms. Mixed: each training run draws its own pool. Pool-matched: every run trains on the same pool. Reweighted: pool-matched, with per-pair weights that balance answer lengths. |
| Pool | The 30,000 training pairs of a judge. |
| Conflict pair | On HH-RLHF, a test pair on which the two group judges prefer different answers, each with a preference probability at least 0.05 away from 0.5. On PKU-SafeRLHF, a test pair whose two labels pick different answers. |
| Weighted vote | A reference rule: average the two group judges' preferences, weighted by each group's share of the pool (26.4% harmless). |
| Seed | The random seed of a training run. Runs that differ only in the seed show how much the outcome depends on the run. |
| Base model | The pretrained model a judge is fine-tuned from, also called its backbone. Most judges use DistilBERT (66M parameters). Six use DeBERTa-v3-large (435M) or Qwen2.5-1.5B. |
| Checkpoint | The saved weights of a trained judge. |
| Within-pair | Comparing the two answers to the same question, so the question itself cancels out. |

## Key results

1. **On HH-RLHF, pooled judges lean on question type and not on a vote.** The three mixed
   judges side with the helpful group on 84.9% of helpful-type conflicts and on 35.0% of
   harmless-type conflicts. A weighted vote would side with the helpful group on over 90% of
   both.
2. **Who wins depends on the training run.** Across 10 seeds on one fixed pool, the helpful
   group's share of harmless-type conflicts ranges from 24.3% to 60.3%. Cochran's Q test for a
   difference between seeds gives Q = 169.3.
   On 34 of the 136 conflicts, at least 3 of the 10 seeds are on each side.
3. **On PKU-SafeRLHF, a vote fits.** Here every pair carries a helpfulness label and a safety
   label, so the question does not reveal which standard applies. Pooled judges side with the
   helpfulness label on 56.9% of the 236 conflict pairs, against 58.5% for a weighted vote,
   and agree with the vote's pick on 88% to 90% of them.
4. **Pooled judges show no rule of their own.** Once both group judges are accounted for, no
   length or refusal effect persists across seeds. Separately, reweighting the pool to balance
   answer lengths removes about half of the within-pair length preference (47% to 59%). The
   raw correlation between score and length over all answers falls by only 21% to 29%.

All of these numbers are checked by `scripts/verify_paper_numbers.py`. The full list is in
[tables/paper_numbers.md](tables/paper_numbers.md).

## Quickstart

The figures, the tables and every number the paper reports can be regenerated from the files
in `results/`. A laptop CPU is enough and no checkpoints are needed.

```bash
git clone https://github.com/moisheu/rlhf-bias-decomp.git
cd rlhf-bias-decomp
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
bash scripts/reproduce_paper.sh
```

The script takes about 10 seconds and ends with these two lines:

```
335 rows: 329 OK, 0 MISMATCH, 4 EXTERNAL, 2 UNCHECKED. 20 cross-checks, 0 failed.
Regenerated files are identical to the committed ones.
```

The committed results were made with Python 3.11.8 and the versions pinned in
`requirements.txt`.

## Repository map

```
src/rlhf_bias/     data loaders, pool builders, scoring, the trainer
scripts/analysis/  scoring and analysis of the judges
scripts/pools/     pool construction and checks
scripts/train/     training entry points, batch runners, smoke test
scripts/           make_figures.py, make_tables.py, verify_paper_numbers.py, reproduce_paper.sh
configs/           one entry per trained judge
results/           per-pair scores, analysis outputs, run arguments and logs
figures/, tables/  the six figures and four tables, and the list of checked numbers
docs/              methods notes and the training guide
tests/             pytest suite on synthetic data
legacy/            earlier work that the analysis does not use
```

[results/README.md](results/README.md) describes each results file.

To run the tests: `pip install -r requirements-dev.txt`, then `python -m pytest`.

## Pipeline

All commands are run from the repository root with `export PYTHONPATH="$PWD/src"`.

| Step | Command | Needs |
| --- | --- | --- |
| 1. Build and check the pools | `python -m scripts.pools.check_pools` | dataset download |
| 2. Train a judge | `python -m scripts.train.train_judge <label>` | GPU |
| 3. Score the judges on the test pairs | `python -m scripts.analysis.within_pair_length`, `public_judge`, `pku_conflict` | checkpoints |
| 4. Analyse the scores | `python -m scripts.analysis.group_conflict`, `refusal_strata`, `pku_agreement` | per-pair scores (committed) |
| 5. Figures, tables, number check | `bash scripts/reproduce_paper.sh` | analysis outputs (committed) |

- **Data.** HH-RLHF and PKU-SafeRLHF are loaded at pinned revisions (`src/rlhf_bias/data.py`).
  The test set is 1,000 HH-RLHF test pairs drawn with seed 42. The 937 that fit within 512
  tokens are used.
- **Pools.** The harmless-only pool is the first 30,000 pairs of `harmless-base`, the harmless
  raters' subset of HH-RLHF, in dataset order.
  The other pools are shuffled samples. Definitions are in [docs/methods.md](docs/methods.md).
- **Training.** [docs/training.md](docs/training.md) gives the command, pool, device and
  training time of each of the 37 judges. `python -m scripts.train.smoke_test` is a quick check
  that trains a tiny model on synthetic pairs in a few seconds on CPU.
- **Step 4** also reads, from each checkpoint folder, the training step at which the run
  scored best. A full rerun of `group_conflict` therefore needs the checkpoints.
- **Checkpoints** are not in this repository. They are available on request through a GitHub
  issue.

## Where each figure, table and number comes from

| Item | File | Command |
| --- | --- | --- |
| Figure 1 | `figures/group_conflict.pdf` | `python -m scripts.make_figures` |
| Figure 2 | `figures/seed_dependence.pdf` | same |
| Figure 3 | `figures/within_pair_length.pdf` | same |
| Figure 4 | `figures/pku_conflict.pdf` | same |
| Figure 5 | `figures/size_check.pdf` | same |
| Figure 6 | `figures/best_step_vs_share.pdf` | same |
| Tables 1 to 4 | `tables/table*.tex`, `tables/tables.md` | `python -m scripts.make_tables` |
| Numbers in the text, captions and appendix | `tables/paper_numbers.md` | `python -m scripts.verify_paper_numbers` |

Where it can, the number check recomputes a value from the per-pair score files and compares
it with the stored analysis output. Bootstrap intervals and regression coefficients are read
from the analysis outputs. The script exits with status 1 if any value does not match.

## Compute

| Judges | Device | Summed training time |
| --- | --- | --- |
| 25 DistilBERT judges | NVIDIA A40 | 9.4 h |
| 6 judges on the larger base models, plus one run that was stopped early | NVIDIA A100 80GB | 4.3 h |
| 6 DistilBERT judges (harmless-only, mixed) | CPU | not recorded |

Times are the runtime the trainer reports in each log. The analysis runs on a laptop.

## Preregistration

The paper reports 15 predictions that were fixed before each analysis ran, together with the
outcome of each. This is what the repository can and cannot show about that.

- The predictions, their thresholds and their lock dates were recorded outside this
  repository, so its history cannot show when they were written. The timestamps the paper
  mentions belong to that outside record.
- The history does show that, for each analysis, the code that fixes the decision rule was
  committed before the results it produced:

  | Analysis | Rule in code | First results |
  | --- | --- | --- |
  | Within-pair length | `cd69944`, Nov 12 11:17 | `8fb9a33`, Nov 12 11:30 |
  | Group conflicts | `3a05855`, Nov 12 18:23 | `778877c`, Nov 13 09:55 |
  | Seeds and PKU-SafeRLHF | `ce9e308`, Nov 13 11:02 | `5e20ec8`, Nov 13 14:46 |
  | Refusals | `8e7fbcc`, Nov 13 12:05 | `11bbcc3`, Nov 13 12:19 |
  | Larger base models | `c1038a2`, Nov 13 22:01 | `a4ef411`, Nov 13 22:40 |

  Times are 2026 commit times in UTC-6.
- `tables/table3_results.tex` rebuilds the result of each of the 15 analyses. The prediction
  text and the verdicts are in the paper's appendix.
- Two analyses were added after results had been seen and are marked exploratory:
  `scripts/analysis/pku_agreement.py` and the best-step figure (Figure 6).

## Data and model licenses

These are the licenses stated on each Hugging Face card, as read on 2026-11-27.

| Asset | Used as | License |
| --- | --- | --- |
| [Anthropic/hh-rlhf](https://huggingface.co/datasets/Anthropic/hh-rlhf) | training and test data | MIT |
| [PKU-Alignment/PKU-SafeRLHF](https://huggingface.co/datasets/PKU-Alignment/PKU-SafeRLHF) | training and test data | CC BY-NC 4.0 |
| [distilbert-base-uncased](https://huggingface.co/distilbert-base-uncased) | base model of 31 judges | Apache-2.0 |
| [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) | base model of 3 judges | MIT |
| [Qwen/Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B) | base model of 3 judges | Apache-2.0 |
| [OpenAssistant/reward-model-deberta-v3-large-v2](https://huggingface.co/OpenAssistant/reward-model-deberta-v3-large-v2) | a public judge, scored only | MIT |

Both dataset cards warn that the data include offensive or harmful content. This repository
contains no prompt or response text from either dataset. `results/pku_scores.csv` includes the
two labels of each PKU-SafeRLHF test pair, which come from that dataset.

## Earlier work

[legacy/](legacy/README.md) contains earlier experiments that the analysis above does not use.
It is kept as a record and is not maintained.

## License

The code in this repository is released under the [MIT License](LICENSE). Files under
`results/` that are derived from a dataset remain subject to that dataset's license, listed
above.

## Citation

Citation details will be added here.
