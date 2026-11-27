# legacy

This folder contains earlier work that the main analysis does not use. It is kept as a record
and is not maintained.

| Folder | Contents |
| --- | --- |
| `dpo/` | Experiments with direct preference optimization (DPO) on GPT-2: data preparation, relabeling with a reward model, supervised fine-tuning, DPO training, generation and a summary. `dpo/results/` holds the summary and the two label masks. |
| `phase3_arms/` | Runner and summary scripts for an earlier set of correction arms (reweighting, symmetric loss, both combined). Those checkpoints no longer exist. `phase3_arms/results/` holds their recorded length correlations. |
| `figures/` | Two earlier figures and the scripts that draw them from results files. |
| `results/` | Summaries of a framing probe and of a position-bias probe on SHP. |
| `notebooks/` | Exploration and Colab runner notebooks, stored without outputs. |

Some notes for anyone who wants to run this code:

- The Python modules import the current package (`rlhf_bias`) and they compile, but they have
  not been rerun since the files were moved here.
- The shell scripts and notebooks still refer to the earlier layout (`experiments/`, `src/`)
  and to earlier branch names. They will not run without changes.
- The DPO scripts read and write under `results/phase4/`. That folder is not tracked, but
  `dpo/build_phase4_data.py` rebuilds its inputs from HH-RLHF.
