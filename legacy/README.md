# legacy

This is earlier work that the main analysis doesn't use. It's kept as a record and isn't
maintained.

| Folder | Contents |
| --- | --- |
| `dpo/` | Downstream DPO experiments on GPT-2: data preparation, relabeling with a reward model, SFT and DPO training, generation and a summary. `dpo/results/` holds the summary and the two label masks. |
| `phase3_arms/` | Runner and summary scripts for an earlier set of correction arms (reweighting, symmetric loss, both combined). Those checkpoints no longer exist. `phase3_arms/results/` holds their recorded length correlations. |
| `figures/` | Two earlier figures and the scripts that draw them from results files. |
| `results/` | Summaries of a framing probe and of a position-bias probe on SHP. |
| `notebooks/` | Exploration and Colab runner notebooks, stored without outputs. |

If you want to run any of it, a few things to know:

- The Python modules import the current package (`rlhf_bias`) and they compile, but they
  haven't been rerun since the files moved here.
- The shell scripts and notebooks still point at the earlier layout (`experiments/`, `src/`)
  and at earlier branch names. They won't run as they are.
- The DPO scripts read and write under `results/phase4/`. That folder isn't tracked, but
  `dpo/build_phase4_data.py` rebuilds its inputs from HH-RLHF.
