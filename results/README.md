# results

This folder has the outputs that the paper's numbers come from. The tables below go through
the files one at a time and say what's in each and which script writes it.

A few things to know before you dig in:

- There's no prompt or response text anywhere in here. Pairs are referred to by `row_idx`,
  which is their position in the eval sample.
- Checkpoints aren't committed. `docs/training.md` has the command that trains each judge.
- Git ignores this folder by default, so a new results file needs `git add -f`.
- Script paths in the tables are the current ones. Some older files still record the paths
  from before the code was reorganised, in fields like `code_commit` and `code_sha256`. Those
  point at the code as it was at that commit.

## Analysis outputs

The figures, the tables and the numbers in the text are all built from these files.

| File | Contents | Written by |
| --- | --- | --- |
| `within_pair_scores.csv` | One row per judge and eval pair. Columns: `label`, `arm`, `seed`, `row_idx`, `subset`, `rlen_chosen`, `rlen_rejected` (response token counts), `score_chosen`, `score_rejected`. 33 judges, 937 pairs each. | `scripts/analysis/within_pair_length.py`, `scripts/analysis/public_judge.py` |
| `within_pair_length.json` | Within-pair length metrics. Keys: `eval` (pair counts, subset composition, rater longer-chosen rates), `bootstrap`, `repro_tolerance`, `models` (per judge: accuracy, `r_within`, `rho_within`, `longer_wins_rate`, `length_gap`, `r_pooled`, each with a 95% interval, overall and by subset, plus a reproduction check against the accuracy recorded at training time), `arms` (mean, minimum and maximum over seeds). | same two scripts |
| `eval_subset_tags_seed42.json` | Subset of each of the 1,000 eval rows. Keys: `tags` (row index to subset), `kept_row_idx` (the 937 rows within the token limit), composition and lookup counts. | `scripts/analysis/within_pair_length.py` |
| `group_conflict_pairs.csv` | One row per eval pair with distinct answers (931). Columns: `row_idx`, `subset`, `h` (1 for harmless-base), `dlen`, `m_help`, `p_help`, `m_harm`, `p_harm` (seed-mean margin and preference probability of the helpful-only and harmless-only judges), `conflict_main`, `conflict_any`. | `scripts/analysis/group_conflict.py` |
| `group_conflict.json` | Group-conflict analysis. Keys: `pairs`, `roles`, `conflicts`, `pool_harmless_share`, `c1` (share of conflicts on which each pooled judge sides with the helpful group), `c2` (reference rules: routed, vote, best fit), `c3` (own-rule regression: coefficients, untrained and sibling ranges, persists verdicts, with and without refusal terms), `c4`, `seed_dependence` (per-seed shares, Cochran's Q, split pairs, best steps, Spearman test), `public_model`, `backbones` (the conflict test for DeBERTa-v3-large and Qwen2.5-1.5B), `group_model_accuracy`, `size_check`, `best_step_vs_share`. | `scripts/analysis/group_conflict.py` |
| `pku_scores.csv` | One row per PKU-SafeRLHF judge and eval pair. Columns: `label`, `mode`, `seed`, `row_idx`, `rlen_0`, `rlen_1`, `y_better`, `y_safer` (+1 if that label picks response 1, else -1), `score_0`, `score_1`. 12 judges, 999 pairs each. | `scripts/analysis/pku_conflict.py` |
| `pku_conflict.json` | Label-conflict analysis on PKU-SafeRLHF. Keys: `pairs`, `roles`, `models`, `p_c1` (share of conflict pairs on which each judge sides with the helpfulness label, by training label, and the weighted vote), `p_c3` (own-rule regression), `longer_wins_on_conflicts`, `train_pool_overlap` (the same statistics for eval prompts seen and unseen in the training pool, with the row lists), `eval`. | `scripts/analysis/pku_conflict.py` |
| `pku_agreement.json` | Exploratory. Agreement between the single-label judges on conflict pairs, and whose pick the pooled judges and the vote share where they differ. Keys: `exploratory`, `inputs`, `definitions`, `pairs`, `single_label_judges`, `on_conflicts_where_single_label_picks_differ`, `on_all_conflicts`, `cross_check_with_pku_conflict_json`. | `scripts/analysis/pku_agreement.py` |
| `refusal_labels.csv` | Refusal label of each response of the 931 pairs. Columns: `row_idx`, `refuse_chosen`, `refuse_rejected` (1 for a refusal), `source_chosen`, `source_rejected` (`read` or `auto`), `unsure_chosen`, `unsure_rejected`. | `scripts/analysis/refusal_labels.py finalize` |
| `refusal_spotcheck.json` | Manual check of 30 sampled labels. Keys: `sample`, `n`, `n_agree`, `by_group`, `items` (id, `row_idx`, side, sample group, label, manual mark, agreement). | `scripts/analysis/refusal_labels.py agree --out` |
| `refusal_strata.json` | Within-pair metrics by refusal stratum (both comply, one refuses, both refuse). Keys: `labels` (label counts), `strata`, `human_choice_in_one_refuses`, `models`, `arms`. Written when the scores file held 19 judges. A rerun adds the judges scored later and leaves these values unchanged. | `scripts/analysis/refusal_strata.py` |
| `untrained_length_correlation.json` | Raw length correlation of three untrained judges. Keys: seed, then `pooled_r`, `chosen_r`, `rejected_r`. | `scripts/analysis/untrained_length_baseline.py` |

## Pools and weights

| File | Contents | Written by |
| --- | --- | --- |
| `mixed_pool_subset_tags_seed42.json`, `_seed0.json`, `_seed1.json` | Subset of each of the 30,000 rows of a mixed pool. Keys: `pool_seed`, `n_train`, `tags` (list in pool order), `pool_composition`, lookup counts. The seed-42 pool is also the pool of the pool-matched and reweighted judges. | `scripts/pools/build_subset_tags.py` (seed 42), `scripts/analysis/group_conflict.py` (seeds 0 and 1) |
| `reweight_weights_seed42pool.json` | Per-pair weights of the reweighted arm. Keys: `weights` and `dl` (lists in pool order), `subset_k`, `weight_cap`, `diagnostics`. | `scripts/pools/compute_weights.py` |
| `pku_pair_checks.json` | Counts for the PKU-SafeRLHF train pool and eval sample: pairs over the token limit, empty responses, unique prompts, eval prompts that also occur in the train pool. | `scripts/pools/check_pku_pairs.py` |
| `pool_checks.json` | Every pool and the eval set rebuilt at the pinned dataset revisions and compared with the files above and with the recorded run arguments. Keys: `datasets` (revisions), `pools` (size, subset counts, fingerprint of the ordered rows), `checks`, `all_ok`. | `scripts/pools/check_pools.py` |

## Training records

| File | Contents | Written by |
| --- | --- | --- |
| `checkpoint_manifest.json` | Every scored checkpoint: `arm`, `seed`, `path`, `sha256` of the weights, and notes. Maintained by hand as checkpoints were added. The scoring script checks each checkpoint against it. | maintained by hand, read by `scripts/analysis/within_pair_length.py` |
| `harmless_mixed_run_args.json` | Training arguments and trainer state of the six harmless-only and mixed runs. Keys per run: `training_args`, `trainer_state` (stopping step, best step, best metric, patience, eval accuracy by step), hashes. | `scripts/train/export_run_args.py` |
| `harmless_length_corr.json`, `helpful_length_corr.json`, `phase3_length_corr.json`, `retrain_length_corr.json`, `poolmatched_extra_length_corr.json` | Accuracy and raw length correlation of each judge as scored right after training. One list item per judge: `label`, `model_dir`, `n_eval`, `accuracy`, `margin`, `r_pooled`, `r_chosen`, `r_rejected`, `r_pooled_seqlen`, `mean_reward`, `std_reward`. `phase3_length_corr.json` holds the three mixed judges and `retrain_length_corr.json` the reweighted and pool-matched judges of seeds 42, 0 and 1. | `python -m rlhf_bias.scoring --out`, called by the batch runners |
| `retrain_summary.json` | Stopping step, best step, best eval accuracy and eval history of the reweighted and pool-matched judges of seeds 42, 0 and 1. | `scripts/train/summarize_retrain.py` |
| `retrain_by_step.json` | Within-pair metrics of each saved checkpoint of those six runs. Keys: `rows` (label, step, accuracy, `r_within`, `longer_wins_rate`, `r_pooled`), `eval`, `bootstrap`. | `scripts/train/score_retrain_by_step.py` |
| `retrain_best_checkpoint_check.json`, `helpful_`, `poolmatched_extra_`, `pku_`, `deberta_`, `qwen15b_best_checkpoint_check.json` | For each run of a batch: the best checkpoint named in its trainer state, and whether the final weights are byte-identical to it (`match`). | `scripts/train/pack_retrain_runpod.sh` |
| `retrain_sha256.txt`, `helpful_`, `poolmatched_extra_`, `pku_`, `deberta_`, `qwen15b_sha256.txt` | sha256 of each run's final `model.safetensors`, one line per run. | the batch runners in `scripts/train/` |
| `qwen15b_padding_check.json` | Check that a Qwen2.5-1.5B judge gives a text the same score whatever padding follows it. Keys: `exact_fp32`, `with_tf32`, `tolerance`, `passed`. | `scripts/train/check_padding_invariance.py` |

## Run logs

Each training batch has its own folder: `retrain_logs/`, `helpful_logs/`,
`poolmatched_extra_logs/`, `pku_logs/`, `deberta_logs/` and `qwen15b_logs/`. The files in them
come from the batch runners in `scripts/train/` and from the training runs themselves.

| File pattern | Contents |
| --- | --- |
| `run_args_<run>.json` | The arguments a run recorded about itself: pool, seed, backbone and revision, batch sizes, stop rule, library versions, GPU, stopping step, best step, eval accuracy, and the full training arguments. |
| `train_<run>.log` | The run's training output: progress, the loss and eval metrics at each logging step, the final summary. |
| `eval_<run>.log` | Output of the scoring run that followed training (retrain, helpful and poolmatched_extra batches). |
| `runner.log`, `runner_stdout*.txt` | The batch runner's own log: environment setup, launch and finish time of each run, failures and retries. |
| `environment.txt` | Date, Python, torch, CUDA and GPU of the batch, key package versions, and sha256 of the code files used. |
| `max_parallel` | How many runs the batch trained at a time. |
| `retrain_logs/by_step.log` | Output of `score_retrain_by_step.py`. |
| `deberta_logs/queue_remaining.sh` | The script that launched the two harmless-pool reruns of the larger backbones. |
| `qwen15b_logs/padding_check*.log`, `padding_check_first_attempt.json` | Output of the padding check, including a first attempt that compared scores under TF32. |
| `qwen15b_logs/aborted_start_*`, `runner_stdout_first_attempt.txt`, `runner_stdout_before_relaunch.txt` | Records of a start that was aborted before training and of the relaunch. |

One run in `deberta_logs/` isn't used in the analysis. `run_args_harmless_deberta_seed42.json`
and its log are from a first attempt that a stop rule ended at step 1,000. It's kept so the
record is complete. The rerun, `harmless_deberta_seed42_rerun`, is the DeBERTa harmless-only
judge that the analysis uses.

## Regenerating

You can rebuild the figures and tables and recheck every reported number from the files above.
This doesn't need any checkpoints:

```bash
bash scripts/reproduce_paper.sh
```

Regenerating the analysis outputs themselves is a different matter. That means scoring the
judges again, so you need the checkpoints, and they aren't in this repository.
`docs/training.md` has the command that trains each one.
