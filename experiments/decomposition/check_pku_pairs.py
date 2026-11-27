"""
Counts describing the PKU-SafeRLHF train pool and eval set built by
src.data_utils.load_pku_pairs / load_pku_eval. Writes counts only, never text.

Reported:
  - dataset revision, rows per split, rows dropped for identical responses
  - pku_pairs_stats for the 30k train pool and the 1k eval set
  - pairs with a side over 512 DistilBERT tokens (the trainer drops these)
  - empty responses among the selected rows
  - eval prompts that also occur in the train pool, and eval pairs whose
    exact (prompt, response pair) also occurs in the train pool

Run from the repo root:
    python -m experiments.decomposition.check_pku_pairs
"""
import json

from datasets import load_dataset
from transformers import AutoTokenizer

from src import data_utils as du

OUT = "results/pku_pair_checks.json"
MODEL_NAME = "distilbert-base-uncased"
N_TRAIN = 30000
N_EVAL = 1000
SEED = 42
MAX_LENGTH = 512


def over_length(tok, ds):
    """Pairs where either side has more than MAX_LENGTH tokens (with special tokens)."""
    a = tok(list(ds["chosen"]), add_special_tokens=True)["input_ids"]
    b = tok(list(ds["rejected"]), add_special_tokens=True)["input_ids"]
    return sum(len(x) > MAX_LENGTH or len(y) > MAX_LENGTH for x, y in zip(a, b))


def raw_rows(split, row_idx):
    raw = load_dataset(
        du.PKU_SAFERLHF_REPO, du.PKU_SAFERLHF_CONFIG, split=split, revision=du.PKU_SAFERLHF_REVISION
    )
    return raw.select(row_idx)


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    pool = du.load_pku_pairs("train", N_TRAIN, seed=SEED, label="pooled", keep_metadata=True)
    ev = du.load_pku_eval(n=N_EVAL, seed=SEED, keep_metadata=True)
    pool_raw = raw_rows("train", pool["row_idx"])
    ev_raw = raw_rows("test", ev["row_idx"])

    pool_prompts = set(pool_raw["prompt"])
    ev_prompts = set(ev_raw["prompt"])

    def pair_keys(ds):
        return {frozenset((c, r)) for c, r in zip(ds["chosen"], ds["rejected"])}

    def n_empty(raw):
        return {
            "response_0": sum(not x for x in raw["response_0"]),
            "response_1": sum(not x for x in raw["response_1"]),
        }

    out = {
        "train_pool": du.pku_pairs_stats("train", N_TRAIN, seed=SEED),
        "eval_set": du.pku_pairs_stats("test", N_EVAL, seed=SEED, assign_seed=SEED + 2000),
        "max_length": MAX_LENGTH,
        "tokenizer": MODEL_NAME,
        "train_pool_pairs_over_max_length": over_length(tok, pool),
        "eval_set_pairs_over_max_length": over_length(tok, ev),
        "train_pool_empty_responses": n_empty(pool_raw),
        "eval_set_empty_responses": n_empty(ev_raw),
        "train_pool_unique_prompts": len(pool_prompts),
        "eval_set_unique_prompts": len(ev_prompts),
        "eval_set_unique_prompts_also_in_train_pool": len(ev_prompts & pool_prompts),
        "eval_set_pairs_with_prompt_in_train_pool": sum(p in pool_prompts for p in ev_raw["prompt"]),
        "eval_set_exact_pairs_also_in_train_pool": len(pair_keys(ev) & pair_keys(pool)),
    }
    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("train_pool", "eval_set")}, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
