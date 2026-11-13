"""
Within-pair length metrics for one public reward model.

Scores OpenAssistant/reward-model-deberta-v3-large-v2 (label
`oasst_deberta_large`, arm `public`, seed -1) on exactly the eval pairs used by
experiments/within_pair/within_pair_length.py and adds it to that script's
outputs with the same metric definitions, bootstrap resamples and per-subset
breakdown.

Pairs: the kept pairs and row_idx values from build_eval_records with the
distilbert-base-uncased tokenizer (pairs with a sequence over 512 DistilBERT
tokens are dropped), so every model is scored on the same pairs.

Input: the model card's format, tokenizer(question, answer), on the raw chosen /
rejected text (no EOS appended):
    answer   = the text after the final "\\n\\nAssistant:", stripped
    question = everything before the final "\\n\\nAssistant:", stripped
Truncation: max_length 512, truncation="only_first" with
tokenizer.truncation_side = "left", so a long context loses its earliest turns
and the answer is never truncated. The number of truncated inputs is recorded.

Length: rlen_chosen / rlen_rejected stay the DistilBERT response-token counts,
so every model uses the same length unit.

The Hub commit sha of the model is looked up, that exact revision is loaded, and
the sha is recorded in the results JSON. The weights are read from that
revision's own pytorch_model.bin (use_safetensors=False, and the library's
lookup of a converted copy on another Hub ref is switched off).

Sanity gate: accuracy on the kept pairs must be at least 0.60; below that the
run stops without writing anything (the input format is probably wrong).

Run from the repo root:
    python -m experiments.within_pair.public_judge --smoke 10      # shapes only
    python -m experiments.within_pair.public_judge --accuracy-only # no files
    python -m experiments.within_pair.public_judge [--out-dir DIR] [--tables-md PATH]
"""
import argparse
import os
import sys

import numpy as np
import torch
import transformers
from huggingface_hub import model_info
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments.decomposition.eval_length_correlation import (
    extract_response,
    get_device,
    pearson,
)
from experiments.within_pair.within_pair_length import (
    eval_context,
    model_csv_rows,
    model_metric_blocks,
    write_outputs,
)

MODEL_ID = "OpenAssistant/reward-model-deberta-v3-large-v2"
LABEL = "oasst_deberta_large"
ARM = "public"
SEED = -1

MAX_LENGTH = 512
BATCH_SIZE = 8
MIN_ACCURACY = 0.60
MARKER = "\n\nAssistant:"

THIS_FILE = "experiments/within_pair/public_judge.py"


def split_question_answer(text):
    """(question, answer) around the final assistant marker of a raw transcript."""
    if MARKER not in text:
        raise ValueError("transcript without an assistant marker")
    question = text.rsplit(MARKER, 1)[0].strip()
    return question, extract_response(text)


def count_truncated(tokenizer, questions, answers):
    """Number of (question, answer) inputs longer than MAX_LENGTH before truncation."""
    n = 0
    for i in range(0, len(questions), 256):
        ids = tokenizer(questions[i : i + 256], answers[i : i + 256], truncation=False)["input_ids"]
        n += sum(len(x) > MAX_LENGTH for x in ids)
    return n


@torch.no_grad()
def score_inputs(questions, answers, tokenizer, model, device, show_shapes=False):
    scores = []
    for i in range(0, len(questions), BATCH_SIZE):
        enc = tokenizer(
            questions[i : i + BATCH_SIZE],
            answers[i : i + BATCH_SIZE],
            padding=True,
            truncation="only_first",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        if enc["input_ids"].shape[1] > MAX_LENGTH:
            sys.exit("An encoded input is longer than the maximum length (answer too long to keep whole).")
        logits = model(**enc.to(device)).logits
        if show_shapes:
            print(f"  batch {i // BATCH_SIZE}: input_ids {tuple(enc['input_ids'].shape)}  "
                  f"logits {tuple(logits.shape)}  finite {bool(torch.isfinite(logits).all())}")
        scores.extend(logits.squeeze(-1).detach().cpu().tolist())
    return scores


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", type=int, default=None, metavar="N",
                    help="score the first N pairs, print input shapes and the truncation count, write nothing")
    ap.add_argument("--accuracy-only", action="store_true",
                    help="score every pair, print accuracy and the truncation count, write nothing")
    ap.add_argument("--out-dir", default=None, metavar="DIR",
                    help="write every output file to DIR instead of results/")
    ap.add_argument("--tables-md", default=None, metavar="PATH",
                    help="also write markdown tables rendered from the results JSON")
    args = ap.parse_args()

    revision = model_info(MODEL_ID).sha
    print(f"{MODEL_ID} revision {revision}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=revision)
    tokenizer.truncation_side = "left"

    ctx = eval_context()
    records = ctx["ref_records"]
    if args.smoke:
        records = records[: args.smoke]
    rows = [ctx["eval_ds"][r["row_idx"]] for r in records]
    chosen = [split_question_answer(row["chosen"]) for row in rows]
    rejected = [split_question_answer(row["rejected"]) for row in rows]
    cq, ca = [q for q, _ in chosen], [a for _, a in chosen]
    rq, ra = [q for q, _ in rejected], [a for _, a in rejected]

    n_trunc_chosen = count_truncated(tokenizer, cq, ca)
    n_trunc_rejected = count_truncated(tokenizer, rq, ra)
    n_inputs = 2 * len(records)
    print(f"pairs: {len(records)}  inputs: {n_inputs}  "
          f"truncated inputs: {n_trunc_chosen + n_trunc_rejected} "
          f"(chosen {n_trunc_chosen}, rejected {n_trunc_rejected})")

    device = get_device()
    # Keep the load on the pinned revision: no converted weights from another ref.
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_ID, revision=revision, use_safetensors=False
    )
    model.eval()
    model.to(device)
    print(f"device: {device}")

    chosen_scores = score_inputs(cq, ca, tokenizer, model, device, show_shapes=bool(args.smoke))
    rejected_scores = score_inputs(rq, ra, tokenizer, model, device, show_shapes=bool(args.smoke))
    del model
    if args.smoke:
        ok = bool(np.isfinite(chosen_scores).all() and np.isfinite(rejected_scores).all())
        print(f"smoke: {len(chosen_scores)} chosen and {len(rejected_scores)} rejected scores, "
              f"all finite: {ok}; nothing written.")
        return

    arr = {
        "score_chosen": np.asarray(chosen_scores, dtype=float),
        "score_rejected": np.asarray(rejected_scores, dtype=float),
        "rlen_chosen": np.asarray([r["rlen_chosen"] for r in records], dtype=float),
        "rlen_rejected": np.asarray([r["rlen_rejected"] for r in records], dtype=float),
    }
    arr["margin"] = arr["score_chosen"] - arr["score_rejected"]
    arr["dlen"] = arr["rlen_chosen"] - arr["rlen_rejected"]
    accuracy = float((arr["margin"] > 0).mean())
    gate = accuracy >= MIN_ACCURACY
    print(f"accuracy on {len(records)} pairs: {accuracy:.4f}  "
          f"(gate: at least {MIN_ACCURACY:.2f} -> {'pass' if gate else 'FAIL'})")
    if not gate:
        sys.exit("STOP: accuracy below the sanity gate; nothing written.")
    if args.accuracy_only:
        print("accuracy only; nothing written.")
        return

    r_pooled = pearson(
        np.concatenate([arr["rlen_chosen"], arr["rlen_rejected"]]),
        np.concatenate([arr["score_chosen"], arr["score_rejected"]]),
    )
    overall, by_subset = model_metric_blocks(arr, ctx)
    result = {
        "label": LABEL,
        "arm": ARM,
        "seed": SEED,
        "path": f"{MODEL_ID}@{revision}",
        "checkpoint_sha256": None,
        "device": str(device),
        # No committed reference values exist for this model.
        "repro": {
            "accuracy": accuracy,
            "accuracy_committed": None,
            "accuracy_abs_diff": None,
            "r_pooled": r_pooled,
            "r_pooled_committed": None,
            "r_pooled_abs_diff": None,
            "status": "n/a",
        },
        "public": {
            "model_id": MODEL_ID,
            "hub_revision": revision,
            "weights_file": "pytorch_model.bin",
            "input_format": "tokenizer(question, answer); raw text, no EOS appended",
            "max_length": MAX_LENGTH,
            "truncation": "only_first, truncation_side=left",
            "n_inputs": n_inputs,
            "n_inputs_truncated": n_trunc_chosen + n_trunc_rejected,
            "n_chosen_truncated": n_trunc_chosen,
            "n_rejected_truncated": n_trunc_rejected,
            "length_unit": "DistilBERT response-token count",
            "min_accuracy_gate": MIN_ACCURACY,
            "batch_size": BATCH_SIZE,
            "versions": {
                "torch": torch.__version__,
                "transformers": transformers.__version__,
            },
        },
        "overall": overall,
        "by_subset": by_subset,
    }
    write_outputs(
        ctx,
        [result],
        model_csv_rows(LABEL, ARM, SEED, arr, ctx),
        keep_existing=True,
        out_dir=args.out_dir,
        tables_md=args.tables_md,
        extra_code_paths=(THIS_FILE,),
    )


if __name__ == "__main__":
    main()
