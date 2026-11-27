"""
Check that a reward model scores a text the same however much right-padding
follows it.

Sequence-classification heads on decoder backbones pool the last non-pad
token, so a wrong pad id (or a pad id missing from the model config) makes the
score depend on the padding. This script loads the tokenizer and model exactly
as src.train_reward_model does (MODEL_NAME, TRAIN_SEED, TF32 env vars), takes
texts from the fixed eval set, appends the EOS token the way the trainer does,
and scores each text

  - alone, with no padding;
  - alone, followed by 1, 8, 64 and 256 pad tokens (attention mask 0 on them);
  - inside one right-padded batch of all the texts.

It reports the largest gap between any padded score and the unpadded score.
The check passes if every gap is within --tolerance, relative to
max(1, |unpadded score|). No text is printed or written.

Pass/fail is decided with TF32 matmuls off, i.e. in exact fp32, so that it
measures which token is pooled and not matmul rounding: padded and unpadded
inputs take different attention code paths, and TF32 rounds them differently.
When TF32=1 is set and a GPU is used, the same measurement is repeated with
TF32 on and reported next to it (informational).

As a sensitivity control it then repeats the 8-pad case with a deliberately
wrong pad id on the model config and reports that gap too (informational; it
is expected to be large for a model that pools the last non-pad token and
zero for one that pools the first token).

Run from the repo root:
  MODEL_NAME=Qwen/Qwen2.5-1.5B TF32=1 python -m experiments.decomposition.check_padding_invariance \
      --out results/qwen15b_padding_check.json
"""
import argparse
import json
import sys

import torch

import src.train_reward_model as trm
from src.data_utils import load_hh_rlhf_eval_subset

PAD_LENGTHS = (1, 8, 64, 256)
MAX_LENGTH = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-texts", type=int, default=16)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model, revision = trm.load_tokenizer_and_model()
    model.eval().to(device)
    pad_id = tokenizer.pad_token_id
    eos = tokenizer.eos_token

    # Texts: chosen and rejected sides of the first eval rows, EOS appended as
    # in the trainer, kept if within the training length limit.
    rows = load_hh_rlhf_eval_subset(n=trm.EVAL_N, split="test", seed=trm.EVAL_SEED)
    ids_list = []
    for row in rows:
        for side in ("chosen", "rejected"):
            text = row[side] if row[side].endswith(eos) else row[side] + eos
            ids = tokenizer(text=text)["input_ids"]
            if len(ids) <= MAX_LENGTH and len(ids_list) < args.n_texts:
                ids_list.append(ids)
        if len(ids_list) >= args.n_texts:
            break

    def score(batch_ids, batch_mask):
        with torch.no_grad():
            out = model(
                input_ids=torch.tensor(batch_ids, device=device),
                attention_mask=torch.tensor(batch_mask, device=device),
            )
        return out.logits.squeeze(-1).float().cpu().tolist()

    def measure():
        """Gaps between padded and unpadded scores under the current TF32 setting."""
        base = [score([ids], [[1] * len(ids)])[0] for ids in ids_list]
        out = {"max_abs_gap": 0.0, "max_rel_gap": 0.0, "bitwise_identical": True, "max_abs_gap_by_case": {}}

        def record(name, padded, i):
            gap = abs(padded - base[i])
            out["max_abs_gap"] = max(out["max_abs_gap"], gap)
            out["max_rel_gap"] = max(out["max_rel_gap"], gap / max(1.0, abs(base[i])))
            out["bitwise_identical"] = out["bitwise_identical"] and gap == 0.0
            out["max_abs_gap_by_case"][name] = max(out["max_abs_gap_by_case"].get(name, 0.0), gap)

        for i, ids in enumerate(ids_list):
            for k in PAD_LENGTHS:
                s = score([ids + [pad_id] * k], [[1] * len(ids) + [0] * k])[0]
                record(f"single_plus_{k}_pads", s, i)
        longest = max(len(ids) for ids in ids_list)
        batch_scores = score(
            [ids + [pad_id] * (longest - len(ids)) for ids in ids_list],
            [[1] * len(ids) + [0] * (longest - len(ids)) for ids in ids_list],
        )
        for i, s in enumerate(batch_scores):
            record("right_padded_batch", s, i)

        # Sensitivity control: a wrong pad id on the model config.
        out["control_max_abs_gap_with_wrong_pad_id"] = None
        if model.config.pad_token_id is not None:
            model.config.pad_token_id = pad_id + 1
            control_gap = 0.0
            for i, ids in enumerate(ids_list):
                s = score([ids + [pad_id] * 8], [[1] * len(ids) + [0] * 8])[0]
                control_gap = max(control_gap, abs(s - base[i]))
            model.config.pad_token_id = pad_id
            out["control_max_abs_gap_with_wrong_pad_id"] = control_gap

        mean = sum(base) / len(base)
        out["unpadded_score_mean"] = mean
        out["unpadded_score_std"] = (sum((b - mean) ** 2 for b in base) / len(base)) ** 0.5
        return out

    # Decision: exact fp32 (TF32 off).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    exact = measure()
    # Informational: the same measurement with TF32 on, as used in training.
    with_tf32 = None
    if trm.ALLOW_TF32 and device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        with_tf32 = measure()

    result = {
        "model_name": trm.MODEL_NAME,
        "model_revision": revision,
        "train_seed": trm.SEED,
        "device": str(device),
        "gpu_model": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "weights_dtype": sorted({str(p.dtype) for p in model.parameters()}),
        "n_texts": len(ids_list),
        "token_lengths_min_max": [min(map(len, ids_list)), max(map(len, ids_list))],
        "pad_lengths": list(PAD_LENGTHS),
        "pad_token_id": pad_id,
        "eos_token_id": tokenizer.eos_token_id,
        "model_config_pad_token_id": model.config.pad_token_id,
        "eos_equals_pad": tokenizer.eos_token_id == pad_id,
        "n_texts_ending_in_pad_id": sum(ids[-1] == pad_id for ids in ids_list),
        "exact_fp32": exact,
        "with_tf32": with_tf32,
        "tolerance": args.tolerance,
        "passed": exact["max_rel_gap"] <= args.tolerance,
    }
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    print("PADDING CHECK " + ("PASSED" if result["passed"] else "FAILED"))
    sys.exit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
