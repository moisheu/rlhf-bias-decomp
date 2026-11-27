"""CPU smoke test: train a tiny judge on synthetic pairs, end to end.

Nothing is downloaded. The pairs are made of invented words, the tokenizer is built from that
vocabulary, and the model is a randomly initialised two-layer DistilBERT with a scalar head.
The test follows the training code's own path:

  1. plain arm       RewardTrainer with the Bradley-Terry loss, evaluation and checkpoints
                     every few steps, early stopping on eval accuracy, best checkpoint
                     restored at the end, model and trainer state saved.
  2. weighted arm    the weighted trainer and collator of the reweighted judges. Checks
                     that the per-pair weights reach the loss (docs/methods.md, section 5).
  3. scoring         the saved model is reloaded and scored with rlhf_bias.scoring, as the
                     analysis does, and the within-pair margins are checked.

Run from the repo root (takes a few seconds on a laptop CPU):
    python -m scripts.train.smoke_test
"""
import json
import os
import random
import tempfile
import time

import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DistilBertConfig,
    DistilBertForSequenceClassification,
    DistilBertTokenizerFast,
    EarlyStoppingCallback,
)
from trl import RewardConfig, RewardTrainer

from rlhf_bias.scoring import pearson, score_texts
from rlhf_bias.weighted_trainer import DataCollatorForWeightedPreference, Phase3RewardTrainer

SEED = 0
N_TRAIN, N_EVAL = 256, 64
MAX_STEPS, EVAL_STEPS = 24, 4
WORDS = [f"w{i:02d}" for i in range(40)]
GOOD, BAD = "zim", "zog"   # the synthetic rule: the preferred response says "zim" more often


def make_pairs(n, rng):
    """Synthetic transcripts in the HH-RLHF layout, with a learnable preference."""
    rows = {"chosen": [], "rejected": []}
    for _ in range(n):
        prompt = "\n\nHuman: " + " ".join(rng.choices(WORDS, k=rng.randint(3, 8))) + "\n\nAssistant: "
        chosen = rng.choices(WORDS, k=rng.randint(4, 14)) + [GOOD] * rng.randint(2, 4)
        rejected = rng.choices(WORDS, k=rng.randint(4, 14)) + [BAD] * rng.randint(2, 4)
        rng.shuffle(chosen)
        rng.shuffle(rejected)
        rows["chosen"].append(prompt + " ".join(chosen))
        rows["rejected"].append(prompt + " ".join(rejected))
    return Dataset.from_dict(rows)


def make_tokenizer():
    """A DistilBERT-style tokenizer over the synthetic vocabulary."""
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "human", "assistant", ":", GOOD, BAD] + WORDS
    tokenizer = DistilBertTokenizerFast(vocab={token: i for i, token in enumerate(vocab)}, do_lower_case=True)
    assert tokenizer.convert_tokens_to_ids(GOOD) != tokenizer.unk_token_id, "the synthetic vocabulary was not loaded"
    tokenizer.eos_token = tokenizer.sep_token  # the trainer appends an EOS, as for DistilBERT
    return tokenizer


def make_model(tokenizer):
    torch.manual_seed(SEED)
    config = DistilBertConfig(vocab_size=len(tokenizer), dim=32, n_layers=2, n_heads=2, hidden_dim=64,
                              max_position_embeddings=128, num_labels=1, pad_token_id=tokenizer.pad_token_id)
    return DistilBertForSequenceClassification(config)


def make_args(output_dir, **extra):
    """The settings of the real runs, scaled down to a few steps."""
    return RewardConfig(
        output_dir=output_dir,
        max_steps=MAX_STEPS,
        use_cpu=True,
        bf16=False,
        fp16=False,
        per_device_train_batch_size=16,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=1,
        learning_rate=5e-3,   # the real runs use 1e-5 on a pretrained model
        max_length=128,
        logging_steps=EVAL_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=EVAL_STEPS,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=SEED,
        report_to="none",
        **extra,
    )


def main():
    start = time.time()
    rng = random.Random(SEED)
    train, evalset = make_pairs(N_TRAIN, rng), make_pairs(N_EVAL, rng)
    with tempfile.TemporaryDirectory(prefix="smoke_") as tmp:
        tokenizer = make_tokenizer()

        print("--- 1. plain arm: RewardTrainer, early stopping on eval accuracy ---")
        out_dir = os.path.join(tmp, "plain")
        trainer = RewardTrainer(
            model=make_model(tokenizer), args=make_args(out_dir), train_dataset=train, eval_dataset=evalset,
            processing_class=tokenizer, callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
        )
        result = trainer.train()
        metrics = trainer.evaluate()
        trainer.save_model(out_dir)
        trainer.save_state()
        tokenizer.save_pretrained(out_dir)
        assert torch.isfinite(torch.tensor(result.training_loss)), "training loss is not finite"
        for name in ("model.safetensors", "config.json", "trainer_state.json", "training_args.bin"):
            assert os.path.isfile(os.path.join(out_dir, name)), f"{name} was not saved"
        with open(os.path.join(out_dir, "trainer_state.json")) as f:
            state = json.load(f)
        assert state["best_model_checkpoint"], "no best checkpoint was recorded"
        print(f"  steps run {state['global_step']}, best step {state['best_global_step']}, "
              f"train loss {result.training_loss:.4f}, eval accuracy {metrics['eval_accuracy']:.3f}")

        print("--- 2. weighted arm: per-pair weights reach the loss ---")
        weighted = train.add_column("weight", [1.0 + 0.5 * (i % 3) for i in range(len(train))])
        w_dir = os.path.join(tmp, "weighted")
        w_trainer = Phase3RewardTrainer(
            model=make_model(tokenizer), args=make_args(w_dir, remove_unused_columns=False),
            data_collator=DataCollatorForWeightedPreference(pad_token_id=tokenizer.pad_token_id),
            train_dataset=weighted, eval_dataset=evalset, processing_class=tokenizer,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=3)], symmetric=False,
        )
        batch = next(iter(w_trainer.get_train_dataloader()))
        assert "weight" in batch and batch["weight"].shape == (16,), "the weight column did not reach the batch"
        w_result = w_trainer.train()
        assert torch.isfinite(torch.tensor(w_result.training_loss)), "weighted training loss is not finite"
        # After training the per-pair losses differ, so the weighting is visible: the trainer's
        # loss must equal the weighted mean of the per-pair losses computed here by hand.
        model = w_trainer.model.eval()
        with torch.no_grad():
            logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits.squeeze(-1)
            chosen, rejected = torch.chunk(logits, chunks=2)
            per_pair = -torch.nn.functional.logsigmoid(chosen - rejected)
            w = batch["weight"]
            by_hand = float((w * per_pair).sum() / w.sum())
            loss_weighted = float(w_trainer.compute_loss(model, dict(batch)))
            one_hot = torch.zeros_like(w)
            one_hot[per_pair.argmax()] = 1.0
            loss_one_pair = float(w_trainer.compute_loss(model, dict(batch, weight=one_hot)))
        assert abs(loss_weighted - by_hand) < 1e-6, "the trainer's loss is not the weighted mean of the pair losses"
        assert abs(loss_one_pair - float(per_pair.max())) < 1e-6, "a one-hot weight did not select its pair's loss"
        assert float(per_pair.max() - per_pair.mean()) > 1e-6, "pair losses are all equal, the check is uninformative"
        print(f"  train loss {w_result.training_loss:.4f}. On one batch: trainer loss {loss_weighted:.6f}, "
              f"weighted mean by hand {by_hand:.6f}, unweighted mean {float(per_pair.mean()):.6f}")

        print("--- 3. scoring: reload the saved model and score pairs as the analysis does ---")
        tok = AutoTokenizer.from_pretrained(out_dir)
        model = AutoModelForSequenceClassification.from_pretrained(out_dir).eval()
        with torch.no_grad():
            chosen = score_texts(list(evalset["chosen"]), tok, model, torch.device("cpu"))
            rejected = score_texts(list(evalset["rejected"]), tok, model, torch.device("cpu"))
        margin = [c - r for c, r in zip(chosen, rejected)]
        accuracy = sum(m > 0 for m in margin) / len(margin)
        dlen = [len(c.split()) - len(r.split()) for c, r in zip(evalset["chosen"], evalset["rejected"])]
        assert all(m == m for m in margin), "a score is NaN"
        assert accuracy > 0.8, f"the tiny judge did not learn the synthetic rule (accuracy {accuracy:.3f})"
        print(f"  {len(margin)} pairs scored, accuracy {accuracy:.3f}, "
              f"r(margin, length difference) {pearson(margin, dlen):+.3f}")

    print(f"SMOKE TEST OK in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
