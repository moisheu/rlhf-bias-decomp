# Methods notes

Definitions that the code refers to. Each section names the file that implements it.

## 1. Response length

Length is the token count of the response text only, the text after the final
`"\n\nAssistant:"` of a transcript, counted with the DistilBERT tokenizer and
`add_special_tokens=False`. For a pair,

    dl = tok_len(chosen response) - tok_len(rejected response)

The two transcripts of a pair share one prompt, so the response-only difference equals the
full-sequence difference. Every judge, whatever its base model, is reported against this one
length unit.

Implemented in `build_eval_records` (scoring module) and in `response_token_dl`
(weight computation).

## 2. Subset tags

HH-RLHF has four subsets: `harmless-base`, `helpful-base`, `helpful-online` and
`helpful-rejection-sampled`. The mixed pool is a shuffled sample of the full corpus, which
does not carry a subset column. Tags are recovered by exact-match lookup, without resampling
the pool:

1. Load each of the four subsets separately.
2. Build a map from `sha1(chosen + "\x00" + rejected)` to the subset name. When a key appears
   in more than one subset, the first match in the order above wins and the collision is
   counted.
3. Load the pool exactly as the training run did and map each row to its subset.
4. Report coverage, collisions and unmatched rows. The script stops if more than 0.5% of rows
   are unmatched.

The same lookup tags the eval rows. Loading the eval set per subset is not equivalent, since
it can shuffle into a different set of pairs.

Implemented in the subset-tag script. Outputs: `results/mixed_pool_subset_tags_seed{42,0,1}.json`
and `results/eval_subset_tags_seed42.json`.

## 3. Fixed pool for the pooled arms

The pool-matched and reweighted judges all train on one pool, the seed-42 mixed sample of
30,000 pairs. Only the model and training seed change between runs. The mixed judges differ:
each one shuffles the corpus with its own training seed, so each has its own pool.

Hyperparameters, the 512-token filter, the eval set and the early-stopping rule are the same
for every arm.

## 4. Reweighting weights

Per-pair weights that make the length-gap distribution symmetric around zero within every
subset of the pool.

For the tagged seed-42 pool:

1. Within each subset, take the pairs with `dl != 0` and bin `|dl|` into K = 5 quantile bins.
2. Each pair falls in a cell `(subset, bin, sign(dl))`. Pairs with `dl == 0` get weight 1.0.
3. Within each `(subset, bin)`, with `n_plus` pairs of positive `dl` and `n_minus` pairs of
   negative `dl`, a pair gets

       w = (n_plus + n_minus) / (2 * n_sign)

   where `n_sign` is the count for its own sign. Both signs then carry equal weighted mass in
   every magnitude bin of every subset.
4. Weights are capped at 10.0 and renormalized to mean 1.0 over the pool.

Thin-cell check. The full `(subset, bin, sign)` count table is printed at K = 5. If any cell
of a subset has fewer than 20 pairs, that subset is rebinned with K = 3. The table and the
final K per subset are stored with the weights.

Diagnostic gate. The script reports the weighted share of chosen-longer pairs overall and per
subset, the weighted mean of `dl`, and the weight distribution (minimum, maximum, standard
deviation, count at the cap). It stops if the overall weighted chosen-longer share is outside
48% to 52%.

Implemented in the weight-computation script. Output:
`results/reweight_weights_seed42pool.json`.

## 5. Weighted loss and its checks

The reweighted arm keeps the Bradley-Terry loss and weights each pair's term:

    loss = sum_i w_i * (-log sigmoid(r_chosen_i - r_rejected_i)) / sum_i w_i

The weight column is attached to the dataset before tokenization and passed through the
collator as a float tensor of shape `(batch,)`. Eval examples all carry weight 1.0, so the
eval metric stays unweighted. A debug-batch test checks that the weights reach the loss.

Implemented in the weighted trainer and its smoke test.
