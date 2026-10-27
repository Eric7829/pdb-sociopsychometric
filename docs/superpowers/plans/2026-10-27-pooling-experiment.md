# Pooling and learning curves (pre-registered 2026-10-27, before any result)

**Question:** is averaging a profile into one vector what limits the encoder half, or is it the amount of data?

**Fixed:** encoder (gte-modernbert-base, frozen, the production chunks), targets (crowd modal type, agent Form M v3b
letters, stage3-v1 agent IPIP domains), scrubber, heads' regularisation (C = .003 logistic, RidgeCV for Big Five).
Encoder half only: TF-IDF does not depend on pooling, so it is left out to isolate the effect.

**Data:** `tools/passage_vectors.py` keeps every encoder chunk (2048-token production chunks; 512-token passages) and the
250-word excerpt of each profile. Rebuilding the production vector from the chunks must match the cache (cosine ~1).

**Aggregators** (`tools/pooling_experiment.py`):

| Name | Profile vector |
|---|---|
| `mean_tok` | production: segments weighted by token count (a 40k-token Google Doc outweighs dozens of comments) |
| `mean_seg` | every segment (comment, pinned comment, doc) counts once |
| `mean_pass` | every 512-token passage counts once |
| `source` | [token-weighted mean of pinned comments + docs, mean of author comments]; a missing half copies the other |
| `mil_uniform` | small torch model, mean of 512-token passages; the control for `mil_attn` (same optimiser and head) |
| `mil_attn` | gated attention MIL (Ilse et al. 2018), one attention per output, over 512-token passages |

**Evaluation:** 5 folds grouped by creator, the same for every method. Held-out full profiles and held-out 250-word
excerpts (an excerpt is a one- or two-passage bag). Metrics: crowd letters and agent letters (mean balanced accuracy),
crowd 16-type exact and top-3, Big Five mean Spearman r against agent IPIP. Paired bootstrap over profiles (1,000
resamples) for each method minus `mean_tok`.

**Learning curves:** each training fold subsampled to 25, 50, 75 and 100% (3 seeds below 100%), test folds unchanged.

**Decision rule:**
- **Pooling is a bottleneck** if some aggregator beats `mean_tok` on excerpts with the 95% bootstrap interval above zero
  on at least two of: crowd letters, agent letters, Big Five r, and does not lose on full profiles beyond its interval.
  `mil_attn` must also beat `mil_uniform`, or the gain is the optimiser, not attention.
- **More data would help** if the best method gains at least 1 point of letter balanced accuracy or .02 Big Five r from
  50% to 100% of the training data (one doubling); a smaller gain says the current recipe has saturated on PDB.
- Neither: the next step is better labels or a different encoder input (context, excerpt-level supervision), not pooling.

Nothing ships from this experiment by itself; a winning aggregator would go through the panel's own CV first.
