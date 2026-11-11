# Question budget: protocol (fixed before any results)

**Question:** how many IPIP-NEO-120 items, asked directly, recover the full 120-item Big Five result better than
PeeDeeBert does from text alone? And does starting from the text prediction, or choosing questions adaptively, cut that
number?

Free, offline, no new labels, no paid calls, production untouched. Tool: `tools/question_budget.py`; output
`data/stage2/question_budget/`.

## Data

- The 752 profiles, creator folds, targets and out-of-fold text predictions saved by the Kumo Medium run
  (`data/stage2/kumo_medium_8_pca96/{O,C,E,A,N}.npz`, column `baseline`: current PeeDeeBert blend, full profile and
  250-word excerpt). They must reproduce mean Spearman .5632 / .3461.
- The same agents' 120 item answers (`psychometric_evaluations.ipip_responses_json`, run chosen as in
  `panel.load_rows`: stage3-v1, lowest seed). Reverse-keyed sums must equal the saved domain targets for every profile;
  otherwise stop.

## Methods (per fold: fit on 4 folds, predict the held-out one)

Budget q = 1..30 questions in total across all five traits, plus 60 and 120 for the fixed form.

1. **Fixed short form.** Greedy forward selection of items on the training folds (largest drop in summed residual
   variance of the five standardised scores), then least squares on the chosen items.
2. **Random questions.** Same fit, 20 random item orders, averaged. Reference for "any questions".
3. **Adaptive.** Training respondents are weighted candidates for the test person. After each answer a candidate's
   weight is multiplied by exp(-(difference in answers)^2 / 2), fixed and untuned. The next question is the one with the
   largest expected drop in weighted variance of the five standardised scores; the prediction is the weighted mean.
   Each test person gets their own question order.

Each in three starts: no text, excerpt text prediction, full-profile text prediction. Text enters methods 1-2 as five
extra regressors, method 3 as starting weights (normal density around a per-trait linear calibration fitted on the
training folds).

**No-overlap control (fixed form only).** Within each facet the first two items by number are askable and the last two
form the target, so questions and target share no items. Text-only correlation with that half-score is the reference.

## Scoring and decisions

Mean of five Spearman correlations on pooled out-of-fold predictions, as in earlier reports. Paired bootstrap over
profiles, 1,000 draws.

- **Break-even:** smallest q where the no-text fixed form beats text-only on full profiles (and on excerpts), with a
  bootstrap range for that q.
- **Adaptive helps** if adaptive minus fixed (no text) is above zero with a 95% interval excluding zero at q = 5 and
  q = 10.
- **Text helps** if fixed-with-full-text minus fixed-without is above zero with a 95% interval excluding zero at q = 5
  and q = 10.

Also reported: Cronbach's alpha of the agents' answers per domain, since answers more consistent than a human's would
make questions look more efficient than they are for people.

## Known limits, stated in advance

Answers and targets come from the same LLM agent, which produced them from the same text the text model reads. This
measures how fast questions recover an agent's questionnaire result, not a human's. The text model's fold predictions
for training profiles came from models that saw the test fold; this touches only the calibration of the text start.
