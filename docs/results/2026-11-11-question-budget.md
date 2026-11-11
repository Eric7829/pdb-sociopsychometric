# Question budget: two questions beat reading the whole profile

**On the agents' own questionnaire results, two well-chosen IPIP questions predict the Big Five better than
PeeDeeBert reading a full profile (.611 vs .563 mean Spearman), and ten reach .91.** Choosing questions adaptively per
person did not help. Starting from the text prediction is worth about one question and stops mattering by ten.

[Protocol](2026-11-11-question-budget-protocol.md), fixed before the run. Tool: `tools/question_budget.py`. Free and
offline: 752 profiles, the same creator folds and out-of-fold text predictions as the Kumo Medium run (they reproduce
.5632 full / .3461 excerpt), and the same agents' 120 stored item answers, which rebuild every saved domain score
exactly.

## Result

Mean of five Spearman correlations with the agent's 120-item domain scores, held-out profiles.

| Questions asked | Fixed short form | + excerpt text | + full-profile text | Random questions | Adaptive |
|---:|---:|---:|---:|---:|---:|
| 0 (text only) | - | .333* | .553* | - | - |
| 1 | .397 | .541 | .661 | .336 | .383 |
| 2 | **.611** | .650 | .732 | .480 | .555 |
| 3 | .739 | .763 | .794 | .594 | .693 |
| 5 | .827 | .826 | .846 | .712 | .782 |
| 10 | **.909** | .911 | .915 | .841 | .844 |
| 15 | .940 | .938 | .943 | .891 | .865 |
| 20 | .956 | .955 | .957 | .918 | .870 |
| 30 | .973 | .972 | .973 | .948 | .875 |
| 60 | .990 | .990 | .990 | | |

*Text predictions refitted through a linear map on the training folds; the raw text scores are .346 and .563.

- **Break-even with full-profile text: 2 questions** (bootstrap 95% range 2 to 2). With a 250-word excerpt: 1 question
  (1 to 1). Random questions need 3 and 2.
- Reading a whole profile is therefore worth between one and two good questions. A 250-word excerpt (.346) is worth
  less than one (.397).
- Five questions, one per trait, beat full-profile text on every trait: O .69, C .87, E .90, A .83, N .85 against
  .52, .51, .55, .64, .59.

### Pre-registered decisions

- **Adaptive helps: no.** Adaptive minus fixed is -.046 (95% interval -.061 to -.031) at 5 questions and -.065
  (-.077 to -.054) at 10. It levels off near .875 because its prediction is a weighted average of about 600 training
  respondents, which is coarser than a regression once several answers are in.
- **Text start helps: not by the rule.** Full-profile text adds +.019 (+.007 to +.032) at 5 questions but +.006
  (-.000 to +.012) at 10; the rule needed both. Excerpt text adds nothing at either (-.001, +.002). The text start
  matters only for the first three or four questions (1 question: .397 to .661; 3 questions: .739 to .794).

### No-overlap control

Askable items and target share no items (two items per facet each). Text-only: .547 full, .333 excerpt.

| Questions | 1 | 2 | 3 | 5 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed short form | .373 | .587 | .710 | .789 | .841 | .887 | .900 |

Same break-even: 2 questions (2 to 2) against full-profile text, 1 (1 to 2) against excerpts. The headline is not an
artefact of the questions being part of the score.

## The first ten questions (fitted on all 752)

| # | Item | Facet | Text |
|---:|---:|---|---|
| 1 | 86 | N6 | Feel that I'm unable to deal with things |
| 2 | 44 | A3 | Am concerned about others |
| 3 | 112 | E5 | Act wild and crazy |
| 4 | 55 | C5 | Carry out my plans |
| 5 | 33 | O1 | Enjoy wild flights of fancy |
| 6 | 6 | N2 | Get angry easily |
| 7 | 108 | O4 (reversed) | Am attached to conventional ways |
| 8 | 32 | E1 | Feel comfortable around other people |
| 9 | 8 | O2 | Believe in the importance of art |
| 10 | 69 | A2 (reversed) | Take advantage of others |

The first five cover the five traits, one each.

## What it means

1. For Big Five, passive text is a weak channel next to asking. The 149M-parameter reader is worth under two
   questions on its home data.
2. A bot should ask a fixed ten-question form, not pick questions adaptively. Text is only worth using as a head start
   if it asks fewer than five.
3. This says nothing yet about real people. The next step that would is collecting consented answers (ten questions,
   plus the full IPIP-120 from anyone willing) alongside text.

## Limits

- **Agent answers, not human answers.** Questions and target come from the same LLM agent, which wrote both from the
  same text. The agents answer more consistently than people do: Cronbach's alpha is O .88, C .95, E .96, A .96, N .93.
  So questions look more efficient here than they would for people. As an outside anchor, Rammstedt & John (2007)
  report that the ten-item BFI-10 correlates about .83 with the full 44-item BFI in humans: the same order as the .91
  here, a little lower, and a different inventory.
- **Two questions is an agent number.** Agent traits are correlated (mean absolute correlation .23, largest .54), so one
  answer informs several traits. For people, expect closer to one question per trait.
- The text model was scored against these same agent targets, which is its best case. Against human self-report it
  does much worse (Essays AUC .59, PANDORA r .06), so the gap to asking is larger for people, not smaller.
- One adaptive scheme, untuned (answer-closeness width fixed at 1). This rejects it, not IRT-based adaptive testing in
  general, though at these lengths a fixed form leaves little to gain.
- Profiles come from one typology forum; the 752 authors have been used in many earlier experiments.
- A first run averaged the predictions of the 20 random orders, which acts as a longer questionnaire and overstated the
  random reference. It now scores each order separately (regression test added). Fixed, adaptive, text-start and
  no-overlap numbers are identical in both runs.

## Reproduction

```powershell
rtk .venv\Scripts\python -X utf8 tools/question_budget.py
```

About 3.5 minutes on CPU. Output in `data/stage2/question_budget/` (`results.json`, `predictions.npz`); the tool
refuses to overwrite existing results.
