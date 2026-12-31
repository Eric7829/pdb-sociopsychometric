---
name: pdb-persona-questionnaire
description: >-
  Orchestrate parallel Haiku research subagents from a Sonnet coordinator to
  research any real public figure (celebrity, scientist, athlete, author) or
  fictional character from primary interviews, canon, and biographies—strictly
  excluding typology sites—then synthesize a clean, jargon-free 21-Question
  PDB persona response and optional Vigilante Lab v2.2 psychometric report.
  Use when the user asks to generate a persona questionnaire, roleplay/simulate
  a character or public figure for PDB typing, or build clean benchmark personas.
---

# PDB 21-Question Persona Research & Synthesis Skill

Run a **Sonnet orchestrator + 4 parallel Haiku researchers** workflow to build a grounded, typology-leak-free first-person response to the classic 21-Question PDB questionnaire ([references/questionnaire-21.md](./references/questionnaire-21.md)).

## Architecture & Role Split

- **Orchestrator (Claude Sonnet):** Disambiguates the subject (e.g., exact version/era of a fictional character or real person), launches all 4 Haiku researchers in parallel, audits their dossiers for leakage/hallucination, writes the final first-person persona in the subject's authentic voice, and optionally scores it with [scripts/score_persona.py](./scripts/score_persona.py).
- **Researchers (4× Claude Haiku subagents via `Agent` tool with `model: "haiku"`):** Fast, cheap, parallel web/canon research returning cited factual bullet dossiers. Haikus **never** write the final persona and **never** read typology sites.

## Hard Anti-Leakage & Anti-Slop Rules

1. **Zero typology contamination (non-negotiable):**
   - **Never** query or cite Personality Database (PDB), Reddit `r/mbti` / `r/enneagram`, Typology Central, 16Personalities, Socionics wikis, or any typing thread.
   - **Never** mention MBTI types, cognitive functions (`Ni`, `Fe`, `Ti`, etc.), Enneagram numbers/wings/instincts (`5w4`, `so/sp`), Big Five labels (`high Openness`, `low Neuroticism`), or SLOAN codes anywhere in research briefs or persona prose.
   - *Why:* Including typology sites leaks crowd stereotypes into the persona; including jargon breaks downstream blind evaluation.
2. **Primary-source evidence only:**
   - **Real people:** interviews, podcasts, autobiographies, documentaries, letters, long-form profiles, verified quotes.
   - **Fictional characters:** canon dialogue, episodes/chapters, creator interviews, character wikis (plot/personality facts only—ignore fan-typing sections).
   - If the subject has multiple versions (e.g., 1998 animated Mulan vs. classical ballad vs. 2020 film, or young vs. older public figure), pick the most canonical version or ask the user briefly if ambiguous, and state the chosen canon explicitly.
3. **Kill generic "AI voice", PR polish & wholesome-hero smoothing:**
   - Never write therapy-speak or generic LLM filler (*"I value authenticity, empathy, and meaningful connections"*). That artificially inflates Agreeableness/Openness and biases psychometric models toward `INFJ/INFP`.
   - **No wholesome-hero smoothing (critical for energetic/shonen/extraverted subjects):** Do NOT smooth reckless, competitive, impulsive, cocky, blunt, or chaotic characters into polite caretakers repeating *"friends come first / I help anyone in trouble / most people are good"* across multiple answers. That artificially spikes Agreeableness (`A1 Trust`, `A3 Altruism`), Conscientiousness, and `Enneagram 2` / `ESFJ`. Keep their real ego, impatience, blind spots, trash talk, stubbornness, and messy habits intact!
   - **Punctuation discipline:** Avoid spamming exclamation marks (`!`) on every sentence for energetic characters—convey energy through concrete actions, impatience, and phrasing rather than `!` density (overusing `!` makes tone-neutral counterfactual probes swing wildly).
   - **Blocked-wiki fallback:** If Fandom/Bulbapedia returns HTTP 403 to Haiku web fetches, pull primary episode transcripts, official game text dumps, or official interviews instead of relying heavily on generic recall.
   - Ground every answer in concrete behaviors, decisions, habits, quotes, and contradictions from the Haiku dossiers.
   - Preserve the subject's real cadence, sentence length, bluntness, humor, blind spots, and flaws.
   - When primary evidence is genuinely silent on a question (e.g., a fictional character's views on daily chores or raising children), infer **conservatively** from established adjacent habits and flag `[INFERRED]` in the audit report (never in the clean persona text).

## Step-by-Step Procedure

### Step 1: Read the Questionnaire
Read [references/questionnaire-21.md](./references/questionnaire-21.md) once to verify exact question numbering and track assignments.

### Step 2: Spawn 4 Parallel Haiku Researchers
In a **single turn**, invoke 4 parallel subagents using the `Agent` tool with `model: "haiku"` (if not in Claude Code, use your platform's lightest fast research subagent). Give every Haiku the exact subject + chosen canon/era + the anti-typology rule, and assign one non-overlapping track each:

1. **Haiku 1 — Personal Concepts & Society (Q1–Q4, Q19):**
   - Research views/quotes/canon moments on: beauty & love (Q1), core values (Q2), religion/spirituality & *why* (Q3), war/militaries/power (Q4), and relationship to society + a specific social problem they care about (Q19).
2. **Haiku 2 — Interests, Habits & Emotional Triggers (Q5–Q10):**
   - Research: obsessions & long conversations (Q5), health/medicine/body focus (Q6), daily chores & domestic habits (Q7), favorite books/films/media (Q8), concrete moments that made them cry or smile (Q9), and environments where they feel belonging/at one (Q10).
3. **Haiku 3 — Self-Evaluation, Flaws & Ruts (Q11–Q14):**
   - Research: documented weaknesses & self-criticisms (Q11), strengths & self-regard (Q12), areas where they need or resist help (Q13), and real ruts/low points/burnouts + how they reacted (Q14).
4. **Haiku 4 — People, Romance & Conflict (Q15–Q18, Q20–Q21):**
   - Research: qualities liked/disliked in others (Q15), views on romance/sex/partners (Q16), parenting/mentorship stance or how they'd raise a child (Q17), inward vs. outward reaction when a friend contradicts their beliefs (Q18), how they pick & treat friends (Q20), and behavior around strangers (Q21).

**Required Haiku return format:** Concise bullet list per question with:
- Concrete behavioral facts / verbatim short quotes / specific canon episodes or interviews.
- Source name/URL or episode/chapter citation.
- Confidence tag: `HIGH` (direct quote/scene), `MED` (strong behavioral pattern), or `GAP` (no direct evidence).
- **Zero typology terms.**

### Step 3: Audit Dossiers & Synthesize Clean Persona (Sonnet)
Once all 4 Haikus return:
1. Scan all dossiers and strip any accidental typology jargon, unverified rumors, or fanon.
2. Draft the subject's **21 first-person answers** (aim for **900–1,800 words total** — ~40–90 words per answer, matching real PDB community profile density):
   - Write strictly in the subject's own voice and register (do not sound like a polite chatbot unless the subject actually speaks that way).
   - Reference concrete habits, stories, and opinions from the dossiers instead of abstract adjectives.
   - Do **not** include the subject's own name as a third-person bio header if avoidable, and do **not** include `"Gender:"` metadata headers unless the user asked for them (demographic headers induce PDB prior shift).
3. Save two clean outputs (default folder: `data/personas/<slug>/`, or wherever the user specifies):
   - `<slug>_clean.txt` — **Answers-only clean prose** (no question headers, no `[INFERRED]` tags, no citations, no markdown formatting). Ready to feed directly into Vigilante Lab (`/api/assess`) or `pdb_ingest` without prompt leakage.
   - `<slug>_report.md` — Full structured report containing:
     - Subject, chosen canon/era, and overall evidence coverage (`HIGH` / `MED` / `GAP` counts across the 21 questions).
     - Complete 21-Question Q&A with `[EVIDENCE: HIGH/MED/INFERRED]` tags and primary source list from the 4 Haikus.
     - Optional psychometric readout & counterfactual stability summary from Step 4.

### Step 4: Validate Hygiene & Optional Local Scoring
Run the bundled helper script to verify zero typology leakage, word count, and (if Vigilante Lab is running on `http://127.0.0.1:8788`) score the clean persona + run the 6× Loop 1 counterfactual stability probe:

```powershell
.venv\Scripts\python .claude\skills\pdb-persona-questionnaire\scripts\score_persona.py data\personas\<slug>\<slug>_clean.txt
```

- Pass `--no-score` for offline hygiene-only validation (no local server required).
- Pass `--batch` to also run `/api/assess_batch` (`auto_probes: true`) and report counterfactual stability flags.

### Step 5: Report Back Concisely
Return to the user:
1. Chosen canon/era and evidence coverage (`X/21 HIGH`, `Y/21 MED`, `Z/21 INFERRED`).
2. Paths to `<slug>_clean.txt` and `<slug>_report.md` (and key highlights or notable voice/evidence caveats).
3. Hygiene check result (`0 typology leaks`, word count) and, if scored, the v2.2 Ensemble readout (MBTI, Enneagram wing, Big Five Gen-Pop percentiles, Naranjo top-3 subtypes, and counterfactual stability).
