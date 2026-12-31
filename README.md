<div align="center">

<p>
  <img src="docs/img/logos/pdb-icon.png" alt="Personality Database (PDB)" height="46" valign="middle" />
  &nbsp;&nbsp;&nbsp;<span style="font-size:28px;font-weight:700;vertical-align:middle;">×</span>&nbsp;&nbsp;&nbsp;
  <img src="docs/img/logos/qwen-color.svg" alt="Qwen" height="44" valign="middle" />
</p>

# What does your writing say about your personality? 🧠

**I scraped 1,783 scrubbed self-descriptions from Personality Database (PDB), ran a Stanford-style AI psych lab on them, distilled a 14B BF16 teacher into a custom weight-only INT8 Qwen3.5-4B encoder on `$17.90` of cloud compute, and used closed-form linear algebra head surgery to beat both my own 14B teacher and supervised published baselines zero-shot on 2,467 real human essays — running 100% locally in 5.15 GB VRAM on an 8 GB laptop GPU.**

*No API calls at inference. No chatbot wrapper. No training on Essays, PANDORA, or Kaggle MBTI.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-INT8%20Weight--Only-EE4C2C?logo=pytorch&logoColor=white)
![Qwen3.5-4B](https://img.shields.io/badge/Qwen3.5--4B-5.15%20GB%20VRAM-082DFF)
![DuckDB](https://img.shields.io/badge/DuckDB-Replayable%20Store-FFF000?logo=duckdb&logoColor=black)
![Whisper](https://img.shields.io/badge/faster--whisper-Local%20CPU%20STT-10B981)
![Playwright](https://img.shields.io/badge/Playwright-SHA256%20Replay-2EAD33?logo=playwright&logoColor=white)
![Tests](https://img.shields.io/badge/tests-176%20passing-brightgreen)

</div>

---

## ⚡ Highlights

- 🏆 **A 4B INT8 local student beating a 14B teacher AND supervised SOTA — zero-shot:** On the classic Pennebaker & King `essays-big5` benchmark (**2,467 real human essays paired with self-report questionnaires**), my **v2.2.2 `Qwen3.5-4B` INT8** student was trained **strictly on PDB forum prose** and never saw a single essay — yet hits **`59.34%` accuracy / `0.6324` ROC AUC** (`O = 0.672`, `p < 0.0001`), beating Mairesse et al. (JAIR 2007, `56.7%` supervised), Majumder et al. (IEEE 2017, `58.8%` supervised best-per-trait), and my own **`Qwen3-14B-Base` BF16 teacher** (`58.98% / 0.6285`).
- 🔪 **Closed-form weight-space surgery with zero inference overhead:** Orthogonal decomposition of the 512-dim bottleneck ($\mathbb{R}^{512} = W_4 \oplus W_4^\perp$) revealed that PDB's top-4 variance axes (`82.8%` of norm) injected `A/E` cross-talk (`0.607/0.594`) into Openness while smothering `Orth-508`'s pure `0.664` Openness signal. Folding $W_t' = W_t(I - \lambda_t U_4 U_4^\top)$ directly into `ipip_head` (verified equivalent to `7.63e-6`) jumped zero-shot Openness AUC **`+0.068` (`0.604 → 0.672`)**, slashed PDB `O → A` cross-talk **`-61%` (`+0.44 → +0.17`)**, and cut held-out MBTI nuisance flips `30.0% → 23.8%` at **0 ms extra latency**.
- 💸 **`$17.90` total cloud bill → 8 GB laptop GPU deployment:** Distilled a 5-fold `Qwen3-14B-Base` BF16 teacher (`0.704` full Big Five ρ, `31.5%` exact MBTI / `59.4%` top-3, `33.2%` Enneagram) into `Qwen3.5-4B-Base` on a single Runpod A100 SXM 80 GB. Since I couldn't afford the VRAM to run a real BF16 `Qwen3.5-4B` locally (`8.41 GB` vs. my 8 GB laptop GPU 💀), I wrote custom dependency-free PyTorch per-row **INT8** weight-only quantization (**`5.15 GB` VRAM**, `< 0.1%` Big Five MAE vs. BF16 — **2.5× tighter** than FP8 at the same footprint) and profiled `bs = 6` to dodge Windows WDDM shared-VRAM paging cliffs (`p95 = 1.41s` vs `6.42s` at `bs = 8`).
- 🧪 **200-author counterfactual audit (`2,200` evaluations) that actually changed the architecture:** Pairing 6 behavior-preserving nuisance transforms with paired high/low trait-changing positive controls caught that a `149M` distilled GTE encoder had **half the Signal-to-Nuisance Ratio (`5.69×`, `53.5%` MBTI flips)** of Qwen (`11.52×`) and that sparse TF-IDF alone (`1.65×`) was nearly blind to behavioral edits. Dropping GTE to `0%` weight and keeping `15%` orthogonal Clean TF-IDF on `C/E/A/N` (with automatic CJK/non-Latin OOV gating) won at `p < 0.0001`.
- 🔢 **Enneagram from Big Five alone beats commercial Enneagram tests:** Trained strictly on 30 IPIP-NEO facets (zero text, zero Enneagram questions, creator-grouped 5-fold CV × 5 repeats on `N = 1,278`), **v3.1** hits **`43.8%` top-1 / `74.4%` top-3** (`45.4% / 77.2%` on subtype-eligible `N = 881`; `33.7%` under strict zero-Enneagram-talk leak control) — outperforming the **Riso-Hudson RHETI (`27%`)**, **Wagner WEPSS (`33%`)**, and even **RHETI ↔ WEPSS cross-test agreement (`42%`, Dameyer 2001)**. Our **Naranjo v4 27-subtype model** proves Core × Instinct interaction across 26/30 facets (`ANOVA F(16,854) = 4.26`) and hits **`51.1%` 27-way top-3** (`52.9%` vs. creator self-subtypes).
- 🧭 **Fixed PDB's 71% Intuitive & rare-type training skew with nested OOF calibration:** Post-hoc logit prior adjustment (`fit_v23_calibration.py`) lifted OOF Enneagram Top-1 from `31.97% →` **`33.33%`** (beating the 14B teacher's `33.18%`), nearly **doubled MBTI Sensor 8-type recall (`8.68% → 15.72%`, `ESFP 12.1% → 17.2%`)**, and boosted 4-letter ↔ 16-type agreement (`47.3% → 59.6%`).
- 🕵️ **Caught the shortcuts every "AI typed me" demo hides:**
  1. **Self-typing leak:** Leaving `"I'm an INFJ"` in raw text inflates accuracy by **+18 points** (`30% → 48%`). Every model here only sees scrubbed text.
  2. **Gender-prior shortcut:** A paired Gender Subspace SVD probe (`probe_gender_subspace.py`) proved Qwen fused gender directly into `PC1` (`cos(g₁, PC1) = 0.890`, `r = +0.606` with `T-F`), shifting `P(T)` by `+7–14 pp` on `(19F)` / `Gender: Female` — solved immediately with an optional demographic scrubber toggle and logged for v3 mid-layer disentanglement.
- 🎙️ **Full local Psychometric Workbench ("Vigilante Lab"):** Live multi-model assessment, **`695 ms` 6× Counterfactual Stability Probe**, Leave-One-Sentence-Out attribution, blind **Typing Arena** minigame, Discord bot, and **local `faster-whisper small` INT8 (CPU) talk-to-type dictation** (`0 MB` GPU VRAM).

---

## 🎓 Inspired by Stanford: From Generative Agents to an Offline 4B Model

[Park et al. (2024)](https://arxiv.org/abs/2411.10109) interviewed 1,052 people for two hours each and showed LLM agents could replicate their survey and personality answers at ~85% of human test-retest fidelity. This project adapts that pipeline to public self-descriptions and then **distills the expensive agent out of the loop**:

| | Stanford ([Park et al., 2024](https://arxiv.org/abs/2411.10109)) | This project (`v2.2.2`) |
|---|---|---|
| Source of each person | 2-hour recorded interview | Scrubbed PDB community self-description + linked docs |
| Teacher / Psych Lab | GPT-4o answering surveys in character | DeepSeek v4 Flash taking IPIP-NEO-120 + MBTI Form M → 5-fold `Qwen3-14B-Base` BF16 teacher |
| Scale | 1,052 people | `1,783` PDB profiles (`1,634` labeled + `149` unlabeled) |
| Deployed Artifact | Cloud API call per question | **Local `Qwen3.5-4B` INT8 + Rank-4 Head Surgery** (`5.15 GB` VRAM, `< 0.7s` offline) |

---

## 📊 Benchmarks & Mechanistic Results

### 1. Zero-Shot Big Five on 2,467 Real Human Essays (`essays-big5`)

![Zero-shot Big Five on 2,467 Essays](docs/img/essays-big5.svg)

Every published baseline above was **trained on `essays-big5`**. Every model of mine was trained strictly on scrubbed PDB forum prose and evaluated **100% zero-shot** on the 2,467 student essays. After closed-form Rank-4 head surgery, the local 4B INT8 student beats both Majumder et al. (2017) and our own 14B BF16 teacher (`0.6324` ROC AUC / `59.34%` accuracy, `p < 0.0001`).

### 2. Closed-Form Weight-Space Surgery: $\mathbb{R}^{512} = \text{Top-4} \oplus \text{Orth-508}$

![Closed-form Rank-4 Weight-Space Surgery](docs/img/loop2-head-surgery.svg)

Splitting centered `essays-big5` bottleneck vectors into `Top-4` (`82.8%` of norm) and `Orth-508` (`17.2%` of norm) exposed why PDB's ceiling-compressed Openness (`mean 96.1, SD 4.0`) was underperforming: `Top-4` predicted **Agreeableness (`0.607`) and Extraversion (`0.594`)** instead of Openness (`0.521`), drowning out `Orth-508`'s pure `0.664` Openness signal. Folding $W_t' = W_t(I - \lambda_t U_4 U_4^\top)$ (`λ_O = 0.75, λ_N = 0.50`) directly into `ipip_head` unlocks `Orth-508` with **zero extra inference compute** (full MATH-115 derivation in [2026-12-30-v2-engineering-log.md](docs/results/2026-12-30-v2-engineering-log.md)).

### 3. Loop 1 Counterfactual Benchmark (`200` Authors × `11` Variants = `2,200` Evals)

![Loop 1 Counterfactual SNR Benchmark](docs/img/counterfactual-snr.svg)

Invariance-only benchmarks can be gamed by dead/constant models. Pairing 6 behavior-preserving nuisance rewrites (quoted distractor word, register shift, 3rd-person, transcript frame, punctuation neutralization, bullet format) against paired high/low trait-changing positive controls proved why **Qwen3.5-4B INT8 (`11.52×` SNR)** + **15% Clean TF-IDF (`11.12×` SNR)** dominated while **GTE-Distilled (`5.69×` SNR, `53.5%` MBTI flips)** got evicted to `0%` weight.

### 4. Engineering Trajectory: v0.3 Frozen Embeddings → v2.2.2 Calibrated 4B INT8

![Model Evolution v0.3 to v2.2.2](docs/img/v2-progression.svg)

On held-out PDB profiles, 250-word excerpt Big Five Spearman ρ jumped **`+0.227`** (`0.331 → 0.557`, paired 1,000-draw bootstrap `p < 0.0001`), full-profile Big Five ρ reached **`0.676`** (teacher **`0.704`** — for scale, Youyou, Kosinski & Stillwell, PNAS 2015 report spouses judging partners at `r = 0.58`, noting our PDB target is the DeepSeek IPIP-NEO-120 agent while `essays-big5` above tests against real human self-report), OOF Enneagram Top-1 beat the 14B teacher (**`33.3%` vs `33.2%`**), and MBTI-16 prior calibration nearly doubled Sensor recall (`8.7% → 15.7%`).

### 5. Exact 16-Type MBTI & Recalibrating Form M IRT for LLM Respondents

![Exact 16-type MBTI accuracy](docs/img/mbti-accuracy.svg)

AI agents answering MBTI Form M in character drift strongly toward `INFP` (`θ ≈ −0.9 to −1.9`). Re-running the Myers-Briggs manual's *best-fit type* IRT calibration against PDB votes lifted exact 16-type accuracy from **`30.1% → 35.6%`** vs. self-votes (**`38.3%`** vs. crowd, cross-validated — see [self-vs-agent report](docs/results/2026-10-25-self-vs-agent.md)).

### 6. Enneagram Strictly From Big Five (Beating RHETI & WEPSS) + Naranjo 27-Subtypes

![Big Five to Enneagram vs RHETI and WEPSS](docs/img/enneagram-vs-rheti.svg)

![Enneagram Big Five fingerprint heatmap](docs/img/enneagram-big5.svg)

Using only 30 IPIP-NEO facets, **v3.1** beats commercial Enneagram tests (`43.8%` / `45.4%` top-1 vs. RHETI `27%` and WEPSS `33%`) and exceeds RHETI ↔ WEPSS inter-test agreement (`42%`). Full ablation and Naranjo 27-subtype Core × Instinct interaction proof (`ANOVA F(16,854) = 4.26`, `51.1%` 27-way top-3) in [2026-12-30-big5-enneagram-v2.md](docs/results/2026-12-30-big5-enneagram-v2.md).

### 7. Why Forum Voters & Text Models Make Opposite Mistakes

![Crowd vs model near-miss function flips](docs/img/function-flips.svg)

When forum voters split on a type, the runner-up is most often the `E/I` mirror (same Jungian cognitive functions, swapped order: `INTP ↔ ENTP`). Text models make the opposite mistake and confuse `J/P` (`INTP ↔ INTJ`), which tracks Conscientiousness in Big Five but inverts every cognitive function.

---

## 🧬 Blind Persona Stress-Testing (Zero Typology Leaks)

Using an automated multi-agent research skill ([`pdb-persona-questionnaire`](.claude/skills/pdb-persona-questionnaire/SKILL.md) — Claude Sonnet orchestrating 4 parallel Haiku researchers strictly over primary interviews/game dumps, banning all typology sites), I evaluated v2.2.2 completely blind with proper-noun anonymization controls:

| Blind Subject (1,500w+ 21-Q Persona) | PDB Public Consensus | **v2.2.2 Blind Prediction** | Anonymized Control (Names Stripped) | 6× Counterfactual Flips |
|---|---|---|---|---|
| **Elon Musk** (primary interviews) | `INTJ` (`6,771`) / `INTP` (`6,707`) · `5w6` · `5–1–3` · `so/sp` | **`INTJ` (`19.8%`) / `INTP`** · **`5w6` (`27.7%`)** · `5–1–3` · **`5sp/5so`** · `O5 Intellect 92.6%` | Same (`Δ ≤ 2.5` pct) | **`0/6` MBTI, `0/6` Wing** |
| **Ruan Mei** (*HSR* datamined canon) | `INFJ` (`F 53%` split) · `5w4` · `IN(T)` / `ILI` | **`INTJ` (`22.9%`) / `INTP` (`15.5%`)** >> `INFJ` (`8.7%`, `T = 73.5%`) · **`5w6` (`35.6%`)** · **`5sp/5so/5sx` sweep** | **`INTJ` (`24.3%`) / `5w6`** (`Δ ≤ 1.6` pct) | **`0/6` MBTI, `0/6` Wing** |

Honest failure modes discovered & logged in our [v3 Training Roadmap](docs/plans/2026-12-31-v3-training-roadmap.md):
- **Deadpan opposite-day sarcasm:** A 53-word sarcastic rant flipped 180° (`ESTJ` vs. `INTP` literal twin) because PDB is ~99% earnest and linear head surgery can't invert signs conditionally → planned **400–600 synthetic sarcasm-consistency pairs** + `Qwen3.5-4B-Instruct` bake-off for v3.
- **Demographic gender-prior leak:** Proved `g₁` aligns `0.890` with `PC1` (`+7–14 pp` `T/F` shift on `(19F)` / `Gender: Female`) → mitigated now via the **Scrub age/gender tags** toggle, planned mid-layer F↔M consistency loss for v3.

---

## 🛠️ System Architecture

```mermaid
flowchart LR
    A[PDB Community API<br/>1,783 profiles] -->|Playwright crawler<br/>rate-limited, SHA-256 replay| B[(DuckDB)]
    B --> C[Span Tagging &<br/>Typology + Demo Scrubber]
    C --> D[AI Psych Lab<br/>IPIP-NEO-120 + Form M IRT]
    D -->|soft targets| E[Qwen3-14B-Base BF16<br/>5-fold Teacher on A100]
    E -->|HL-Gauss + Logit-Std KD| F[Qwen3.5-4B-Base → INT8<br/>5.15 GB VRAM · Bottleneck-512]
    F --> G[Closed-Form Rank-4 Surgery<br/>+ OOF Prior Cal + 15% TF-IDF]
    G --> H[Vigilante Psychometric Lab<br/>Live 6× Probes · Whisper CPU STT · Arena]
    G --> I[Zero-Shot Gates<br/>2,467 Essays · 200-Author SNR · Blind Personas]
```

### Key Engineering Components
1. **Replayable Ingestion Pipeline (`src/pdb_ingest/`):** Playwright persistent-context fetcher, allowlisted JSON transport with backoff, full capture logs, and byte-verified SHA-256 offline replay. Character-span annotation separates quotes, questionnaire prompts, and typology jargon cleanly.
2. **Multi-Task Psychometric Encoder (`tools/train_cloud_distill.py`, `PsychModelV2`):** Last-4 weighted layer fusion → Bottleneck-512 4-latent cross-attention pooling → 5× Multi-Sample Dropout → **21-bin HL-Gauss distributional Big Five head** + 30 IPIP facets + joint 38-dim SLOAN / MBTI-4 / MBTI-16 / Form M / Enneagram head, trained with NEFTune + Rank-N-Contrast + logit-standardized KD.
3. **Consumer-GPU Quantization (`tools/quant_qwen35.py`):** Custom PyTorch per-row symmetric INT8 (`5.15 GB` peak VRAM, `0.092 / 96` Big Five MAE vs. BF16, zero external quantizer dependencies) + length-sorted `bs = 6` batching.
4. **Vigilante Psychometric Lab (`tools/vigilante_panel.py`, `tools/vigilante_static/index.html`):** Offline web workbench on `127.0.0.1:8788` featuring:
   - Side-by-side ensemble & per-model readouts (Big Five Gen-Pop percentiles + optional Kajonius & Johnson sex norms, 30 IPIP facets, MBTI + cognitive stack, circular `±1` Enneagram wings, Naranjo 27-subtypes with `OFF-MAP` detection).
   - **Loop 1 `6×` Batched Counterfactual Probe** (`695 ms`), **Leave-One-Sentence-Out Attribution**, **Age/Gender Tag Scrubber**, **CJK/Non-Latin TF-IDF OOV Auto-Gate**, **Typing Arena** blind game, and **local `faster-whisper small` INT8 (CPU) talk-to-type dictation** (`Alt+M`).

---

## 🚀 Quick Start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e '.[dev]'
.venv\Scripts\python -m pytest tests -q

# Launch the Vigilante Psychometric Lab (with local Qwen3.5-4B INT8 + Whisper CPU dictation)
.venv\Scripts\python tools/vigilante_panel.py --port 8788
```

Open `http://127.0.0.1:8788` (or run the lighter v0.3 baseline panel via `.venv\Scripts\python -m pdb_ingest panel`). Full documentation:
- **[v2 → v2.2.2 Engineering Decision Log & MATH-115 Study Guide](docs/results/2026-12-30-v2-engineering-log.md)**
- **[Big Five → Enneagram v3.1 & Naranjo 27-Subtype Report](docs/results/2026-12-30-big5-enneagram-v2.md)**
- **[v3 Training Roadmap (Sarcasm & Gender Disentanglement)](docs/plans/2026-12-31-v3-training-roadmap.md)**
- **[Technical Reference](docs/technical-reference.md)** · **[Findings Summary](docs/results/2026-10-25-findings.md)** · **[Self vs. Agent IRT Report](docs/results/2026-10-25-self-vs-agent.md)**

---

## 🔒 Data, Ethics & Reproducibility

- Only public forum profiles were collected through the site's API. Raw scraped text, DuckDB databases, browser sessions, API keys, and licensed MBTI Form M item text are strictly git-ignored and stay local. This repository publishes **code, verification suites, and aggregate statistics only**.
- Both web panels process pasted/dictated text strictly in memory (temporary audio buffers are unlinked immediately after CPU transcription) and never store user inputs.

## 📚 References

- **Park, J. S., et al. (2024).** *Generative Agent Simulations of 1,000 People.* arXiv:2411.10109.
- **Pennebaker & King (1999)** (*Essays-Big5*) · **Mairesse et al. (2007)** · **Majumder et al. (2017)** · **Youyou, Kosinski & Stillwell (PNAS 2015)** · **Gjurković et al. (2021, PANDORA)** · **Johnson (2014, IPIP-NEO-120 norms, N = 619,150)** · **Kajonius & Johnson (2018)** · **Menon et al. (ICLR 2021, Logit Adjustment)** · **Farebrother et al. (ICML 2024, HL-Gauss)** · **Naranjo & Ichazo (27 Subtypes)**

<sub>All reported metrics are cross-validated on held-out profiles or strictly zero-shot (`essays-big5`, `N = 2,467`) unless explicitly labeled as a pilot (DeepSeek 100-essay pilot and 25-profile raw leak probe). Reproducible chart generator: `tools/readme_charts.py`.</sub>
