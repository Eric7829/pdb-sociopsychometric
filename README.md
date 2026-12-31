<div align="center">

<p>
  <img src="docs/img/logos/pdb-icon.png" alt="Personality Database (PDB)" height="46" valign="middle" />
  &nbsp;&nbsp;&nbsp;<span style="font-size:28px;font-weight:700;vertical-align:middle;">×</span>&nbsp;&nbsp;&nbsp;
  <img src="docs/img/logos/qwen-color.svg" alt="Qwen" height="44" valign="middle" />
</p>

# What does your writing say about your personality? 🧠

**I scraped 1,783 scrubbed self-descriptions from Personality Database, ran a Stanford-style AI psych lab on them, and trained a local 4B model on `$17.90` of cloud compute that beats published supervised models zero-shot on 2,467 real human essays — running 100% offline on my 8 GB laptop.**

*No API calls at inference. No chatbot wrapper. Never trained on Essays, PANDORA, or Kaggle MBTI.*

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-Custom%20INT8-EE4C2C?logo=pytorch&logoColor=white)
![Qwen3.5-4B](https://img.shields.io/badge/Qwen3.5--4B-5.15%20GB%20VRAM-082DFF)
![DuckDB](https://img.shields.io/badge/DuckDB-Replayable%20DB-FFF000?logo=duckdb&logoColor=black)
![Whisper](https://img.shields.io/badge/Whisper-Local%20CPU%20Voice-10B981)
![Tests](https://img.shields.io/badge/tests-176%20passing-brightgreen)

<!-- 🎬 Video demo coming soon -->

</div>

---

## ⚡ Headlines

- 🏆 **4B local model beats my 14B teacher AND supervised SOTA — zero-shot:** On `essays-big5` (2,467 real human essays), my offline model hits **`59.34%` accuracy (`0.632` AUC)** without ever seeing an essay — beating Majumder et al. (2017, `58.8%` trained on Essays) and my own `Qwen3-14B` teacher (`58.98%`).
- 💀 **Couldn't afford the VRAM for a real BF16 `Qwen3.5-4B` (`8.41 GB` vs. my 8 GB laptop):** So I distilled `Qwen3-14B → Qwen3.5-4B` on **`$17.90`** of Runpod A100 compute and wrote custom PyTorch **INT8** quantization (**`5.15 GB` VRAM**, `< 0.1%` error vs. BF16, **2.5× tighter** than FP8).
- 🔪 **Closed-form weight surgery (`0 ms` added latency):** Projected 4 noisy directions out of the output head weights and jumped zero-shot Openness AUC **`0.604 → 0.672`** while cutting cross-trait bias **`-61%`**.
- 🔢 **Enneagram from Big Five alone beats paid tests:** Hits **`43.8%` top-1 / `74.4%` top-3** with zero Enneagram questions — beating **Riso-Hudson RHETI (`27%`)**, **Wagner WEPSS (`33%`)**, and how often those two paid tests agree (**`42%`**).
- 🎙️ **Full offline Psychometric Lab:** Paste or **talk-to-type** (local CPU Whisper) to get Big Five, 30 facets, MBTI, Enneagram wings, 27 Naranjo subtypes, sentence attribution, and a **`695 ms` 6× counterfactual stability probe**.

---

## 1. Zero-Shot Big Five on 2,467 Human Essays

![Zero-shot Big Five on 2,467 Essays](docs/img/essays-big5.svg)

The production model (`Qwen3.5-4B INT8`) trains only on scrubbed Personality Database profiles. It never sees a single essay during training. It still scores `59.34%` accuracy (`0.632` AUC) against real human questionnaires, and it beats both the `Qwen3-14B` teacher and supervised baselines.

**Real-world application:** Teams can infer stable personality traits directly on user devices with zero cloud API fees. No private text leaves the machine. This supports adaptive tutoring, personalized interfaces, and privacy-first behavioral analytics.

---

## 2. Closed-Form Weight Surgery

![Closed-form Rank-4 Weight Surgery](docs/img/loop2-head-surgery.svg)

Four high-variance directions dominated `82.8%` of the 512-dim bottleneck and pushed Agreeableness bias into Openness. I applied a closed-form orthogonal projection directly to the saved output weights. Zero-shot Openness AUC rose from `0.604` to `0.672`, Neuroticism rose from `0.603` to `0.618`, and inference time stayed identical (`0 ms` overhead).

**Real-world application:** Engineers can remove dataset skew inside linear output heads without expensive retraining. This pattern applies to any fine-tuned classifier that inherits bias from small or skewed community data.

---

## 3. Counterfactual Stress Testing

![Counterfactual Stress Test](docs/img/counterfactual-snr.svg)

Accuracy alone hides fragile models. I tested every candidate model on 200 authors across 11 variants (`2,200` evaluations): 6 wording rewrites that must not change traits, plus real behavioral edits that must change traits. `Qwen3.5-4B INT8` achieved an `11.5×` signal-to-nuisance ratio. The smaller `149M` GTE model flipped `53.5%` of MBTI types on simple rewrites, so I removed it from the production ensemble.

**Real-world application:** Pairing invariance tests with positive controls creates a fast CI gate for NLP systems. It blocks brittle models that break when users change tone, formatting, or phrasing.

---

## 4. Enneagram From Big Five Alone

![Enneagram From Big Five](docs/img/enneagram-vs-rheti.svg)

![Enneagram Big Five Fingerprints](docs/img/enneagram-big5.svg)

The production tabular ensemble reads only 30 Big Five facets and predicts all 9 Enneagram cores and 27 Naranjo subtypes. It scores `43.8%` top-1 (`74.4%` top-3) on 1,278 profiles, and `51.1%` top-3 across all 27 subtypes. It outperforms commercial Enneagram questionnaires (`RHETI 27%`, `WEPSS 33%`) without asking a single Enneagram question.

**Real-world application:** One open-source Big Five instrument can translate cleanly into multiple typology frameworks. Consumer apps and coaching platforms can replace redundant 140-item surveys with one unified trait profile.

---

## 5. MBTI Matching & Shortcut Detection

![Exact 16-Type MBTI Match](docs/img/mbti-accuracy.svg)

Leaving explicit self-labels (`"I'm an INFJ"`) in raw text inflates accuracy by `18` points (`30% → 48%`). Explicit gender tags (`19F`, `Gender: Female`) also shift Thinking/Feeling scores by `7` to `14` points. The production pipeline strips typology labels and demographic metadata before inference, and it adjusts class priors so Sensor types are not suppressed.

**Real-world application:** Language models copy explicit labels and demographic shortcuts instead of reading user behavior. Automated text scrubbing and prior calibration prevent demographic stereotyping in user-facing AI tools.

---

## 6. Blind Persona Verification

To verify that the production model reads behavior instead of memorized names, I generated clean 21-question personas from primary interviews and game text with all typology sites excluded. I then stripped all proper nouns as a control.

| Blind Subject | Public Crowd | Production Model (Blind) | Names Removed | 6× Rewrite Flips |
|---|---|---|---|---|
| **Elon Musk** | `INTJ` / `INTP` · `5w6` | `INTJ` / `INTP` · `5w6` · `Intellect 93%` | Same (`Δ ≤ 2.5` pct) | `0/6` |
| **Ruan Mei** (*Honkai: Star Rail*) | `INFJ` (`F 53%`) · `IN(T)` | `INTJ` (`22.9%`) / `INTP` (`15.5%`) · `5w6` | Same (`Δ ≤ 1.6` pct) | `0/6` |

**Real-world application:** Entity-anonymized evaluation separates real behavioral reasoning from celebrity memorization. Known limitation: deadpan opposite-day sarcasm still flips the base encoder; v3 adds synthetic sarcasm pairs to fix this.

---

## 7. Production Architecture

```mermaid
flowchart LR
    A[PDB API<br/>1,783 profiles] -->|Playwright + SHA-256 replay| B[(DuckDB)]
    B --> C[Label & Gender<br/>Scrubber]
    C --> D[AI Psych Lab<br/>IPIP-120 + Form M]
    D --> E[Qwen3-14B Teacher<br/>Runpod A100 · $17.90]
    E -->|Distill + Custom INT8| F[Qwen3.5-4B Prod<br/>5.15 GB VRAM]
    F --> G[Rank-4 Weight Surgery<br/>+ OOF Prior Calibration]
    G --> H[Vigilante Lab UI<br/>6× Probes · Whisper CPU · Arena]
```

This system adapts Stanford's generative-agent method ([Park et al., 2024](https://arxiv.org/abs/2411.10109)). The LLM agent acts only as the offline teacher. The quantized 4B model runs locally as the production engine.

---

## Run Locally

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e '.[dev]'
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python tools/vigilante_panel.py --port 8788
```

Open `http://127.0.0.1:8788`. Paste text or press **Talk (`Alt+M`)** to transcribe speech locally on CPU with Whisper.

**Technical documentation:** [Engineering Decision Log](docs/results/2026-12-30-v2-engineering-log.md) · [Big Five → Enneagram Report](docs/results/2026-12-30-big5-enneagram-v2.md) · [v3 Roadmap](docs/plans/2026-12-31-v3-training-roadmap.md) · [Technical Reference](docs/technical-reference.md)

---

<sub>**Data policy:** Only public forum profiles were collected. Raw text, databases, API keys, and licensed MBTI Form M items stay local and git-ignored. All metrics are cross-validated or strictly zero-shot (`essays-big5`, N = 2,467). Charts are generated by `tools/readme_charts.py`.</sub>
