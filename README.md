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

<!-- 🎬 Drop GitHub video demo link here once recorded -->

</div>

---

## ⚡ The Headline Numbers

- 🏆 **4B local model beats my own 14B teacher AND published SOTA — zero-shot:** On `essays-big5` (**2,467 real human essays + questionnaires**), my model never saw a single essay yet hits **`59.34%` accuracy (`0.6324` AUC)** — beating Majumder et al. (2017, `58.8%` *trained on Essays*) and my own `Qwen3-14B` teacher (`58.98%`).
- 💀 **Couldn't afford the VRAM for a real BF16 `Qwen3.5-4B` (`8.41 GB` vs. my 8 GB laptop):** So I distilled `Qwen3-14B → Qwen3.5-4B` on **`$17.90`** of Runpod A100 compute and wrote custom dependency-free PyTorch **INT8** quantization (**`5.15 GB` VRAM**, `< 0.1%` error vs. BF16, **2.5× tighter** than FP8).
- 🔪 **Closed-form linear algebra surgery (`0 ms` overhead):** Found 4 noisy bottleneck directions drowning out Openness, projected them down directly in the weight matrix, and jumped zero-shot Openness AUC **`0.604 → 0.672`** while cutting cross-trait interference **`-61%`**.
- 🔢 **Enneagram from Big Five alone beats paid tests:** Using zero Enneagram questions, my model hits **`43.8%` top-1 / `74.4%` top-3** (`45.4%` on subtype-eligible profiles) — beating **Riso-Hudson RHETI (`27%`)**, **Wagner WEPSS (`33%`)**, and even how often those two commercial tests agree with each other (**`42%`**).
- 🕵️ **Caught the shortcuts every "AI typed me" demo hides:** Leaving `"I'm an INFJ"` in text fakes a **+18 pt** jump (`30% → 48%`), and `(19F)` / `Gender: Female` tags shift `T/F` by **+7–14 pp**. Everything here runs on scrubbed text, audited with a **200-author counterfactual stress test** (`2,200` evals).
- 🎙️ **Full offline Psychometric Workbench:** Paste or **talk-to-type** (local CPU Whisper, `0 MB` GPU VRAM) and get Big Five, 30 facets, MBTI, Enneagram wings, 27 Naranjo subtypes, sentence attribution, a **`695 ms` 6× counterfactual stability probe**, and a blind typing minigame.

---

## 📊 Results (Charts > Walls of Text)

### 1. Zero-shot Big Five on 2,467 real human essays
![Zero-shot Big Five on 2,467 Essays](docs/img/essays-big5.svg)
<sub>Published models trained directly on Essays. Mine trained only on scrubbed PDB profiles and ran 100% zero-shot.</sub>

### 2. Linear algebra head surgery: unlocking Openness at zero runtime cost
![Closed-form Rank-4 Weight-Space Surgery](docs/img/loop2-head-surgery.svg)
<sub>4 loud directions hogged 82.8% of the bottleneck and drowned out Openness. Dampening them in the saved weights fixed it with 0 ms added latency.</sub>

### 3. Counterfactual stress test (2,200 evals): why I deleted my 149M encoder
![Loop 1 Counterfactual SNR Benchmark](docs/img/counterfactual-snr.svg)
<sub>6 phrasing rewrites that shouldn't change your personality vs. real trait edits that should. GTE flipped 53.5% of MBTI types → evicted to 0% weight.</sub>

### 4. From frozen embeddings (v0.3) to calibrated 4B INT8 (v2.2.2)
![Model Evolution v0.3 to v2.2.2](docs/img/v2-progression.svg)
<sub>Held-out 5-fold CV: 250w excerpt Big Five ρ jumped +0.227 (p < 0.0001), 4B Enneagram beat the 14B teacher, and Sensor recall nearly doubled.</sub>

### 5. Predicting Enneagram strictly from Big Five (vs. paid tests)
![Big Five to Enneagram vs RHETI and WEPSS](docs/img/enneagram-vs-rheti.svg)

![Enneagram Big Five fingerprint heatmap](docs/img/enneagram-big5.svg)

### 6. Exact 16-type MBTI & how voters vs. AI make opposite mistakes
![Exact 16-type MBTI accuracy](docs/img/mbti-accuracy.svg)

![Crowd vs model near-miss function flips](docs/img/function-flips.svg)

---

## 🧬 Blind Stress Tests (Names & Typology Stripped)

Built a multi-agent research pipeline (Claude Sonnet + 4 parallel Haikus reading only primary interviews/game scripts, zero typology sites) to test v2.2.2 completely blind:

| Blind Subject (1,500w+ interview/canon) | Public PDB Crowd | **My Local 4B Model (Blind)** | Names Stripped Control | 6× Rewrite Flips |
|---|---|---|---|---|
| **Elon Musk** | `INTJ` / `INTP` · `5w6` · `5–1–3` | **`INTJ` / `INTP`** · **`5w6`** · **`5–1–3`** · `Intellect 93%` | Same (`Δ ≤ 2.5` pct) | **`0/6`** |
| **Ruan Mei** (*Honkai: Star Rail*) | `INFJ` (`F 53%` coin-flip) · `IN(T)` | **`INTJ` (`22.9%`) / `INTP` (`15.5%`)** >> `INFJ` (`8.7%`) · **`5w6`** | **`INTJ` / `5w6`** (`Δ ≤ 1.6` pct) | **`0/6`** |

*(Honest blind spot caught in testing: deadpan opposite-day sarcasm still flips the 4B base encoder — logged in the [v3 roadmap](docs/plans/2026-12-31-v3-training-roadmap.md) with synthetic sarcasm-consistency training.)*

---

## 🛠️ How It Works

```mermaid
flowchart LR
    A[PDB API<br/>1,783 profiles] -->|Playwright + SHA-256 replay| B[(DuckDB)]
    B --> C[Typology & Gender<br/>Scrubber]
    C --> D[AI Psych Lab<br/>IPIP-120 + Form M]
    D --> E[Qwen3-14B Teacher<br/>Runpod A100 · $17.90]
    E -->|Distill + Custom INT8| F[Qwen3.5-4B Local<br/>5.15 GB VRAM]
    F --> G[Rank-4 Head Surgery<br/>+ OOF Prior Cal]
    G --> H[Vigilante Lab UI<br/>6× Probes · Whisper Voice · Arena]
```

Inspired by Stanford's [Generative Agent Simulations of 1,000 People](https://arxiv.org/abs/2411.10109) (Park et al., 2024) — except instead of paying for cloud LLM calls every time, the agent is just the teacher and the **offline 4B model is the product**.

---

## 🚀 Run It Locally

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e '.[dev]'
.venv\Scripts\python -m pytest tests -q
.venv\Scripts\python tools/vigilante_panel.py --port 8788
```

Open `http://127.0.0.1:8788` — paste text or hit **Talk (`Alt+M`)** to dictate locally.

**Deep dives for engineers:** [v2→v2.2.2 Engineering Log & Linear Algebra Study Guide](docs/results/2026-12-30-v2-engineering-log.md) · [Big Five → Enneagram & 27 Subtypes](docs/results/2026-12-30-big5-enneagram-v2.md) · [v3 Roadmap](docs/plans/2026-12-31-v3-training-roadmap.md) · [Technical Reference](docs/technical-reference.md)

---

<sub>**Privacy & Data:** Only public profiles were collected; raw text, databases, API keys, and licensed Form M items are git-ignored and stay local. All metrics are cross-validated or strictly zero-shot (`essays-big5`, N = 2,467) unless marked as a pilot. Charts generated by `tools/readme_charts.py`.</sub>
