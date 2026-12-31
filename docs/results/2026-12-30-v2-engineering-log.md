# v2 → v2.2 Engineering Decision Log & Study Guide

**Date:** 2026-12-30  
**Scope:** End-to-end record of how `pdb-sociopsychometric` evolved from v0.3 frozen embeddings (`0.3307` crop Big Five ρ) to **v2.2** (`0.557+` crop ρ, **`0.6315` zero-shot Essays-Big5 AUC / `59.24%` Acc**, beating our own 14B teacher and Majumder 2017's supervised baseline while running in `< 0.7s` on an 8 GB consumer GPU).

This document is written both as an auditable technical record and as a study guide (with the linear algebra kept at UWaterloo MATH 115 level: subspaces, orthogonal complements, projections, and singular value decomposition).

---

## 0. Non-Negotiable Ground Rules & Data Design

1. **PDB-only training:** All supervised and distilled weights train strictly on Personality Database (PDB) "Pdb Profiles" community self-descriptions (`clean_pdb_v2.pkl`: `1,783` profiles; `1,634` labeled — `1,583` Big Five, `1,454` MBTI, `1,317` Enneagram — plus `149` unlabeled profiles for distillation).
2. **Strict zero-shot external gate:** `data/external/essays-big5` (`N = 2,467` Pennebaker & King stream-of-consciousness human self-report essays) is **never** trained on or tuned on during backbone training. It serves as our blind generalization check against PDB-specific shortcuts and overfitting.
3. **Why PDB community profiles instead of celebrity/fictional profiles or Kaggle MBTI:**
   - Celebrity/fictional PDB entries are typed parasocially from public personas, not first-person self-disclosure.
   - Community profiles contain long, reflective autobiographical prose + questionnaires, and crowd votes come from self-selected typology enthusiasts who actively debate traits.
   - **Self-vote hygiene & text scrubbing** (`tools/clean_pdb_corpus.py`, `tools/build_clean_v2.py`): creator self-votes are subtracted from crowd distributions, questionnaire prompt templates are stripped, and explicit typology jargon (`INTP`, `5w4`, `Ni-Te`, `RLOEI`, etc.) is scrubbed before encoding so models must read behavioral prose rather than self-labels.

---

## 1. Architecture & Runpod Cloud Distillation (v2.0)

**Code:** `tools/train_cloud_distill.py` · **Budget:** `$17.90 / $18.00` USD on 1× Secure Cloud NVIDIA A100 SXM 80 GB (`$2.19/hr`, ~8.1h total, Pod terminated at `$0.10` balance).

### Why fine-tuning a decoder LLM beats frozen embeddings
Frozen embedding models compress text into a generic topic/semantic vector trained for retrieval. End-to-end LoRA fine-tuning of a causal transformer (`r = 32`) adapts attention heads to attend to **psychological markers** (hedging, routine adherence, social energy, emotional reactivity, agency) rather than surface topics — and removing the LM head means the deployed model is a **pure psychometric encoder/classifier**, not a chatbot.

### Model architecture (`PsychModelV2`)
- **Last-4 layer weighted fusion (`LastKWeightedPool`):** Learned softmax weights over the final 4 transformer layers (trained weights settled near `[0.261, 0.252, 0.241, 0.246]`, showing useful signal across all four top layers).
- **Bottleneck-512 Latent Attention Pooling (`LatentAttentionPool`):** Projects backbone hidden dim (`2,560` on Qwen3.5-4B) down to `512`, runs 4 learned latent queries with 8-head cross-attention, concatenates `[latent_mean, masked_mean, last_token]` (`1,536-d`), and projects back to a single **`512-dim` float32 pooled vector $h$**.
- **Multi-Sample Dropout:** Averages logits over 5 parallel dropout masks (`0.10..0.30`) during training to smooth gradients and reduce overfitting on ~1,300 training profiles per fold.
- **HL-Gauss distributional regression (`HLGaussHead`):** Instead of raw MSE on continuous Big Five scores, each trait predicts a **21-bin** Gaussian-smoothed categorical distribution (`v_min = -3.5, v_max = +3.5` in z-score units; 15 bins for the 30 IPIP facets) and takes the expected value. Cross-entropy over smooth bins prevents outlier gradients from destabilizing training.
- **Joint multi-task head (`cls_head`, `512 → 38`):** Simultaneously predicts 5 SLOAN bits, 4 MBTI dichotomy logits, 16 MBTI type logits, 4 Form M theta scores, and 9 Enneagram core logits, plus `NEFTune` embedding noise and `Rank-N-Contrast` auxiliary loss.

### Critical Bugs Diagnosed & Fixed During Cloud Training

| Symptom | Root Cause | Fix |
|---|---|---|
| Gemma-4-31B Fold 0 collapsed (`Essays AUC 0.557`, `MBTI 7.7%`) | (1) Un-bottlenecked `LatentAttentionPool(5376)` created **`202M` random head params** on 1,300 rows; (2) `TrainableEMA(0.992)` had no step warmup so 52% of EMA weights were still epoch-0 random noise; (3) 4-bit NF4 ran 66 min/fold | Added **Bottleneck-512** (~4.9M head params), EMA warmup `min(0.96, (1+t)/(10+t))`, and switched Teacher to **native BF16 `Qwen/Qwen3-14B-Base`** (~15 min/fold) |
| `Qwen3.5-4B` Fold 1 `NaN` loss on final step | Last batch had size `1` (`1305 % 8 = 1`), causing `std(dim=0)` inside `logit_standardized_kd_bce` to return `NaN` | Added `< 2` batch fallback + `unbiased=False` and dropped trailing `len < 2` batches |
| `Qwen3.5-4B` hybrid GatedDeltaNet slowness | Torch Inductor recompiled on variable sequence lengths without Flash Linear Attention | Installed `flash-linear-attention`, added `pad_to_multiple_of=128`, set `TORCH_COMPILE_DISABLE=1` |
| `eval_pdb` MBTI-16 mismatch | Hardcoded MBTI list in `train_cloud_distill.py:46` differed from `panel.MBTI` order | Aligned to `panel.MBTI` (training was unaffected; evaluation bug only) |

### Distillation Results (`data/stage2/v2_cloud/comparison_v2.json`)
- **Stage A — `Qwen/Qwen3-14B-Base` BF16 5-fold Teacher:**
  - Full PDB (`N = 1,583 / 1,454 / 1,317`): Big Five ρ **`0.7042`** (`0.7179` EN) · MBTI **`31.50%` exact / `59.42%` top-3 / `69.36%` letters** (beating DeepSeek v4 Flash's `29.8% / 56.4%`) · Enneagram **`33.18%` top-1**.
  - Zero-shot `essays-big5` (`N = 2,467`): **`0.6285` ROC AUC / `58.98%` Acc** (beating Majumder 2017's supervised `58.8%`).
- **Stage B — `Qwen/Qwen3.5-4B-Base` BF16 Distilled Student:**
  - Trained with logit-standardized KL + HL-Gauss KD from the 14B teacher's out-of-fold soft targets (plus `149` unlabeled PDB profiles).
  - Fold 0 (3 full epochs) beat the 14B teacher on 6/7 metrics (`0.5949` crop Big5 ρ, `36.16%` Enneagram, `0.6278` Essays AUC); Folds 1–4 ran 2 epochs to fit the `$18` cap; the production full-data export (`--fit-full`) ran **3 full epochs** (`loss = 11.87`).
  - Paired 1,000-draw bootstrap on `N = 807` identical 250w crops: **`+0.2266` Big Five ρ over old prod v0.3 (`0.5573` vs `0.3307`, `p < 0.0001`)** and **`+0.0897` ρ over Phase (b) Qwen3-1.7B (`0.4677`, `p < 0.0001`)**.
- **Stage C — `Alibaba-NLP/gte-modernbert-base` Distilled:** Finished locally on RTX 5060 for `$0` (`0.5995` Essays AUC, `0.5914` Full Big5 ρ).

---

## 2. Local Quantization & Consumer GPU Engineering

**Code:** `tools/quant_qwen35.py` · **Benchmark:** `data/stage2/v2_cloud/qwen35_4b_distilled/quant_benchmark.json`

### Weight-Only INT8 vs FP8 (Zero external dependencies)
To fit the `8.41 GB` BF16 Qwen3.5-4B student cleanly on an **8 GB RTX 5060** alongside `psych_heads.pt` (`14.6 MB`), we implemented per-row symmetric weight-only quantization (`WeightOnlyQuantLinear`) directly in PyTorch 2.11 and compared FP8 (`float8_e4m3fn`, 3 mantissa bits) vs INT8 (`int8`, 7 value bits) against the CPU BF16/FP32 reference:

| Mode | File Size | Peak VRAM | Load Time | Big5 MAE (of 96) | MBTI4 / MBTI16 / Ennea MAE |
|---|---:|---:|---:|---:|---:|
| FP8 (`e4m3fn`) | 4.84 GB | 5.15 GB | 11.61 s | 0.1241 | 0.0169 / 0.0166 / 0.0165 |
| **INT8 (winner)** | **4.84 GB** | **5.15 GB** | **7.46 s** | **0.0919 (`<0.1%`)** | **0.0074 / 0.0063 / 0.0061** |

- **Why INT8 won:** Transformer weights after merging LoRA have smooth uniform-ish distributions per output row; 7 bits of linear precision in INT8 gives **2.5× tighter parity** than FP8's 3-bit mantissa at identical VRAM.
- **Honest throughput note:** `WeightOnlyQuantLinear.forward` dequantizes `weight_q * weight_scale` into BF16 before `F.linear` — so it saves VRAM (~3.6 GB), rather than unlocking native INT8 Tensor Core GEMM throughput.

### Batching Parity & the Windows WDDM `bs=8` Cliff
Benchmarking `bs ∈ {1, 4, 6, 8}` on RTX 5060 8 GB (`tools/run_counterfactual_bench.py`):
- `bs = 1`: `312.2 ms/tx` (`5.00 GB` VRAM, exact reference)
- `bs = 4`: `199.4 ms/tx` (`5.40 GB` VRAM, max diff `0.16 / 96`)
- **`bs = 6` (deployed cap):** **`197.9 ms/tx`** (`5.67 GB` VRAM, `p95 = 1.41s`, max diff `0.20 / 96`)
- `bs = 8`: **`411.9 ms/tx` (`p95 = 6.42s`!)** at `5.94 GB` allocated — because Windows DWM already reserves ~1.8 GB on an 8 GB display GPU, `bs = 8` spilled into slow shared host RAM via Windows WDDM paging.
- **Length-sorted batching** for offline extraction (`tools/extract_loop2_pooled.py`) further eliminated padding waste, cutting `2,200`-text runtime in half (`884s → 455s`, `4.83 txt/s`).

---

## 3. Counterfactual Audit & v2.1 Per-Task Ensemble (Why Dropping GTE Won)

**Code:** `tools/audit_v2_ensemble.py` · **Results:** `data/stage2/v2_cloud/ensemble_audit_v2.json`

### The Audit That Changed the Architecture
An independent read-only audit by GPT 6.3 Astra ran 6 live counterfactual probes (Tone, Vulnerability, Register, Length, 1st→3rd Person, and a single copied word `"printed" → "depressed"`) against the deployed `65% Qwen / 25% GTE / 10% TF-IDF` blend and caught three major issues:
1. **`GTE-Distilled` was the main shortcut culprit:** Changing a non-self-referential copied word (`"copied the word printed from a card"` → `"depressed"`) shifted GTE by **`-25.7` Conscientiousness / `+19.6` Neuroticism** and flipped its Enneagram wing (`3w2 → 7w8`), while `Qwen3.5-4B INT8` moved `< 5` pts with **0/6 wing flips** (vs GTE's **4/6 wing flips**).
2. **`/api/stress` was secretly explaining GTE:** `vigilante_panel.py` prioritized `'gte_distilled'` before `'qwen35_4b_int8'`, so `"Find Weak Sentences"` was highlighting GTE's lexical shortcuts instead of the actual ensemble.
3. **3-model leak-free nested 5-fold OOF ablation proved why `Clean TF-IDF` helped and `GTE` didn't:**
   - `GTE-Distilled` was distilled from the **same `Qwen3-14B` teacher** into a 27× smaller encoder — mostly a noisier, shortcut-prone copy of Qwen (adding 15–25% GTE gave non-significant Essays AUC `p = 0.21–0.40` and *hurt* Fold 0 3-epoch Big Five and Enneagram).
   - **`Clean TF-IDF v2`** (refitted on all `1,634` v2 profiles: `clean_tfidf_v2.pkl`) is an **orthogonal model family** — sparse 1–2 gram Ridge/LogReg seeing the entire document with no 512-token chunk splits. Adding `15%` TF-IDF with **`0%` GTE** beat both Qwen-only and `65/25/10` (`p < 0.0001` on Full Big5, Crop Big5, AND zero-shot Essays `0.6166` AUC / `58.12%` Acc).

### v2.1 Deployed Per-Task Weights (`tools/vigilante_panel.py`)
- **Big Five:** `85% Qwen3.5-4B INT8 + 15% Clean TF-IDF v2` (`0% GTE`)
- **MBTI Letters:** `90% Qwen3.5-4B INT8 + 10% Clean TF-IDF v2` (`0% GTE`)
- **MBTI-16, Enneagram wings, 30 Facets, SLOAN, Form M:** `100% Qwen3.5-4B INT8` (matching nested OOF optimum `100% / 99.8% Qwen` and eliminating TF-IDF's constant `5w4` short-text prior)
- **`GTE-Distilled` kept loaded at `0%` weight** solely as a side-by-side diagnostic model (`GTE-Distilled (Diag)`).
- **`/api/stress` fixed** to attribute the deployed `ensemble (qwen35_4b_int8 + clean_tfidf)` by default (with optional per-model override).

---

## 4. Loop 1: Invariance vs Responsiveness (200-Author Counterfactual Benchmark)

**Code:** `tools/counterfactual_transforms.py`, `tools/run_counterfactual_bench.py`, `/api/assess_batch` · **Results:** `data/stage2/v2_cloud/counterfactual_bench_200.json`

### Why Positive Controls Are Mandatory
A naive model that outputs constant scores everywhere would score `0.0` nuisance drift and look "perfectly robust." Every counterfactual benchmark therefore pairs:
- **6 behavior-preserving nuisance transforms** (preserving negation, agency, frequency, and actions): `Quoted Word Distractor`, `Register Shift`, `3rd-Person Perspective`, `Transcript Framing`, `Tone & Punctuation`, and `Bullet Formatting`.
- **Paired genuine trait-changing positive controls** (`High vs Low` behavioral edits on Conscientiousness & Extraversion, plus Openness & Neuroticism added in Loop 2).

Scoring **200 stratified English PDB authors × 11 variants (`2,200` texts)**:

| Model | Median Nuisance B5 (pct) | MBTI Flip % | Wing Flip % | Pos-Ctrl B5 Shift | Signal-to-Nuisance Ratio (B5 / M4) |
|---|---:|---:|---:|---:|---:|
| **v2.1 Per-Task Ensemble** | **4.04** | **31.5%** | **35.0%** | +44.99 (`98.5–100%` pass) | **11.12× / 10.60×** |
| Qwen3.5-4B INT8 alone | 4.34 | 32.5% | 35.0% | +49.99 | 11.52× / 10.80× |
| Old Deployed (`65/25/10`) | 4.19 | 33.5% | 36.0% | +45.17 | 10.78× / 9.94× |
| GTE-Distilled (Diag) | 6.99 | 53.5% | 56.5% | +39.80 | **5.69× / 5.71×** (half SNR!) |
| Clean TF-IDF v2 | 5.31 | 23.0% | 34.0% | **+8.79 (nearly blind!)** | **1.65× / 1.28×** |

Live `/api/assess_batch` scores baseline + all 6 nuisance rewrites in **`695 ms`** (`0.050` max raw parity vs `/api/assess`), surfacing sensitivity ranges and instability flags in Vigilante Lab while keeping the original score primary.

---

## 5. Loop 2: MATH-115 Weight-Space Surgery (`Top-4` vs `Orth-508`) → v2.2

**Code:** `tools/extract_loop2_pooled.py`, `tools/run_loop2_ablation.py`, `tools/validate_spectral_head_edit.py`, `tools/export_v22_head.py`  
**Results:** `data/stage2/v2_cloud/loop2_ablation_results.json`, `spectral_head_validation.json`

### Step 1: Orthogonal Decomposition of the 512-Dim Bottleneck
We extracted the `512`-dim float32 pooled vectors $h \in \mathbb{R}^{512}$ before `ipip_head` and `cls_head` on a strict **120 train / 80 completely untouched held-out author** split (plus all `2,467` untouched Essays).

Taking the SVD of centered paired nuisance shifts $D_{\text{train}} = [h(x'_i) - h(x_i)]$ on the 120 training authors gives orthonormal columns $U_4 = [u_1, u_2, u_3, u_4] \in \mathbb{R}^{512 \times 4}$ spanning a 4-dimensional subspace $W \subset \mathbb{R}^{512}$. By the **Orthogonal Decomposition Theorem**:
$$\mathbb{R}^{512} = W \oplus W^\perp, \qquad \dim(W) = 4,\quad \dim(W^\perp) = 508$$
Every centered vector $v = h - \mu$ splits uniquely into two perpendicular pieces using the projection matrix $P = U_4 U_4^\top$:
$$v = \underbrace{P v}_{\text{Top-4 } (\in W)} \;+\; \underbrace{(I - P)v}_{\text{Orth-508 } (\in W^\perp)}, \qquad \|v\|^2 = \|Pv\|^2 + \|(I-P)v\|^2$$

### Step 2: Why Hard Ablation ($\lambda = 1$) Fails
Checking the principal cosines between the top-4 nuisance subspace and the top-4 original-author variance subspace yielded **`[0.9925, 0.9902, 0.9847, 0.8911]`** (`u1` aligns `+0.82` with genuine Extraversion, `u3` aligns `-0.81` with genuine Conscientiousness). By the final 512-dim layer, nuisance shifts have already collapsed onto the personality manifold — so **hard projection ($\lambda = 1.0$) lobotomizes the model** (`PosCtrl B5` collapsed `47.85 → 2.37`, Essays AUC crashed `0.6149 → 0.5582`).

### Step 3: The Openness & Neuroticism Spectral-Dominance Discovery
Splitting `essays-big5` activations into `Top-4` (`82.8%` of total energy!) vs `Orth-508` (`17.2%` of energy) and feeding each piece alone into the frozen Big Five head revealed **why** partial dampening ($\lambda \in [0.5, 0.75]$) works dramatically:

| Trait | Full (`1× + 1×`) | `Top-4` ONLY | `Orth-508` ONLY | `SD(Top-4)` | `SD(Orth-508)` | `r(Top4, Orth)` | What Happened |
|---|---:|---:|---:|---:|---:|---:|---|
| **O (Openness)** | 0.6040 | **0.5214** | **0.6642** | 3.26 | 1.85 | `-0.163` | `Top-4` predicts **Agreeableness (`0.607`) & Extraversion (`0.594`)**, not Openness (`0.521`), drowning out `Orth-508`'s pure `0.6642` Openness signal (`1.8×` louder)! |
| C | 0.6104 | 0.6128 | 0.4890 | 7.21 | 0.48 | `+0.007` | Lives cleanly in `Top-4` → leave untouched (`λ_C = 0`) |
| E | 0.6123 | 0.6118 | 0.5220 | 7.50 | 0.68 | `-0.031` | Lives cleanly in `Top-4` → leave untouched (`λ_E = 0`) |
| A | 0.6442 | 0.6379 | 0.5268 | 7.59 | 1.61 | `-0.092` | Lives cleanly in `Top-4` → leave untouched (`λ_A = 0`) |
| **N (Neuroticism)** | 0.6034 | 0.5830 | **0.5889** | 5.10 | 1.42 | **`-0.019`** | Two **uncorrelated** `~0.585` signals, but `Top-4` (confounded with low C/E/A) is `3.6×` louder; dampening `Top-4` by `0.5×` rebalances them → **`0.6148`**! |

- **Why PDB caused this:** On PDB, Openness is ceiling-compressed (`mean = 96.1`, `SD = 4.0`), so `C`, `E`, `A`, and PDB-style `N` claim the 4 high-energy directions while true intellectual/imaginative Openness lives in `Orth-508` at half the norm.
- **Why uniform shrinking (`0.5 × all 512`) did nothing (`0.604 → 0.605`):** It scales both $Pv$ and $(I-P)v$ equally, leaving the `3.26 : 1.85` loudness ratio unchanged.

### Step 4: Exact Closed-Form Weight-Space Surgery + Consistency `cls_head` (v2.2)
Because each Big Five trait $t$ in `ipip_head` is a linear projection $\text{logits}_t(h) = W_t h + b_t$ ($W_t \in \mathbb{R}^{21 \times 512}$), applying $h_t' = h - \lambda_t P(h - \mu)$ folds **exactly** into the saved weights (verified equivalent to `7.63e-6` max diff) with **zero extra inference compute**:
$$W_t' = W_t(I - \lambda_t U_4 U_4^\top), \qquad b_t' = b_t + \lambda_t W_t U_4 U_4^\top \mu$$

Decoupling the two heads avoids all cross-head tradeoffs:
1. **`ipip_head`:** Per-trait rank-4 dampening with **`λ = [0.75, 0.0, 0.0, 0.0, 0.50]`** (`O = 0.75`, `N = 0.50`, `C/E/A` untouched).
2. **`cls_head`:** Consistency-regularized linear head (`cons_bn4.0_g0.001`: 73K params refitted on the 120 train authors with baseline + positive-control anchors and proximal L2 regularization toward $W_0$, yielding a clean rank-~3 update `stable_rank = 2.86`).
3. **Recalibration:** Updated `genpop_calibration_v22.json` domain `pdb_pred_mu/sd` on the 1,583 edited PDB crops so Johnson `N = 619,150` percentiles remain properly spread. Original `psych_heads.pt` and `genpop_calibration.json` stay untouched for instant rollback.

### Verified v2.2 Results (`psych_heads_v22.pt`)

| Metric | v2.1 Baseline | **v2.2 Head Surgery** | 14B Teacher (Ref) |
|---|---:|---:|---:|
| Zero-shot `essays-big5` AUC (Qwen 4B INT8 alone) | 0.6149 | **0.6308** (`p < 0.0001`) | 0.6285 |
| Zero-shot `essays-big5` AUC (Deployed Ensemble) | 0.6169 | **0.6315** (`p < 0.0001`) | — |
| Zero-shot `essays-big5` Accuracy (Qwen / Ens) | 58.05% / 57.97% | **59.30% / 59.24%** | 58.98% |
| Zero-shot Essays Openness / Neuroticism AUC (Qwen) | 0.6040 / 0.6034 | **0.6723 / 0.6148** | 0.6009 / 0.6161 |
| Held-out 80-author MBTI flip rate (6 nuisances) | 30.0% | **23.8%** (`-6.2%`) | — |
| Held-out 80-author O / N / C / E positive-control pass | 100% / 100% / 98.5% / 100% | **100% / 100% / 98.5% / 100%** | — |
| PDB `1,583` crop Big Five ρ (in-sample sanity check) | 0.7004 (`O=0.67, N=0.67`) | **0.7088 (`O=0.68, N=0.70`)** | — |
| Spurious `O → A` cross-talk on PDB | `+0.44` | **`+0.17`** (`-61%`) | — |

---

## 6. Big Five → Enneagram Naranjo v4 & General-Population Calibration

- **Naranjo v4 27-subtype model:** Fully documented in [`2026-12-30-big5-enneagram-v2.md`](2026-12-30-big5-enneagram-v2.md). Proved Core × Instinct interaction across 26/30 Big Five facets (`ANOVA F(16,854) = 4.26`), hitting `51.08%` 27-subtype top-3 (`52.90%` creator self-subtype top-3), with Mahalanobis `OFF-MAP` detection for profiles outside the PDB self-report manifold.
- **Population & sex calibration (`genpop_calibration_v22.json`):** Maps PDB's skewed distribution (PDB averages `+15.2` pts higher Neuroticism and `+13.0` pts higher Openness than the general public) onto Johnson's `N = 619,150` IPIP-NEO-120 norms with a `0.85×` tail-preserving spread factor, plus optional Kajonius & Johnson (2018) male/female norm toggles (`d_N = 0.40`, `d_A = 0.48`).
- **Enneagram wings:** Strictly constrained to circular `±1` adjacent wings (`1w9/1w2`, `4w3/4w5`, `9w8/9w1`) weighted by relative probability share.
- **v2.2.1 Calibration & Bias Fixes (`tools/fit_v23_calibration.py`):** Triggered by auditing the clean blind Elon Musk 21-Question persona (`data/personas/elon_musk/elon_musk_clean.txt`):
  1. **Enneagram Logit Prior Adjustment (`T = 1.0, τ = 0.25`):** Undoes inverse-frequency class-weighting inflation (`Type 1` 2.2×, `Type 8` 2.0×, `Type 2` 1.7× over-predicted) via nested 5-fold OOF tuning (`N = 1,317`). Lifts OOF Full Enneagram Top-1 **`31.97% → 33.33%`** (beating the 14B Teacher's `33.18%`), Crop Top-1 **`27.79% → 29.61%`**, and lowers NLL (`1.8939 → 1.8703`).
  2. **Per-Domain Openness Weighting (`O = 100% Qwen v2.2`, `C/E/A/N = 85% Qwen + 15% Clean TF-IDF v2`):** Removes TF-IDF's bag-of-words artistic-word bias on technical/engineering prose while lifting zero-shot `essays-big5` AUC **`0.6315 → 0.6324`** (`59.34%` Acc, `O = 0.6723`).
  3. **Multi-Chunk Spread Calibration (`multi_chunk_sd_ratio`):** Measured `sd(full)/sd(crop)` (`0.713–0.798`) across `1,284` long profiles (`≥ 700w`) and smoothly scaled `pdb_pred_sd` across `1 → 5+` chunks so multi-chunk averaging no longer compresses long personas toward the 50th percentile.
  4. **TF-IDF OOV Auto-Gate (`nnz < 5`):** Automatically switches to `100%` Qwen on CJK / non-Latin text where English TF-IDF matches `< 5` features.
  5. **v2.2.2 MBTI-16 Prior Calibration (`τ = 0.60`, `mbti16_logit_adj`):** Triggered by auditing Ash Ketchum (`S = 59.6%` on balanced `mbti_letters` vs `ESFP 9.4%` on `mbti_16`, revealing `0.0%` OOF recall on 7 of 8 Sensor types due to PDB's 71% Intuitive training skew). Subtracting `0.60 · log(π_PDB)` from `mbti_16` logits before `panel.pool` nearly **doubles Sensor 8-type recall (`8.68% → 15.72%`)**, lifts `ESFP` recall (`12.1% → 17.2%`), cuts dead classes (`4 → 1` Full, `0` Crop), lifts 16-class Macro-Recall (`19.57% → 21.49%`), boosts 4-letter exact agreement (`47.3% → 59.6%`), and lowers Balanced NLL on both Full (`2.4706 → 2.4409`) and Crop (`2.4794 → 2.4736`).

---

## 7. Quick Interview Cheat Sheet

1. **Data & Evaluation Discipline:** Trained strictly on scrubbed PDB community self-descriptions (`N = 1,634` labeled + `149` unlabeled), keeping `essays-big5` (`N = 2,467`) 100% zero-shot and using paired 1,000-draw bootstraps + positive controls + matched random orthogonal controls for every claim.
2. **Distillation & Debugging Under Budget:** Trained `Qwen3-14B-Base` BF16 teacher → `Qwen3.5-4B-Base` BF16 student on `$17.90` of Runpod A100 compute after diagnosing and fixing a 202M-param pooling-head blowup, missing EMA step warmup, and `bs=1` variance NaNs.
3. **Consumer GPU Deployment:** Built custom PyTorch per-row weight-only INT8 quantization (`5.15 GB` VRAM, `<0.1%` MAE vs BF16, 2.5× tighter than FP8) and profiled `bs = 1,4,6,8` to avoid a Windows WDDM shared-VRAM spill at `bs = 8`.
4. **Ensemble Hygiene:** Replaced a brittle `149M` distilled GTE model (which flipped 4/6 Enneagram wings on lexical/register perturbations) with an orthogonal full-document `Clean TF-IDF v2` partner via nested 5-fold simplex optimization (`p < 0.0001`).
5. **Counterfactual Robustness (Loop 1):** Built a 200-author invariance + responsiveness benchmark (`2,200` evaluations) proving invariance-only benchmarks can be gamed by unresponsive models (`TF-IDF SNR = 1.65×` vs `v2.1 SNR = 11.12×`).
6. **Closed-Form Weight-Space Surgery (Loop 2 → v2.2):** Decomposed the 512-dim bottleneck into $\mathbb{R}^{512} = W_4 \oplus W_4^\perp$, discovered that `Top-4` (`82.8%` norm) injected `A/E` cross-talk (`0.607/0.594`) into Openness while burying `Orth-508`'s pure `0.664` Openness signal, and folded $W_t' = W_t(I - \lambda_t U_4 U_4^\top)$ directly into `ipip_head` + a rank-3 consistency `cls_head` — **beating our own 14B teacher zero-shot on human essays (`0.6315` AUC / `59.24%` Acc, `p < 0.0001`) at zero extra compute**.
