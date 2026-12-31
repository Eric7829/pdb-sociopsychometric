# PsychModel v3 Training & Architecture Roadmap

*Compiled 2026-12-31 from live stress-testing, counterfactual probing, and mechanistic audits of v2.0 → v2.2.2 (`0.6324` zero-shot `essays-big5` AUC, `33.33%` OOF Enneagram Top-1, `21.49%` OOF MBTI-16 Macro-Recall).*

> **Hard Rule (Unchanged):** Train strictly on scrubbed PDB community profiles + synthetic PDB-derived consistency rewrites. Never train on `essays-big5`, `pandora`, or `kaggle-mbti` (`essays-big5` `N = 2,467` stays 100% zero-shot forever).

---

## 1. Backbone & Distillation Setup

- **Test `Qwen3.5-4B-Instruct` vs. `Qwen3.5-4B-Base`:** `Base` excelled on earnest diary prose (`0.6324` zero-shot Essays AUC), but failed completely on deadpan sarcasm (taking opposite-day praise literally). `Instruct` checkpoints retain stronger pretrained irony, pragmatics, and multilingual circuits in middle/upper layers — run a controlled head-to-head on fold 0 before full 5-fold distillation.
- **Scale PDB Corpus First (Target `2,500–3,000+` profiles):** Prioritize **Sensor & Extraverted** coverage (`ESTJ`, `ESTP`, `ESFP`, `ISTJ`, `ISTP`, `ISFJ`, `ISFP`) so v3 isn't fighting a 71% Intuitive training skew from day one.
- **Keep INT8 Weight-Only Deployment Budget (`~5.15 GB` VRAM):** Consumer 8 GB laptop GPU compatibility (`bs = 6` safe on Windows WDDM) remains a first-class constraint.

---

## 2. Training-Time Fixes for Failure Modes Linear Head Surgery Cannot Solve

### A. Sarcasm, Irony & Deadpan Humor (Nonlinear Sign-Inversion)
- **What broke in v2.2.2:** A 53-word deadpan sarcastic paragraph (*"Oh yeah, I'm totally a beacon of calm emotional stability... six half-empty coffee mugs and three overdue deadlines"*) flipped **180°** vs. its literal twin: `ESTJ 1w2` (`C 97.3%, E 71.4%, N 6.2%`) vs. `INTP 5w6` (`C 25.8%, E 28.9%, N 70.1%`). Linear head surgery $W(I - P)$ cannot conditionally multiply a phrase by `-1`.
- **v3 Fix:** Generate **400–600 synthetic sarcasm / dry-irony rewrites** of real PDB profiles (same ground-truth Big Five & MBTI targets, rewritten in opposite-day sarcasm or self-deprecating humor) and train with a **sarcasm-invariance consistency loss** so Qwen's 36 attention layers learn pragmatic inversion natively in one forward pass.

### B. Gender-Invariance & Mid-Layer Disentanglement
- **What broke in v2.2.2:** `tools/probe_gender_subspace.py` proved the top gender-swap direction $g_1$ (`64.0%` variance, `stable_rank = 1.56`) sits **95.7% inside Loop 2's `Top-4`** (`cos(g₁, PC1) = 0.890`, `r = +0.606` with `T-F`, `r = -0.586` with `A`). Swapping `(19F) → (19M)` or `Gender: Female → Male` shifted `P(T)` by `+7–14 pp` and flipped `INTP ↔ INFP` / `INTJ ↔ INFJ`. Because the backbone *already merged* gender into `PC1` before the 512-dim bottleneck, full post-hoc erasure (`λ = 1.0`) collapsed `T-F` AUC (`0.817 → 0.584`).
- **v3 Fix:**
  1. Scrub explicit demographic metadata (`(19F)`, `Gender: Female`, `she/her`) from training profiles.
  2. Add **paired F↔M counterfactual consistency loss** (`daughter/son`, `girlfriend/boyfriend`, `woman/man`, `she/he`) on `mbti_letters` and `mbti_16` during fine-tuning so middle layers keep gender **orthogonal** to `T-F` *before* reaching the 512-dim bottleneck.
  3. Keep Kajonius & Johnson (2018) male/female Big Five norms strictly as an explicit post-hoc UI toggle — never let text gender cues shortcut personality inference.

### C. Register, Workplace Vocabulary & Punctuation Robustness
- **What broke in v2.2.2:**
  - Ordinary adult workplace words (*desk, deadlines, job title, networking mixers*) pushed even literal failure facts (`"six half-empty coffee mugs and three overdue deadlines"`) to `C = 88.6%` (`ENTJ`), because PDB's teen/college corpus rarely uses office vocabulary outside high-`C` profiles.
  - Stripping exclamation marks (`!`) on Ash Ketchum dropped `O` by `-14.6` pct and `E` by `-7.8` pct; `3rd-person` shifted Ruan Mei's `O` by `+7.8` pct.
- **v3 Fix:** Bake Loop 1's 6 nuisance transforms (**register shift, workplace/formal paraphrase, 3rd-person, bullet formatting, quote framing, punctuation neutralization**) directly into training-time consistency augmentation.

### D. Native Subspace Decorrelation (Baking Loop 2 Into Training)
- **What happened in v2.2:** `Top-4` claimed `82.8%` of bottleneck norm and smothered `Orth-508`'s pure Openness (`0.664` AUC) and Neuroticism signals, requiring post-hoc rank-4 weight surgery (`λ = [0.75, 0, 0, 0, 0.50]`).
- **v3 Fix:** Add a light **covariance / VICReg-style spectral regularizer** on the 512-dim pooled bottleneck so secondary traits (like ceiling-compressed PDB Openness) keep healthy variance without getting drowned out by `A/E/N` super-axes.

---

## 3. Architecture, Loss & Calibration Fixes

1. **Unified Factored `MBTI-4` ↔ `MBTI-16` Head:**
   - In v2.2.1, `mbti_letters` and `mbti_16` were separate linear slices that disagreed on **52.7%** of profiles (`mbti_letters` saw `S = 59.6%` on Ash while `mbti_16` crushed `ESFP` to `9.4%` with `0.0%` OOF recall on 7/8 Sensor types!).
   - **v3 Fix:** Parameterize 16-type logits as a **balanced 4-letter base + regularized residual interaction**:
     $$\log P(t) = \sum_{a=1}^{4} \log P_a(t_a) + r_\theta(t) - \log Z$$
     with `L2` shrinkage on $r_\theta(t)$ and **Menon logit-adjusted loss** during training so all 16 types stay calibrated and self-consistent out of the box.
2. **Enneagram Class-Weighting Fix:**
   - Replace raw inverse-frequency weights (which inflated Type 1 `2.2×`, Type 8 `2.0×`, Type 2 `1.7×` until v2.2.1's post-hoc `τ = 0.25`) with gentle **logit-adjusted CE** or power-law weights ($w_c \propto \pi_c^{-0.25}$).
3. **Variable-Length / Multi-Chunk Training:**
   - Mix `100w`, `300w`, and multi-chunk (`700–1,800w`) crops during distillation so 1-chunk posts and 7-chunk questionnaires share a single calibrated prediction variance (removing the need for v2.2.1's post-hoc `multi_chunk_sd_ratio` interpolation).
4. **Re-audit TF-IDF Partner:**
   - Keep CJK/non-Latin OOV auto-gating (`nnz < 5`) and `O = 100%` neural. Re-check on v3 OOF whether `Clean TF-IDF` still adds orthogonal lift on `C/E/A/N` or if a stronger v3 student beats it standalone.

---

## 4. v3 Release Gates (Must Beat v2.2.2 Before Shipping)

| Gate | Benchmark | v2.2.2 Baseline | **v3 Target** |
|---|---|---:|---:|
| **Zero-Shot External Validity** | `essays-big5` (`N = 2,467`, strictly zero-shot) | `0.6324` AUC / `59.34%` Acc | **`≥ 0.640` AUC / `≥ 60%` Acc** |
| **Sarcasm Robustness** | 50 paired deadpan sarcasm vs. literal twins *(new)* | 180° flip (`ΔC = -72`, `ΔN = +64`) | **`|ΔBig5| < 15 pct`, `≥ 75%` MBTI match** |
| **Implicit Gender Invariance** | 40 held-out authors × unseen `she/her/boyfriend` template | `10.98 pp` `|ΔT|` (w/o scrubber) | **`< 2.0 pp` `|ΔT|` at `0.000` `T-F` AUC drop** |
| **Counterfactual Stability** | 200 authors × 6 nuisances + 2 positive controls | `23.8%` MBTI flips, `11.1×` SNR | **`< 15%` MBTI flips, `≥ 15×` SNR** |
| **MBTI-16 Class Balance** | Nested 5-fold OOF (`N ≥ 1,454`) | `15.7%` Sensor rec, `1` dead type | **`≥ 22%` Sensor rec, `0` dead types** |
| **Enneagram Calibration** | Nested 5-fold OOF Full Top-1 / TV Bias | `33.33%` / `15.18%` | **`≥ 35%` / `< 10%` TV bias** |
| **Blind Persona Suite** | Sonnet + 4× Haiku zero-leak personas across all 4 temperaments | Elon (`INTJ 5w6`), Ruan Mei (`INTJ/INTP 5w6`), Ash (`ESFJ/ESFP`) | **8–12 balanced personas** (`INTJ`, `INTP`, `INFJ`, `INFP`, `ESFP`, `ESTP`, `ESFJ`, `ISTJ`, `ENTP`, `ENFJ`) |
