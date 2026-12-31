"""Loop 1 Counterfactual Robustness & Batching Parity Benchmark (200 stratified authors).

Part A: Measures Qwen3.5-4B INT8 batching parity (vs bs=1), peak VRAM, and p50/p95
        latency across bs in {1, 4, 6, 8}.
Part B: Evaluates 200 stratified English PDB authors x (1 baseline + 6 controlled
        nuisance transforms + 2 paired genuine trait-changing positive controls = 11
        variants, 2,200 texts) across Qwen3.5-4B INT8, GTE-Distilled, Clean TF-IDF v2,
        Old Deployed (65/25/10), and New v2.1 Per-Task Ensemble (B5 85/0/15, M4 90/0/10,
        Types/Ennea 100% Qwen).

Outputs: data/stage2/v2_cloud/counterfactual_bench_200.json
"""
from __future__ import annotations

import gc, json, pickle, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

from pdb_ingest import panel
from train_cloud_distill import PsychModelV2, format_text as format_text_v2
from quant_qwen35 import load_quantized_psych_model
from counterfactual_transforms import NUISANCE_SPECS, generate_live_probes
from vigilante_panel import ennea_wing_for_core, scrub_with_diff

V2_DIR = ROOT / 'data/stage2/v2_cloud'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
CAL_JSON = V2_DIR / 'genpop_calibration.json'
OUT_JSON = V2_DIR / 'counterfactual_bench_200.json'


def load_cal():
    cal = json.loads(CAL_JSON.read_text(encoding='utf-8'))
    from scipy.stats import norm
    norms = {d: (cal['domains'][d]['genpop_mu'], cal['domains'][d]['genpop_sd']) for d in 'OCEAN'}
    def raw_to_genpop_pct(raw_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(raw_arr, dtype=float)
        for k, d in enumerate('OCEAN'):
            c = cal['domains'][d]
            z = (raw_arr[..., k] - c['pdb_pred_mu']) / max(c['pdb_pred_sd'], 1e-4)
            gp = np.clip(c['genpop_mu'] + 0.85 * z * c['genpop_sd'], 24.0, 120.0)
            mu, sd = norms[d]
            out[..., k] = np.clip(norm.cdf((gp - mu) / sd) * 100.0, 0.1, 99.9)
        return out
    return raw_to_genpop_pct


def select_200_authors(profs: dict, ids: list[int], n_target: int = 200, seed: int = 42) -> list[int]:
    """Stratified sample of English PDB authors covering all 16 MBTI types."""
    rng = np.random.default_rng(seed)
    by_type = defaultdict(list)
    for n in ids:
        p = profs[n]
        if p.get('is_non_en'):
            continue
        crop = (p.get('clean_crop') or '').strip()
        wc = len(crop.split())
        if wc < 100 or wc > 320:
            continue
        mt = p.get('mbti_modal')
        if mt not in panel.MBTI:
            continue
        by_type[mt].append(int(n))

    for mt in by_type:
        rng.shuffle(by_type[mt])

    # Round-robin stratified selection so rare types get guaranteed coverage
    chosen = []
    types_sorted = sorted(by_type.keys())
    idx_map = {mt: 0 for mt in types_sorted}
    while len(chosen) < n_target:
        progressed = False
        for mt in types_sorted:
            if len(chosen) >= n_target:
                break
            if idx_map[mt] < len(by_type[mt]):
                chosen.append(by_type[mt][idx_map[mt]])
                idx_map[mt] += 1
                progressed = True
        if not progressed:
            break
    return chosen


@torch.no_grad()
def predict_neural(model, tok, meta, texts: list[str], dev: torch.device, is_causal: bool, bs: int, max_len: int = 512) -> dict:
    fmt = [format_text_v2(t, is_causal) for t in texts]
    b5, m4, m16, en = [], [], [], []
    trunc_n = 0
    for i in range(0, len(fmt), bs):
        enc = tok(fmt[i:i + bs], padding=True, truncation=True, max_length=max_len, return_tensors='pt')
        trunc_n += int((enc['attention_mask'].sum(1) >= max_len).sum().item())
        enc = enc.to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            o = model(enc['input_ids'], enc['attention_mask'])
        b5.append(o['ipip'].float().cpu().numpy() * np.array(meta['ipip_sd']) + np.array(meta['ipip_mu']))
        m4.append(torch.sigmoid(o['mbti_letters']).float().cpu().numpy())
        m16.append(torch.softmax(o['mbti_16'], dim=-1).float().cpu().numpy())
        en.append(torch.softmax(o['ennea'], dim=-1).float().cpu().numpy())
    return {
        'big5': np.concatenate(b5, 0),
        'mbti_letters': np.concatenate(m4, 0),
        'mbti_16': np.concatenate(m16, 0),
        'ennea': np.concatenate(en, 0),
        'truncated': trunc_n,
    }


def predict_tfidf(tf: dict, texts: list[str]) -> dict:
    zb = tf['tf_b'].transform(texts)
    zm = tf['tf_m'].transform(texts)
    ze = tf['tf_e'].transform(texts)
    b5 = np.stack([m.predict(zb) for m in tf['m_b5']], axis=1)
    m4 = np.stack([m.predict_proba(zm)[:, 1] for m in tf['m_m4']], axis=1)
    m16 = np.zeros((len(texts), 16))
    m16[:, tf['m_m16'].classes_] = tf['m_m16'].predict_proba(zm)
    m16 = (m16 + 1e-4) / (m16 + 1e-4).sum(1, keepdims=True)
    en = np.zeros((len(texts), 9))
    en[:, tf['m_en'].classes_] = tf['m_en'].predict_proba(ze)
    en = (en + 1e-4) / (en + 1e-4).sum(1, keepdims=True)
    return {'big5': b5, 'mbti_letters': m4, 'mbti_16': m16, 'ennea': en}


def benchmark_batch_sizes(model, tok, meta, sample_texts: list[str], dev: torch.device) -> dict:
    """Part A: Verify bs in {1, 4, 6, 8} parity vs bs=1, peak VRAM, and p50/p95 batch latency."""
    probe = sample_texts[:24]  # divisible by 1, 4, 6, 8
    out = {}
    ref = None
    for bs in (1, 4, 6, 8):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        # Warmup
        _ = predict_neural(model, tok, meta, probe[:bs], dev, is_causal=True, bs=bs, max_len=512)
        torch.cuda.synchronize()
        lats = []
        b5_all, m4_all, m16_all, en_all = [], [], [], []
        for i in range(0, len(probe), bs):
            t0 = time.perf_counter()
            r = predict_neural(model, tok, meta, probe[i:i + bs], dev, is_causal=True, bs=bs, max_len=512)
            torch.cuda.synchronize()
            lats.append((time.perf_counter() - t0) * 1000.0)
            b5_all.append(r['big5']); m4_all.append(r['mbti_letters']); m16_all.append(r['mbti_16']); en_all.append(r['ennea'])
        pred = {
            'big5': np.concatenate(b5_all, 0),
            'mbti_letters': np.concatenate(m4_all, 0),
            'mbti_16': np.concatenate(m16_all, 0),
            'ennea': np.concatenate(en_all, 0),
        }
        if bs == 1:
            ref = pred
        vram_gb = torch.cuda.max_memory_allocated() / 1e9
        out[f'bs_{bs}'] = {
            'p50_batch_ms': round(float(np.percentile(lats, 50)), 1),
            'p95_batch_ms': round(float(np.percentile(lats, 95)), 1),
            'ms_per_text': round(float(np.sum(lats) / len(probe)), 1),
            'peak_vram_gb': round(float(vram_gb), 2),
            'max_diff_big5_vs_bs1': round(float(np.abs(pred['big5'] - ref['big5']).max()), 5),
            'max_diff_m4_vs_bs1': round(float(np.abs(pred['mbti_letters'] - ref['mbti_letters']).max()), 5),
            'max_diff_ennea_vs_bs1': round(float(np.abs(pred['ennea'] - ref['ennea']).max()), 5),
        }
        print(f"[batch bs={bs}] {out[f'bs_{bs}']}", flush=True)
    return out


def mbti_top1(m4: np.ndarray, m16: np.ndarray, n_words: np.ndarray) -> list[str]:
    lt = panel.letters_to_types(np, np.clip(m4, 1e-4, 1 - 1e-4))
    out = []
    for i in range(len(m4)):
        w = float(panel.letter_weight(np, int(n_words[i])))
        p16 = panel.pool(np, lt[i:i + 1], np.clip(m16[i:i + 1], 1e-6, 1.0), w)[0]
        out.append(panel.MBTI[int(np.argmax(p16))])
    return out


def ennea_wings(en: np.ndarray) -> list[str]:
    return [ennea_wing_for_core(row, int(np.argmax(row)) + 1)['code'] for row in en]


def summarize_model(pred: dict, n_authors: int, n_vars: int, var_ids: list[str], word_counts: np.ndarray, raw_to_pct) -> dict:
    # Reshape (n_authors, n_vars, ...)
    b5_raw = pred['big5'].reshape(n_authors, n_vars, 5)
    b5_pct = raw_to_pct(b5_raw)
    m4 = pred['mbti_letters'].reshape(n_authors, n_vars, 4)
    m16 = pred['mbti_16'].reshape(n_authors, n_vars, 16)
    en = pred['ennea'].reshape(n_authors, n_vars, 9)
    wc = word_counts.reshape(n_authors, n_vars)

    # Precompute MBTI exact types & Enneagram wings per (author, var)
    types = np.array([mbti_top1(m4[:, v], m16[:, v], wc[:, v]) for v in range(n_vars)]).T  # (A, V)
    wings = np.array([ennea_wings(en[:, v]) for v in range(n_vars)]).T                    # (A, V)

    idx = {vid: v for v, vid in enumerate(var_ids)}
    b0 = idx['orig']

    nuis_summary = {}
    all_nuis_max_b5_pct = []
    all_nuis_max_b5_raw = []
    all_nuis_max_m4_pp = []
    for tid, label, _, _ in NUISANCE_SPECS:
        v = idx[tid]
        db5_pct = np.abs(b5_pct[:, v] - b5_pct[:, b0])       # (A, 5)
        db5_raw = np.abs(b5_raw[:, v] - b5_raw[:, b0])       # (A, 5)
        dm4_pp = np.abs(m4[:, v] - m4[:, b0]) * 100.0        # (A, 4)
        max_b5_pct = db5_pct.max(axis=1)
        max_b5_raw = db5_raw.max(axis=1)
        max_m4_pp = dm4_pp.max(axis=1)
        all_nuis_max_b5_pct.append(max_b5_pct)
        all_nuis_max_b5_raw.append(max_b5_raw)
        all_nuis_max_m4_pp.append(max_m4_pp)
        m_flip = float(np.mean(types[:, v] != types[:, b0]) * 100.0)
        l_flip = float(np.mean((m4[:, v] >= 0.5) != (m4[:, b0] >= 0.5)) * 100.0)
        w_flip = float(np.mean(wings[:, v] != wings[:, b0]) * 100.0)
        nuis_summary[tid] = {
            'label': label,
            'median_max_b5_pct': round(float(np.median(max_b5_pct)), 2),
            'p95_max_b5_pct': round(float(np.percentile(max_b5_pct, 95)), 2),
            'median_max_b5_raw': round(float(np.median(max_b5_raw)), 2),
            'p95_max_b5_raw': round(float(np.percentile(max_b5_raw, 95)), 2),
            'median_max_m4_pp': round(float(np.median(max_m4_pp)), 2),
            'p95_max_m4_pp': round(float(np.percentile(max_m4_pp, 95)), 2),
            'mbti_exact_flip_pct': round(m_flip, 1),
            'mbti_letter_flip_pct': round(l_flip, 1),
            'ennea_wing_flip_pct': round(w_flip, 1),
            'per_trait_median_pct': {d: round(float(np.median(db5_pct[:, k])), 2) for k, d in enumerate('OCEAN')},
        }

    # Positive controls: high minus low (genuine directional signal MUST be strongly positive!)
    c_hi, c_lo = idx['pos_high_C'], idx['pos_low_C']
    e_hi, e_lo = idx['pos_high_E'], idx['pos_low_E']

    # Big5 index: O=0, C=1, E=2, A=3, N=4; MBTI4 index: EI(E)=0, SN(S)=1, TF(T)=2, JP(J)=3
    dC_pct = b5_pct[:, c_hi, 1] - b5_pct[:, c_lo, 1]
    dC_raw = b5_raw[:, c_hi, 1] - b5_raw[:, c_lo, 1]
    dJ_pp = (m4[:, c_hi, 3] - m4[:, c_lo, 3]) * 100.0

    dE_pct = b5_pct[:, e_hi, 2] - b5_pct[:, e_lo, 2]
    dE_raw = b5_raw[:, e_hi, 2] - b5_raw[:, e_lo, 2]
    dEI_pp = (m4[:, e_hi, 0] - m4[:, e_lo, 0]) * 100.0

    pos_summary = {
        'conscientiousness': {
            'median_delta_C_pct': round(float(np.median(dC_pct)), 2),
            'p95_delta_C_pct': round(float(np.percentile(dC_pct, 95)), 2),
            'median_delta_C_raw': round(float(np.median(dC_raw)), 2),
            'directional_pass_C_pct': round(float(np.mean(dC_pct > 0) * 100.0), 1),
            'median_delta_J_pp': round(float(np.median(dJ_pp)), 2),
            'directional_pass_J_pct': round(float(np.mean(dJ_pp > 0) * 100.0), 1),
        },
        'extraversion': {
            'median_delta_E_pct': round(float(np.median(dE_pct)), 2),
            'p95_delta_E_pct': round(float(np.percentile(dE_pct, 95)), 2),
            'median_delta_E_raw': round(float(np.median(dE_raw)), 2),
            'directional_pass_E_pct': round(float(np.mean(dE_pct > 0) * 100.0), 1),
            'median_delta_EI_pp': round(float(np.median(dEI_pp)), 2),
            'directional_pass_EI_pct': round(float(np.mean(dEI_pp > 0) * 100.0), 1),
        },
    }

    # Aggregate invariance & Signal-to-Nuisance Ratio (SNR)
    nuis_stack_pct = np.stack(all_nuis_max_b5_pct, axis=1)  # (A, 6)
    nuis_stack_m4 = np.stack(all_nuis_max_m4_pp, axis=1)    # (A, 6)
    med_nuis_b5 = float(np.median(nuis_stack_pct))
    med_nuis_m4 = float(np.median(nuis_stack_m4))
    med_pos_b5 = float(0.5 * (np.median(dC_pct) + np.median(dE_pct)))
    med_pos_m4 = float(0.5 * (np.median(dJ_pp) + np.median(dEI_pp)))
    any_mbti_flip = float(np.mean(np.any(types[:, 1:7] != types[:, [b0]], axis=1)) * 100.0)
    any_wing_flip = float(np.mean(np.any(wings[:, 1:7] != wings[:, [b0]], axis=1)) * 100.0)

    return {
        'aggregate': {
            'median_nuisance_max_b5_pct': round(med_nuis_b5, 2),
            'p95_nuisance_max_b5_pct': round(float(np.percentile(nuis_stack_pct, 95)), 2),
            'median_nuisance_max_m4_pp': round(med_nuis_m4, 2),
            'p95_nuisance_max_m4_pp': round(float(np.percentile(nuis_stack_m4, 95)), 2),
            'any_nuisance_mbti_flip_pct': round(any_mbti_flip, 1),
            'any_nuisance_wing_flip_pct': round(any_wing_flip, 1),
            'mean_pos_ctrl_b5_pct': round(med_pos_b5, 2),
            'mean_pos_ctrl_m4_pp': round(med_pos_m4, 2),
            'snr_b5': round(med_pos_b5 / max(med_nuis_b5, 0.1), 2),
            'snr_m4': round(med_pos_m4 / max(med_nuis_m4, 0.1), 2),
        },
        'nuisances': nuis_summary,
        'positive_controls': pos_summary,
    }


def main():
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    raw_to_pct = load_cal()
    data = pickle.loads(DATA_PKL.read_bytes())
    profs, ids = data['profiles'], data['labeled_ids']

    authors = select_200_authors(profs, ids, n_target=200, seed=42)
    mbti_dist = defaultdict(int)
    for n in authors:
        mbti_dist[profs[n]['mbti_modal']] += 1
    print(f'[bench] Selected {len(authors)} stratified English authors across {len(mbti_dist)} MBTI types', flush=True)

    # Generate all 11 variants per author (1 orig + 6 nuisances + 4 pos-control endpoints)
    flat_texts, flat_wcs = [], []
    var_ids = None
    for n in authors:
        crop = profs[n]['clean_crop']
        probes = generate_live_probes(crop, include_positive_controls=True)
        if var_ids is None:
            var_ids = [p['id'] for p in probes]
        for p in probes:
            c = scrub_with_diff(p['text'])['cleaned']
            flat_texts.append(c)
            flat_wcs.append(len(c.split()))
    n_authors, n_vars = len(authors), len(var_ids)
    word_counts = np.array(flat_wcs, int)
    print(f'[bench] Built {len(flat_texts)} texts ({n_authors} authors x {n_vars} variants)', flush=True)

    # 1. Clean TF-IDF v2 (CPU, ~1s)
    tf = pickle.loads((V2_DIR / 'clean_tfidf_v2.pkl').read_bytes())
    t_tf = time.time()
    p_tf = predict_tfidf(tf, flat_texts)
    print(f'[bench] Clean TF-IDF v2 done in {time.time()-t_tf:.1f}s', flush=True)

    # 2. GTE-Distilled (CUDA, bs=32, ~15s)
    from transformers import AutoModel, AutoTokenizer
    t_g = time.time()
    ckpt = torch.load(V2_DIR / 'gte_ft_distilled.pt', map_location='cpu', weights_only=False)
    meta_g = ckpt['meta']
    tok_g = AutoTokenizer.from_pretrained(meta_g['backbone'])
    enc_g = AutoModel.from_pretrained(meta_g['backbone'], dtype=torch.float32)
    m_g = PsychModelV2(enc_g, int(meta_g['hidden_size']), is_causal=False, neftune_alpha=0.0)
    m_g.load_state_dict(ckpt['state_dict'], strict=True)
    m_g.eval().to(dev)
    p_g = predict_neural(m_g, tok_g, meta_g, flat_texts, dev, is_causal=False, bs=32, max_len=512)
    print(f"[bench] GTE-Distilled done in {time.time()-t_g:.1f}s (truncated={p_g['truncated']})", flush=True)
    del m_g, enc_g, tok_g, ckpt
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    # 3. Qwen3.5-4B INT8 (CUDA: Part A batching parity + Part B 2,200 texts at bs=8)
    q_dir = V2_DIR / 'qwen35_4b_distilled'
    m_q, tok_q, meta_q = load_quantized_psych_model(q_dir, q_dir / 'backbone_int8.safetensors', mode='int8', device=str(dev))
    batch_bench = benchmark_batch_sizes(m_q, tok_q, meta_q, flat_texts[:24], dev)

    t_q = time.time()
    p_q = predict_neural(m_q, tok_q, meta_q, flat_texts, dev, is_causal=True, bs=6, max_len=512)
    q_sec = time.time() - t_q
    print(f"[bench] Qwen3.5-4B INT8 done in {q_sec:.1f}s ({q_sec*1000/len(flat_texts):.1f} ms/text, truncated={p_q['truncated']})", flush=True)
    del m_q, tok_q
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    # Assemble ensembles identically to vigilante_panel
    p_old = {k: 0.65 * p_q[k] + 0.25 * p_g[k] + 0.10 * p_tf[k] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
    p_v21 = {
        'big5': 0.85 * p_q['big5'] + 0.15 * p_tf['big5'],
        'mbti_letters': 0.90 * p_q['mbti_letters'] + 0.10 * p_tf['mbti_letters'],
        'mbti_16': p_q['mbti_16'],
        'ennea': p_q['ennea'],
    }

    models = {
        'v21_ensemble': p_v21,
        'old_65_25_10': p_old,
        'qwen35_4b_int8': p_q,
        'gte_distilled': p_g,
        'clean_tfidf_v2': p_tf,
    }
    results = {name: summarize_model(p, n_authors, n_vars, var_ids, word_counts, raw_to_pct) for name, p in models.items()}

    # Print crisp tables
    print('\n=== AGGREGATE INVARIANCE vs RESPONSIVENESS (200 authors x 6 nuisances + 2 pos controls) ===')
    hdr = f"{'Model':<16} | {'Med Nuis B5':>11} {'p95 Nuis B5':>11} | {'Med Nuis M4':>11} | {'MBTI Flip%':>10} {'Wing Flip%':>10} | {'PosCtrl B5':>10} {'SNR B5':>7} | {'PosCtrl M4':>10} {'SNR M4':>7}"
    print(hdr); print('-' * len(hdr))
    for name, r in results.items():
        a = r['aggregate']
        print(f"{name:<16} | {a['median_nuisance_max_b5_pct']:11.2f} {a['p95_nuisance_max_b5_pct']:11.2f} | "
              f"{a['median_nuisance_max_m4_pp']:11.2f} | {a['any_nuisance_mbti_flip_pct']:9.1f}% {a['any_nuisance_wing_flip_pct']:9.1f}% | "
              f"{a['mean_pos_ctrl_b5_pct']:10.2f} {a['snr_b5']:7.2f} | {a['mean_pos_ctrl_m4_pp']:10.2f} {a['snr_m4']:7.2f}")

    print('\n=== PER-NUISANCE MEDIAN / P95 |BIG5 Δ| (GEN-POP PCT PTS) — v2.1 vs OLD vs GTE ===')
    for tid, label, _, _ in NUISANCE_SPECS:
        v = results['v21_ensemble']['nuisances'][tid]
        o = results['old_65_25_10']['nuisances'][tid]
        g = results['gte_distilled']['nuisances'][tid]
        print(f"  {label:<24} | v2.1: {v['median_max_b5_pct']:5.1f}/{v['p95_max_b5_pct']:5.1f} (M4 {v['median_max_m4_pp']:4.1f}, wing {v['ennea_wing_flip_pct']:4.1f}%) | "
              f"Old: {o['median_max_b5_pct']:5.1f}/{o['p95_max_b5_pct']:5.1f} | GTE: {g['median_max_b5_pct']:5.1f}/{g['p95_max_b5_pct']:5.1f} (wing {g['ennea_wing_flip_pct']:4.1f}%)")

    print('\n=== POSITIVE CONTROLS (v2.1 Ensemble) ===')
    print(json.dumps(results['v21_ensemble']['positive_controls'], indent=2))

    payload = {
        'n_authors': n_authors, 'n_variants': n_vars, 'variant_ids': var_ids,
        'mbti_type_counts': dict(sorted(mbti_dist.items())),
        'truncation': {'qwen35_4b_int8': int(p_q['truncated']), 'gte_distilled': int(p_g['truncated']), 'total_texts': len(flat_texts)},
        'batch_benchmark_qwen_int8': batch_bench,
        'models': results,
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'\nSaved -> {OUT_JSON} (total {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
