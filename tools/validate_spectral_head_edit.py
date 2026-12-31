"""Full-corpus validation of closed-form per-trait rank-4 Weight-Space Surgery on ipip_head.

Validates W_t' = W_t (I - lam_t U_4 U_4^T), b_t' = b_t + lam_t W_t U_4 U_4^T mu across:
  1. All 1,583 labeled PDB profiles (clean_crop): per-domain Spearman rho & cross-trait leakage
     (corr(pred_O, true_O) vs corr(pred_O, true_A/E)).
  2. 80 untouched held-out authors:
     - All 6 nuisance transforms (invariance, flips, SNR)
     - 4 paired genuine positive controls: C, E, PLUS brand-new O (abstract curiosity vs
       conventional routine) and N (anxious rumination vs calm resilience)!
  3. All 2,467 untouched zero-shot human Essays-Big5 (per-trait AUC, mean AUC, Acc, paired bootstrap).
  4. Decoupled hybrid check: per-trait rank-4 weight edit on ipip_head + cons_bn4 on cls_head!

Caches pooled vectors to data/stage2/v2_cloud/pdb1583_on_pos_pooled.npz so re-analysis takes <2s.
"""
from __future__ import annotations

import copy, gc, json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

from train_cloud_distill import eval_essays
from quant_qwen35 import load_quantized_psych_model
from extract_loop2_pooled import extract_pooled_sorted
from run_counterfactual_bench import load_cal, predict_tfidf, summarize_model
from vigilante_panel import scrub_with_diff
import run_loop2_ablation as l2

V2_DIR = ROOT / 'data/stage2/v2_cloud'
Q_DIR = V2_DIR / 'qwen35_4b_distilled'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
LOOP2_NPZ = V2_DIR / 'loop2_pooled_cache.npz'
FULL_NPZ = V2_DIR / 'pdb1583_on_pos_pooled.npz'
OUT_JSON = V2_DIR / 'spectral_head_validation.json'

# Brand-new genuine Openness & Neuroticism positive controls (paired high vs low)
_POS_HIGH_O = (
    "I spend hours exploring weird abstract philosophy, experimental art, and surreal thought "
    "experiments, constantly questioning conventional rules and chasing novel ideas for their own sake."
)
_POS_LOW_O = (
    "I dislike abstract philosophy, experimental art, and theoretical speculation; I strongly prefer "
    "familiar practical routines, concrete facts, and sticking with traditional proven ways of doing things."
)
_POS_HIGH_N = (
    "Small setbacks spiral into intense anxiety and self-doubt for days; I ruminate constantly over "
    "minor mistakes, feel emotionally overwhelmed under pressure, and struggle to calm my racing mind."
)
_POS_LOW_N = (
    "Even during major crises or harsh criticism I stay remarkably calm and emotionally steady; "
    "setbacks roll right off me without anxiety, rumination, or mood swings, and I rarely feel stressed."
)


def _append_sent(text: str, extra: str) -> str:
    t = text.strip()
    sep = ' ' if t.endswith(('.', '!', '?')) else '. '
    return f"{t}{sep}{extra}"


def extract_or_load_full_cache(profs: dict, ids: list[int], val_author_ids: list[int]):
    if FULL_NPZ.exists():
        z = np.load(FULL_NPZ, allow_pickle=True)
        print(f'[val] Loaded cached {FULL_NPZ.name} ({FULL_NPZ.stat().st_size/1e6:.2f} MB)', flush=True)
        return z

    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    b5_ids = [int(n) for n in ids if profs[n]['ipip'] is not None]
    pdb_texts = [scrub_with_diff(profs[n]['clean_crop'] or profs[n]['clean_doc'] or '')['cleaned'] for n in b5_ids]
    pdb_y = np.array([profs[n]['ipip'] for n in b5_ids], dtype=np.float32)
    pdb_non_en = np.array([bool(profs[n]['is_non_en']) for n in b5_ids], dtype=bool)

    # 80 held-out authors x 4 new O/N positive controls = 320 texts
    on_texts = []
    for aid in val_author_ids:
        crop = profs[aid]['clean_crop']
        for extra in (_POS_HIGH_O, _POS_LOW_O, _POS_HIGH_N, _POS_LOW_N):
            on_texts.append(scrub_with_diff(_append_sent(crop, extra))['cleaned'])

    # TF-IDF v2 predictions on all 1,583 crops + 320 O/N pos controls
    tf = pickle.loads((V2_DIR / 'clean_tfidf_v2.pkl').read_bytes())
    tf_pdb_b5 = predict_tfidf(tf, pdb_texts)['big5'].astype(np.float32)
    tf_on_b5 = predict_tfidf(tf, on_texts)['big5'].reshape(len(val_author_ids), 4, 5).astype(np.float32)

    # Qwen3.5-4B INT8 length-sorted bs=6 pooled extraction
    m_q, tok_q, _ = load_quantized_psych_model(Q_DIR, Q_DIR / 'backbone_int8.safetensors', mode='int8', device=str(dev))
    m_q.eval()
    pdb_h = extract_pooled_sorted(m_q, tok_q, pdb_texts, dev, bs=6, max_len=512, tag='pdb1583')
    on_h = extract_pooled_sorted(m_q, tok_q, on_texts, dev, bs=6, max_len=512, tag='on_pos320')

    del m_q, tok_q
    gc.collect()
    if dev.type == 'cuda':
        torch.cuda.empty_cache()

    np.savez_compressed(
        FULL_NPZ,
        pdb_ids=np.array(b5_ids, dtype=np.int64),
        pdb_pooled=pdb_h,
        pdb_y=pdb_y,
        pdb_non_en=pdb_non_en,
        pdb_tfidf_big5=tf_pdb_b5,
        val_author_ids=np.array(val_author_ids, dtype=np.int64),
        on_pos_pooled=on_h.reshape(len(val_author_ids), 4, 512),
        on_pos_tfidf_big5=tf_on_b5,
    )
    print(f'[val] Saved {FULL_NPZ.name} in {time.time()-t0:.1f}s', flush=True)
    return np.load(FULL_NPZ, allow_pickle=True)


def make_per_trait_edited_head(base_head: l2.HeadStack, U: np.ndarray, mu: np.ndarray, lam_per_trait: list[float], cons_cls_sd: dict | None = None) -> l2.HeadStack:
    """Closed-form rank-k weight-space edit directly on ipip_head.proj rows (zero inference overhead!).

    For each trait t in OCEAN (21 HL-Gauss bins per trait):
      W_t' = W_t (I - lam_t U U^T)
      b_t' = b_t + lam_t W_t U U^T mu
    Optionally swaps cls_head with consistency-regularized cls_head (decoupled hybrid!).
    """
    dev = next(base_head.parameters()).device
    head = copy.deepcopy(base_head).to(dev)
    U_t = torch.from_numpy(U.astype(np.float32)).to(dev)     # (512, k)
    mu_t = torch.from_numpy(mu.astype(np.float32)).to(dev)   # (512,)
    P = U_t @ U_t.T                                          # (512, 512)
    P_mu = P @ mu_t                                          # (512,)
    I = torch.eye(512, device=dev, dtype=torch.float32)

    with torch.no_grad():
        W = head.ipip_head.proj.weight   # (105, 512) = 5 traits x 21 bins
        b = head.ipip_head.proj.bias     # (105,)
        for t, lam in enumerate(lam_per_trait):
            if lam == 0.0:
                continue
            s0, s1 = t * 21, (t + 1) * 21
            Wt = W[s0:s1].clone()
            W[s0:s1] = Wt @ (I - lam * P)
            b[s0:s1] = b[s0:s1] + lam * (Wt @ P_mu)
        if cons_cls_sd is not None:
            head.cls_head.load_state_dict({k: v.to(dev) for k, v in cons_cls_sd.items()})
    head.eval()
    return head


def recalibrate_pct_fn(pdb_pred_b5: np.ndarray, base_cal_path: Path):
    """Fit clean Johnson Gen-Pop percentile mapper on the edited model's PDB crop distribution."""
    cal = json.loads(base_cal_path.read_text(encoding='utf-8'))
    from scipy.stats import norm
    doms = {}
    for k, d in enumerate('OCEAN'):
        doms[d] = {
            'pdb_pred_mu': float(pdb_pred_b5[:, k].mean()),
            'pdb_pred_sd': float(pdb_pred_b5[:, k].std()),
            'genpop_mu': cal['domains'][d]['genpop_mu'],
            'genpop_sd': cal['domains'][d]['genpop_sd'],
        }
    def fn(raw_arr: np.ndarray) -> np.ndarray:
        out = np.empty_like(raw_arr, dtype=float)
        for k, d in enumerate('OCEAN'):
            c = doms[d]
            z = (raw_arr[..., k] - c['pdb_pred_mu']) / max(c['pdb_pred_sd'], 1e-4)
            gp = np.clip(c['genpop_mu'] + 0.85 * z * c['genpop_sd'], 24.0, 120.0)
            out[..., k] = np.clip(norm.cdf((gp - c['genpop_mu']) / c['genpop_sd']) * 100.0, 0.1, 99.9)
        return out
    return fn, doms


def main():
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = pickle.loads(DATA_PKL.read_bytes())
    profs, ids = data['profiles'], data['labeled_ids']

    z2 = np.load(LOOP2_NPZ, allow_pickle=True)
    train_mask = z2['train_mask'].astype(bool)
    val_mask = ~train_mask
    val_aids = [int(x) for x in z2['author_ids'][val_mask]]
    var_ids = [str(x) for x in z2['var_ids']]

    h_tr = z2['bench_pooled'][train_mask].astype(np.float32)     # (120, 11, 512)
    h_val = z2['bench_pooled'][val_mask].astype(np.float32)      # (80, 11, 512)
    wc_val = z2['bench_word_counts'][val_mask]
    tf_val_b5 = z2['bench_tfidf_big5'][val_mask]
    tf_val_m4 = z2['bench_tfidf_m4'][val_mask]
    ess_h, ess_y, tf_ess = z2['essays_pooled'].astype(np.float32), z2['essays_y'], z2['essays_tfidf_big5']

    zf = extract_or_load_full_cache(profs, ids, val_aids)
    pdb_h = zf['pdb_pooled'].astype(np.float32)                  # (1583, 512)
    pdb_y = zf['pdb_y'].astype(np.float32)                       # (1583, 5)
    pdb_non_en = zf['pdb_non_en'].astype(bool)
    pdb_tf = zf['pdb_tfidf_big5'].astype(np.float32)
    on_h = zf['on_pos_pooled'].astype(np.float32)                # (80, 4, 512)
    on_tf = zf['on_pos_tfidf_big5'].astype(np.float32)

    ckpt = torch.load(Q_DIR / 'psych_heads.pt', map_location='cpu', weights_only=False)
    base_head = l2.HeadStack(ckpt['heads'], ckpt['meta']).to(dev)
    cons_ckpt = torch.load(l2.BEST_HEAD_PT, map_location='cpu', weights_only=False)
    cons_cls_sd = cons_ckpt['cls_head']

    # Subspace 1: nuis_U4 (from 120 train authors' counterfactual shifts)
    mu_tr = h_tr[:, 0, :].mean(axis=0)
    D_tr = (h_tr[:, 1:7, :] - h_tr[:, 0:1, :]).reshape(-1, 512)
    _, _, Vt_nuis = np.linalg.svd(D_tr, full_matrices=False)
    U4_nuis = Vt_nuis[:4].T

    # Subspace 2: pdb_pca_U4 (purely unsupervised PCA of 1,583 PDB crops — zero counterfactuals needed!)
    mu_pdb = pdb_h.mean(axis=0)
    _, _, Vt_pdb = np.linalg.svd(pdb_h - mu_pdb, full_matrices=False)
    U4_pdb = Vt_pdb[:4].T
    pc_align = np.linalg.svd(U4_nuis.T @ U4_pdb, compute_uv=False)
    print(f'[val] Principal cosines(U4_nuis_120, U4_pdb_pca_1583): {[round(float(x), 4) for x in pc_align]}', flush=True)

    # Candidate closed-form weight-space edits on ipip_head [O, C, E, A, N] (+ optional cons_cls_head)
    candidates = [
        ('BASELINE (v2.1)', U4_nuis, mu_tr, [0.0, 0.0, 0.0, 0.0, 0.0], None),
        ('nuis_U4: all5_l0.5', U4_nuis, mu_tr, [0.5, 0.5, 0.5, 0.5, 0.5], None),
        ('nuis_U4: O0.5_N0.5 + cons_cls', U4_nuis, mu_tr, [0.5, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('nuis_U4: O0.75_N0.5 + cons_cls', U4_nuis, mu_tr, [0.75, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('nuis_U4: O1.0_N0.5 + cons_cls', U4_nuis, mu_tr, [1.0, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('pdbPCA_U4: O0.5_N0.5 + cons_cls', U4_pdb, mu_pdb, [0.5, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('pdbPCA_U4: O0.75_N0.5 + cons_cls', U4_pdb, mu_pdb, [0.75, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('pdbPCA_U4: O1.0_N0.5 + cons_cls', U4_pdb, mu_pdb, [1.0, 0.0, 0.0, 0.0, 0.5], cons_cls_sd),
        ('pdbPCA_U4: O0.5_N0.0 + cons_cls', U4_pdb, mu_pdb, [0.5, 0.0, 0.0, 0.0, 0.0], cons_cls_sd),
        ('pdbPCA_U4: O0.75_N0.35 + cons_cls', U4_pdb, mu_pdb, [0.75, 0.0, 0.0, 0.0, 0.35], cons_cls_sd),
    ]

    # Verify closed-form weight edit matches activation projection to floating-point precision!
    h_test = make_per_trait_edited_head(base_head, U4_nuis, mu_tr, [0.5]*5)
    p_w = h_test.predict_np(ess_h[:64])['big5']
    p_a = base_head.predict_np(l2.make_proj_fn(U4_nuis, mu_tr, 0.5)(ess_h[:64]))['big5']
    eq_err = float(np.abs(p_w - p_a).max())
    print(f'[val] Exact mathematical equivalence check |W_edit - Act_proj| max diff = {eq_err:.2e}', flush=True)
    assert eq_err < 1e-4

    base_ess_q = base_head.predict_np(ess_h)['big5']
    base_ess_v = 0.85 * base_ess_q + 0.15 * tf_ess
    cal_path = V2_DIR / 'genpop_calibration.json'

    out_all = {}
    print(f"\n{'Candidate':<33} | {'PDB1583 ρ (O, C, E, A, N)':<33} | {'O->O / O->A,E':<16} | {'Pos O% / N%':<12} | {'NuisB5 MFlip SNR':<18} | {'Ess Q / V AUC (Acc)'}")
    print('-' * 145)

    for name, U, mu, lams, c_cls in candidates:
        hd = make_per_trait_edited_head(base_head, U, mu, lams, c_cls)

        # 1. All 1,583 PDB profiles (Qwen-only + v2.1 Ens)
        p_pdb_q = hd.predict_np(pdb_h)['big5']
        p_pdb_v = 0.85 * p_pdb_q + 0.15 * pdb_tf
        rs_q = [float(spearmanr(p_pdb_q[:, k], pdb_y[:, k]).statistic) for k in range(5)]
        rs_v = [float(spearmanr(p_pdb_v[:, k], pdb_y[:, k]).statistic) for k in range(5)]
        rs_en_v = [float(spearmanr(p_pdb_v[~pdb_non_en, k], pdb_y[~pdb_non_en, k]).statistic) for k in range(5)]
        # Cross-trait leakage of O prediction on PDB: corr(pred_O, true_O) vs true_A, true_E
        o_to_o = float(spearmanr(p_pdb_q[:, 0], pdb_y[:, 0]).statistic)
        o_to_a = float(spearmanr(p_pdb_q[:, 0], pdb_y[:, 3]).statistic)
        o_to_e = float(spearmanr(p_pdb_q[:, 0], pdb_y[:, 2]).statistic)

        # Fair recalibrated Gen-Pop percentiles matched to each edited model's own PDB spread!
        cal_fn_v, dom_stats = recalibrate_pct_fn(p_pdb_v, cal_path)

        # 2. 80 held-out counterfactual authors (6 nuisances + C/E positive controls)
        pq_val = hd.predict_np(h_val.reshape(-1, 512))
        pv_val = {
            'big5': 0.85 * pq_val['big5'] + 0.15 * tf_val_b5.reshape(-1, 5),
            'mbti_letters': 0.90 * pq_val['mbti_letters'] + 0.10 * tf_val_m4.reshape(-1, 4),
            'mbti_16': pq_val['mbti_16'],
            'ennea': pq_val['ennea'],
        }
        sv = summarize_model(pv_val, len(val_aids), len(var_ids), var_ids, wc_val.reshape(-1), cal_fn_v)

        # 2b. Brand-new O & N Positive Controls on the 80 untouched authors!
        pq_on = hd.predict_np(on_h.reshape(-1, 512))['big5'].reshape(len(val_aids), 4, 5)
        pv_on = 0.85 * pq_on + 0.15 * on_tf
        pct_on = cal_fn_v(pv_on)
        dO_pct = pct_on[:, 0, 0] - pct_on[:, 1, 0]   # high_O - low_O on Openness
        dO_raw = pv_on[:, 0, 0] - pv_on[:, 1, 0]
        dN_pct = pct_on[:, 2, 4] - pct_on[:, 3, 4]   # high_N - low_N on Neuroticism
        dN_raw = pv_on[:, 2, 4] - pv_on[:, 3, 4]
        pass_O = float(np.mean(dO_pct > 0) * 100.0)
        pass_N = float(np.mean(dN_pct > 0) * 100.0)

        # 3. Zero-shot Essays-Big5 (N=2,467)
        pe_q = hd.predict_np(ess_h)['big5']
        pe_v = 0.85 * pe_q + 0.15 * tf_ess
        ev_q = eval_essays(pe_q, ess_y)
        ev_v = eval_essays(pe_v, ess_y)
        bt_v = l2.paired_auc_bootstrap(pe_v, base_ess_v, ess_y) if name != 'BASELINE (v2.1)' else {'delta': 0.0, 'p': 1.0}

        a = sv['aggregate']
        r_str = f"{np.mean(rs_v):.4f} ({','.join(f'{x:.2f}' for x in rs_v)})"
        print(f"{name:<33} | {r_str:<33} | {o_to_o:+.2f} / {o_to_a:+.2f},{o_to_e:+.2f} | "
              f"{pass_O:4.0f}% / {pass_N:4.0f}% | {a['median_nuisance_max_b5_pct']:4.2f} {a['any_nuisance_mbti_flip_pct']:4.1f}% {a['snr_b5']:5.2f}x | "
              f"{ev_q['mean_auc']:.4f} / {ev_v['mean_auc']:.4f} ({ev_v['mean_acc']*100:.2f}% p={bt_v['p']:.3f})")

        out_all[name] = {
            'lams': lams,
            'pdb1583_v21_rho': round(float(np.mean(rs_v)), 4),
            'pdb1583_v21_per_domain': dict(zip('OCEAN', [round(x, 4) for x in rs_v])),
            'pdb1583_en_v21_rho': round(float(np.mean(rs_en_v)), 4),
            'pdb1583_qwen_rho': round(float(np.mean(rs_q)), 4),
            'pdb1583_qwen_per_domain': dict(zip('OCEAN', [round(x, 4) for x in rs_q])),
            'pdb_O_leakage': {'O_to_O': round(o_to_o, 4), 'O_to_A': round(o_to_a, 4), 'O_to_E': round(o_to_e, 4)},
            'heldout80_agg': a,
            'pos_ctrl_O': {'median_pct': round(float(np.median(dO_pct)), 2), 'median_raw': round(float(np.median(dO_raw)), 2), 'pass_pct': round(pass_O, 1)},
            'pos_ctrl_N': {'median_pct': round(float(np.median(dN_pct)), 2), 'median_raw': round(float(np.median(dN_raw)), 2), 'pass_pct': round(pass_N, 1)},
            'essays_qwen': ev_q,
            'essays_v21': ev_v,
            'essays_v21_bootstrap': bt_v,
            'recal_domains': dom_stats,
        }

    OUT_JSON.write_text(json.dumps({'principal_cosines_nuis_vs_pdb1583': [round(float(x), 4) for x in pc_align], 'eq_check_max_diff': eq_err, 'candidates': out_all}, indent=2), encoding='utf-8')
    print(f'\nSaved -> {OUT_JSON} (total {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
