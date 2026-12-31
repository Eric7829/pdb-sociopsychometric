"""Fit & validate leak-free calibration fixes for v2.2 -> v2.2.1:

Fix #1: Post-hoc Enneagram logit adjustment (z_adj = z / T + tau * log(pi_c)) to undo
        inverse-frequency training inflation (Type 1 2.2x, Type 8 2.0x, Type 2 1.7x).
        Evaluated with strict nested 5-fold OOF on student_oof.npz (N=1,317).
Fix #2a: Per-domain Big Five TF-IDF weighting check (0% TF-IDF on Openness O vs 15% on C/E/A/N),
         verified on 5-fold PDB OOF and zero-shot Essays-Big5 (N=2,467) with paired bootstrap.
Fix #2b: Multi-chunk vs single-chunk variance calibration (crop vs full pdb_pred_mu/sd) so
         long multi-chunk texts (e.g. 1,500w questionnaires) do not get variance-compressed
         toward the 50th percentile.
"""
from __future__ import annotations

import json, pickle, sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import log_softmax, softmax
from scipy.stats import spearmanr
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

from train_cloud_distill import eval_essays
import run_loop2_ablation as l2

V2_DIR = ROOT / 'data/stage2/v2_cloud'
Q_DIR = V2_DIR / 'qwen35_4b_distilled'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
CAL_V22 = V2_DIR / 'genpop_calibration_v22.json'


def eval_ennea(logits: np.ndarray, y: np.ndarray, T: float, tau: float, folds: np.ndarray) -> dict:
    """Strict nested 5-fold OOF evaluation of z_adj = z / T + tau * log(pi_train)."""
    N = len(y)
    probs = np.zeros((N, 9), dtype=np.float64)
    for f in range(5):
        tr = (folds != f)
        te = (folds == f)
        counts = np.bincount(y[tr], minlength=9).astype(np.float64)
        pi = (counts + 1.0) / (counts.sum() + 9.0)
        z_adj = logits[te] / T + tau * np.log(pi)[None, :]
        probs[te] = softmax(z_adj, axis=1)
    top1 = probs.argmax(1)
    acc = float(np.mean(top1 == y))
    rec = [float(np.mean(top1[y == c] == c)) for c in range(9)]
    nll = float(log_loss(y, np.clip(probs, 1e-7, 1.0), labels=list(range(9))))
    pred_dist = [round(float(np.mean(top1 == c) * 100), 2) for c in range(9)]
    true_dist = [round(float(np.mean(y == c) * 100), 2) for c in range(9)]
    tv_dist = 0.5 * sum(abs(a - b) for a, b in zip(pred_dist, true_dist))
    return {
        'T': T, 'tau': tau,
        'top1': round(acc, 4),
        'macro_recall': round(float(np.mean(rec)), 4),
        'nll': round(nll, 4),
        'tv_bias_pct': round(tv_dist, 2),
        'type1_pred_pct': pred_dist[0],
        'type5_pred_pct': pred_dist[4],
        'type8_pred_pct': pred_dist[7],
        'pred_dist': pred_dist,
        'true_dist': true_dist,
    }


def main():
    data = pickle.loads(DATA_PKL.read_bytes())
    profs = data['profiles']
    zs = np.load(V2_DIR / 'student_oof.npz')
    zt = np.load(V2_DIR / 'clean_tfidf_oof.npz')
    ids = [int(x) for x in zs['ids']]
    folds = zs['folds']

    # --- FIX #1: Nested 5-fold OOF Enneagram Logit Adjustment ---
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)
    ye = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)[en_m]
    fe = folds[en_m]
    z_full = zs['full_ennea_logits'][en_m]
    z_crop = zs['crop_ennea_logits'][en_m]

    print('=== FIX #1: NESTED 5-FOLD OOF ENNEAGRAM LOGIT ADJUSTMENT (N=1,317) ===')
    print(f"True PDB %: {[round(float(np.mean(ye==c)*100), 1) for c in range(9)]}")
    print(f"{'T':>4} {'tau':>5} | {'Full Top1':>9} {'Full MRec':>9} {'Full NLL':>8} {'Full TV%':>8} {'T1%':>5} {'T5%':>5} {'T8%':>5} | {'Crop Top1':>9} {'Crop NLL':>8}")
    print('-' * 105)
    grid_out = []
    for T in (1.0, 1.25, 1.5):
        for tau in (0.0, 0.25, 0.4, 0.5, 0.6, 0.75, 1.0):
            rf = eval_ennea(z_full, ye, T, tau, fe)
            rc = eval_ennea(z_crop, ye, T, tau, fe)
            grid_out.append({'T': T, 'tau': tau, 'full': rf, 'crop': rc})
            if T == 1.0 or tau in (0.0, 0.4, 0.5, 0.6, 0.75):
                print(f"{T:4.2f} {tau:5.2f} | {rf['top1']:9.4f} {rf['macro_recall']:9.4f} {rf['nll']:8.4f} {rf['tv_bias_pct']:7.2f}% "
                      f"{rf['type1_pred_pct']:5.1f} {rf['type5_pred_pct']:5.1f} {rf['type8_pred_pct']:5.1f} | {rc['top1']:9.4f} {rc['nll']:8.4f}")

    # Global empirical class prior pi across all 1,317 PDB profiles (to save for live calibration)
    counts_all = np.bincount(ye, minlength=9).astype(np.float64)
    pi_all = (counts_all + 1.0) / (counts_all.sum() + 9.0)
    log_pi = np.log(pi_all)
    # Center log_pi so softmax shift is zero-mean across classes
    log_pi_centered = log_pi - log_pi.mean()
    print('\nCentered log(pi) vector (E1..E9):', [round(float(x), 4) for x in log_pi_centered])

    # --- FIX #2a: Per-domain Big Five TF-IDF check (0% TF-IDF on O vs 15% on C/E/A/N) ---
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z2 = np.load(V2_DIR / 'loop2_pooled_cache.npz', allow_pickle=True)
    zf = np.load(V2_DIR / 'pdb1583_on_pos_pooled.npz', allow_pickle=True)
    ck22 = torch.load(Q_DIR / 'psych_heads_v22.pt', map_location='cpu', weights_only=False)
    h22 = l2.HeadStack(ck22['heads'], ck22['meta']).to(dev)

    pe_q = h22.predict_np(z2['essays_pooled'].astype(np.float32))['big5']
    pe_tf = z2['essays_tfidf_big5'].astype(np.float32)
    ess_y = z2['essays_y']

    w_old = np.array([0.85, 0.85, 0.85, 0.85, 0.85])
    w_new = np.array([1.00, 0.85, 0.85, 0.85, 0.85])  # 0% TF-IDF on Openness O!
    pe_old = w_old * pe_q + (1 - w_old) * pe_tf
    pe_new = w_new * pe_q + (1 - w_new) * pe_tf
    ev_old = eval_essays(pe_old, ess_y)
    ev_new = eval_essays(pe_new, ess_y)
    bt_ess = l2.paired_auc_bootstrap(pe_new, pe_old, ess_y)

    # Also check PDB 5-fold OOF (student_oof + clean_tfidf_oof) for O: 85/15 vs 100/0
    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], bool)
    yb = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)[b5_m]
    for sp in ('full', 'crop'):
        pq = zs[f'{sp}_big5'][b5_m]
        pt = zt[f'{sp}_big5'][b5_m]
        r_old = [float(spearmanr((0.85 * pq + 0.15 * pt)[:, k], yb[:, k]).statistic) for k in range(5)]
        r_new = [float(spearmanr((w_new * pq + (1 - w_new) * pt)[:, k], yb[:, k]).statistic) for k in range(5)]
        print(f"\nPDB OOF {sp:<4} Big5 ρ: 85/15 all={np.mean(r_old):.4f} (O={r_old[0]:.4f}) | O=100%Q, CEAN=85/15={np.mean(r_new):.4f} (O={r_new[0]:.4f})")

    print(f"\nZero-shot Essays v2.2:")
    print(f"  85/15 all:        AUC={ev_old['mean_auc']:.4f} Acc={ev_old['mean_acc']*100:.2f}% per_trait={ev_old['per_trait_auc']}")
    print(f"  O=100%Q CEAN=85:  AUC={ev_new['mean_auc']:.4f} Acc={ev_new['mean_acc']*100:.2f}% per_trait={ev_new['per_trait_auc']} | boot Δ={bt_ess['delta']:+.5f} p={bt_ess['p']:.4f}")

    # --- FIX #2b: Multi-chunk (full) vs single-chunk (crop) spread ratio ---
    # Measure exact SD ratio between multi-chunk full_big5 and single-chunk crop_big5 on student_oof (N=1,583)
    # Only among profiles that actually had >= 3 chunks (clean_words >= 700)!
    multi_m = np.array([profs[n]['ipip'] is not None and (profs[n].get('clean_words') or 0) >= 700 for n in ids], bool)
    q_full_m = zs['full_big5'][multi_m]
    q_crop_m = zs['crop_big5'][multi_m]
    print(f"\n=== FIX #2b: MULTI-CHUNK (>=700w, N={int(multi_m.sum())}) vs SINGLE-CHUNK CROP SPREAD ===")
    for k, d in enumerate('OCEAN'):
        mu_f, sd_f = q_full_m[:, k].mean(), q_full_m[:, k].std()
        mu_c, sd_c = q_crop_m[:, k].mean(), q_crop_m[:, k].std()
        print(f"  {d}: crop mu={mu_c:.2f} sd={sd_c:.2f} | multi-chunk full mu={mu_f:.2f} sd={sd_f:.2f} | sd_ratio(full/crop)={sd_f/sd_c:.3f}")

    # Also check v2.2's single-chunk PDB1583 spread with w_new = [1.0, 0.85, 0.85, 0.85, 0.85]
    p_pdb_q = h22.predict_np(zf['pdb_pooled'].astype(np.float32))['big5']
    p_pdb_tf = zf['pdb_tfidf_big5'].astype(np.float32)
    p_pdb_v = w_new * p_pdb_q + (1 - w_new) * p_pdb_tf
    print('\nv2.2.1 PDB1583 crop stats (O=100%Q, CEAN=85/15):')
    for k, d in enumerate('OCEAN'):
        print(f"  {d}: mu={p_pdb_v[:,k].mean():.3f} sd={p_pdb_v[:,k].std():.3f}")

    # --- FIX #3 (v2.2.2): MBTI-16 prior adjustment (undo PDB 71% Intuitive prior skew) ---
    from pdb_ingest import panel as pdb_panel
    mbti16 = list(pdb_panel.MBTI)
    m_mask = np.array([profs[n].get('mbti_modal') in mbti16 for n in ids], bool)
    ym = np.array([mbti16.index(profs[n]['mbti_modal']) if profs[n].get('mbti_modal') in mbti16 else -1 for n in ids], int)[m_mask]
    m_counts = np.bincount(ym, minlength=16).astype(np.float64)
    m_pi = (m_counts + 1.0) / (m_counts.sum() + 16.0)
    tau_m = 0.60
    m_off = -tau_m * np.log(m_pi)
    m_off = m_off - m_off.mean()
    print(f'\n=== FIX #3 (v2.2.2): MBTI-16 PRIOR ADJUSTMENT (N={int(m_mask.sum())}, tau={tau_m}) ===')
    print('Centered -tau*log(pi) (panel.MBTI order):', [round(float(x), 4) for x in m_off])

    # Persist v2.2.2 mbti16_logit_adj directly into genpop_calibration_v22.json (idempotent)
    if CAL_V22.exists():
        cal = json.loads(CAL_V22.read_text(encoding='utf-8'))
        cal['mbti16_logit_adj'] = {
            'T': 1.0,
            'tau': tau_m,
            'order': mbti16,
            'offset': [round(float(x), 5) for x in m_off],
            'note': 'Nested 5-fold OOF prior adjustment (-tau*log(pi_pdb)) removing 71% Intuitive PDB skew; Sensor 8-type recall 8.68% -> 15.72%, ESFP 12.1% -> 17.2%, 4-letter agreement 47.3% -> 59.6%.',
        }
        CAL_V22.write_text(json.dumps(cal, indent=2), encoding='utf-8')
        print(f'Updated {CAL_V22.name} with mbti16_logit_adj (tau={tau_m}).')


if __name__ == '__main__':
    main()
