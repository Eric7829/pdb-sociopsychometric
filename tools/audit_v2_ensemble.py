"""Nested OOF + zero-shot Essays ensemble weight audit for v2 Distilled models.

Compares Qwen3.5-4B Student alone, GTE-Distilled alone, Clean TF-IDF alone,
fixed blends (including deployed 65/25/10), and nested fold-out per-task weights
on PDB Full, PDB 250w Crop, and zero-shot Essays-Big5 (never trained on Essays).
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

import train_cloud_distill as tcd
from pdb_ingest import panel

V2_DIR = ROOT / 'data/stage2/v2_cloud'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
ESSAYS_DIR = ROOT / 'data/external/essays-big5'
OUT_JSON = V2_DIR / 'ensemble_audit_v2.json'
TFIDF_OOF_NPZ = V2_DIR / 'clean_tfidf_oof.npz'


def fit_or_load_tfidf_oof(ids: list[int], folds: np.ndarray, profs: dict, essays_texts: list[str]) -> dict:
    if TFIDF_OOF_NPZ.exists():
        z = np.load(TFIDF_OOF_NPZ)
        if np.array_equal(z['ids'], np.array(ids)):
            return {k: z[k] for k in z.files}

    t0 = time.time()
    N = len(ids)
    D_full = [profs[n]['clean_doc'] or '' for n in ids]
    D_crop = [profs[n]['clean_crop'] or '' for n in ids]

    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], bool)
    mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids], bool)
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)

    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)
    Y_m4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], int)
    Y_m16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], int)
    Y_en = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)

    full_b5 = np.zeros((N, 5)); crop_b5 = np.zeros((N, 5)); ess_b5 = np.zeros((len(essays_texts), 5))
    full_m4 = np.full((N, 4), 0.5); crop_m4 = np.full((N, 4), 0.5)
    full_m16 = np.full((N, 16), 1/16); crop_m16 = np.full((N, 16), 1/16)
    full_en = np.full((N, 9), 1/9); crop_en = np.full((N, 9), 1/9)

    alphas = np.logspace(-1, 4, 12)
    for f in range(5):
        tf0 = time.time()
        tr = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        tf = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True)
        Ztr_all = tf.fit_transform([D_full[i] for i in tr])
        Zte_f = tf.transform([D_full[i] for i in te])
        Zte_c = tf.transform([D_crop[i] for i in te])
        Ze = tf.transform(essays_texts)

        # Big Five
        m_b = b5_m[tr]
        Ztr_b = Ztr_all[m_b]
        for k in range(5):
            m = RidgeCV(alphas=alphas).fit(Ztr_b, Y_b5[tr[m_b], k])
            full_b5[te, k] = m.predict(Zte_f)
            crop_b5[te, k] = m.predict(Zte_c)
            ess_b5[:, k] += m.predict(Ze) / 5.0

        # MBTI
        m_m = mb_m[tr]
        Ztr_m = Ztr_all[m_m]
        for k in range(4):
            m = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_m, Y_m4[tr[m_m], k])
            full_m4[te, k] = m.predict_proba(Zte_f)[:, 1]
            crop_m4[te, k] = m.predict_proba(Zte_c)[:, 1]
        m16 = LogisticRegression(C=4, max_iter=3000).fit(Ztr_m, Y_m16[tr[m_m]])
        for out, Zx in [(full_m16, Zte_f), (crop_m16, Zte_c)]:
            p = np.zeros((len(te), 16)); p[:, m16.classes_] = m16.predict_proba(Zx)
            out[te] = (p + 1e-4) / (p + 1e-4).sum(1, keepdims=True)

        # Enneagram
        m_e = en_m[tr]
        Ztr_e = Ztr_all[m_e]
        me = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_e, Y_en[tr[m_e]])
        for out, Zx in [(full_en, Zte_f), (crop_en, Zte_c)]:
            p = np.zeros((len(te), 9)); p[:, me.classes_] = me.predict_proba(Zx)
            out[te] = (p + 1e-4) / (p + 1e-4).sum(1, keepdims=True)
        print(f'[audit] TF-IDF fold {f}/4 done in {time.time()-tf0:.1f}s', flush=True)

    out = {
        'ids': np.array(ids), 'folds': folds,
        'essays_big5': ess_b5,
        'full_big5': full_b5, 'crop_big5': crop_b5,
        'full_mbti_letters': full_m4, 'crop_mbti_letters': crop_m4,
        'full_mbti_16': full_m16, 'crop_mbti_16': crop_m16,
        'full_ennea': full_en, 'crop_ennea': crop_en,
    }
    np.savez_compressed(TFIDF_OOF_NPZ, **out)
    print(f'[audit] Fitted 5-fold Clean TF-IDF OOF in {time.time()-t0:.1f}s -> {TFIDF_OOF_NPZ.name}', flush=True)
    return out


def to_prob_bundle(z, is_tfidf: bool = False) -> dict:
    """Standardize OOF predictions into probability/raw space matching vigilante_panel.py."""
    b = {'essays_big5': z['essays_big5']}
    for split in ('full', 'crop'):
        b[f'{split}_big5'] = z[f'{split}_big5']
        if is_tfidf:
            b[f'{split}_m4'] = np.clip(z[f'{split}_mbti_letters'], 1e-5, 1 - 1e-5)
            b[f'{split}_m16'] = np.clip(z[f'{split}_mbti_16'], 1e-6, 1.0)
            b[f'{split}_en'] = np.clip(z[f'{split}_ennea'], 1e-6, 1.0)
        else:
            b[f'{split}_m4'] = expit(np.clip(z[f'{split}_mbti_letters_logits'], -30, 30))
            b[f'{split}_m16'] = softmax(z[f'{split}_mbti_16_logits'], axis=1)
            b[f'{split}_en'] = softmax(z[f'{split}_ennea_logits'], axis=1)
            b[f'{split}_m4_logit'] = z[f'{split}_mbti_letters_logits']
            b[f'{split}_m16_logit'] = z[f'{split}_mbti_16_logits']
            b[f'{split}_en_logit'] = z[f'{split}_ennea_logits']
    return b


def blend_probs(bundles: list[dict], w_b5, w_m4, w_m16, w_en) -> dict:
    """Blend 3 models (qwen, gte, tfidf) in probability/raw space (per-task weights)."""
    out = {'essays_big5': sum(w * b['essays_big5'] for w, b in zip(w_b5, bundles))}
    for s in ('full', 'crop'):
        out[f'{s}_big5'] = sum(w * b[f'{s}_big5'] for w, b in zip(w_b5, bundles))
        out[f'{s}_m4'] = sum(w * b[f'{s}_m4'] for w, b in zip(w_m4, bundles))
        out[f'{s}_m16'] = sum(w * b[f'{s}_m16'] for w, b in zip(w_m16, bundles))
        out[f'{s}_en'] = sum(w * b[f'{s}_en'] for w, b in zip(w_en, bundles))
    return out


def eval_prob_bundle(ids: list[int], profs: dict, b: dict, essays_y: np.ndarray, subset_mask: np.ndarray | None = None) -> dict:
    """Exact same metric definitions as train_cloud_distill.eval_pdb & vigilante_panel."""
    res = {}
    N = len(ids)
    sm = np.ones(N, bool) if subset_mask is None else subset_mask
    ne = np.array([profs[n]['is_non_en'] for n in ids], bool)
    b5_m = sm & np.array([profs[n]['ipip'] is not None for n in ids], bool)
    mb_m = sm & np.array([profs[n]['mbti_modal'] is not None for n in ids], bool)
    en_m = sm & np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)

    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)
    Y4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], int)
    Y16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], int)
    YE = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)

    for split in ('full', 'crop'):
        sr = {}
        P_b5 = b[f'{split}_big5']
        for tag, m in [('all', b5_m), ('en', b5_m & ~ne)]:
            rs = [float(spearmanr(P_b5[m, k], Y_b5[m, k]).statistic) for k in range(5)]
            mae = float(np.abs(P_b5[m] - Y_b5[m]).mean())
            sr[f'big5_{tag}'] = {'spearman': round(float(np.mean(rs)), 4), 'mae': round(mae, 3), 'per_domain': dict(zip('OCEAN', [round(x, 4) for x in rs]))}

        PL = np.clip(b[f'{split}_m4'], 1e-6, 1 - 1e-6)
        P16 = np.clip(b[f'{split}_m16'], 1e-6, 1.0)
        P16 = P16 / P16.sum(1, keepdims=True)
        for tag, m in [('all', mb_m), ('en', mb_m & ~ne)]:
            bals = [tcd.bal_acc(PL[m, k], Y4[m, k]) for k in range(4)]
            ll4 = float(np.mean([log_loss(Y4[m, k], PL[m, k]) for k in range(4)]))
            LT = tcd.letters_to_types(PL[m])
            Pcomb = tcd.pool_probs(LT, P16[m], 0.70 if split == 'crop' else 0.45)
            top1 = Pcomb.argmax(1)
            ll16 = float(log_loss(Y16[m], np.clip(Pcomb, 1e-6, 1.0), labels=list(range(16))))
            sr[f'mbti_{tag}'] = {
                'letters_bal': round(float(np.mean(bals)), 4),
                'letters_ll': round(ll4, 4),
                'exact': round(float(np.mean(top1 == Y16[m])), 4),
                'top3': round(float(np.mean([t in np.argsort(-row)[:3] for row, t in zip(Pcomb, Y16[m])])), 4),
                'll16': round(ll16, 4),
            }

        PE = np.clip(b[f'{split}_en'], 1e-6, 1.0)
        PE = PE / PE.sum(1, keepdims=True)
        for tag, m in [('all', en_m), ('en', en_m & ~ne)]:
            top1 = PE[m].argmax(1)
            rec = [float(np.mean(top1[YE[m] == c] == c)) for c in range(9) if (YE[m] == c).any()]
            lle = float(log_loss(YE[m], PE[m], labels=list(range(9))))
            sr[f'ennea_{tag}'] = {
                'top1': round(float(np.mean(top1 == YE[m])), 4),
                'macro_recall': round(float(np.mean(rec)), 4),
                'll9': round(lle, 4),
            }
        res[split] = sr

    res['essays'] = tcd.eval_essays(b['essays_big5'], essays_y)
    return res


def fit_simplex_mse(preds_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Fit non-negative simplex weights minimizing MSE across combined full+crop targets."""
    K = len(preds_list)
    def loss(w):
        p = sum(w[i] * preds_list[i] for i in range(K))
        return float(np.mean((p - y) ** 2))
    r = minimize(loss, np.ones(K) / K, bounds=[(0, 1)] * K, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    return np.clip(r.x, 0, 1) / np.sum(np.clip(r.x, 0, 1))


def fit_simplex_bce(preds_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    K = len(preds_list)
    def loss(w):
        p = np.clip(sum(w[i] * preds_list[i] for i in range(K)), 1e-6, 1 - 1e-6)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    r = minimize(loss, np.ones(K) / K, bounds=[(0, 1)] * K, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    return np.clip(r.x, 0, 1) / np.sum(np.clip(r.x, 0, 1))


def fit_simplex_ce(preds_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    K = len(preds_list)
    idx = np.arange(len(y))
    def loss(w):
        p = np.clip(sum(w[i] * preds_list[i] for i in range(K)), 1e-6, 1.0)
        return float(-np.mean(np.log(p[idx, y])))
    r = minimize(loss, np.ones(K) / K, bounds=[(0, 1)] * K, constraints={'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    return np.clip(r.x, 0, 1) / np.sum(np.clip(r.x, 0, 1))


def fit_nested_weights(ids: list[int], folds: np.ndarray, profs: dict, bundles: list[dict], split_mode: str = 'both'):
    """Leak-free nested 5-fold simplex weights per task."""
    N = len(ids)
    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], bool)
    mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids], bool)
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)
    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)
    Y4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], float)
    Y16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], int)
    YE = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)

    out = {
        'essays_big5': np.zeros_like(bundles[0]['essays_big5']),
        'full_big5': np.zeros((N, 5)), 'crop_big5': np.zeros((N, 5)),
        'full_m4': np.zeros((N, 4)), 'crop_m4': np.zeros((N, 4)),
        'full_m16': np.zeros((N, 16)), 'crop_m16': np.zeros((N, 16)),
        'full_en': np.zeros((N, 9)), 'crop_en': np.zeros((N, 9)),
    }
    w_log = {'big5': [], 'm4': [], 'm16': [], 'ennea': []}
    splits_fit = ('full', 'crop') if split_mode == 'both' else (split_mode,)

    for f in range(5):
        tr_b = np.where((folds != f) & b5_m)[0]
        tr_m = np.where((folds != f) & mb_m)[0]
        tr_e = np.where((folds != f) & en_m)[0]
        te = np.where(folds == f)[0]

        # Stack full + crop (or chosen split) for robust general-length weights
        wb5 = fit_simplex_mse([np.concatenate([b[f'{s}_big5'][tr_b] for s in splits_fit], 0) for b in bundles],
                              np.concatenate([Y_b5[tr_b] for _ in splits_fit], 0))
        wm4 = fit_simplex_bce([np.concatenate([b[f'{s}_m4'][tr_m] for s in splits_fit], 0) for b in bundles],
                              np.concatenate([Y4[tr_m] for _ in splits_fit], 0))
        wm16 = fit_simplex_ce([np.concatenate([b[f'{s}_m16'][tr_m] for s in splits_fit], 0) for b in bundles],
                              np.concatenate([Y16[tr_m] for _ in splits_fit], 0))
        wen = fit_simplex_ce([np.concatenate([b[f'{s}_en'][tr_e] for s in splits_fit], 0) for b in bundles],
                             np.concatenate([YE[tr_e] for _ in splits_fit], 0))
        w_log['big5'].append(wb5); w_log['m4'].append(wm4); w_log['m16'].append(wm16); w_log['ennea'].append(wen)

        for s in ('full', 'crop'):
            out[f'{s}_big5'][te] = sum(wb5[i] * bundles[i][f'{s}_big5'][te] for i in range(len(bundles)))
            out[f'{s}_m4'][te] = sum(wm4[i] * bundles[i][f'{s}_m4'][te] for i in range(len(bundles)))
            out[f'{s}_m16'][te] = sum(wm16[i] * bundles[i][f'{s}_m16'][te] for i in range(len(bundles)))
            out[f'{s}_en'][te] = sum(wen[i] * bundles[i][f'{s}_en'][te] for i in range(len(bundles)))
        out['essays_big5'] += sum(wb5[i] * bundles[i]['essays_big5'] for i in range(len(bundles))) / 5.0

    mean_w = {k: [round(float(x), 4) for x in np.mean(v, axis=0)] for k, v in w_log.items()}
    return out, mean_w


def paired_bootstrap_diff(a: np.ndarray, b: np.ndarray, y: np.ndarray, metric: str, n_boot: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap of metric(a) - metric(b) across identical samples."""
    rng = np.random.default_rng(seed)
    N = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, N, N)
        if metric == 'spearman5':
            ma = np.mean([spearmanr(a[idx, k], y[idx, k]).statistic for k in range(5)])
            mb = np.mean([spearmanr(b[idx, k], y[idx, k]).statistic for k in range(5)])
        elif metric == 'auc5':
            ma = np.mean([roc_auc_score(y[idx, k], a[idx, k]) for k in range(5)])
            mb = np.mean([roc_auc_score(y[idx, k], b[idx, k]) for k in range(5)])
        elif metric == 'acc':
            ma = float(np.mean(a[idx] == y[idx]))
            mb = float(np.mean(b[idx] == y[idx]))
        diffs[i] = ma - mb
    p_two = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {
        'delta': round(float(diffs.mean()), 5),
        'ci95': [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)],
        'p': round(min(1.0, p_two), 4),
    }


def main():
    data = pickle.loads(DATA_PKL.read_bytes())
    profs = data['profiles']
    essays_texts, essays_y = tcd.load_essays(ESSAYS_DIR)

    zs = np.load(V2_DIR / 'student_oof.npz')
    zg = np.load(V2_DIR / 'gte_oof.npz')
    ids = [int(x) for x in zs['ids']]
    folds = zs['folds']
    assert np.array_equal(zs['ids'], zg['ids'])

    zt = fit_or_load_tfidf_oof(ids, folds, profs, essays_texts)

    b_q = to_prob_bundle(zs, is_tfidf=False)
    b_g = to_prob_bundle(zg, is_tfidf=False)
    b_t = to_prob_bundle(zt, is_tfidf=True)
    bundles = [b_q, b_g, b_t]

    # Candidate ensembles: [w_qwen, w_gte, w_tfidf]
    candidates = {
        'qwen_only': ([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
        'gte_only': ([0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]),
        'tfidf_only': ([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]),
        'deployed_65_25_10': ([0.65, 0.25, 0.10], [0.65, 0.25, 0.10], [0.65, 0.25, 0.10], [0.65, 0.25, 0.10]),
        'qwen90_tfidf10': ([0.90, 0.00, 0.10], [0.90, 0.00, 0.10], [0.90, 0.00, 0.10], [0.90, 0.00, 0.10]),
        'qwen85_tfidf15': ([0.85, 0.00, 0.15], [0.85, 0.00, 0.15], [0.85, 0.00, 0.15], [0.85, 0.00, 0.15]),
        'qwen85_gte15': ([0.85, 0.15, 0.00], [0.85, 0.15, 0.00], [0.85, 0.15, 0.00], [0.85, 0.15, 0.00]),
        'qwen80_gte10_tfidf10': ([0.80, 0.10, 0.10], [0.80, 0.10, 0.10], [0.80, 0.10, 0.10], [0.80, 0.10, 0.10]),
    }

    results = {}
    pred_map = {}
    for name, (wb5, wm4, wm16, wen) in candidates.items():
        bp = blend_probs(bundles, wb5, wm4, wm16, wen)
        pred_map[name] = bp
        results[name] = eval_prob_bundle(ids, profs, bp, essays_y)

    # Nested OOF-fitted per-task weights: (a) 3-model [Qwen, GTE, TF-IDF], (b) 2-model [Qwen, TF-IDF] (zero GTE!)
    for tag, sub_b, labels in [
        ('nested_3model_both', [b_q, b_g, b_t], ['qwen', 'gte', 'tfidf']),
        ('nested_3model_full', [b_q, b_g, b_t], ['qwen', 'gte', 'tfidf']),
        ('nested_3model_crop', [b_q, b_g, b_t], ['qwen', 'gte', 'tfidf']),
        ('nested_qwen_tfidf_only', [b_q, b_t], ['qwen', 'tfidf']),
    ]:
        smode = 'full' if tag.endswith('_full') else ('crop' if tag.endswith('_crop') else 'both')
        bp, mw = fit_nested_weights(ids, folds, profs, sub_b, split_mode=smode)
        pred_map[tag] = bp
        ev = eval_prob_bundle(ids, profs, bp, essays_y)
        ev['mean_nested_weights'] = {k: dict(zip(labels, v)) for k, v in mw.items()}
        results[tag] = ev

    # Fold 0 only (where Qwen Student ran full 3 epochs, matching production checkpoint!)
    f0 = (folds == 0)
    fold0_cmp = {
        name: eval_prob_bundle(ids, profs, pred_map[name], essays_y, subset_mask=f0)
        for name in ('qwen_only', 'gte_only', 'deployed_65_25_10', 'qwen90_tfidf10', 'nested_3model_both', 'nested_qwen_tfidf_only')
    }

    # Paired bootstrap comparisons vs qwen_only
    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], bool)
    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], float)
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], bool)
    YE = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], int)

    boot = {}
    for cmp_name in ('deployed_65_25_10', 'qwen90_tfidf10', 'qwen85_gte15', 'nested_3model_both', 'nested_qwen_tfidf_only'):
        boot[f'{cmp_name}_vs_qwen_only'] = {
            'full_big5_rho': paired_bootstrap_diff(pred_map[cmp_name]['full_big5'][b5_m], pred_map['qwen_only']['full_big5'][b5_m], Y_b5[b5_m], 'spearman5'),
            'crop_big5_rho': paired_bootstrap_diff(pred_map[cmp_name]['crop_big5'][b5_m], pred_map['qwen_only']['crop_big5'][b5_m], Y_b5[b5_m], 'spearman5'),
            'essays_auc': paired_bootstrap_diff(pred_map[cmp_name]['essays_big5'], pred_map['qwen_only']['essays_big5'], essays_y, 'auc5'),
            'full_ennea_top1': paired_bootstrap_diff(pred_map[cmp_name]['full_en'][en_m].argmax(1), pred_map['qwen_only']['full_en'][en_m].argmax(1), YE[en_m], 'acc'),
        }

    # Print crisp summary table
    print('\n=== ALL 5 FOLDS (N=1583 Big5, 1454 MBTI, 1317 Ennea, 2467 Essays) ===')
    hdr = f"{'Candidate':<24} | {'Full B5':>7} {'Crop B5':>7} | {'Full M4':>7} {'Full16':>6} {'Crop16':>6} | {'Full En':>7} {'Crop En':>7} | {'Essays AUC':>10}"
    print(hdr)
    print('-' * len(hdr))
    for name, r in results.items():
        print(f"{name:<24} | {r['full']['big5_all']['spearman']:7.4f} {r['crop']['big5_all']['spearman']:7.4f} | "
              f"{r['full']['mbti_all']['letters_bal']:7.4f} {r['full']['mbti_all']['exact']:6.4f} {r['crop']['mbti_all']['exact']:6.4f} | "
              f"{r['full']['ennea_all']['top1']:7.4f} {r['crop']['ennea_all']['top1']:7.4f} | {r['essays']['mean_auc']:10.4f}")

    print('\n=== NESTED WEIGHTS LEARNED (mean across 5 folds) ===')
    for tag in ('nested_3model_both', 'nested_3model_full', 'nested_3model_crop', 'nested_qwen_tfidf_only'):
        print(tag, json.dumps(results[tag]['mean_nested_weights']))

    print('\n=== FOLD 0 ONLY (Qwen Student = full 3 epochs, matching production) ===')
    for name, r in fold0_cmp.items():
        print(f"{name:<24} | Full B5={r['full']['big5_all']['spearman']:.4f} Crop B5={r['crop']['big5_all']['spearman']:.4f} "
              f"Full16={r['full']['mbti_all']['exact']:.4f} FullEn={r['full']['ennea_all']['top1']:.4f}")

    print('\n=== PAIRED BOOTSTRAP vs QWEN ONLY (1000 draws) ===')
    for k, v in boot.items():
        print(k)
        for mk, mv in v.items():
            print(f"  {mk:<16}: delta={mv['delta']:+.5f} CI95={mv['ci95']} p={mv['p']:.4f}")

    # Also check Production 3-epoch INT8 Qwen3.5-4B Essays zero-shot blends if present
    prod_int8_ess = {}
    int8_p = V2_DIR / 'qwen35_4b_distilled/essays_preds_int8.npy'
    if int8_p.exists():
        ep_q = np.load(int8_p)
        ep_g = b_g['essays_big5']
        ep_t = b_t['essays_big5']
        print('\n=== PRODUCTION 3-EPOCH INT8 QWEN ON ZERO-SHOT ESSAYS (N=2467) ===')
        for label, w in [
            ('prod_int8_only (100/0/0)', (1.0, 0.0, 0.0)),
            ('prod_int8_90_tfidf10', (0.90, 0.0, 0.10)),
            ('prod_int8_85_tfidf15', (0.85, 0.0, 0.15)),
            ('prod_int8_85_gte15', (0.85, 0.15, 0.0)),
            ('prod_int8_80_10_10', (0.80, 0.10, 0.10)),
            ('prod_int8_75_25_0', (0.75, 0.25, 0.0)),
            ('prod_int8_65_25_10', (0.65, 0.25, 0.10)),
        ]:
            pred = w[0] * ep_q + w[1] * ep_g + w[2] * ep_t
            ev = tcd.eval_essays(pred, essays_y)
            bt = paired_bootstrap_diff(pred, ep_q, essays_y, 'auc5') if w != (1.0, 0.0, 0.0) else None
            prod_int8_ess[label] = {'essays': ev, 'vs_int8_only': bt}
            bstr = f"  delta={bt['delta']:+.5f} p={bt['p']:.4f}" if bt else ''
            print(f"  {label:<26} AUC={ev['mean_auc']:.4f} Acc={ev['mean_acc']:.4f}{bstr}")

    out_payload = {'all_folds': results, 'fold0_3ep': fold0_cmp, 'bootstrap_vs_qwen': boot, 'prod_int8_essays': prod_int8_ess}
    OUT_JSON.write_text(json.dumps(out_payload, indent=2), encoding='utf-8')
    print(f'\nSaved -> {OUT_JSON}', flush=True)


if __name__ == '__main__':
    main()
