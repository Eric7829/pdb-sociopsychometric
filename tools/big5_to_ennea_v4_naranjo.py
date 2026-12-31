"""Big Five (IPIP-NEO-120) -> Naranjo 27-Subtype Native Model (v4).

Addresses the core structural flaw of Core-First factorization (v3.1) and heavily-shrunk
subtype Gaussians (Claude v2, k=50):
  1. Empirically, 26/30 Big Five facets have a statistically significant Core x Instinct
     interaction (ANOVA F(16,854)=4.26; E3 p=4.8e-20, A6 p=3.5e-18, N2 p=5.6e-14).
     Instincts do NOT act uniformly across cores (SP6=warmth A=53 vs SX6=strength A=12;
     SP7=pragmatic A=9 vs SX7=dreamer A=45; SP9=appetite A=42 vs SO9=participative A=83).
  2. Modeling 9 cores first as unimodal clusters averages contradictory subtypes together,
     and k=50 shrinkage crushes small countertypes (e.g. 6sx n=19) back into majority
     subtypes (6sp n=60), while failing to debias the 27-subtype PDB prior.

Naranjo v4 Architecture (27-Subtype-First, Bottom-Up Core Marginalization):
  - HierarchicalNaranjoLR: z_{c,i}(x) = (W_core[c] + dW_sub[c,i])^T x + b_{c,i}
      * Zero global instinct vector (instincts only modify cores via dW_sub[c,i])
      * Trained JOINTLY on all N=1,278 profiles: exact 27-way CE on the N=881 subtype-labeled
        profiles + exact marginalized 3-mode mixture CE (logsumexp over {sp,so,sx}) on the
        N=397 core-only profiles!
  - NaranjoGaussian27: 27-class empirical-Bayes Gaussian with tuned low k (preserving
      subtype interactions) + Ledoit-Wolf covariance around the 27 subtype centroids +
      optional Naranjo theory shrinkage + off-map Mahalanobis tempering.
  - DirectSoftLR27: Direct 27-class L2 multinomial LR on 85 Big Five features.
  - ExtraTrees27: Non-linear 27-class tree ensemble capturing sharp facet interactions.
  - v4 Naranjo Ensemble + TRUE 27-way flat prior (removes per-subtype PDB count skew).
  - Core probabilities are obtained BOTTOM-UP by marginalizing each core's 3-subtype mixture:
      P(core=c | x) = sum_{i in sp,so,sx} P(c, i | x).

Evaluated via strictly creator-grouped stratified 5-fold CV (5 repeats) on N=881 27-subtype
profiles and all N=1,278 core profiles.
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import pickle
import sys
import time
import duckdb
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

import big5_to_ennea_v2 as v2
from subtype_model import COUNTER, FACETS, NAMES, SUBTYPES, THEORY, Model as ClaudeGaussian, probit

CORES = '123456789'
INST = ('sp', 'so', 'sx')
DOMAINS = ('O', 'C', 'E', 'A', 'N')


def load_all_with_soft_inst(db_path: Path) -> list[dict]:
    """Load all N=1,278 core profiles + full 3-way soft instinct distributions for N=881."""
    rows = v2.load_all(db_path)
    c = duckdb.connect(str(db_path), read_only=True)
    inst_soft = {}
    inst_n = {}
    for pnum, vc_json, eligible in c.execute(
        "SELECT profile_num, vote_counts_json, training_eligible FROM vote_distributions WHERE system_name='INSTINCT'"
    ).fetchall():
        if not eligible or not vc_json:
            continue
        vc = json.loads(vc_json)
        cnt = Counter()
        for k, v in vc.items():
            pref = k[:2].lower()
            if pref in INST:
                cnt[pref] += v
        tot = sum(cnt.values())
        if tot > 0:
            inst_soft[pnum] = np.array([cnt[i] / tot for i in INST], dtype=np.float64)
            inst_n[pnum] = int(tot)
    c.close()

    for r in rows:
        pnum = r['id']
        if r['inst'] in INST and pnum in inst_soft:
            si = inst_soft[pnum]
            r['soft_inst'] = si
            r['inst_n'] = inst_n[pnum]
            # 27-way soft target: blend hard modal 27-subtype with outer product of crowd core x crowd instinct
            # Outer product gives natural uncertainty across adjacent subtypes without injecting cross-core instinct pooling
            outer = (r['soft9'][:, None] * si[None, :]).ravel()
            outer /= max(outer.sum(), 1e-12)
            hard = np.zeros(27, dtype=np.float64)
            hard[r['core'] * 3 + INST.index(r['inst'])] = 1.0
            r['sub_idx'] = r['core'] * 3 + INST.index(r['inst'])
            r['sub_str'] = CORES[r['core']] + r['inst']
            r['soft27_outer'] = outer
            r['soft27_blend'] = 0.55 * hard + 0.45 * outer
        else:
            r['soft_inst'] = None
            r['inst_n'] = 0
            r['sub_idx'] = -1
            r['sub_str'] = None
            r['soft27_outer'] = None
            r['soft27_blend'] = None
    return rows


class HierarchicalNaranjoLR:
    """27-class hierarchical softmax: z_{c,i}(x) = (W_core[c] + dW_sub[c,i])^T x + b_{c,i}.

    Zero global instinct weight! Each instinct modifies each core uniquely via dW_sub[c,i].
    Trains jointly on:
      - subtype-labeled profiles (exact 27-way cross-entropy)
      - core-only profiles (exact 3-mode mixture marginalized cross-entropy: logsumexp over sp/so/sx)
    """
    def __init__(self, reg_core: float = 20.0, reg_sub: float = 45.0, core_only_weight: float = 0.7):
        self.reg_core = reg_core
        self.reg_sub = reg_sub
        self.core_only_weight = core_only_weight

    def fit(self, X: np.ndarray, Y27: np.ndarray, has_sub: np.ndarray, Y9: np.ndarray, w: np.ndarray):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        N, D = Xs.shape
        sw = (w / w.mean()).astype(np.float64)
        mask_sub = has_sub.astype(bool)
        mask_core = ~mask_sub
        Xs_sub, Y27_sub, w_sub = Xs[mask_sub], Y27[mask_sub], sw[mask_sub]
        Xs_c, Y9_c, w_c = Xs[mask_core], Y9[mask_core], sw[mask_core] * self.core_only_weight
        N_eff = float(w_sub.sum() + w_c.sum())

        # Parameter layout: W_core (D, 9), dW_sub (D, 27), b (27,)
        n_wc = D * 9
        n_dw = D * 27

        def obj(theta):
            Wc = theta[:n_wc].reshape(D, 9)
            dW = theta[n_wc:n_wc + n_dw].reshape(D, 27)
            b = theta[n_wc + n_dw:]
            W27 = np.repeat(Wc, 3, axis=1) + dW  # (D, 27)

            loss = 0.0
            gW27 = np.zeros((D, 27), dtype=np.float64)
            gb = np.zeros(27, dtype=np.float64)

            # 1) Subtype-labeled profiles: exact 27-way CE
            if len(Xs_sub) > 0:
                Z = Xs_sub @ W27 + b[None, :]
                Z -= Z.max(axis=1, keepdims=True)
                lse = np.log(np.exp(Z).sum(axis=1, keepdims=True))
                logP = Z - lse
                P = np.exp(logP)
                loss += -(w_sub[:, None] * Y27_sub * logP).sum() / N_eff
                diff = (P - Y27_sub) * (w_sub[:, None] / N_eff)
                gW27 += Xs_sub.T @ diff
                gb += diff.sum(axis=0)

            # 2) Core-only profiles: exact 3-mode mixture marginalized CE!
            # P(core=c | x) = sum_i P(c,i | x). Gradient wrt z_{c,i} is P(c,i|x) - Y9[c] * P(i | c, x)
            if len(Xs_c) > 0:
                Zc = Xs_c @ W27 + b[None, :]
                Zc -= Zc.max(axis=1, keepdims=True)
                lse_all = np.log(np.exp(Zc).sum(axis=1, keepdims=True))  # (Nc, 1)
                P27 = np.exp(Zc - lse_all)                              # (Nc, 27)
                Zc3 = Zc.reshape(-1, 9, 3)
                lse_c = logsumexp(Zc3, axis=2)                          # (Nc, 9)
                logP9 = lse_c - lse_all                                 # (Nc, 9)
                loss += -(w_c[:, None] * Y9_c * logP9).sum() / N_eff
                # Responsibility of each subtype i within core c: r_{c,i} = P(i | c, x)
                resp = np.exp(Zc3 - lse_c[:, :, None])                  # (Nc, 9, 3)
                target27 = (Y9_c[:, :, None] * resp).reshape(-1, 27)    # (Nc, 27)
                diff_c = (P27 - target27) * (w_c[:, None] / N_eff)
                gW27 += Xs_c.T @ diff_c
                gb += diff_c.sum(axis=0)

            # Hierarchical L2 penalty: W_core regularized by reg_core, core-specific dW_sub by reg_sub
            loss += 0.5 * (self.reg_core / N_eff) * (Wc * Wc).sum() + 0.5 * (self.reg_sub / N_eff) * (dW * dW).sum()
            gWc = gW27.reshape(D, 9, 3).sum(axis=2) + (self.reg_core / N_eff) * Wc
            gdW = gW27 + (self.reg_sub / N_eff) * dW
            return float(loss), np.concatenate([gWc.ravel(), gdW.ravel(), gb])

        x0 = np.zeros(n_wc + n_dw + 27, dtype=np.float64)
        res = minimize(obj, x0, jac=True, method='L-BFGS-B', options={'maxiter': 500, 'ftol': 1e-10})
        Wc = res.x[:n_wc].reshape(D, 9)
        dW = res.x[n_wc:n_wc + n_dw].reshape(D, 27)
        self.Wc = Wc
        self.dW = dW
        self.W27 = np.repeat(Wc, 3, axis=1) + dW
        self.b = res.x[n_wc + n_dw:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return softmax(Xs @ self.W27 + self.b[None, :], axis=1)


class NaranjoGaussian27:
    """27-class empirical-Bayes Gaussian over within-person facet shapes.

    - Shrinks each subtype mean toward `core_mean + lam * Naranjo_theory_dir(s)` with
      tuned low `k` (preserving Core x Instinct character differences!)
    - Estimates Ledoit-Wolf precision around the 27 SUBTYPE centroids (sharper than core!)
    - Optional soft weighting of subtype centroids
    - Off-map Mahalanobis tempering + explicit flat vs PDB 27-way prior
    """
    def __init__(self, k: float = 10.0, lam: float = 0.0, cap: float | None = 2.6,
                 shape: bool = True, temper: bool = True, dist: str = 'gauss', nu: float = 7.0):
        self.k = k; self.lam = lam; self.cap = cap; self.shape = shape
        self.temper = temper; self.dist = dist; self.nu = nu

    def _prep(self, X_probit: np.ndarray) -> np.ndarray:
        X = np.array(X_probit, dtype=np.float64)
        if self.cap:
            X = np.clip(X, -self.cap, self.cap)
        if self.shape:
            X = X - X.mean(axis=1, keepdims=True)
        return X

    def fit(self, X_probit: np.ndarray, y_sub_idx: np.ndarray, Y27_soft: np.ndarray | None = None,
            extra_core_X: np.ndarray | None = None, extra_core_y: np.ndarray | None = None):
        X = self._prep(X_probit)
        cores = y_sub_idx // 3
        g = X.mean(axis=0)
        # Estimate core means & within-core SDs using ALL available core profiles (including core-only!)
        if extra_core_X is not None and len(extra_core_X) > 0:
            X_all = np.vstack([X, self._prep(extra_core_X)])
            c_all = np.concatenate([cores, extra_core_y])
        else:
            X_all, c_all = X, cores
        cm = {c: X_all[c_all == c].mean(0) if (c_all == c).any() else g for c in range(9)}
        csd = {c: X_all[c_all == c].std(0) if (c_all == c).sum() > 2 else X_all.std(0) for c in range(9)}

        self.mu = np.zeros((27, X.shape[1]), dtype=np.float64)
        self.n = np.zeros(27, dtype=np.float64)
        for s_idx, s_name in enumerate(SUBTYPES):
            c_idx = s_idx // 3
            # Naranjo prior centroid: core_mean + lam * theory_direction * core_sd
            prior_mu = cm[c_idx].copy()
            if self.lam > 0.0:
                t_vec = np.array([THEORY['subtypes'][s_name]['expect'].get(f, 0.0) for f in FACETS], dtype=np.float64)
                if self.shape:
                    t_vec = t_vec - t_vec.mean()
                prior_mu = prior_mu + self.lam * (t_vec / 2.0) * csd[c_idx]

            if Y27_soft is not None:
                ws = Y27_soft[:, s_idx]
                eff_n = float(ws.sum())
                emp_mu = (X * ws[:, None]).sum(0) / max(eff_n, 1e-6) if eff_n > 1e-6 else prior_mu
            else:
                m = (y_sub_idx == s_idx)
                eff_n = float(m.sum())
                emp_mu = X[m].mean(0) if eff_n > 0 else prior_mu

            w = 0.0 if eff_n <= 0 else (1.0 if self.k == 0 else eff_n / (eff_n + self.k))
            self.mu[s_idx] = w * emp_mu + (1.0 - w) * prior_mu
            self.n[s_idx] = eff_n

        # Residuals around 27 subtype centroids -> removes within-core subtype variance!
        res = X - self.mu[y_sub_idx]
        cov = LedoitWolf().fit(res).covariance_
        self.P = np.linalg.inv(cov)
        tot = float(self.n.sum())
        self.prior = (self.n + 0.5) / (tot + 27 * 0.5)
        d = np.sqrt(np.einsum('ij,jk,ik->i', res, self.P, res))
        self.d95 = float(np.quantile(d, 0.95))
        self.d50 = float(np.median(d))
        return self

    def dists(self, X_probit: np.ndarray) -> np.ndarray:
        X = self._prep(X_probit)
        D = X[:, None, :] - self.mu[None, :, :]
        return np.sqrt(np.einsum('nsj,jk,nsk->ns', D, self.P, D))

    def predict_proba(self, X_probit: np.ndarray, flat: bool = False) -> np.ndarray:
        D = self.dists(X_probit)
        p = D.shape[1]
        if self.dist == 'gauss':
            L = -0.5 * (D ** 2)
        else:
            L = -0.5 * (self.nu + X_probit.shape[1]) * np.log1p((D ** 2) / self.nu)
        if self.temper:
            L = L * np.minimum(1.0, (self.d95 / np.clip(D.min(axis=1, keepdims=True), 1e-6, None)) ** 2)
        if not flat:
            L = L + np.log(np.clip(self.prior, 1e-6, 1.0))[None, :]
        return softmax(L, axis=1)


def marginalize_core(P27: np.ndarray) -> np.ndarray:
    return P27.reshape(-1, 9, 3).sum(axis=2)


def eval_27(P27: np.ndarray, ys_idx: np.ndarray, ys_core: np.ndarray, ys_str: np.ndarray,
            self_sc: np.ndarray, self_si: np.ndarray) -> dict:
    top = np.argsort(-P27, axis=1)
    p_core = marginalize_core(P27)
    p_inst = P27.reshape(-1, 9, 3).sum(axis=1)
    ct = np.isin(ys_str, COUNTER)
    mc = self_sc >= 0
    mi = np.array([x in INST for x in self_si], bool)
    m_both = mc & mi
    self_sub_idx = np.array([c * 3 + INST.index(i) if (c >= 0 and i in INST) else -1 for c, i in zip(self_sc, self_si)])
    return {
        'sub_top1': round(float(np.mean(top[:, 0] == ys_idx)), 4),
        'sub_top3': round(float(np.mean([i in t[:3] for t, i in zip(top, ys_idx)])), 4),
        'sub_bal': round(float(balanced_accuracy_score(ys_idx, top[:, 0])), 4),
        'ct_top1': round(float(np.mean(top[ct, 0] == ys_idx[ct])), 4),
        'ct_top3': round(float(np.mean([i in t[:3] for t, i in zip(top[ct], ys_idx[ct])])), 4),
        'core_top1': round(float(np.mean(p_core.argmax(1) == ys_core)), 4),
        'core_top3': round(float(np.mean([c in np.argsort(-r)[:3] for r, c in zip(p_core, ys_core)])), 4),
        'core_bal': round(float(balanced_accuracy_score(ys_core, p_core.argmax(1))), 4),
        'self_core1': round(float(np.mean(p_core[mc].argmax(1) == self_sc[mc])), 4) if mc.any() else None,
        'self_inst1': round(float(np.mean([INST[i] == s for i, s in zip(p_inst[mi].argmax(1), self_si[mi])])), 4) if mi.any() else None,
        'self_sub1': round(float(np.mean(top[m_both, 0] == self_sub_idx[m_both])), 4) if m_both.any() else None,
        'self_sub3': round(float(np.mean([i in t[:3] for t, i in zip(top[m_both], self_sub_idx[m_both])])), 4) if m_both.any() else None,
        'self_both_n': int(m_both.sum()),
        'll_27': round(float(-np.mean(np.log(np.clip(P27[np.arange(len(ys_idx)), ys_idx], 1e-12, 1.0)))), 4),
        'll_9': round(float(-np.mean(np.log(np.clip(p_core[np.arange(len(ys_core)), ys_core], 1e-12, 1.0)))), 4),
    }


def main():
    t0 = time.time()
    db = ROOT / 'data/pdb-top.duckdb'
    rows = load_all_with_soft_inst(db)
    N_all = len(rows)
    has_sub = np.array([r['sub_idx'] >= 0 for r in rows], bool)
    sub_idx_all = np.where(has_sub)[0]
    Ns = len(sub_idx_all)
    print(f'Loaded {N_all} core profiles ({Ns} with 27-subtype labels, {N_all - Ns} core-only).', flush=True)

    fac_all = np.array([r['fac_pct'] for r in rows], dtype=np.float64)
    dom_all = np.array([r['dom_pct'] for r in rows], dtype=np.float64)
    X_p_all = probit(fac_all)
    X_ps_all = np.hstack([X_p_all, X_p_all - X_p_all.mean(axis=1, keepdims=True)])
    X_f_all = v2.build_features(fac_all, dom_all)
    Y9_all = np.array([r['soft9'] for r in rows], dtype=np.float64)
    y9_all = np.array([r['core'] for r in rows], dtype=int)
    w_all = np.array([min(math.log1p(r['ennea_n']) / math.log(40.0), 1.5) for r in rows], dtype=np.float64)
    g_all = np.array([r['creator'] for r in rows])
    self_y_all = np.array([r['self_core'] for r in rows], dtype=int)
    no_talk_all = np.array([not r['talk'] for r in rows], dtype=bool)

    Y27_hard_all = np.zeros((N_all, 27), dtype=np.float64)
    Y27_blend_all = np.zeros((N_all, 27), dtype=np.float64)
    y27_all = np.full(N_all, -1, dtype=int)
    for i, r in enumerate(rows):
        if r['sub_idx'] >= 0:
            y27_all[i] = r['sub_idx']
            Y27_hard_all[i, r['sub_idx']] = 1.0
            Y27_blend_all[i] = r['soft27_blend']

    ys_idx = y27_all[sub_idx_all]
    ys_core = y9_all[sub_idx_all]
    ys_str = np.array([rows[i]['sub_str'] for i in sub_idx_all])
    self_sc = self_y_all[sub_idx_all]
    self_si = np.array([rows[i]['self_inst'] for i in sub_idx_all], dtype=object)

    # Strictly creator-grouped 5-fold CV x 5 repeats across ALL 1,278 profiles
    # (so BOTH 27-subtype metrics on N=881 AND marginalized 9-core metrics on N=1,278 are 100% leak-free!)
    REPS = 5
    models = [
        'claude_v2_k50',
        'v31_core_first',
        'naranjo_g27_k8',
        'naranjo_g27_k14',
        'naranjo_g27_k14_th',
        'hier_naranjo_lr_f',
        'hier_naranjo_lr_p',
        'direct_lr27',
        'et27',
        'v4_naranjo_pdb',
        'v4_naranjo_flat27',
    ]
    oof27 = {m: np.zeros((N_all, 27), dtype=np.float64) for m in models}
    # Stratify by core (and whether subtype exists) while grouping strictly by creator
    strat_key = y9_all * 2 + has_sub.astype(int)

    for rep in range(REPS):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + rep)
        P_r = {m: np.zeros((N_all, 27), dtype=np.float64) for m in models}
        for tr, te in sgkf.split(X_f_all, strat_key, g_all):
            tr_sub = tr[has_sub[tr]]
            tr_core_only = tr[~has_sub[tr]]

            # 1) Claude v2 baseline (k=50, pool='core', shape=True, temper=True)
            m_cl = ClaudeGaussian(k=50, pool='core', shape=True, temper=True).fit(
                X_p_all[tr_sub], np.array([rows[i]['sub_str'] for i in tr_sub])
            )
            p_cl = m_cl.proba(X_p_all[te])
            P_r['claude_v2_k50'][te] = p_cl

            # 2) v3.1 Core-First baseline (for direct apples-to-apples comparison on identical folds)
            slr_f = v2.SoftMultinomialLR(reg=40.0).fit(X_f_all[tr], Y9_all[tr], w_all[tr])
            slr_p = v2.SoftMultinomialLR(reg=25.0).fit(X_ps_all[tr], Y9_all[tr], w_all[tr])
            sg9 = v2.ShrinkageQDA(gamma=0.0, shape=True).fit(X_p_all[tr], y9_all[tr], Y9_all[tr])
            et9 = ExtraTreesClassifier(n_estimators=250, max_depth=12, min_samples_leaf=4, random_state=42 + rep, n_jobs=-1).fit(
                X_f_all[tr], y9_all[tr], sample_weight=w_all[tr]
            )
            p9_v31 = softmax(
                0.40 * np.log(np.clip(slr_f.predict_proba(X_f_all[te]), 1e-6, 1.0))
                + 0.25 * np.log(np.clip(slr_p.predict_proba(X_ps_all[te]), 1e-6, 1.0))
                + 0.20 * np.log(np.clip(sg9.predict_proba(X_p_all[te]), 1e-6, 1.0))
                + 0.15 * np.log(np.clip(et9.predict_proba(X_f_all[te]), 1e-6, 1.0)),
                axis=1,
            )
            p_v31 = np.zeros_like(p_cl)
            for c_i in range(9):
                cols = [c_i * 3 + k for k in range(3)]
                pc = p_cl[:, cols]
                pc = pc / np.clip(pc.sum(axis=1, keepdims=True), 1e-12, None)
                p_v31[:, cols] = p9_v31[:, c_i:c_i + 1] * pc
            P_r['v31_core_first'][te] = p_v31

            # 3) NaranjoGaussian27 variants (low k preserving Core x Instinct + 27-centroid Ledoit-Wolf cov)
            ng8 = NaranjoGaussian27(k=8.0, lam=0.0, cap=2.6, shape=True, temper=True).fit(
                X_p_all[tr_sub], y27_all[tr_sub], Y27_blend_all[tr_sub], X_p_all[tr_core_only], y9_all[tr_core_only]
            )
            ng14 = NaranjoGaussian27(k=14.0, lam=0.0, cap=2.6, shape=True, temper=True).fit(
                X_p_all[tr_sub], y27_all[tr_sub], Y27_blend_all[tr_sub], X_p_all[tr_core_only], y9_all[tr_core_only]
            )
            ng14_th = NaranjoGaussian27(k=14.0, lam=0.35, cap=2.6, shape=True, temper=True).fit(
                X_p_all[tr_sub], y27_all[tr_sub], Y27_blend_all[tr_sub], X_p_all[tr_core_only], y9_all[tr_core_only]
            )
            P_r['naranjo_g27_k8'][te] = ng8.predict_proba(X_p_all[te])
            P_r['naranjo_g27_k14'][te] = ng14.predict_proba(X_p_all[te])
            P_r['naranjo_g27_k14_th'][te] = ng14_th.predict_proba(X_p_all[te])

            # 4) HierarchicalNaranjoLR (jointly trained on ALL tr profiles: 27-way CE + 3-mode core-only mixture CE!)
            hlr_f = HierarchicalNaranjoLR(reg_core=30.0, reg_sub=70.0, core_only_weight=0.75).fit(
                X_f_all[tr], Y27_blend_all[tr], has_sub[tr], Y9_all[tr], w_all[tr]
            )
            hlr_p = HierarchicalNaranjoLR(reg_core=18.0, reg_sub=45.0, core_only_weight=0.75).fit(
                X_ps_all[tr], Y27_blend_all[tr], has_sub[tr], Y9_all[tr], w_all[tr]
            )
            P_r['hier_naranjo_lr_f'][te] = hlr_f.predict_proba(X_f_all[te])
            P_r['hier_naranjo_lr_p'][te] = hlr_p.predict_proba(X_ps_all[te])

            # 5) Direct 27-way SoftMultinomialLR (only on tr_sub)
            dlr27 = v2.SoftMultinomialLR(reg=55.0).fit(X_f_all[tr_sub], Y27_blend_all[tr_sub], w_all[tr_sub])
            P_r['direct_lr27'][te] = dlr27.predict_proba(X_f_all[te])

            # 6) ExtraTrees-27 (non-linear interaction splits directly over 27 subtypes)
            et27 = ExtraTreesClassifier(
                n_estimators=400, max_depth=13, min_samples_leaf=3, random_state=100 + rep, n_jobs=-1
            ).fit(X_f_all[tr_sub], y27_all[tr_sub], sample_weight=w_all[tr_sub])
            # Map predicted classes to full 27-column array safely
            p_et27 = np.full((len(te), 27), 1e-6, dtype=np.float64)
            p_et27[:, et27.classes_] = et27.predict_proba(X_f_all[te])
            p_et27 /= p_et27.sum(axis=1, keepdims=True)
            P_r['et27'][te] = p_et27

            # 7) v4 Naranjo 27-Native Ensemble (clean log-pool: 45% HierLR-85 + 35% HierLR-60 + 20% NaranjoG27)
            p_v4 = softmax(
                0.45 * np.log(np.clip(P_r['hier_naranjo_lr_f'][te], 1e-6, 1.0))
                + 0.35 * np.log(np.clip(P_r['hier_naranjo_lr_p'][te], 1e-6, 1.0))
                + 0.20 * np.log(np.clip(P_r['naranjo_g27_k14'][te], 1e-6, 1.0)),
                axis=1,
            )
            P_r['v4_naranjo_pdb'][te] = p_v4

            # 8) True 27-Subtype Flat Prior (removes PDB per-subtype count imbalance, e.g. 6sp n=60 vs 6sx n=19!)
            tr_prior27 = np.bincount(y27_all[tr_sub], minlength=27).astype(np.float64)
            tr_prior27 = (tr_prior27 + 1.0) / (len(tr_sub) + 27.0)
            p_flat = p_v4 / (tr_prior27[None, :] ** 0.70)
            p_flat /= p_flat.sum(axis=1, keepdims=True)
            P_r['v4_naranjo_flat27'][te] = p_flat

        for m in models:
            oof27[m] += P_r[m] / REPS

    print('\n=== 27-Subtype Benchmark (N=881, strictly creator-grouped 5-fold CV x 5 reps) ===')
    hdr = f'{"Model":20s} | {"Sub1":>6s} | {"Sub3":>6s} | {"SubBal":>6s} | {"CT1":>6s} | {"CT3":>6s} | {"Core1":>6s} | {"Core3":>6s} | {"SlfSub3":>7s} | {"LL27":>6s}'
    print(hdr)
    print('-' * len(hdr))
    bench27 = {}
    for m in models:
        r = eval_27(oof27[m][sub_idx_all], ys_idx, ys_core, ys_str, self_sc, self_si)
        bench27[m] = r
        ss3 = f'{r["self_sub3"]*100:6.2f}%' if r['self_sub3'] is not None else '    —  '
        print(
            f'{m:20s} | {r["sub_top1"]*100:5.2f}% | {r["sub_top3"]*100:5.2f}% | {r["sub_bal"]*100:5.2f}% | '
            f'{r["ct_top1"]*100:5.2f}% | {r["ct_top3"]*100:5.2f}% | {r["core_top1"]*100:5.2f}% | '
            f'{r["core_top3"]*100:5.2f}% | {ss3} | {r["ll_27"]:6.4f}',
            flush=True,
        )

    # Also check bottom-up marginalized 9-Core accuracy across ALL N=1,278 profiles!
    print('\n=== Bottom-Up Marginalized 9-Core Benchmark across ALL N=1,278 profiles ===')
    bench9 = {}
    for m in ['v31_core_first', 'hier_naranjo_lr_f', 'naranjo_g27_k14', 'v4_naranjo_pdb', 'v4_naranjo_flat27']:
        p9 = marginalize_core(oof27[m])
        r9 = v2.score_core_probs(p9, y9_all, self_y_all, no_talk_all)
        bench9[m] = r9
        print(
            f'  {m:20s} | top1={r9["top1"]*100:5.2f}% | top3={r9["top3"]*100:5.2f}% | bal={r9["bal_acc"]*100:5.2f}% | '
            f'self1={r9.get("self_top1",0)*100:5.2f}% | notalk1={r9.get("no_talk_top1",0)*100:5.2f}% | LL9={r9["log_loss"]:.4f}'
        )

    # Paired creator-bootstrap: v4_naranjo_pdb vs claude_v2_k50 and vs v31_core_first on N=881
    rng = np.random.default_rng(42)
    g_sub = g_all[sub_idx_all]
    u_c = np.unique(g_sub)
    c2i = defaultdict(list)
    for idx, g in enumerate(g_sub):
        c2i[g].append(idx)

    def boot_diff(P_a, P_b):
        ta1 = (P_a.argmax(1) == ys_idx).astype(float)
        tb1 = (P_b.argmax(1) == ys_idx).astype(float)
        ta3 = np.array([yi in np.argsort(-r)[:3] for r, yi in zip(P_a, ys_idx)], float)
        tb3 = np.array([yi in np.argsort(-r)[:3] for r, yi in zip(P_b, ys_idx)], float)
        lla = -np.log(np.clip(P_a[np.arange(Ns), ys_idx], 1e-12, 1.0))
        llb = -np.log(np.clip(P_b[np.arange(Ns), ys_idx], 1e-12, 1.0))
        d1, d3, dll = [], [], []
        for _ in range(1000):
            picks = rng.choice(u_c, size=len(u_c), replace=True)
            bi = np.array([i for c in picks for i in c2i[c]])
            d1.append(ta1[bi].mean() - tb1[bi].mean())
            d3.append(ta3[bi].mean() - tb3[bi].mean())
            dll.append(lla[bi].mean() - llb[bi].mean())
        return {
            'sub_top1': {'delta': round(float(np.mean(d1)), 4), 'ci95': [round(float(np.quantile(d1, 0.025)), 4), round(float(np.quantile(d1, 0.975)), 4)], 'p': round(float(np.mean(np.array(d1) <= 0)), 4)},
            'sub_top3': {'delta': round(float(np.mean(d3)), 4), 'ci95': [round(float(np.quantile(d3, 0.025)), 4), round(float(np.quantile(d3, 0.975)), 4)], 'p': round(float(np.mean(np.array(d3) <= 0)), 4)},
            'll_27': {'delta': round(float(np.mean(dll)), 4), 'ci95': [round(float(np.quantile(dll, 0.025)), 4), round(float(np.quantile(dll, 0.975)), 4)], 'p': round(float(np.mean(np.array(dll) >= 0)), 4)},
        }

    b_vs_cl = boot_diff(oof27['v4_naranjo_pdb'][sub_idx_all], oof27['claude_v2_k50'][sub_idx_all])
    b_vs_v31 = boot_diff(oof27['v4_naranjo_pdb'][sub_idx_all], oof27['v31_core_first'][sub_idx_all])
    print('\nPaired Bootstrap v4 Naranjo vs Claude v2 (N=881):', b_vs_cl)
    print('Paired Bootstrap v4 Naranjo vs v3.1 Core-First (N=881):', b_vs_v31)

    # Fit full-data v4 Naranjo production model
    tr_sub_all = np.where(has_sub)[0]
    tr_co_all = np.where(~has_sub)[0]
    full_hlr_f = HierarchicalNaranjoLR(reg_core=30.0, reg_sub=70.0, core_only_weight=0.75).fit(
        X_f_all, Y27_blend_all, has_sub, Y9_all, w_all
    )
    full_hlr_p = HierarchicalNaranjoLR(reg_core=18.0, reg_sub=45.0, core_only_weight=0.75).fit(
        X_ps_all, Y27_blend_all, has_sub, Y9_all, w_all
    )
    full_ng14 = NaranjoGaussian27(k=14.0, lam=0.0, cap=2.6, shape=True, temper=True).fit(
        X_p_all[tr_sub_all], y27_all[tr_sub_all], Y27_blend_all[tr_sub_all], X_p_all[tr_co_all], y9_all[tr_co_all]
    )
    full_ng14_th = NaranjoGaussian27(k=14.0, lam=0.35, cap=2.6, shape=True, temper=True).fit(
        X_p_all[tr_sub_all], y27_all[tr_sub_all], Y27_blend_all[tr_sub_all], X_p_all[tr_co_all], y9_all[tr_co_all]
    )
    full_et27 = ExtraTreesClassifier(
        n_estimators=500, max_depth=13, min_samples_leaf=3, random_state=42, n_jobs=-1
    ).fit(X_f_all[tr_sub_all], y27_all[tr_sub_all], sample_weight=w_all[tr_sub_all])
    prior27 = (np.bincount(y27_all[tr_sub_all], minlength=27).astype(np.float64) + 1.0) / (Ns + 27.0)

    out_pkl = ROOT / 'data/stage2/big5_ennea_v4_naranjo_model.pkl'
    out_pkl.write_bytes(pickle.dumps({
        'version': '4.0-naranjo',
        'n_core': N_all, 'n_sub': Ns,
        'facets': FACETS, 'domains': DOMAINS, 'subtypes': SUBTYPES, 'cores': CORES, 'inst': INST,
        'prior_27': prior27,
        'weights': [0.45, 0.35, 0.20],
        'hier_lr_f': full_hlr_f,
        'hier_lr_p': full_hlr_p,
        'naranjo_g27': full_ng14,
        'naranjo_g27_theory': full_ng14_th,
        'flat_power': 0.70,
    }))

    out_json = ROOT / 'data/stage2/big5_ennea_v4_naranjo_results.json'
    out_json.write_text(json.dumps({
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'n_core': N_all, 'n_sub': Ns,
        'bench27': bench27,
        'bench9_all1278': bench9,
        'bootstrap_vs_claude_v2': b_vs_cl,
        'bootstrap_vs_v31': b_vs_v31,
        'seconds': round(time.time() - t0, 1),
    }, indent=2), encoding='utf-8')
    print(f'\nSaved {out_pkl} & {out_json} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
