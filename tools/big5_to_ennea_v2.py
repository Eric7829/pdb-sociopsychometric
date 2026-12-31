"""Big Five (IPIP-NEO-120) -> Enneagram Core (9) & Instinctual Subtype (27) v2 Benchmark & Model.

Rebuilds and upgrades Claude's Oct 2025 Big Five -> Enneagram model (`subtype_model.py` + `ennea_report.py`)
across ALL complete profiles in `data/pdb-top.duckdb` (~1,278 cores / ~881 27-subtypes vs old 727 / 703).

Features strictly creator-grouped stratified 5-fold CV (zero creator leakage), soft-crowd-vote
training, leak-control evaluation (profiles with zero Enneagram vocabulary), self-vote evaluation
(creator's own confirmed Enneagram/instinct badge), and head-to-head comparison against:
  - Claude's original v2 Ledoit-Wolf Gaussian model (on both old and expanded data)
  - Regularized Shrinkage QDA (per-core covariance blended with shared Ledoit-Wolf)
  - Soft-Target Multinomial Logistic Regression (probit facets + shape + domain interactions)
  - Soft-Target Residual MLP (PyTorch, cosine LR, dropout, weight decay)
  - Calibrated Stacking Ensemble (v3)

Outputs:
  data/stage2/big5_ennea_v2_results.json
  data/stage2/big5_ennea_v2_model.pkl
"""
from __future__ import annotations
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time
import duckdb
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from scipy.stats import kruskal, mannwhitneyu, norm
from sklearn.covariance import LedoitWolf
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from ennea_compare import bh
from so5_big5 import SLOAN, cohen_d, first_instinct
from subtype_model import COUNTER, FACETS, NAMES, SUBTYPES, THEORY, Model as ClaudeGaussian, probit

CORES = '123456789'
INST = ('sp', 'so', 'sx')
DOMAINS = ('O', 'C', 'E', 'A', 'N')
ENNEA_TALK = re.compile(
    r'ennea|\b[1-9]w[1-9]\b|\btype [1-9]\b|tritype|trifix|\b(sp|so|sx)[ /-]?(sp|so|sx|[1-9])\b|instinct', re.I
)


def kruskal_eps(groups):
    groups = [g for g in groups if len(g) >= 3]
    n = sum(len(g) for g in groups)
    H, p = kruskal(*groups)
    return {'H': round(float(H), 2), 'p': float(p), 'eps2': round(float((H - len(groups) + 1) / (n - len(groups))), 3)}


def build_features(fac_pct: np.ndarray, dom_pct: np.ndarray) -> np.ndarray:
    """Rich Big Five feature matrix from IPIP-NEO-120 percentiles ONLY (zero text / zero MBTI)."""
    pf = probit(fac_pct)                              # [N, 30]
    pf_shape = pf - pf.mean(axis=1, keepdims=True)    # [N, 30] within-person centered (kills PDB N/O bias!)
    pd = probit(dom_pct)                              # [N, 5] O, C, E, A, N
    pd_shape = pd - pd.mean(axis=1, keepdims=True)    # [N, 5]
    # Pairwise domain interactions (10) + squared terms (5)
    inter = []
    for i in range(5):
        for j in range(i + 1, 5):
            inter.append(pd[:, i] * pd[:, j])
    inter = np.stack(inter, axis=1)                   # [N, 10]
    sq = pd ** 2                                      # [N, 5]
    # Facet dispersion per domain (within-domain std across its 6 facets -> captures conflicted/countertype profiles!)
    # FACETS order is N1..6, E1..6, O1..6, A1..6, C1..6
    d_std = np.stack([pf[:, i * 6:(i + 1) * 6].std(axis=1) for i in range(5)], axis=1)  # [N, 5]
    return np.hstack([pf, pf_shape, pd, pd_shape, inter, sq, d_std]).astype(np.float64)


class SoftMultinomialLR:
    """L2-regularized multinomial logistic regression trained directly on soft vote distributions."""
    def __init__(self, reg: float = 12.0, class_balance: bool = False):
        self.reg = reg
        self.class_balance = class_balance

    def fit(self, X: np.ndarray, Y_soft: np.ndarray, w: np.ndarray):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        N, D = Xs.shape
        K = Y_soft.shape[1]
        sw = w.copy().astype(np.float64)
        if self.class_balance:
            cls_mass = np.clip(Y_soft.sum(axis=0), 1.0, None)
            cw = (cls_mass.sum() / (K * cls_mass))
            Y_eff = Y_soft * cw[None, :]
            Y_eff = Y_eff / np.clip(Y_eff.sum(axis=1, keepdims=True), 1e-12, None)
        else:
            Y_eff = Y_soft
        sw = sw / sw.mean()

        def obj(theta):
            W = theta[:D * K].reshape(D, K)
            b = theta[D * K:]
            Z = Xs @ W + b[None, :]
            Z -= Z.max(axis=1, keepdims=True)
            lse = np.log(np.exp(Z).sum(axis=1, keepdims=True))
            logP = Z - lse
            P = np.exp(logP)
            loss = -(sw[:, None] * Y_eff * logP).sum() / N + 0.5 * self.reg / N * (W * W).sum()
            diff = (P - Y_eff) * (sw[:, None] / N)
            gW = Xs.T @ diff + (self.reg / N) * W
            gb = diff.sum(axis=0)
            return float(loss), np.concatenate([gW.ravel(), gb])

        x0 = np.zeros(D * K + K, dtype=np.float64)
        res = minimize(obj, x0, jac=True, method='L-BFGS-B', options={'maxiter': 500, 'ftol': 1e-10})
        self.W = res.x[:D * K].reshape(D, K)
        self.b = res.x[D * K:]
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self.scaler.transform(X)
        return softmax(Xs @ self.W + self.b[None, :], axis=1)


class ShrinkageQDA:
    """Regularized QDA over probit facets + shape: blends per-core covariance with Ledoit-Wolf shared covariance."""
    def __init__(self, gamma: float = 0.25, shape: bool = True, flat_prior: bool = False):
        self.gamma = gamma
        self.shape = shape
        self.flat_prior = flat_prior

    def _prep(self, X: np.ndarray) -> np.ndarray:
        return X - X.mean(axis=1, keepdims=True) if self.shape else X

    def fit(self, X_probit: np.ndarray, y: np.ndarray, Y_soft: np.ndarray | None = None):
        X = self._prep(X_probit)
        N, D = X.shape
        K = 9
        self.mu = np.zeros((K, D))
        self.priors = np.zeros(K)
        res = np.zeros_like(X)
        for c in range(K):
            if Y_soft is not None:
                wc = Y_soft[:, c]
                self.mu[c] = (X * wc[:, None]).sum(0) / max(wc.sum(), 1e-6)
                self.priors[c] = (wc.sum() + 1.0) / (N + K)
            else:
                m = (y == c)
                self.mu[c] = X[m].mean(0)
                self.priors[c] = (m.sum() + 1.0) / (N + K)
        for i in range(N):
            res[i] = X[i] - self.mu[y[i]]
        shared_cov = LedoitWolf().fit(res).covariance_
        self.prec = []
        self.logdet = []
        for c in range(K):
            m = (y == c)
            if m.sum() > 8:
                rc = X[m] - self.mu[c]
                ccov = LedoitWolf().fit(rc).covariance_
                # Empirical Bayes shrinkage toward shared covariance by sample size
                eff_g = self.gamma * (m.sum() / (m.sum() + 40.0))
                cov = (1.0 - eff_g) * shared_cov + eff_g * ccov
            else:
                cov = shared_cov
            sign, ld = np.linalg.slogdet(cov)
            self.prec.append(np.linalg.inv(cov))
            self.logdet.append(float(ld))
        return self

    def predict_proba(self, X_probit: np.ndarray) -> np.ndarray:
        X = self._prep(X_probit)
        N = len(X)
        L = np.zeros((N, 9))
        for c in range(9):
            d = X - self.mu[c]
            maha = np.einsum('ij,jk,ik->i', d, self.prec[c], d)
            L[:, c] = -0.5 * (maha + self.logdet[c]) + (0.0 if self.flat_prior else math.log(self.priors[c]))
        return softmax(L, axis=1)


class SoftResMLP:
    """Compact PyTorch Residual MLP trained on soft Enneagram vote distributions with cosine LR + dropout."""
    def __init__(self, hidden: int = 128, epochs: int = 140, lr: float = 2e-3, wd: float = 4e-2, seed: int = 0):
        self.hidden = hidden; self.epochs = epochs; self.lr = lr; self.wd = wd; self.seed = seed

    def fit(self, X: np.ndarray, Y_soft: np.ndarray, w: np.ndarray):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler = StandardScaler().fit(X)
        Xs = torch.tensor(self.scaler.transform(X), dtype=torch.float32)
        Ys = torch.tensor(Y_soft, dtype=torch.float32)
        Ws = torch.tensor(w / w.mean(), dtype=torch.float32)
        D, K = Xs.shape[1], Ys.shape[1]

        class Net(nn.Module):
            def __init__(self, d, h, k):
                super().__init__()
                self.in_l = nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.35))
                self.blk = nn.Sequential(nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.35), nn.Linear(h, h))
                self.ln = nn.LayerNorm(h)
                self.out = nn.Linear(h, k)
            def forward(self, x):
                z = self.in_l(x)
                return self.out(self.ln(z + self.blk(z)))

        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.dev = dev
        self.net = Net(D, self.hidden, K).to(dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        Xt, Yt, Wt = Xs.to(dev), Ys.to(dev), Ws.to(dev)
        self.net.train()
        bs = 128
        for ep in range(self.epochs):
            perm = torch.randperm(len(Xt), device=dev)
            for s in range(0, len(Xt), bs):
                idx = perm[s:s + bs]
                # Mild Gaussian feature noise regularization (like NEFTune for tabular!)
                xb = Xt[idx] + 0.08 * torch.randn_like(Xt[idx])
                logits = self.net(xb)
                ce = -(Yt[idx] * F.log_softmax(logits, dim=-1)).sum(dim=-1)
                loss = (ce * Wt[idx]).sum() / Wt[idx].sum()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        self.net.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = torch.tensor(self.scaler.transform(X), dtype=torch.float32, device=self.dev)
        return torch.softmax(self.net(Xs), dim=-1).cpu().numpy()


def score_core_probs(P: np.ndarray, y: np.ndarray, self_y: np.ndarray, no_talk: np.ndarray) -> dict:
    top = np.argsort(-P, axis=1)
    top1 = float(np.mean(top[:, 0] == y))
    top2 = float(np.mean([yi in t[:2] for t, yi in zip(top, y)]))
    top3 = float(np.mean([yi in t[:3] for t, yi in zip(top, y)]))
    bal = float(balanced_accuracy_score(y, top[:, 0]))
    ll = float(log_loss(y, np.clip(P, 1e-6, 1.0), labels=list(range(9))))
    out = {
        'top1': round(top1, 4), 'top2': round(top2, 4), 'top3': round(top3, 4),
        'bal_acc': round(bal, 4), 'log_loss': round(ll, 4),
    }
    ms = self_y >= 0
    if ms.any():
        out['self_n'] = int(ms.sum())
        out['self_top1'] = round(float(np.mean(top[ms, 0] == self_y[ms])), 4)
        out['self_top3'] = round(float(np.mean([yi in t[:3] for t, yi in zip(top[ms], self_y[ms])])), 4)
    if no_talk.any():
        out['no_talk_n'] = int(no_talk.sum())
        out['no_talk_top1'] = round(float(np.mean(top[no_talk, 0] == y[no_talk])), 4)
        out['no_talk_top3'] = round(float(np.mean([yi in t[:3] for t, yi in zip(top[no_talk], y[no_talk])])), 4)
        out['no_talk_bal'] = round(float(balanced_accuracy_score(y[no_talk], top[no_talk, 0])), 4)
    # Per-core recall
    out['per_core_recall'] = {CORES[c]: round(float(np.mean(top[y == c, 0] == c)), 3) for c in range(9) if (y == c).any()}
    return out


def load_all(db_path: Path):
    con = duckdb.connect(str(db_path), read_only=True)
    sample_map = dict(con.execute("SELECT profile_num, coalesce(sample,'top') FROM crawl_queue").fetchall())
    creator_map = dict(con.execute("SELECT profile_num, coalesce(creator_id, 'p:'||cast(profile_num as varchar)) FROM profiles WHERE complete").fetchall())

    # Raw text check for Enneagram talk (leak control across text_segments + user_posts)
    raw_txt = defaultdict(list)
    for n, t in con.execute("SELECT profile_num, raw_text FROM text_segments").fetchall():
        if t: raw_txt[n].append(t)
    for n, t in con.execute("SELECT profile_num, raw_text FROM user_posts").fetchall():
        if t: raw_txt[n].append(t)

    # Vote distributions
    ennea_cnt, ennea_self, inst_dom, inst_self, sloan_map, mbti_map = {}, {}, {}, {}, {}, {}
    for n, sysn, cnt_j, ev_j, sv_st, tot, elig in con.execute(
        "SELECT profile_num, system_name, vote_counts_json, evidence_json, self_vote_status, total_system_votes, training_eligible FROM vote_distributions"
    ).fetchall():
        if not cnt_j: continue
        cnt = json.loads(cnt_j)
        if sysn == 'ENNEAGRAM' and elig:
            vec = np.zeros(9)
            for k, v in cnt.items():
                if k and k[0] in CORES: vec[int(k[0]) - 1] += v
            if vec.sum() >= 10:
                ennea_cnt[n] = (vec, int(vec.sum()))
        if sysn == 'ENNEAGRAM' and sv_st == 'SUBTRACTED':
            labs = [e['label'] for e in json.loads(ev_j or '[]') if e.get('confirmed') and e.get('label')]
            if labs and labs[0][0] in CORES:
                ennea_self[n] = int(Counter(labs).most_common(1)[0][0][0]) - 1
        if sysn == 'INSTINCT' and elig:
            fi = first_instinct(cnt)
            if fi in INST: inst_dom[n] = fi
        if sysn == 'INSTINCT' and sv_st == 'SUBTRACTED':
            labs = [e['label'] for e in json.loads(ev_j or '[]') if e.get('confirmed') and e.get('label')]
            if labs:
                lab = Counter(labs).most_common(1)[0][0][:2].lower()
                if lab in INST: inst_self[n] = lab
        if sysn == 'BIG5_SLOAN' and (tot or 0) >= 10:
            t = sum(cnt.values())
            sloan_map[n] = [sum(v for code, v in cnt.items() if len(code) == 5 and code[i] == ch) / t for k, (i, ch) in ((k, SLOAN[k]) for k in DOMAINS)]
        if sysn == 'MBTI' and elig and cnt:
            mbti_map[n] = max(cnt.items(), key=lambda kv: kv[1])[0]

    # DeepSeek Stage 3 IPIP-NEO-120 domains + 30 facets (prefer latest seed=0)
    dom_pct, fac_pct = {}, {}
    for n, dj, fj in con.execute("""
        SELECT r.profile_num, e.ipip_domains_json, e.ipip_facets_json
        FROM agent_runs r JOIN psychometric_evaluations e ON e.run_id=r.run_id
        WHERE r.complete AND r.prompt_version='stage3-v1' AND r.model='deepseek/deepseek-v4-flash'
          AND r.text_view IN ('raw', 'raw_clean')
        ORDER BY r.seed, r.finished_at DESC NULLS LAST, r.run_id DESC
    """).fetchall():
        if n not in dom_pct and dj and fj:
            d = json.loads(dj); f = json.loads(fj)
            dom_pct[n] = [float(d[k]['percentile']) for k in DOMAINS]
            fac_pct[n] = [float(f[k]['percentile']) for k in FACETS]
    con.close()

    rows = []
    for n in sorted(set(ennea_cnt) & set(fac_pct)):
        vec, tot = ennea_cnt[n]
        talk = bool(ENNEA_TALK.search(' '.join(raw_txt.get(n, []))))
        rows.append({
            'id': n,
            'sample': sample_map.get(n, 'top'),
            'creator': creator_map.get(n, f'p:{n}'),
            'core': int(vec.argmax()),
            'soft9': vec / vec.sum(),
            'ennea_n': tot,
            'self_core': ennea_self.get(n, -1),
            'inst': inst_dom.get(n),
            'self_inst': inst_self.get(n),
            'dom_pct': dom_pct[n],
            'fac_pct': fac_pct[n],
            'sloan': sloan_map.get(n),
            'mbti': mbti_map.get(n),
            'talk': talk,
        })
    return rows


def main():
    t0 = time.time()
    rows = load_all(ROOT / 'data/pdb-top.duckdb')
    N = len(rows)
    dom_pct = np.array([r['dom_pct'] for r in rows], float)
    fac_pct = np.array([r['fac_pct'] for r in rows], float)
    X_probit = probit(fac_pct)
    X_feat = build_features(fac_pct, dom_pct)
    y = np.array([r['core'] for r in rows], int)
    Y_soft = np.array([r['soft9'] for r in rows], float)
    w_votes = np.array([min(math.log1p(r['ennea_n']) / math.log(40.0), 1.5) for r in rows], float)
    self_y = np.array([r['self_core'] for r in rows], int)
    no_talk = np.array([not r['talk'] for r in rows], bool)
    groups = np.array([r['creator'] for r in rows])
    is_old = np.array([r['sample'] in ('top', 'top2', 'es') for r in rows], bool)

    print(f'Loaded N={N} profiles with DeepSeek IPIP-NEO-120 + Crowd Enneagram (old={is_old.sum()}, new={(~is_old).sum()}, no_talk={no_talk.sum()}, self_core={(self_y>=0).sum()})', flush=True)

    # ===== 1. Updated Core Big Five Fingerprint & Kruskal-Wallis Statistics =====
    all_names = list(DOMAINS) + list(FACETS)
    X_all_pct = np.hstack([dom_pct, fac_pct])
    kw_all = {k: kruskal_eps([X_all_pct[y == c, j] for c in range(9)]) for j, k in enumerate(all_names)}
    kw_notalk = {k: kruskal_eps([X_all_pct[(y == c) & no_talk, j] for c in range(9)]) for j, k in enumerate(all_names)}
    core_means = {
        CORES[c]: {'n': int((y == c).sum()), **{d: round(float(dom_pct[y == c, j].mean()), 1) for j, d in enumerate(DOMAINS)}}
        for c in range(9)
    }
    # Signature facets (BH-corrected core vs rest)
    sig_rows = []
    for c in range(9):
        m = (y == c)
        for j, k in enumerate(all_names):
            sig_rows.append([CORES[c], k, float(X_all_pct[m, j].mean()), float(cohen_d(X_all_pct[m, j], X_all_pct[~m, j])),
                             float(mannwhitneyu(X_all_pct[m, j], X_all_pct[~m, j]).pvalue)])
    qs = bh([r[4] for r in sig_rows])
    sig_by_core = defaultdict(list)
    for (c, k, mean_v, d_v, _), qv in zip(sig_rows, qs):
        if qv < 0.05:
            sig_by_core[c].append({'scale': k, 'name': NAMES.get(k, k), 'mean': round(mean_v, 1), 'd': round(d_v, 2), 'q': round(float(qv), 4)})
    for c in sig_by_core:
        sig_by_core[c].sort(key=lambda r: -abs(r['d']))

    # ===== 2. Head-to-Head 9-Core Prediction Benchmark (Creator-Grouped 5-Fold CV x 5 repeats) =====
    REPS = 5
    model_names = ['logreg_5dom', 'claude_gauss_v2', 'shrinkage_qda', 'soft_logreg', 'soft_mlp', 'et_hgb', 'ens_v3', 'ens_v3_flat']
    oof_probs = {m: np.zeros((N, 9), float) for m in model_names}

    # Precompute PDB class priors for flat-prior de-biasing
    for rep in range(REPS):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + rep)
        P_rep = {m: np.zeros((N, 9), float) for m in model_names}
        for tr, te in sgkf.split(X_feat, y, groups):
            # M1: 5 domains logistic regression (Claude's ennea_report baseline)
            sc5 = StandardScaler().fit(dom_pct[tr])
            lr5 = LogisticRegression(C=0.5, max_iter=2000).fit(sc5.transform(dom_pct[tr]), y[tr])
            P_rep['logreg_5dom'][te] = lr5.predict_proba(sc5.transform(dom_pct[te]))

            # M2: Claude's shared-covariance Ledoit-Wolf Gaussian on 30 probit facets + shape
            qg_shared = ShrinkageQDA(gamma=0.0, shape=True, flat_prior=False).fit(X_probit[tr], y[tr])
            P_rep['claude_gauss_v2'][te] = qg_shared.predict_proba(X_probit[te])

            # M3: Regularized Shrinkage QDA (per-core covariance + soft-vote means + shape)
            sqda = ShrinkageQDA(gamma=0.35, shape=True, flat_prior=False).fit(X_probit[tr], y[tr], Y_soft[tr])
            P_rep['shrinkage_qda'][te] = sqda.predict_proba(X_probit[te])

            # M4: Soft-Target Multinomial Logistic Regression on rich Big5 features
            slr = SoftMultinomialLR(reg=28.0, class_balance=False).fit(X_feat[tr], Y_soft[tr], w_votes[tr])
            P_rep['soft_logreg'][te] = slr.predict_proba(X_feat[te])

            # M5: Soft-Target Residual MLP (PyTorch)
            mlp = SoftResMLP(hidden=128, epochs=130, lr=2e-3, wd=5e-2, seed=100 * rep + int(te[0])).fit(X_feat[tr], Y_soft[tr], w_votes[tr])
            P_rep['soft_mlp'][te] = mlp.predict_proba(X_feat[te])

            # M6: Tree ensemble (ExtraTrees + HistGradientBoosting)
            et = ExtraTreesClassifier(n_estimators=300, max_depth=12, min_samples_leaf=4, random_state=42 + rep, n_jobs=-1).fit(X_feat[tr], y[tr], sample_weight=w_votes[tr])
            hgb = HistGradientBoostingClassifier(max_iter=150, max_depth=4, learning_rate=0.04, l2_regularization=5.0, random_state=42 + rep).fit(X_feat[tr], y[tr], sample_weight=w_votes[tr])
            P_rep['et_hgb'][te] = 0.55 * et.predict_proba(X_feat[te]) + 0.45 * hgb.predict_proba(X_feat[te])

            # M7: v3 Ensemble (geometric / log-prob blend of SoftLogReg + SoftMLP + ShrinkageQDA + Trees)
            def lpool(ps, ws):
                acc = sum(wi * np.log(np.clip(pi, 1e-6, 1.0)) for pi, wi in zip(ps, ws))
                return softmax(acc, axis=1)
            p_ens = lpool(
                [P_rep['soft_logreg'][te], P_rep['soft_mlp'][te], P_rep['shrinkage_qda'][te], P_rep['et_hgb'][te]],
                [0.35, 0.30, 0.25, 0.10],
            )
            P_rep['ens_v3'][te] = p_ens

            # M8: Flat-prior v3 (divides out PDB class prior -> fair general-pop / balanced recall!)
            tr_prior = np.clip((Y_soft[tr].sum(0) + 1.0) / (len(tr) + 9.0), 1e-4, 1.0)
            p_flat = p_ens / (tr_prior[None, :] ** 0.75)
            P_rep['ens_v3_flat'][te] = p_flat / p_flat.sum(axis=1, keepdims=True)

        for m in model_names:
            oof_probs[m] += P_rep[m] / REPS

    core_bench = {}
    for m in model_names:
        core_bench[m] = score_core_probs(oof_probs[m], y, self_y, no_talk)
        print(f'  {m:18s} | top1={core_bench[m]["top1"]*100:5.2f}% | top2={core_bench[m]["top2"]*100:5.2f}% | top3={core_bench[m]["top3"]*100:5.2f}% | bal={core_bench[m]["bal_acc"]*100:5.2f}% | self1={core_bench[m].get("self_top1",0)*100:5.2f}% | notalk1={core_bench[m].get("no_talk_top1",0)*100:5.2f}% | LL={core_bench[m]["log_loss"]:.4f}', flush=True)

    # Also compare v3 on OLD slice (top+top2+es) vs NEW profiles (top3+bal)
    core_old_vs_new = {
        'old_slice_n': int(is_old.sum()),
        'new_slice_n': int((~is_old).sum()),
        'claude_on_old': score_core_probs(oof_probs['claude_gauss_v2'][is_old], y[is_old], self_y[is_old], no_talk[is_old]),
        'ens_v3_on_old': score_core_probs(oof_probs['ens_v3'][is_old], y[is_old], self_y[is_old], no_talk[is_old]),
        'ens_v3_on_new': score_core_probs(oof_probs['ens_v3'][~is_old], y[~is_old], self_y[~is_old], no_talk[~is_old]),
    }

    # Paired creator-bootstrap 95% CI: ens_v3 vs claude_gauss_v2
    rng = np.random.default_rng(42)
    u_creators = np.unique(groups)
    c_to_idx = defaultdict(list)
    for i, g in enumerate(groups): c_to_idx[g].append(i)
    deltas_t1, deltas_t3, deltas_bal, deltas_ll = [], [], [], []
    p_v3, p_cl = oof_probs['ens_v3'], oof_probs['claude_gauss_v2']
    t1_v3 = (p_v3.argmax(1) == y).astype(float)
    t1_cl = (p_cl.argmax(1) == y).astype(float)
    t3_v3 = np.array([yi in np.argsort(-row)[:3] for row, yi in zip(p_v3, y)], float)
    t3_cl = np.array([yi in np.argsort(-row)[:3] for row, yi in zip(p_cl, y)], float)
    ll_v3 = -np.log(np.clip(p_v3[np.arange(N), y], 1e-6, 1.0))
    ll_cl = -np.log(np.clip(p_cl[np.arange(N), y], 1e-6, 1.0))
    for _ in range(1000):
        picks = rng.choice(u_creators, size=len(u_creators), replace=True)
        b_idx = np.array([i for c in picks for i in c_to_idx[c]])
        deltas_t1.append(t1_v3[b_idx].mean() - t1_cl[b_idx].mean())
        deltas_t3.append(t3_v3[b_idx].mean() - t3_cl[b_idx].mean())
        deltas_ll.append(ll_v3[b_idx].mean() - ll_cl[b_idx].mean())
    bootstrap = {
        'v3_minus_claude_top1': {'delta': round(float(np.mean(deltas_t1)), 4), 'ci95': [round(float(np.quantile(deltas_t1, 0.025)), 4), round(float(np.quantile(deltas_t1, 0.975)), 4)], 'p': round(float(np.mean(np.array(deltas_t1) <= 0)), 4)},
        'v3_minus_claude_top3': {'delta': round(float(np.mean(deltas_t3)), 4), 'ci95': [round(float(np.quantile(deltas_t3, 0.025)), 4), round(float(np.quantile(deltas_t3, 0.975)), 4)], 'p': round(float(np.mean(np.array(deltas_t3) <= 0)), 4)},
        'v3_minus_claude_logloss': {'delta': round(float(np.mean(deltas_ll)), 4), 'ci95': [round(float(np.quantile(deltas_ll, 0.025)), 4), round(float(np.quantile(deltas_ll, 0.975)), 4)], 'p': round(float(np.mean(np.array(deltas_ll) >= 0)), 4)},
    }

    # ===== 3. Updated 27-Subtype Model Benchmark (N=881) =====
    sub_rows = [r for r in rows if r['inst'] in INST]
    Ns = len(sub_rows)
    Xs_p = probit(np.array([r['fac_pct'] for r in sub_rows], float))
    Xs_f = build_features(np.array([r['fac_pct'] for r in sub_rows], float), np.array([r['dom_pct'] for r in sub_rows], float))
    ys_str = np.array([CORES[r['core']] + r['inst'] for r in sub_rows])
    ys_idx = np.array([SUBTYPES.index(s) for s in ys_str])
    ys_core = np.array([r['core'] for r in sub_rows])
    gs = np.array([r['creator'] for r in sub_rows])
    self_sc = np.array([r['self_core'] for r in sub_rows], int)
    self_si = np.array([r['self_inst'] for r in sub_rows], dtype=object)

    P_sub_cl = np.zeros((Ns, 27))
    P_sub_v3 = np.zeros((Ns, 27))
    for rep in range(REPS):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=99 + rep)
        p_cl_r = np.zeros((Ns, 27))
        p_v3_r = np.zeros((Ns, 27))
        for tr, te in sgkf.split(Xs_p, ys_core, gs):
            # Claude v2 Gaussian (shape + per-core pool k=50 + off-map tempering)
            m_cl = ClaudeGaussian(k=50, pool='core', shape=True, temper=True).fit(Xs_p[tr], ys_str[tr])
            p_cl = m_cl.proba(Xs_p[te])
            p_cl_r[te] = p_cl

            # v3 Hybrid 27-Subtype: factorize P(core, inst) = P_v3(core) * P_cond(inst | core, Big5)
            # Combine Claude's per-core Gaussian P(inst | core, x) with our stronger v3 Core posterior!
            Y_tr_soft = np.array([sub_rows[i]['soft9'] for i in tr])
            w_tr = np.array([min(math.log1p(sub_rows[i]['ennea_n']) / math.log(40.0), 1.5) for i in tr])
            slr = SoftMultinomialLR(reg=28.0).fit(Xs_f[tr], Y_tr_soft, w_tr)
            mlp = SoftResMLP(hidden=128, epochs=120, lr=2e-3, wd=5e-2, seed=200 * rep + int(te[0])).fit(Xs_f[tr], Y_tr_soft, w_tr)
            sqda = ShrinkageQDA(gamma=0.35, shape=True).fit(Xs_p[tr], ys_core[tr], Y_tr_soft)
            p_core_v3 = softmax(0.40 * np.log(np.clip(slr.predict_proba(Xs_f[te]), 1e-6, 1.0))
                                + 0.35 * np.log(np.clip(mlp.predict_proba(Xs_f[te]), 1e-6, 1.0))
                                + 0.25 * np.log(np.clip(sqda.predict_proba(Xs_p[te]), 1e-6, 1.0)), axis=1)
            # Extract within-core conditional P(inst | core, x) from Claude Gaussian v2
            p_sub = np.zeros_like(p_cl)
            for c_i in range(9):
                cols = [c_i * 3 + k for k in range(3)]
                p_cond = p_cl[:, cols]
                p_cond = p_cond / np.clip(p_cond.sum(axis=1, keepdims=True), 1e-12, None)
                p_sub[:, cols] = p_core_v3[:, c_i:c_i + 1] * p_cond
            p_v3_r[te] = p_sub
        P_sub_cl += p_cl_r / REPS
        P_sub_v3 += p_v3_r / REPS

    def eval_sub(P):
        top = np.argsort(-P, axis=1)
        p_core = np.stack([P[:, c * 3:(c + 1) * 3].sum(1) for c in range(9)], axis=1)
        p_inst = np.stack([P[:, [c * 3 + i for c in range(9)]].sum(1) for i in range(3)], axis=1)
        ct = np.isin(ys_str, COUNTER)
        mc = self_sc >= 0
        mi = np.array([x in INST for x in self_si], bool)
        return {
            'n': Ns,
            'subtype_top1': round(float(np.mean(top[:, 0] == ys_idx)), 4),
            'subtype_top3': round(float(np.mean([i in t[:3] for t, i in zip(top, ys_idx)])), 4),
            'core_top1': round(float(np.mean(p_core.argmax(1) == ys_core)), 4),
            'core_top3': round(float(np.mean([c in np.argsort(-row)[:3] for row, c in zip(p_core, ys_core)])), 4),
            'log_loss': round(float(-np.mean(np.log(np.clip(P[np.arange(Ns), ys_idx], 1e-12, 1.0)))), 4),
            'countertype_top3': round(float(np.mean([i in t[:3] for t, i in zip(top[ct], ys_idx[ct])])), 4),
            'self_core_top1': round(float(np.mean(p_core[mc].argmax(1) == self_sc[mc])), 4) if mc.any() else None,
            'self_core_top3': round(float(np.mean([c in np.argsort(-row)[:3] for row, c in zip(p_core[mc], self_sc[mc])])), 4) if mc.any() else None,
            'self_inst_top1': round(float(np.mean([INST[i] == s for i, s in zip(p_inst[mi].argmax(1), self_si[mi])])), 4) if mi.any() else None,
        }

    sub_bench = {'claude_v2_on_881': eval_sub(P_sub_cl), 'v3_factorized_on_881': eval_sub(P_sub_v3)}
    print('\n27-Subtype Benchmark (N=881):')
    print('  Claude v2 Gaussian:', sub_bench['claude_v2_on_881'])
    print('  v3 Factorized:     ', sub_bench['v3_factorized_on_881'])

    # ===== 4. Fit Full-Data Production Big5 -> Enneagram v3 Model & Save =====
    full_slr = SoftMultinomialLR(reg=28.0).fit(X_feat, Y_soft, w_votes)
    full_mlp = SoftResMLP(hidden=128, epochs=130, lr=2e-3, wd=5e-2, seed=42).fit(X_feat, Y_soft, w_votes)
    full_sqda = ShrinkageQDA(gamma=0.35, shape=True).fit(X_probit, y, Y_soft)
    full_sub_g = ClaudeGaussian(k=50, pool='core', shape=True, temper=True).fit(Xs_p, ys_str)
    prior_9 = (Y_soft.sum(0) + 1.0) / (N + 9.0)

    out_model = ROOT / 'data/stage2/big5_ennea_v2_model.pkl'
    out_model.write_bytes(pickle.dumps({
        'version': 3, 'n_core': N, 'n_sub': Ns, 'facets': FACETS, 'domains': DOMAINS,
        'prior_9': prior_9, 'slr': full_slr, 'sqda': full_sqda, 'sub_gauss': full_sub_g,
        'mlp_state': {k: v.cpu() for k, v in full_mlp.net.state_dict().items()},
        'mlp_scaler': full_mlp.scaler,
    }))

    results = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'n_core': N, 'n_old': int(is_old.sum()), 'n_new': int((~is_old).sum()),
        'n_no_talk': int(no_talk.sum()), 'n_self_core': int((self_y >= 0).sum()), 'n_sub': Ns,
        'core_counts': {CORES[c]: int((y == c).sum()) for c in range(9)},
        'core_means': core_means,
        'kruskal_all': {k: kw_all[k] for k in DOMAINS},
        'kruskal_no_talk': {k: kw_notalk[k] for k in DOMAINS},
        'signature_facets': {c: sig_by_core[c][:8] for c in CORES},
        'core_benchmark': core_bench,
        'old_vs_new': core_old_vs_new,
        'bootstrap_v3_vs_claude': bootstrap,
        'subtype_benchmark': sub_bench,
        'seconds': round(time.time() - t0, 1),
    }
    out_json = ROOT / 'data/stage2/big5_ennea_v2_results.json'
    out_json.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(f'\nSaved {out_json} and {out_model} in {results["seconds"]}s', flush=True)


if __name__ == '__main__':
    main()
