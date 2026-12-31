"""Multi-task PDB-only fine-tuning benchmark (5-fold creator-grouped CV + zero-shot Essays Big Five).

Modes:
  baseline : exact production panel.py recipe + clean TF-IDF on unified 5 folds + Essays zero-shot
  train    : multi-task fine-tuning (encoder full-FT or causal LLM LoRA) on cleaned PDB chunks
  compare  : side-by-side table + paired creator-bootstrap 95% CIs vs production baseline

Strictly PDB-only training (top+top2); Essays (2,467 real human self-reports) is 100% untouched zero-shot eval.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import argparse
import copy
import json
import math
from pathlib import Path
import pickle
import random
import sys
import time
import duckdb
import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from pdb_ingest import panel
from pdb_ingest.encoder_text import clean

DATA_PKL = Path('data/stage2/clean_pdb_v1.pkl')
OUT_DIR = Path('data/stage2/finetune_exp')
LORA_TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')

LLM_PREFIX = (
    "Analyze the author's Big Five personality traits (Openness, Conscientiousness, Extraversion, "
    "Agreeableness, Neuroticism), MBTI cognitive preferences, and Enneagram core motivations from their writing:\n\n"
)
LLM_SUFFIX = "\n\nPsychological trait profile:"


def l2_np(X):
    X = np.asarray(X, dtype=float)
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.where(n == 0, 1, n)


def bal_acc(p, y):
    return float(np.mean([np.mean((p >= 0.5)[y == v] == v) for v in (0, 1) if (y == v).any()]))


def load_clean_data():
    raw = pickle.loads(DATA_PKL.read_bytes())
    profs = raw['profiles']
    # Keep top+top2 profiles that have at least one label and text
    ids = sorted(
        n for n, d in profs.items()
        if d['sample'] in ('top', 'top2') and (d['ipip'] is not None or d['mbti_modal'] is not None or d['ennea_modal'] is not None)
    )
    return ids, profs, raw['facet_keys']


def load_essays():
    p = str(Path('data/external/essays-big5') / '*.parquet').replace('\\', '/')
    rows = duckdb.connect().execute(f'SELECT O, C, E, A, "N", text FROM read_parquet(\'{p}\')').fetchall()
    y = np.array([[int(v) for v in r[:5]] for r in rows], dtype=int)
    texts = [clean(r[5], True) for r in rows]
    return texts, y


def eval_essays(preds, y):
    aucs = [float(roc_auc_score(y[:, k], preds[:, k])) for k in range(5)]
    accs = [float(np.mean((preds[:, k] > np.median(preds[:, k])) == y[:, k])) for k in range(5)]
    return {
        'mean_auc': round(float(np.mean(aucs)), 4),
        'mean_acc': round(float(np.mean(accs)), 4),
        'per_trait_auc': dict(zip('OCEAN', [round(x, 4) for x in aucs])),
        'per_trait_acc': dict(zip('OCEAN', [round(x, 4) for x in accs])),
    }


def eval_pdb_bundle(ids, profs, pred_dict, split_name='orig_crop'):
    """Score big5, mbti_letters, mbti_16, enneagram on unified top+top2 ids (plus English subset)."""
    res = {}
    ne = np.array([profs[n]['is_non_en'] for n in ids], dtype=bool)
    # 1. Big Five
    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], dtype=bool)
    if 'big5' in pred_dict and b5_m.any():
        Y = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], dtype=float)
        P = pred_dict['big5']
        for tag, m in [('all', b5_m), ('en', b5_m & ~ne), ('non_en', b5_m & ne)]:
            if m.sum() < 5:
                continue
            rs = [float(spearmanr(P[m, k], Y[m, k]).statistic) for k in range(5)]
            res[f'big5_{tag}'] = {'n': int(m.sum()), 'spearman': round(float(np.mean(rs)), 4), 'per_domain': dict(zip('OCEAN', [round(x, 4) for x in rs]))}

    # 2. Crowd MBTI letters & 16-type
    mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids], dtype=bool)
    if 'mbti_letters' in pred_dict and mb_m.any():
        Y4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], dtype=int)
        Y16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], dtype=int)
        PL = pred_dict['mbti_letters']
        P16 = pred_dict.get('mbti_16')
        for tag, m in [('all', mb_m), ('en', mb_m & ~ne), ('non_en', mb_m & ne)]:
            if m.sum() < 5:
                continue
            bals = [bal_acc(PL[m, k], Y4[m, k]) for k in range(4)]
            entry = {'n': int(m.sum()), 'letters_bal': round(float(np.mean(bals)), 4), 'per_letter': dict(zip(['EI', 'SN', 'TF', 'JP'], [round(x, 4) for x in bals]))}
            # 16-type from letters_to_types pooled with 16-type head (if present)
            LT = panel.letters_to_types(np, PL[m])
            if P16 is not None:
                w = 0.7 if 'crop' in split_name else 0.45
                Pcomb = panel.pool(np, LT, np.clip(P16[m], 1e-6, 1.0), w)
            else:
                Pcomb = LT
            top1 = Pcomb.argmax(1)
            entry['exact'] = round(float(np.mean(top1 == Y16[m])), 4)
            entry['top3'] = round(float(np.mean([t in np.argsort(-row)[:3] for row, t in zip(Pcomb, Y16[m])])), 4)
            res[f'mbti_{tag}'] = entry

    # 3. Crowd Enneagram core
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], dtype=bool)
    if 'ennea' in pred_dict and en_m.any():
        YE = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], dtype=int)
        PE = pred_dict['ennea']
        for tag, m in [('all', en_m), ('en', en_m & ~ne), ('non_en', en_m & ne)]:
            if m.sum() < 5:
                continue
            top1 = PE[m].argmax(1)
            rec = [float(np.mean(top1[YE[m] == c] == c)) for c in range(9) if (YE[m] == c).any()]
            res[f'ennea_{tag}'] = {'n': int(m.sum()), 'top1': round(float(np.mean(top1 == YE[m])), 4), 'macro_recall': round(float(np.mean(rec)), 4)}
    return res


def run_baseline():
    """Run exact production panel.py recipe AND clean TF-IDF on the exact unified 5 folds + Essays zero-shot."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ids, profs, _ = load_clean_data()
    N = len(ids)
    folds = np.array([profs[n]['fold'] for n in ids])
    assert (folds >= 0).all()

    # Production uses cached GTE vectors (where missing, fall back to zero vector and mark mask)
    has_gte = np.array([profs[n]['gte_vec'] is not None and profs[n]['crop_gte_vec'] is not None for n in ids])
    dim = 768
    Xg = l2_np([profs[n]['gte_vec'] if profs[n]['gte_vec'] is not None else np.zeros(dim) for n in ids])
    Qg = l2_np([profs[n]['crop_gte_vec'] if profs[n]['crop_gte_vec'] is not None else np.zeros(dim) for n in ids])
    D_orig = [profs[n]['orig_doc'] for n in ids]
    C_orig = [profs[n]['orig_crop'] for n in ids]
    D_clean = [profs[n]['clean_doc'] for n in ids]
    C_clean = [profs[n]['clean_crop'] for n in ids]

    # Essays texts + cached GTE embeddings if present (reuse essays_transformer_edit/original_vectors.npy!)
    e_texts, e_y = load_essays()
    e_vec_path = Path('data/stage2/essays_transformer_edit/original_vectors.npy')
    if e_vec_path.exists():
        Eg = l2_np(np.load(e_vec_path))
    else:
        raise FileNotFoundError(f'Missing {e_vec_path}')

    # Allocate OOF predictions for: prod (exact panel.py) and clean_tfidf (word 1-2 gram on clean_doc)
    def alloc():
        return {
            'big5': np.zeros((N, 5)),
            'mbti_letters': np.full((N, 4), 0.5),
            'mbti_16': np.full((N, 16), 1/16),
            'ennea': np.full((N, 9), 1/9),
        }
    prod = {k: alloc() for k in ('full', 'orig_crop')}
    ctf = {k: alloc() for k in ('full', 'orig_crop', 'clean_crop')}
    prod_essays = np.zeros((len(e_texts), 5))
    ctf_essays = np.zeros((len(e_texts), 5))

    b5_m = np.array([profs[n]['ipip'] is not None for n in ids])
    mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids])
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids])
    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], dtype=float)
    Y_m4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], dtype=int)
    Y_m16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], dtype=int)
    Y_en = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], dtype=int)
    alphas = np.logspace(-1, 4, 12)

    for f in range(5):
        tr = np.where((folds != f) & has_gte)[0]
        te = np.where(folds == f)[0]
        # 1. Big Five
        tr_b = tr[b5_m[tr]]
        tf_p = TfidfVectorizer(min_df=3, max_features=50000, sublinear_tf=True)
        Ztr_p = tf_p.fit_transform([D_orig[i] for i in tr_b])
        Zte_f = tf_p.transform([D_orig[i] for i in te]); Zte_c = tf_p.transform([C_orig[i] for i in te]); Ze_p = tf_p.transform(e_texts)
        sc = StandardScaler().fit(Xg[tr_b]); Etr = sc.transform(Xg[tr_b]); Ete_f = sc.transform(Xg[te]); Ete_c = sc.transform(Qg[te]); Ee = sc.transform(Eg)

        tf_c = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True)
        tr_bc = np.where((folds != f) & b5_m)[0]
        Ztr_c = tf_c.fit_transform([D_clean[i] for i in tr_bc])
        Zte_cf = tf_c.transform([D_clean[i] for i in te]); Zte_co = tf_c.transform([C_orig[i] for i in te]); Zte_cc = tf_c.transform([C_clean[i] for i in te]); Ze_c = tf_c.transform(e_texts)

        for k in range(5):
            mt = RidgeCV(alphas=alphas).fit(Ztr_p, Y_b5[tr_b, k])
            me = RidgeCV(alphas=alphas).fit(Etr, Y_b5[tr_b, k])
            prod['full']['big5'][te, k] = (mt.predict(Zte_f) + me.predict(Ete_f)) / 2
            prod['orig_crop']['big5'][te, k] = (mt.predict(Zte_c) + me.predict(Ete_c)) / 2
            prod_essays[:, k] += ((mt.predict(Ze_p) + me.predict(Ee)) / 2) / 5

            mc = RidgeCV(alphas=alphas).fit(Ztr_c, Y_b5[tr_bc, k])
            ctf['full']['big5'][te, k] = mc.predict(Zte_cf)
            ctf['orig_crop']['big5'][te, k] = mc.predict(Zte_co)
            ctf['clean_crop']['big5'][te, k] = mc.predict(Zte_cc)
            ctf_essays[:, k] += mc.predict(Ze_c) / 5

        # 2. Crowd MBTI
        tr_m = tr[mb_m[tr]]
        tf_p = TfidfVectorizer(min_df=3, max_features=50000, sublinear_tf=True)
        Ztr_p = tf_p.fit_transform([D_orig[i] for i in tr_m])
        Zte_f = tf_p.transform([D_orig[i] for i in te]); Zte_c = tf_p.transform([C_orig[i] for i in te])
        sc = StandardScaler().fit(Xg[tr_m]); Etr = sc.transform(Xg[tr_m]); Ete_f = sc.transform(Xg[te]); Ete_c = sc.transform(Qg[te])

        tf_c = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True)
        tr_mc = np.where((folds != f) & mb_m)[0]
        Ztr_c = tf_c.fit_transform([D_clean[i] for i in tr_mc])
        Zte_cf = tf_c.transform([D_clean[i] for i in te]); Zte_co = tf_c.transform([C_orig[i] for i in te]); Zte_cc = tf_c.transform([C_clean[i] for i in te])

        for k in range(4):
            mt = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_p, Y_m4[tr_m, k])
            me = LogisticRegression(C=panel.ENCODER_LETTER_C, max_iter=3000, class_weight='balanced').fit(Etr, Y_m4[tr_m, k])
            prod['full']['mbti_letters'][te, k] = (mt.predict_proba(Zte_f)[:, 1] + me.predict_proba(Ete_f)[:, 1]) / 2
            prod['orig_crop']['mbti_letters'][te, k] = (mt.predict_proba(Zte_c)[:, 1] + me.predict_proba(Ete_c)[:, 1]) / 2

            mc = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_c, Y_m4[tr_mc, k])
            ctf['full']['mbti_letters'][te, k] = mc.predict_proba(Zte_cf)[:, 1]
            ctf['orig_crop']['mbti_letters'][te, k] = mc.predict_proba(Zte_co)[:, 1]
            ctf['clean_crop']['mbti_letters'][te, k] = mc.predict_proba(Zte_cc)[:, 1]

        mt16 = LogisticRegression(C=4, max_iter=3000).fit(Ztr_p, Y_m16[tr_m])
        me16 = LogisticRegression(C=panel.ENCODER_TYPE_C, max_iter=3000).fit(Etr, Y_m16[tr_m])
        for name_, Zx, Ex in [('full', Zte_f, Ete_f), ('orig_crop', Zte_c, Ete_c)]:
            T16 = np.zeros((len(te), 16))
            T16[:, mt16.classes_] += mt16.predict_proba(Zx) / 2
            T16[:, me16.classes_] += me16.predict_proba(Ex) / 2
            prod[name_]['mbti_16'][te] = (T16 + 1e-4) / (T16 + 1e-4).sum(1, keepdims=True)
        mc16 = LogisticRegression(C=4, max_iter=3000).fit(Ztr_c, Y_m16[tr_mc])
        for name_, Zx in [('full', Zte_cf), ('orig_crop', Zte_co), ('clean_crop', Zte_cc)]:
            T16 = np.zeros((len(te), 16)); T16[:, mc16.classes_] = mc16.predict_proba(Zx)
            ctf[name_]['mbti_16'][te] = (T16 + 1e-4) / (T16 + 1e-4).sum(1, keepdims=True)

        # 3. Enneagram
        tr_e = tr[en_m[tr]]
        tf_p = TfidfVectorizer(min_df=3, max_features=50000, sublinear_tf=True)
        Ztr_p = tf_p.fit_transform([D_orig[i] for i in tr_e])
        Zte_f = tf_p.transform([D_orig[i] for i in te]); Zte_c = tf_p.transform([C_orig[i] for i in te])
        sc = StandardScaler().fit(Xg[tr_e]); Etr = sc.transform(Xg[tr_e]); Ete_f = sc.transform(Xg[te]); Ete_c = sc.transform(Qg[te])
        mt = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_p, Y_en[tr_e])
        me = LogisticRegression(C=panel.ENCODER_TYPE_C, max_iter=3000, class_weight='balanced').fit(Etr, Y_en[tr_e])
        for name_, Zx, Ex in [('full', Zte_f, Ete_f), ('orig_crop', Zte_c, Ete_c)]:
            PE = np.zeros((len(te), 9))
            PE[:, mt.classes_] += mt.predict_proba(Zx) / 2
            PE[:, me.classes_] += me.predict_proba(Ex) / 2
            prod[name_]['ennea'][te] = PE

        tr_ec = np.where((folds != f) & en_m)[0]
        tf_c = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True)
        Ztr_c = tf_c.fit_transform([D_clean[i] for i in tr_ec])
        mc = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ztr_c, Y_en[tr_ec])
        for name_, Zx in [('full', tf_c.transform([D_clean[i] for i in te])), ('orig_crop', tf_c.transform([C_orig[i] for i in te])), ('clean_crop', tf_c.transform([C_clean[i] for i in te]))]:
            PE = np.zeros((len(te), 9)); PE[:, mc.classes_] = mc.predict_proba(Zx)
            ctf[name_]['ennea'][te] = PE
        print(f'Baseline fold {f} done ({time.time()-t0:.1f}s)', flush=True)

    # Restrict production summary to profiles that have cached GTE (the exact ~752/795 cohort)
    sub_idx = np.where(has_gte)[0]
    sub_ids = [ids[i] for i in sub_idx]
    def sub_d(d): return {k: v[sub_idx] for k, v in d.items()}
    summary = {
        'n_all': N, 'n_gte': int(has_gte.sum()),
        'prod_full': eval_pdb_bundle(sub_ids, profs, sub_d(prod['full']), 'full'),
        'prod_orig_crop': eval_pdb_bundle(sub_ids, profs, sub_d(prod['orig_crop']), 'orig_crop'),
        'prod_essays': eval_essays(prod_essays, e_y),
        'clean_tfidf_full': eval_pdb_bundle(sub_ids, profs, sub_d(ctf['full']), 'full'),
        'clean_tfidf_orig_crop': eval_pdb_bundle(sub_ids, profs, sub_d(ctf['orig_crop']), 'orig_crop'),
        'clean_tfidf_clean_crop': eval_pdb_bundle(sub_ids, profs, sub_d(ctf['clean_crop']), 'clean_crop'),
        'clean_tfidf_essays': eval_essays(ctf_essays, e_y),
    }
    np.savez_compressed(
        OUT_DIR / 'baseline.npz',
        ids=np.array(ids), folds=folds, has_gte=has_gte,
        **{f'prod_{s}_{k}': v for s, d in prod.items() for k, v in d.items()},
        **{f'ctf_{s}_{k}': v for s, d in ctf.items() for k, v in d.items()},
        prod_essays=prod_essays, ctf_essays=ctf_essays,
    )
    (OUT_DIR / 'baseline.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2), flush=True)


# ===== Neural Multi-Task Architecture + Pure-PyTorch LoRA =====

class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        out = self.base(x)
        xd = self.drop(x.float())
        delta = F.linear(F.linear(xd, self.A), self.B) * self.scale
        return out + delta.to(out.dtype)


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
    for p in model.parameters():
        p.requires_grad = False
    replaced = 0
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child_name in LORA_TARGETS:
                setattr(module, child_name, LoRALinear(child, r=r, alpha=alpha, dropout=dropout))
                replaced += 1
    return replaced


class MultiTaskPsychModel(nn.Module):
    """Shared Transformer backbone -> pooled hidden -> linear multi-task psychometric head (73 targets)."""
    def __init__(self, backbone_name: str, *, use_lora: bool = False, lora_r: int = 16, pooling: str = 'mean', dropout: float = 0.2):
        super().__init__()
        from transformers import AutoModel
        self.pooling = pooling
        self.use_lora = use_lora
        if use_lora:
            self.encoder = AutoModel.from_pretrained(backbone_name, dtype=torch.bfloat16)
            if hasattr(self.encoder, 'config'):
                self.encoder.config.use_cache = False
            n_rep = inject_lora(self.encoder, r=lora_r, alpha=lora_r * 2.0, dropout=0.05)
            self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            print(f'Injected LoRA (r={lora_r}) into {n_rep} linear layers', flush=True)
        else:
            # fp32 master weights + bf16 autocast so small LRs never underflow
            self.encoder = AutoModel.from_pretrained(backbone_name, dtype=torch.float32)
            if getattr(self.encoder, 'supports_gradient_checkpointing', False):
                self.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        dim = self.encoder.config.hidden_size
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
        # 5 ipip + 30 facets + 5 sloan + 4 mbti_letters + 16 mbti_16 + 4 formm + 9 ennea = 73
        self.head = nn.Linear(dim, 73)

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        h = out.last_hidden_state.float()
        if self.pooling == 'last':
            idx = attention_mask.sum(dim=1).clamp_min(1) - 1
            pooled = h[torch.arange(h.size(0), device=h.device), idx]
        elif self.pooling == 'cls':
            pooled = h[:, 0]
        else:
            m = attention_mask.unsqueeze(-1).float()
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        z = self.head(self.drop(self.norm(pooled)))
        return {
            'ipip': z[:, 0:5],
            'facets': z[:, 5:35],
            'sloan': z[:, 35:40],
            'mbti_letters': z[:, 40:44],
            'mbti_16': z[:, 44:60],
            'formm': z[:, 60:64],
            'ennea': z[:, 64:73],
        }


def pearson_loss(pred, target, mask):
    """Differentiable 1 - mean Pearson r across columns where >=4 masked samples exist."""
    losses = []
    for k in range(pred.shape[1]):
        m = mask[:, k] if mask.ndim == 2 else mask
        if m.sum() < 4:
            continue
        p = pred[m, k]; y = target[m, k]
        p = p - p.mean(); y = y - y.mean()
        denom = torch.sqrt((p * p).sum() * (y * y).sum()).clamp_min(1e-6)
        losses.append(1.0 - (p * y).sum() / denom)
    return torch.stack(losses).mean() if losses else pred.new_tensor(0.0)


def build_target_tensors(ids, profs, tr_idx):
    """Precompute per-profile targets & masks; z-score continuous targets strictly on tr_idx!"""
    N = len(ids)
    ipip = np.zeros((N, 5), 'float32'); m_ipip = np.zeros(N, bool)
    facets = np.zeros((N, 30), 'float32'); m_fac = np.zeros(N, bool)
    sloan = np.zeros((N, 5), 'float32'); w_sloan = np.zeros(N, 'float32')
    mb4 = np.zeros((N, 4), 'float32'); w_mb = np.zeros(N, 'float32')
    mb16 = np.zeros((N, 16), 'float32')
    formm = np.zeros((N, 4), 'float32'); m_fm = np.zeros(N, bool)
    en9 = np.zeros((N, 9), 'float32'); w_en = np.zeros(N, 'float32')

    for i, n in enumerate(ids):
        d = profs[n]
        if d['ipip'] is not None:
            ipip[i] = d['ipip']; m_ipip[i] = True
        if d['facets'] is not None:
            facets[i] = d['facets']; m_fac[i] = True
        if d['sloan'] is not None:
            sloan[i] = d['sloan']; w_sloan[i] = min(math.log1p(d['sloan_n']) / math.log(40.0), 1.5)
        if d['mbti_letters'] is not None:
            mb4[i] = d['mbti_letters']; mb16[i] = d['mbti_soft16']; w_mb[i] = min(math.log1p(d['mbti_n']) / math.log(40.0), 1.5)
        if d['formm_theta'] is not None:
            formm[i] = d['formm_theta']; m_fm[i] = True
        if d['ennea_soft9'] is not None:
            en9[i] = d['ennea_soft9']; w_en[i] = min(math.log1p(d['ennea_n']) / math.log(40.0), 1.5)

    # Fold-internal z-scoring for continuous targets
    tr_b = tr_idx[m_ipip[tr_idx]]
    ipip_mu = ipip[tr_b].mean(0); ipip_sd = np.maximum(ipip[tr_b].std(0), 1e-4)
    ipip_z = (ipip - ipip_mu) / ipip_sd

    tr_f = tr_idx[m_fac[tr_idx]]
    fac_mu = facets[tr_f].mean(0); fac_sd = np.maximum(facets[tr_f].std(0), 1e-4)
    fac_z = (facets - fac_mu) / fac_sd

    tr_fm = tr_idx[m_fm[tr_idx]]
    fm_mu = formm[tr_fm].mean(0); fm_sd = np.maximum(formm[tr_fm].std(0), 1e-4)
    fm_z = (formm - fm_mu) / fm_sd

    # Fold-internal class balance weights for MBTI letters (pos/neg) and Enneagram 9 cores
    tr_m = tr_idx[w_mb[tr_idx] > 0]
    p_bar = np.clip(mb4[tr_m].mean(0), 0.1, 0.9)
    mb4_pos_w = (0.5 / p_bar).astype('float32')
    mb4_neg_w = (0.5 / (1.0 - p_bar)).astype('float32')

    tr_e = tr_idx[w_en[tr_idx] > 0]
    e_bar = np.clip(en9[tr_e].mean(0), 0.02, 0.5)
    en9_cw = (1.0 / (9.0 * e_bar)).astype('float32')
    en9_cw /= en9_cw.mean()

    return {
        'ipip_z': ipip_z, 'ipip_mu': ipip_mu, 'ipip_sd': ipip_sd, 'm_ipip': m_ipip,
        'fac_z': fac_z, 'fac_mu': fac_mu, 'fac_sd': fac_sd, 'm_fac': m_fac,
        'sloan': sloan, 'w_sloan': w_sloan,
        'mb4': mb4, 'mb16': mb16, 'w_mb': w_mb, 'mb4_pos_w': mb4_pos_w, 'mb4_neg_w': mb4_neg_w,
        'fm_z': fm_z, 'fm_mu': fm_mu, 'fm_sd': fm_sd, 'm_fm': m_fm,
        'en9': en9, 'w_en': w_en, 'en9_cw': en9_cw,
    }


def compute_loss(out, batch_idx, T, dev):
    idx = batch_idx
    total = out['ipip'].new_tensor(0.0)

    # 1. Big Five domains (Huber + Pearson)
    mi = torch.as_tensor(T['m_ipip'][idx], device=dev)
    if mi.any():
        yi = torch.as_tensor(T['ipip_z'][idx], device=dev)
        total = total + 1.0 * F.smooth_l1_loss(out['ipip'][mi], yi[mi]) + 0.5 * pearson_loss(out['ipip'], yi, mi)

    # 2. 30 IPIP facets
    mf = torch.as_tensor(T['m_fac'][idx], device=dev)
    if mf.any():
        yf = torch.as_tensor(T['fac_z'][idx], device=dev)
        total = total + 0.5 * F.smooth_l1_loss(out['facets'][mf], yf[mf])

    # 3. Crowd BIG5_SLOAN soft BCE
    ws = torch.as_tensor(T['w_sloan'][idx], device=dev)
    if (ws > 0).any():
        ys = torch.as_tensor(T['sloan'][idx], device=dev)
        bce = F.binary_cross_entropy_with_logits(out['sloan'], ys, reduction='none').mean(-1)
        total = total + 0.6 * (bce * ws).sum() / ws.sum().clamp_min(1e-6)

    # 4. Crowd MBTI 4 soft letters (class-balanced soft BCE)
    wm = torch.as_tensor(T['w_mb'][idx], device=dev)
    if (wm > 0).any():
        ym = torch.as_tensor(T['mb4'][idx], device=dev)
        pw = torch.as_tensor(T['mb4_pos_w'], device=dev)
        nw = torch.as_tensor(T['mb4_neg_w'], device=dev)
        logits = out['mbti_letters']
        loss_pos = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction='none')
        loss_neg = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction='none')
        soft_bce = (ym * pw * loss_pos + (1.0 - ym) * nw * loss_neg).mean(-1)
        total = total + 1.6 * (soft_bce * wm).sum() / wm.sum().clamp_min(1e-6)

        # 5. Crowd MBTI 16-type soft CE
        y16 = torch.as_tensor(T['mb16'][idx], device=dev)
        ce16 = -(y16 * F.log_softmax(out['mbti_16'], dim=-1)).sum(-1)
        total = total + 0.4 * (ce16 * wm).sum() / wm.sum().clamp_min(1e-6)

    # 6. Scrubbed Form M v3b theta
    mfm = torch.as_tensor(T['m_fm'][idx], device=dev)
    if mfm.any():
        yfm = torch.as_tensor(T['fm_z'][idx], device=dev)
        total = total + 0.5 * F.smooth_l1_loss(out['formm'][mfm], yfm[mfm])

    # 7. Crowd Enneagram 9 cores (class-balanced soft CE)
    we = torch.as_tensor(T['w_en'][idx], device=dev)
    if (we > 0).any():
        ye = torch.as_tensor(T['en9'][idx], device=dev)
        cw = torch.as_tensor(T['en9_cw'], device=dev)
        ce9 = -(ye * cw * F.log_softmax(out['ennea'], dim=-1)).sum(-1)
        total = total + 0.5 * (ce9 * we).sum() / we.sum().clamp_min(1e-6)

    return total


def format_text(txt, is_llm, max_words=300):
    if not is_llm:
        return txt
    ws = txt.split()
    if len(ws) > max_words:
        txt = ' '.join(ws[:max_words])
    return LLM_PREFIX + txt + LLM_SUFFIX


@torch.no_grad()
def predict_texts(model, tok, texts_per_item, max_len, batch_size, is_llm, ipip_mu, ipip_sd, dev):
    """texts_per_item: list of list[str] (1 or more chunks per profile/essay). Averages chunk predictions."""
    model.eval()
    flat_texts = []
    owners = []
    for i, chunks in enumerate(texts_per_item):
        use = [c for c in chunks if c and c.strip()] or ['']
        for c in use:
            flat_texts.append(format_text(c, is_llm))
            owners.append(i)
    n_items = len(texts_per_item)
    b5 = np.zeros((n_items, 5), 'float64')
    mb4 = np.zeros((n_items, 4), 'float64')
    mb16 = np.zeros((n_items, 16), 'float64')
    en9 = np.zeros((n_items, 9), 'float64')
    cnt = np.zeros(n_items, 'float64')

    # Sort by length for fast batched inference!
    order = sorted(range(len(flat_texts)), key=lambda i: len(flat_texts[i]))
    for start in range(0, len(order), batch_size):
        sub = order[start:start + batch_size]
        enc = tok([flat_texts[k] for k in sub], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            out = model(enc['input_ids'], enc['attention_mask'])
        p_b5 = out['ipip'].float().cpu().numpy() * ipip_sd + ipip_mu
        p_mb4 = torch.sigmoid(out['mbti_letters']).float().cpu().numpy()
        p_mb16 = torch.softmax(out['mbti_16'], dim=-1).float().cpu().numpy()
        p_en9 = torch.softmax(out['ennea'], dim=-1).float().cpu().numpy()
        for j, k in enumerate(sub):
            o = owners[k]
            b5[o] += p_b5[j]; mb4[o] += p_mb4[j]; mb16[o] += p_mb16[j]; en9[o] += p_en9[j]; cnt[o] += 1.0
    cnt = np.maximum(cnt, 1.0)[:, None]
    return {'big5': b5 / cnt, 'mbti_letters': mb4 / cnt, 'mbti_16': mb16 / cnt, 'ennea': en9 / cnt}


def split_essay_chunks(txt, words_per_chunk=350):
    ws = txt.split()
    if len(ws) <= words_per_chunk * 1.2:
        return [txt]
    return [' '.join(ws[i:i + words_per_chunk]) for i in range(0, len(ws), words_per_chunk)][:3]


def sample_train_pairs(fit_idx, ids, profs, chunks_per_profile, rng):
    """Sample diverse chunks per training profile (including random sub-crops so model masters short excerpts!)."""
    pairs = []
    for i in fit_idx:
        chunks = profs[ids[i]]['clean_chunks']
        if not chunks:
            txt = profs[ids[i]]['clean_doc'] or profs[ids[i]]['orig_doc']
            chunks = [txt[:2000]] if txt else ['']
        k = min(chunks_per_profile, len(chunks))
        # Always include chunk 0 (highest-priority intro/pinned/doc), plus random others
        chosen = [chunks[0]]
        if k > 1:
            rest_idx = rng.choice(np.arange(1, len(chunks)), size=k - 1, replace=False)
            chosen += [chunks[int(j)] for j in rest_idx]
        for c in chosen:
            # 40% of the time, randomly crop to 140-280 words to match short pasted excerpts!
            ws = c.split()
            if len(ws) > 220 and rng.random() < 0.4:
                crop_len = int(rng.integers(140, min(280, len(ws))))
                start = int(rng.integers(0, len(ws) - crop_len + 1))
                c = ' '.join(ws[start:start + crop_len])
            pairs.append((i, c))
    rng.shuffle(pairs)
    return pairs


def run_train(args):
    from transformers import AutoTokenizer
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.90)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    ids, profs, _ = load_clean_data()
    N = len(ids)
    folds = np.array([profs[n]['fold'] for n in ids])
    has_gte = np.array([profs[n]['gte_vec'] is not None and profs[n]['crop_gte_vec'] is not None for n in ids])
    is_llm = args.lora
    pooling = 'last' if is_llm else 'mean'

    print(f'=== TRAINING {args.name} ({args.backbone}, lora={is_llm}, pooling={pooling}, epochs={args.epochs}, lr={args.lr}) ===', flush=True)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'

    e_texts, e_y = load_essays()
    e_chunks = [split_essay_chunks(t, 340) for t in e_texts]

    def alloc():
        return {'big5': np.zeros((N, 5)), 'mbti_letters': np.full((N, 4), 0.5), 'mbti_16': np.full((N, 16), 1/16), 'ennea': np.full((N, 9), 1/9)}
    oof = {s: alloc() for s in ('full', 'orig_crop', 'clean_crop')}
    essays_pred = np.zeros((len(e_texts), 5), 'float64')
    fold_logs = []
    t_all = time.time()

    for f in range(5):
        tf0 = time.time()
        tr_all = np.where(folds != f)[0]
        te = np.where(folds == f)[0]
        # Creator-grouped inner validation split (15% of tr_all) for honest early stopping
        tr_creators = sorted({profs[ids[i]]['creator'] for i in tr_all})
        rng = np.random.default_rng(args.seed * 100 + f)
        perm_c = rng.permutation(len(tr_creators))
        n_val_c = max(1, int(round(len(tr_creators) * 0.15)))
        val_c = {tr_creators[j] for j in perm_c[:n_val_c]}
        val_idx = np.array([i for i in tr_all if profs[ids[i]]['creator'] in val_c])
        fit_idx = np.array([i for i in tr_all if profs[ids[i]]['creator'] not in val_c])
        assert not (set(profs[ids[i]]['creator'] for i in fit_idx) & set(profs[ids[i]]['creator'] for i in val_idx))
        assert not (set(profs[ids[i]]['creator'] for i in tr_all) & set(profs[ids[i]]['creator'] for i in te))

        T = build_target_tensors(ids, profs, fit_idx)
        model = MultiTaskPsychModel(args.backbone, use_lora=is_llm, lora_r=args.lora_r, pooling=pooling, dropout=args.dropout).to(dev)

        # Optimizer with differential LR (head faster than backbone)
        head_params = list(model.norm.parameters()) + list(model.head.parameters())
        head_ids = {id(p) for p in head_params}
        backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        opt = torch.optim.AdamW([
            {'params': backbone_params, 'lr': args.lr, 'weight_decay': args.wd},
            {'params': head_params, 'lr': args.head_lr, 'weight_decay': 0.01},
        ])

        steps_per_epoch = max(1, math.ceil((len(fit_idx) * args.chunks_per_profile) / (args.batch_size * args.grad_accum)))
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(1, int(total_steps * 0.1))

        def lr_mult(step):
            if step < warmup_steps:
                return float(step + 1) / warmup_steps
            prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)

        val_crops = [[profs[ids[i]]['clean_crop']] for i in val_idx]
        val_ids = [ids[i] for i in val_idx]
        best_score = -1e9
        best_state = None
        best_ep = 0

        trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
        for ep in range(1, args.epochs + 1):
            model.train()
            pairs = sample_train_pairs(fit_idx, ids, profs, args.chunks_per_profile, rng)
            # Megabatch length bucketing (cuts padding waste ~35% while keeping stochastic batch order)
            batches = []
            mb_size = args.batch_size * 16
            for m0 in range(0, len(pairs), mb_size):
                mb = sorted(pairs[m0:m0 + mb_size], key=lambda x: len(x[1]))
                for b0 in range(0, len(mb), args.batch_size):
                    batches.append(mb[b0:b0 + args.batch_size])
            rng.shuffle(batches)
            opt.zero_grad()
            ep_loss = 0.0; n_batches = 0
            for bi, batch in enumerate(batches):
                b_idx = np.array([x[0] for x in batch])
                b_txt = [format_text(x[1], is_llm) for x in batch]
                enc = tok(b_txt, padding=True, truncation=True, max_length=args.max_len, return_tensors='pt').to(dev)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    out = model(enc['input_ids'], enc['attention_mask'])
                    loss = compute_loss(out, b_idx, T, dev) / args.grad_accum
                loss.backward()
                ep_loss += float(loss.item()) * args.grad_accum
                n_batches += 1
                if n_batches % args.grad_accum == 0 or bi + 1 == len(batches):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step(); sched.step(); opt.zero_grad()

            # Inner-val checkpoint selection on clean excerpts
            vp = predict_texts(model, tok, val_crops, args.max_len, args.eval_batch_size, is_llm, T['ipip_mu'], T['ipip_sd'], dev)
            vs = eval_pdb_bundle(val_ids, profs, vp, 'clean_crop')
            b5_v = vs.get('big5_all', {}).get('spearman', 0.0)
            mb_v = vs.get('mbti_all', {}).get('letters_bal', 0.5)
            # Composite inner-val score (Big Five rho + MBTI balanced letter acc lift above 0.5)
            comb = b5_v + (mb_v - 0.5) * 2.0
            print(f'  [fold {f} ep {ep}/{args.epochs}] loss={ep_loss/max(n_batches,1):.3f} | val_crop b5={b5_v:.4f} mbti={mb_v:.4f} comb={comb:.4f} ({time.time()-tf0:.0f}s)', flush=True)
            if comb > best_score:
                best_score = comb; best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_keys or not is_llm}

        # Restore best inner-val checkpoint
        model.load_state_dict(best_state, strict=False)
        # Predict on held-out outer fold (orig_crop, clean_crop, full multi-chunk up to 12 chunks)
        te_orig = [[profs[ids[i]]['orig_crop']] for i in te]
        te_clean = [[profs[ids[i]]['clean_crop']] for i in te]
        te_full = [profs[ids[i]]['clean_chunks'][:12] or [profs[ids[i]]['clean_crop']] for i in te]
        for sname, tlist in [('orig_crop', te_orig), ('clean_crop', te_clean), ('full', te_full)]:
            pr = predict_texts(model, tok, tlist, args.max_len, args.eval_batch_size, is_llm, T['ipip_mu'], T['ipip_sd'], dev)
            for k in pr:
                oof[sname][k][te] = pr[k]

        # Zero-shot Essays evaluation for this fold (averaged across 5 folds)
        ep_pred = predict_texts(model, tok, e_chunks, args.max_len, args.eval_batch_size, is_llm, T['ipip_mu'], T['ipip_sd'], dev)
        essays_pred += ep_pred['big5'] / 5.0
        fold_logs.append({'fold': f, 'best_epoch': best_ep, 'best_val_comb': round(best_score, 4), 'seconds': round(time.time() - tf0, 1)})
        print(f'Fold {f} finished in {time.time()-tf0:.1f}s (best_ep={best_ep})', flush=True)

        del model, opt, sched, best_state
        torch.cuda.empty_cache()

    sub_idx = np.where(has_gte)[0]
    sub_ids = [ids[i] for i in sub_idx]
    def sub_d(d): return {k: v[sub_idx] for k, v in d.items()}
    summary = {
        'name': args.name, 'backbone': args.backbone, 'lora': is_llm, 'lora_r': args.lora_r if is_llm else None,
        'epochs': args.epochs, 'lr': args.lr, 'max_len': args.max_len, 'chunks_per_profile': args.chunks_per_profile,
        'seconds': round(time.time() - t_all, 1), 'folds': fold_logs,
        'full': eval_pdb_bundle(sub_ids, profs, sub_d(oof['full']), 'full'),
        'orig_crop': eval_pdb_bundle(sub_ids, profs, sub_d(oof['orig_crop']), 'orig_crop'),
        'clean_crop': eval_pdb_bundle(sub_ids, profs, sub_d(oof['clean_crop']), 'clean_crop'),
        'essays': eval_essays(essays_pred, e_y),
    }
    np.savez_compressed(
        OUT_DIR / f'{args.name}.npz',
        ids=np.array(ids), folds=folds, has_gte=has_gte,
        **{f'{s}_{k}': v for s, d in oof.items() for k, v in d.items()},
        essays=essays_pred,
    )
    (OUT_DIR / f'{args.name}.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print('\n=== SUMMARY ===')
    print(json.dumps(summary, indent=2), flush=True)


def _blend_dict(parts):
    """parts: list of (weight, pred_dict) with keys big5, mbti_letters, mbti_16, ennea."""
    out = {}
    for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea'):
        if k == 'big5':
            # Standardize each model's continuous predictions by its own scale before blending?
            # Actually all models predict raw IPIP 1-5 scale already; weighted average preserves calibration.
            out[k] = sum(w * d[k] for w, d in parts)
        else:
            out[k] = sum(w * d[k] for w, d in parts)
    return out


def _fast_spearman_5(A, B):
    """Fast mean Spearman across 5 columns using rankdata + vectorized Pearson."""
    from scipy.stats import rankdata
    rs = []
    for k in range(5):
        ra = rankdata(A[:, k]); rb = rankdata(B[:, k])
        ra -= ra.mean(); rb -= rb.mean()
        d = math.sqrt(float((ra * ra).sum() * (rb * rb).sum()))
        rs.append(float((ra * rb).sum() / d) if d > 0 else 0.0)
    return float(np.mean(rs))


def _fast_auc(y, s):
    """Exact ROC-AUC via rankdata (10x faster than sklearn per call)."""
    from scipy.stats import rankdata
    n1 = int(y.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = rankdata(s)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def paired_bootstrap_pdb(ids, profs, pred_a, pred_b, split_name, B=1000, seed=42):
    """Creator-clustered paired bootstrap delta (pred_a - pred_b) for key PDB metrics."""
    rng = np.random.default_rng(seed)
    creators = sorted({profs[n]['creator'] for n in ids})
    c_to_idx = {c: [] for c in creators}
    for i, n in enumerate(ids):
        c_to_idx[profs[n]['creator']].append(i)
    c_arrays = [np.array(c_to_idx[c], dtype=int) for c in creators]
    n_c = len(c_arrays)

    b5_m = np.array([profs[n]['ipip'] is not None for n in ids], dtype=bool)
    Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], dtype=float)
    mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids], dtype=bool)
    Y_m4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], dtype=int)
    Y_m16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], dtype=int)
    en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids], dtype=bool)
    Y_en = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], dtype=int)

    w = 0.7 if 'crop' in split_name else 0.45
    def p16_comb(pd):
        LT = panel.letters_to_types(np, pd['mbti_letters'])
        return panel.pool(np, LT, np.clip(pd['mbti_16'], 1e-6, 1.0), w)
    Pa16 = p16_comb(pred_a); Pb16 = p16_comb(pred_b)

    def prep(pd, P16):
        top1_ok = (P16.argmax(1) == Y_m16).astype(float)
        top3_idx = np.argpartition(-P16, 3, axis=1)[:, :3]
        top3_ok = (top3_idx == Y_m16[:, None]).any(axis=1).astype(float)
        en1_ok = (pd['ennea'].argmax(1) == Y_en).astype(float)
        ml_pred = (pd['mbti_letters'] >= 0.5).astype(int)
        return pd['big5'], ml_pred, top1_ok, top3_ok, en1_ok

    A = prep(pred_a, Pa16); B_ = prep(pred_b, Pb16)

    def metrics_on(idx, P):
        b5, ml_pred, top1_ok, top3_ok, en1_ok = P
        mb = idx[b5_m[idx]]
        r_b5 = _fast_spearman_5(b5[mb], Y_b5[mb])
        mm = idx[mb_m[idx]]
        ym = Y_m4[mm]; pm = ml_pred[mm]
        bals = []
        for k in range(4):
            y1 = ym[:, k] == 1; y0 = ~y1
            t1 = (pm[y1, k] == 1).mean() if y1.any() else 0.5
            t0 = (pm[y0, k] == 0).mean() if y0.any() else 0.5
            bals.append(0.5 * (t1 + t0))
        r_ml = float(np.mean(bals))
        r_m1 = float(top1_ok[mm].mean())
        r_m3 = float(top3_ok[mm].mean())
        me = idx[en_m[idx]]
        r_e1 = float(en1_ok[me].mean())
        return np.array([r_b5, r_ml, r_m1, r_m3, r_e1])

    all_idx = np.arange(len(ids))
    obs = metrics_on(all_idx, A) - metrics_on(all_idx, B_)
    deltas = np.zeros((B, 5))
    for b in range(B):
        draw = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([c_arrays[c] for c in draw])
        deltas[b] = metrics_on(idx, A) - metrics_on(idx, B_)

    names = ['big5_rho', 'mbti_letters', 'mbti_exact', 'mbti_top3', 'ennea_top1']
    res = {}
    for k, nm in enumerate(names):
        lo, hi = np.percentile(deltas[:, k], [2.5, 97.5])
        p_val = float(2.0 * min(np.mean(deltas[:, k] <= 0), np.mean(deltas[:, k] >= 0)))
        res[nm] = {'delta': round(float(obs[k]), 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'p': round(p_val, 4)}
    return res


def paired_bootstrap_essays(pred_a, pred_b, y, B=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y)
    def score(idx, P):
        aucs = [_fast_auc(y[idx, k], P[idx, k]) for k in range(5)]
        accs = [np.mean((P[idx, k] > np.median(P[idx, k])) == y[idx, k]) for k in range(5)]
        return np.array([float(np.mean(aucs)), float(np.mean(accs))])
    all_idx = np.arange(n)
    obs = score(all_idx, pred_a) - score(all_idx, pred_b)
    deltas = np.zeros((B, 2))
    for b in range(B):
        idx = rng.integers(0, n, size=n)
        deltas[b] = score(idx, pred_a) - score(idx, pred_b)
    res = {}
    for k, nm in enumerate(['essays_auc', 'essays_acc']):
        lo, hi = np.percentile(deltas[:, k], [2.5, 97.5])
        p_val = float(2.0 * min(np.mean(deltas[:, k] <= 0), np.mean(deltas[:, k] >= 0)))
        res[nm] = {'delta': round(float(obs[k]), 4), 'ci95': [round(float(lo), 4), round(float(hi), 4)], 'p': round(p_val, 4)}
    return res


def run_compare():
    ids, profs, _ = load_clean_data()
    base = np.load(OUT_DIR / 'baseline.npz')
    has_gte = base['has_gte']
    sub_idx = np.where(has_gte)[0]
    sub_ids = [ids[i] for i in sub_idx]
    _, e_y = load_essays()

    models = {'prod_baseline': {
        'full': {k: base[f'prod_full_{k}'][sub_idx] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')},
        'orig_crop': {k: base[f'prod_orig_crop_{k}'][sub_idx] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')},
        'essays': base['prod_essays'],
    }}
    ctf = {
        s: {k: base[f'ctf_{s}_{k}'][sub_idx] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
        for s in ('full', 'orig_crop', 'clean_crop')
    }
    ctf['essays'] = base['ctf_essays']
    models['clean_tfidf'] = ctf

    loaded = {}
    for f in sorted(OUT_DIR.glob('*.npz')):
        if f.name == 'baseline.npz':
            continue
        name = f.stem
        z = np.load(f)
        m = {s: {k: z[f'{s}_{k}'][sub_idx] for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')} for s in ('full', 'orig_crop', 'clean_crop')}
        m['essays'] = z['essays']
        loaded[name] = m
        models[name] = m
        # 75% fine-tuned neural + 25% clean TF-IDF
        ens = {s: _blend_dict([(0.75, m[s]), (0.25, ctf[s])]) for s in ('full', 'orig_crop', 'clean_crop')}
        ens['essays'] = 0.75 * m['essays'] + 0.25 * ctf['essays']
        models[name + '+tfidf'] = ens

    if 'gte_ft' in loaded and 'qwen3_1.7b_lora' in loaded:
        q = loaded['qwen3_1.7b_lora']; g = loaded['gte_ft']
        # Pure neural ensemble (60% Qwen3-1.7B LoRA + 40% GTE-ModernBERT FT)
        en_n = {s: _blend_dict([(0.60, q[s]), (0.40, g[s])]) for s in ('full', 'orig_crop', 'clean_crop')}
        en_n['essays'] = 0.60 * q['essays'] + 0.40 * g['essays']
        models['ens_neural'] = en_n
        # Full PDB-only ensemble (50% Qwen3-1.7B LoRA + 30% GTE-ModernBERT FT + 20% Clean TF-IDF)
        en_f = {s: _blend_dict([(0.50, q[s]), (0.30, g[s]), (0.20, ctf[s])]) for s in ('full', 'orig_crop', 'clean_crop')}
        en_f['essays'] = 0.50 * q['essays'] + 0.30 * g['essays'] + 0.20 * ctf['essays']
        models['ens_full'] = en_f

    out = {'models': {}, 'bootstrap_vs_prod': {}}
    for name, m in models.items():
        row = {'essays': eval_essays(m['essays'], e_y)}
        for s in ('full', 'orig_crop', 'clean_crop'):
            if s in m:
                row[s] = eval_pdb_bundle(sub_ids, profs, m[s], s)
        out['models'][name] = row

    # Paired creator-bootstrap 95% CIs vs production baseline
    pb = models['prod_baseline']
    for target_name in [k for k in ('qwen3_1.7b_lora', 'ens_neural', 'ens_full') if k in models]:
        tm = models[target_name]
        out['bootstrap_vs_prod'][target_name] = {
            'essays': paired_bootstrap_essays(tm['essays'], pb['essays'], e_y, B=1000),
            'orig_crop_vs_prod_orig_crop': paired_bootstrap_pdb(sub_ids, profs, tm['orig_crop'], pb['orig_crop'], 'orig_crop', B=1000),
            'clean_crop_vs_prod_orig_crop': paired_bootstrap_pdb(sub_ids, profs, tm['clean_crop'], pb['orig_crop'], 'clean_crop', B=1000),
            'full_vs_prod_full': paired_bootstrap_pdb(sub_ids, profs, tm['full'], pb['full'], 'full', B=1000),
        }

    (OUT_DIR / 'comparison.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


def run_fit_full(args):
    """Train ONE full-data checkpoint on all clean top+top2 profiles and save weights + scalers for live inference."""
    from transformers import AutoTokenizer
    save_dir = Path('data/stage2/live_models')
    save_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device('cuda')
    torch.cuda.set_per_process_memory_fraction(0.88)
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    ids, profs, facet_keys = load_clean_data()
    all_idx = np.arange(len(ids))
    is_llm = args.lora
    pooling = 'last' if is_llm else 'mean'
    print(f'=== FIT_FULL {args.name} ({args.backbone}, lora={is_llm}, N={len(ids)}, epochs={args.epochs}) ===', flush=True)

    # Also save clean TF-IDF models once (takes ~4s) for live ensemble + baseline comparison
    tf_path = save_dir / 'clean_tfidf.pkl'
    if not tf_path.exists():
        b5_m = np.array([profs[n]['ipip'] is not None for n in ids])
        mb_m = np.array([profs[n]['mbti_modal'] is not None for n in ids])
        en_m = np.array([profs[n]['ennea_modal'] is not None for n in ids])
        Y_b5 = np.array([profs[n]['ipip'] if profs[n]['ipip'] is not None else [0]*5 for n in ids], dtype=float)
        Y_m4 = np.array([[profs[n]['mbti_modal'][k] == a if profs[n]['mbti_modal'] else False for k, (a, _) in enumerate(panel.LETTERS)] for n in ids], dtype=int)
        Y_m16 = np.array([panel.MBTI.index(profs[n]['mbti_modal']) if profs[n]['mbti_modal'] else 0 for n in ids], dtype=int)
        Y_en = np.array([profs[n]['ennea_modal'] if profs[n]['ennea_modal'] is not None else 0 for n in ids], dtype=int)
        D = [profs[n]['clean_doc'] for n in ids]
        alphas = np.logspace(-1, 4, 12)
        tf_b = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True).fit([D[i] for i in np.where(b5_m)[0]])
        Zb = tf_b.transform([D[i] for i in np.where(b5_m)[0]])
        m_b5 = [RidgeCV(alphas=alphas).fit(Zb, Y_b5[b5_m, k]) for k in range(5)]
        tf_m = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True).fit([D[i] for i in np.where(mb_m)[0]])
        Zm = tf_m.transform([D[i] for i in np.where(mb_m)[0]])
        m_m4 = [LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Zm, Y_m4[mb_m, k]) for k in range(4)]
        m_m16 = LogisticRegression(C=4, max_iter=3000).fit(Zm, Y_m16[mb_m])
        tf_e = TfidfVectorizer(min_df=3, max_features=60000, ngram_range=(1, 2), sublinear_tf=True).fit([D[i] for i in np.where(en_m)[0]])
        Ze = tf_e.transform([D[i] for i in np.where(en_m)[0]])
        m_en = LogisticRegression(C=4, max_iter=3000, class_weight='balanced').fit(Ze, Y_en[en_m])
        pickle.dump({'tf_b': tf_b, 'm_b5': m_b5, 'tf_m': tf_m, 'm_m4': m_m4, 'm_m16': m_m16, 'tf_e': tf_e, 'm_en': m_en}, tf_path.open('wb'))
        print(f'Saved {tf_path}', flush=True)

    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = 'right'
    T = build_target_tensors(ids, profs, all_idx)
    model = MultiTaskPsychModel(args.backbone, use_lora=is_llm, lora_r=args.lora_r, pooling=pooling, dropout=args.dropout).to(dev)
    head_params = list(model.norm.parameters()) + list(model.head.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([
        {'params': backbone_params, 'lr': args.lr, 'weight_decay': args.wd},
        {'params': head_params, 'lr': args.head_lr, 'weight_decay': 0.01},
    ])
    steps_per_epoch = max(1, math.ceil((len(all_idx) * args.chunks_per_profile) / (args.batch_size * args.grad_accum)))
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(total_steps * 0.1))
    def lr_mult(step):
        if step < warmup_steps: return float(step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_mult)
    rng = np.random.default_rng(args.seed)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        pairs = sample_train_pairs(all_idx, ids, profs, args.chunks_per_profile, rng)
        batches = []
        mb_size = args.batch_size * 16
        for m0 in range(0, len(pairs), mb_size):
            mb = sorted(pairs[m0:m0 + mb_size], key=lambda x: len(x[1]))
            for b0 in range(0, len(mb), args.batch_size):
                batches.append(mb[b0:b0 + args.batch_size])
        rng.shuffle(batches)
        opt.zero_grad(); ep_loss = 0.0; n_batches = 0
        for bi, batch in enumerate(batches):
            b_idx = np.array([x[0] for x in batch])
            b_txt = [format_text(x[1], is_llm) for x in batch]
            enc = tok(b_txt, padding=True, truncation=True, max_length=args.max_len, return_tensors='pt').to(dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(enc['input_ids'], enc['attention_mask'])
                loss = compute_loss(out, b_idx, T, dev) / args.grad_accum
            loss.backward(); ep_loss += float(loss.item()) * args.grad_accum; n_batches += 1
            if n_batches % args.grad_accum == 0 or bi + 1 == len(batches):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad()
        print(f'  [fit_full ep {ep}/{args.epochs}] loss={ep_loss/max(n_batches,1):.3f} ({time.time()-t0:.0f}s)', flush=True)

    trainable_keys = {k for k, p in model.named_parameters() if p.requires_grad}
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if k in trainable_keys or not is_llm}
    ckpt = {
        'name': args.name, 'backbone': args.backbone, 'lora': is_llm, 'lora_r': args.lora_r,
        'pooling': pooling, 'max_len': args.max_len, 'facet_keys': facet_keys,
        'ipip_mu': T['ipip_mu'].tolist(), 'ipip_sd': T['ipip_sd'].tolist(),
        'fac_mu': T['fac_mu'].tolist(), 'fac_sd': T['fac_sd'].tolist(),
        'fm_mu': T['fm_mu'].tolist(), 'fm_sd': T['fm_sd'].tolist(),
        'state_dict': state,
    }
    tmp_p = save_dir / f'{args.name}.pt.tmp'
    final_p = save_dir / f'{args.name}.pt'
    torch.save(ckpt, tmp_p)
    tmp_p.replace(final_p)
    print(f'Saved live checkpoint to {final_p} in {time.time()-t0:.1f}s', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=('baseline', 'train', 'compare', 'fit_full'))
    p.add_argument('--backbone', default='Alibaba-NLP/gte-modernbert-base')
    p.add_argument('--name', default='gte_ft')
    p.add_argument('--lora', action='store_true')
    p.add_argument('--lora-r', type=int, default=16)
    p.add_argument('--epochs', type=int, default=6)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--head-lr', type=float, default=5e-4)
    p.add_argument('--wd', type=float, default=0.05)
    p.add_argument('--dropout', type=float, default=0.2)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--eval-batch-size', type=int, default=16)
    p.add_argument('--grad-accum', type=int, default=2)
    p.add_argument('--max-len', type=int, default=448)
    p.add_argument('--chunks-per-profile', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.mode == 'baseline':
        run_baseline()
    elif args.mode == 'train':
        run_train(args)
    elif args.mode == 'fit_full':
        run_fit_full(args)
    else:
        run_compare()


if __name__ == '__main__':
    main()
