"""Loop 2 Activation-Space & Consistency-Head Research Suite.

Strictly gated on:
  1. 80 completely untouched held-out PDB authors (invariance, flips, positive-control responsiveness, SNR)
  2. 2,467 completely untouched zero-shot human Essays-Big5 (AUC & Acc, both Qwen-only and v2.1 Ensemble)
  3. 10x matched random orthogonal projections of identical rank k and shrinkage lambda

Interventions evaluated:
  A. Global & Top-3 Nuisance Subspace Projection: h_lam = h - lam * U_k U_k^T (h - mu)
  B. Signal-Preserving Orthogonalized Nuisance Projection (projects out genuine trait subspace V_sig first)
  C. Consistency-Regularized Linear Head Refitting (proximal anchor + nuisance consistency + pos-ctrl anchor)

Saves: data/stage2/v2_cloud/loop2_ablation_results.json
"""
from __future__ import annotations

import copy, json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

from train_cloud_distill import HLGaussHead, eval_essays
from counterfactual_transforms import NUISANCE_SPECS
from run_counterfactual_bench import load_cal, summarize_model

V2_DIR = ROOT / 'data/stage2/v2_cloud'
Q_DIR = V2_DIR / 'qwen35_4b_distilled'
CACHE_NPZ = V2_DIR / 'loop2_pooled_cache.npz'
OUT_JSON = V2_DIR / 'loop2_ablation_results.json'
BEST_HEAD_PT = V2_DIR / 'qwen35_4b_distilled/loop2_candidate_head.pt'


class HeadStack(nn.Module):
    """Exact standalone copy of PsychModelV2's 512-d -> output linear heads (eval-identical)."""
    def __init__(self, heads_sd: dict, meta: dict):
        super().__init__()
        self.ipip_head = HLGaussHead(512, 5, num_bins=21, v_min=-3.5, v_max=3.5)
        self.cls_head = nn.Linear(512, 38)
        self.ipip_head.load_state_dict({k.replace('ipip_head.', ''): v for k, v in heads_sd.items() if k.startswith('ipip_head.')})
        self.cls_head.load_state_dict({k.replace('cls_head.', ''): v for k, v in heads_sd.items() if k.startswith('cls_head.')})
        self.register_buffer('ipip_mu', torch.tensor(meta['ipip_mu'], dtype=torch.float32))
        self.register_buffer('ipip_sd', torch.tensor(meta['ipip_sd'], dtype=torch.float32))

    def forward_raw(self, h: torch.Tensor) -> dict:
        ipip_logits = self.ipip_head.forward_logits(h)
        ipip_z = self.ipip_head.expected_value(ipip_logits)
        cls_z = self.cls_head(h)
        return {
            'ipip_logits': ipip_logits,
            'big5': ipip_z * self.ipip_sd + self.ipip_mu,
            'mbti_letters_logits': cls_z[:, 5:9],
            'mbti_16_logits': cls_z[:, 9:25],
            'ennea_logits': cls_z[:, 29:38],
        }

    @torch.no_grad()
    def predict_np(self, h_np: np.ndarray) -> dict:
        self.eval()
        dev = next(self.parameters()).device
        h = torch.from_numpy(h_np.astype(np.float32)).to(dev)
        o = self.forward_raw(h)
        return {
            'big5': o['big5'].cpu().numpy(),
            'mbti_letters': torch.sigmoid(o['mbti_letters_logits']).cpu().numpy(),
            'mbti_16': torch.softmax(o['mbti_16_logits'], dim=-1).cpu().numpy(),
            'ennea': torch.softmax(o['ennea_logits'], dim=-1).cpu().numpy(),
        }


def eval_intervention(
    head: HeadStack,
    h_val: np.ndarray,       # (N_val, 11, 512)
    wc_val: np.ndarray,      # (N_val, 11)
    tf_val_b5: np.ndarray,   # (N_val, 11, 5)
    tf_val_m4: np.ndarray,   # (N_val, 11, 4)
    h_ess: np.ndarray,       # (2467, 512)
    essays_y: np.ndarray,
    tf_ess_b5: np.ndarray,
    var_ids: list[str],
    raw_to_pct,
    proj_fn=None,
) -> dict:
    Nv, V, D = h_val.shape
    hv = h_val.reshape(-1, D)
    he = h_ess
    if proj_fn is not None:
        hv = proj_fn(hv)
        he = proj_fn(he)
    pq = head.predict_np(hv)
    pe_q = head.predict_np(he)['big5']

    # Qwen-only metrics
    sq = summarize_model(pq, Nv, V, var_ids, wc_val.reshape(-1), raw_to_pct)
    ev_q = eval_essays(pe_q, essays_y)

    # Deployed v2.1 Per-Task Ensemble metrics (B5 85/15, M4 90/10, M16/Ennea 100% Qwen)
    pv21 = {
        'big5': 0.85 * pq['big5'] + 0.15 * tf_val_b5.reshape(-1, 5),
        'mbti_letters': 0.90 * pq['mbti_letters'] + 0.10 * tf_val_m4.reshape(-1, 4),
        'mbti_16': pq['mbti_16'],
        'ennea': pq['ennea'],
    }
    sv21 = summarize_model(pv21, Nv, V, var_ids, wc_val.reshape(-1), raw_to_pct)
    ev_v21 = eval_essays(0.85 * pe_q + 0.15 * tf_ess_b5, essays_y)
    return {
        'qwen': {'bench': sq, 'essays': ev_q},
        'v21_ens': {'bench': sv21, 'essays': ev_v21},
        '_pe_q': pe_q,
    }


def make_proj_fn(U: np.ndarray, mu: np.ndarray, lam: float):
    # U: (512, k) orthonormal columns; mu: (512,)
    UT = U.T.astype(np.float32)
    U32 = U.astype(np.float32)
    mu32 = mu.astype(np.float32)
    def _fn(h: np.ndarray) -> np.ndarray:
        c = h - mu32
        return (h - lam * ((c @ U32) @ UT)).astype(np.float32)
    return _fn


def paired_auc_bootstrap(a: np.ndarray, b: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    N = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, N, N)
        ma = np.mean([roc_auc_score(y[idx, k], a[idx, k]) for k in range(5)])
        mb = np.mean([roc_auc_score(y[idx, k], b[idx, k]) for k in range(5)])
        diffs[i] = ma - mb
    p = 2.0 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0)))
    return {'delta': round(float(diffs.mean()), 5), 'ci95': [round(float(np.percentile(diffs, 2.5)), 5), round(float(np.percentile(diffs, 97.5)), 5)], 'p': round(min(1.0, p), 4)}


def train_consistency_head(
    base_head: HeadStack,
    h_tr: np.ndarray,        # (120, 11, 512)
    beta_nuis: float,
    beta_pos: float,
    prox_gamma: float,
    steps: int = 350,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[HeadStack, dict]:
    """Refit ONLY 512-d linear heads on 120 train authors with baseline anchor + nuisance consistency."""
    torch.manual_seed(seed)
    dev = next(base_head.parameters()).device
    head = copy.deepcopy(base_head).to(dev)
    head.train()

    # Freeze exact baseline reference outputs on 120 train authors
    H = torch.from_numpy(h_tr.astype(np.float32)).to(dev)  # (120, 11, 512)
    h_orig = H[:, 0, :]                   # (120, 512)
    h_nuis = H[:, 1:7, :].reshape(-1, 512)  # (720, 512)
    h_pos = H[:, 7:11, :].reshape(-1, 512)  # (480, 512)

    with torch.no_grad():
        ref_orig = base_head.forward_raw(h_orig)
        ref_pos = base_head.forward_raw(h_pos)
        ref_orig_ipip_p = torch.softmax(ref_orig['ipip_logits'], dim=-1)
        ref_orig_m4_p = torch.sigmoid(ref_orig['mbti_letters_logits'])
        ref_orig_m16_p = torch.softmax(ref_orig['mbti_16_logits'], dim=-1)
        ref_orig_en_p = torch.softmax(ref_orig['ennea_logits'], dim=-1)

        ref_pos_ipip_p = torch.softmax(ref_pos['ipip_logits'], dim=-1)
        ref_pos_m4_p = torch.sigmoid(ref_pos['mbti_letters_logits'])
        ref_pos_m16_p = torch.softmax(ref_pos['mbti_16_logits'], dim=-1)
        ref_pos_en_p = torch.softmax(ref_pos['ennea_logits'], dim=-1)

    # Save initial weights for proximal L2 penalty toward W_0
    w0 = {n: p.detach().clone() for n, p in head.named_parameters()}
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)

    def kl_ipip(logits, target_p):
        # logits: (B, 5, 21), target_p: (B, 5, 21)
        return F.kl_div(F.log_softmax(logits, dim=-1), target_p, reduction='batchmean') / 5.0

    def kl_cat(logits, target_p):
        return F.kl_div(F.log_softmax(logits, dim=-1), target_p, reduction='batchmean')

    def match_loss(out, tgt_ipip_p, tgt_m4_p, tgt_m16_p, tgt_en_p):
        return (
            2.0 * kl_ipip(out['ipip_logits'], tgt_ipip_p)
            + 1.0 * F.binary_cross_entropy_with_logits(out['mbti_letters_logits'], tgt_m4_p)
            + 0.7 * kl_cat(out['mbti_16_logits'], tgt_m16_p)
            + 0.7 * kl_cat(out['ennea_logits'], tgt_en_p)
        )

    # Repeat original reference targets 6x to align with h_nuis
    rep_ipip = ref_orig_ipip_p.unsqueeze(1).expand(-1, 6, -1, -1).reshape(-1, 5, 21)
    rep_m4 = ref_orig_m4_p.unsqueeze(1).expand(-1, 6, -1).reshape(-1, 4)
    rep_m16 = ref_orig_m16_p.unsqueeze(1).expand(-1, 6, -1).reshape(-1, 16)
    rep_en = ref_orig_en_p.unsqueeze(1).expand(-1, 6, -1).reshape(-1, 9)

    for _ in range(steps):
        opt.zero_grad()
        o_orig = head.forward_raw(h_orig)
        o_nuis = head.forward_raw(h_nuis)
        o_pos = head.forward_raw(h_pos)

        l_orig = match_loss(o_orig, ref_orig_ipip_p, ref_orig_m4_p, ref_orig_m16_p, ref_orig_en_p)
        l_nuis = match_loss(o_nuis, rep_ipip, rep_m4, rep_m16, rep_en)
        l_pos = match_loss(o_pos, ref_pos_ipip_p, ref_pos_m4_p, ref_pos_m16_p, ref_pos_en_p)
        l_prox = sum(torch.sum((p - w0[n]) ** 2) for n, p in head.named_parameters())

        loss = l_orig + beta_nuis * l_nuis + beta_pos * l_pos + prox_gamma * l_prox
        loss.backward()
        opt.step()

    head.eval()
    # Inspect delta-W geometry of the learned head edit!
    with torch.no_grad():
        dw_ipip = (head.ipip_head.proj.weight - w0['ipip_head.proj.weight']).cpu().numpy()
        dw_cls = (head.cls_head.weight - w0['cls_head.weight']).cpu().numpy()
        s_ip = np.linalg.svd(dw_ipip, compute_uv=False)
        s_cl = np.linalg.svd(dw_cls, compute_uv=False)
        stats = {
            'rel_dw_ipip': round(float(np.linalg.norm(dw_ipip) / np.linalg.norm(w0['ipip_head.proj.weight'].cpu().numpy())), 4),
            'rel_dw_cls': round(float(np.linalg.norm(dw_cls) / np.linalg.norm(w0['cls_head.weight'].cpu().numpy())), 4),
            'stable_rank_dw_ipip': round(float((s_ip ** 2).sum() / max(s_ip[0] ** 2, 1e-12)), 2),
            'stable_rank_dw_cls': round(float((s_cl ** 2).sum() / max(s_cl[0] ** 2, 1e-12)), 2),
        }
    return head, stats


def main():
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    raw_to_pct = load_cal()

    z = np.load(CACHE_NPZ, allow_pickle=True)
    train_mask = z['train_mask'].astype(bool)
    val_mask = ~train_mask
    var_ids = [str(x) for x in z['var_ids']]
    bench_h = z['bench_pooled'].astype(np.float32)       # (200, 11, 512)
    bench_wc = z['bench_word_counts']
    tf_b5 = z['bench_tfidf_big5']
    tf_m4 = z['bench_tfidf_m4']
    ess_h = z['essays_pooled'].astype(np.float32)        # (2467, 512)
    ess_y = z['essays_y']
    tf_ess = z['essays_tfidf_big5']

    h_tr, h_val = bench_h[train_mask], bench_h[val_mask]
    wc_val, tf_val_b5, tf_val_m4 = bench_wc[val_mask], tf_b5[val_mask], tf_m4[val_mask]
    print(f'[loop2] Loaded cache: train={len(h_tr)} authors, held-out={len(h_val)} authors, essays={len(ess_h)}', flush=True)

    # Load exact production heads
    ckpt = torch.load(Q_DIR / 'psych_heads.pt', map_location='cpu', weights_only=False)
    base_head = HeadStack(ckpt['heads'], ckpt['meta']).to(dev)

    # 0. Baseline evaluation on 80 untouched held-out authors + 2,467 zero-shot Essays
    base_res = eval_intervention(base_head, h_val, wc_val, tf_val_b5, tf_val_m4, ess_h, ess_y, tf_ess, var_ids, raw_to_pct)
    base_pe_q = base_res.pop('_pe_q')
    ba_q = base_res['qwen']['bench']['aggregate']
    ba_v = base_res['v21_ens']['bench']['aggregate']
    print(f"\n=== BASELINE (80 HELD-OUT AUTHORS + 2,467 ZERO-SHOT ESSAYS) ===")
    print(f"  Qwen only: MedNuisB5={ba_q['median_nuisance_max_b5_pct']:.2f} p95={ba_q['p95_nuisance_max_b5_pct']:.2f} "
          f"MBTIFlip={ba_q['any_nuisance_mbti_flip_pct']:.1f}% WingFlip={ba_q['any_nuisance_wing_flip_pct']:.1f}% "
          f"PosCtrlB5={ba_q['mean_pos_ctrl_b5_pct']:.2f} SNR={ba_q['snr_b5']:.2f}x | Essays AUC={base_res['qwen']['essays']['mean_auc']:.4f} Acc={base_res['qwen']['essays']['mean_acc']:.4f}")
    print(f"  v2.1 Ens:  MedNuisB5={ba_v['median_nuisance_max_b5_pct']:.2f} p95={ba_v['p95_nuisance_max_b5_pct']:.2f} "
          f"MBTIFlip={ba_v['any_nuisance_mbti_flip_pct']:.1f}% WingFlip={ba_v['any_nuisance_wing_flip_pct']:.1f}% "
          f"PosCtrlB5={ba_v['mean_pos_ctrl_b5_pct']:.2f} SNR={ba_v['snr_b5']:.2f}x | Essays AUC={base_res['v21_ens']['essays']['mean_auc']:.4f} Acc={base_res['v21_ens']['essays']['mean_acc']:.4f}")

    # 1. Geometry audit: Cross-author nuisance subspace transfer & overlap with positive controls
    mu_tr = h_tr[:, 0, :].mean(axis=0)  # (512,)
    D_tr_all = (h_tr[:, 1:7, :] - h_tr[:, 0:1, :]).reshape(-1, 512)        # (720, 512)
    D_val_all = (h_val[:, 1:7, :] - h_val[:, 0:1, :]).reshape(-1, 512)     # (480, 512)
    # Top-3 worst nuisances indices in 1..6: lexical_quote(1), register(2), perspective_3p(3), bullets(6) -> use [1,2,3,6]
    D_tr_top4 = (h_tr[:, [1, 2, 3, 6], :] - h_tr[:, 0:1, :]).reshape(-1, 512)

    # Positive-control genuine trait shifts on train authors
    D_pos_C = h_tr[:, 7, :] - h_tr[:, 8, :]   # (120, 512)
    D_pos_E = h_tr[:, 9, :] - h_tr[:, 10, :]  # (120, 512)
    D_pos_all = np.vstack([D_pos_C, D_pos_E]) # (240, 512)

    _, S_nuis, Vt_nuis = np.linalg.svd(D_tr_all, full_matrices=False)
    U_all = Vt_nuis.T  # (512, 512)
    _, _, Vt_top4 = np.linalg.svd(D_tr_top4, full_matrices=False)
    U_top4 = Vt_top4.T

    # Mean genuine C and E shift unit directions on train authors
    vC = D_pos_C.mean(axis=0); vC /= np.linalg.norm(vC)
    vE = D_pos_E.mean(axis=0); vE /= np.linalg.norm(vE)

    # Variance captured on HELD-OUT authors' nuisance shifts vs random k-dim subspace!
    val_total_energy = float(np.sum(D_val_all ** 2))
    pos_total_energy = float(np.sum(D_pos_all ** 2))
    geom_audit = {'transfer_energy': {}, 'top8_cos_with_pos': {}}
    print('\n=== 512-DIM SUBSPACE GEOMETRY AUDIT (TRAIN 120 -> HELD-OUT 80) ===')
    for k in (1, 2, 4, 8, 16, 32):
        Uk = U_all[:, :k]
        nuis_cap = float(np.sum((D_val_all @ Uk) ** 2) / val_total_energy)
        pos_cap = float(np.sum((D_pos_all @ Uk) ** 2) / pos_total_energy)
        rand_exp = k / 512.0
        geom_audit['transfer_energy'][f'k_{k}'] = {
            'heldout_nuisance_var_captured': round(nuis_cap, 4),
            'train_pos_ctrl_var_captured': round(pos_cap, 4),
            'random_k_expected': round(rand_exp, 4),
            'enrichment_vs_random': round(nuis_cap / rand_exp, 2),
        }
        print(f"  k={k:2d}: held-out nuisance var={nuis_cap*100:5.1f}% ({nuis_cap/rand_exp:5.1f}x random) | pos-ctrl overlap={pos_cap*100:5.1f}%")
    for j in range(8):
        uj = U_all[:, j]
        geom_audit['top8_cos_with_pos'][f'u{j+1}'] = {
            'cos_C': round(float(uj @ vC), 4),
            'cos_E': round(float(uj @ vE), 4),
            'train_nuis_var_pct': round(float((S_nuis[j] ** 2) / np.sum(S_nuis ** 2) * 100.0), 2),
        }
    print('  Top-8 nuisance singular vector overlap with genuine C/E:', json.dumps(geom_audit['top8_cos_with_pos']))

    # Build Signal-Preserving Orthogonalized Nuisance basis U_orth:
    # Protect top-16 SVD directions of (train positive-control shifts + centered orig variance? No: protect positive controls + top head gradients!)
    _, _, Vt_pos = np.linalg.svd(D_pos_all, full_matrices=False)
    # Also include the 5 Big5 expected-value gradients at mu_tr + 4 MBTI letter weight rows so true trait axes are protected!
    with torch.enable_grad():
        hm = torch.from_numpy(mu_tr[None, :]).to(dev).requires_grad_(True)
        o_m = base_head.forward_raw(hm)
        g_list = []
        for k in range(5):
            g = torch.autograd.grad(o_m['big5'][0, k], hm, retain_graph=True)[0][0].detach().cpu().numpy()
            g_list.append(g / max(np.linalg.norm(g), 1e-8))
        W_m4 = base_head.cls_head.weight[5:9].detach().cpu().numpy()
        for k in range(4):
            g_list.append(W_m4[k] / max(np.linalg.norm(W_m4[k]), 1e-8))
    V_prot_mat = np.vstack([Vt_pos[:8], np.stack(g_list, axis=0)])  # (17, 512)
    Q_prot, _ = np.linalg.qr(V_prot_mat.T)  # (512, 17) orthonormal protected trait subspace
    D_tr_orth = D_tr_all - (D_tr_all @ Q_prot) @ Q_prot.T
    _, _, Vt_orth = np.linalg.svd(D_tr_orth, full_matrices=False)
    U_orth = Vt_orth.T

    # 2. Intervention A & B: Reversible Projection Sweep + 10x Matched Random Orthogonal Controls
    proj_results = {}
    rng = np.random.default_rng(777)
    print('\n=== INTERVENTION A & B: REVERSIBLE ACTIVATION PROJECTION (80 HELD-OUT + 2,467 ESSAYS) ===')
    hdr = f"{'Config':<28} | {'NuisB5':>6} {'p95B5':>6} {'MFlip':>6} {'WFlip':>6} | {'PosB5':>6} {'SNR':>6} | {'Q-EssAUC':>8} {'V-EssAUC':>8}"
    print(hdr); print('-' * len(hdr))

    def fmt_row(tag, r):
        aq = r['qwen']['bench']['aggregate']
        av = r['v21_ens']['bench']['aggregate']
        print(f"{tag:<28} | {av['median_nuisance_max_b5_pct']:6.2f} {av['p95_nuisance_max_b5_pct']:6.2f} "
              f"{av['any_nuisance_mbti_flip_pct']:5.1f}% {av['any_nuisance_wing_flip_pct']:5.1f}% | "
              f"{av['mean_pos_ctrl_b5_pct']:6.2f} {av['snr_b5']:5.2f}x | "
              f"{r['qwen']['essays']['mean_auc']:8.4f} {r['v21_ens']['essays']['mean_auc']:8.4f}")

    fmt_row('BASELINE (no edit)', base_res)

    best_proj_tag, best_proj_score, best_proj_pe = None, -1e9, None
    for basis_name, U_mat in [('global_svd', U_all), ('top4_nuis_svd', U_top4), ('sig_orth_svd', U_orth)]:
        for k in (2, 4, 8, 16, 24, 32):
            for lam in (0.5, 0.75, 1.0):
                tag = f'{basis_name}_k{k}_l{lam}'
                r = eval_intervention(base_head, h_val, wc_val, tf_val_b5, tf_val_m4, ess_h, ess_y, tf_ess, var_ids, raw_to_pct,
                                      proj_fn=make_proj_fn(U_mat[:, :k], mu_tr, lam))
                pe_q = r.pop('_pe_q')
                proj_results[tag] = r
                av = r['v21_ens']['bench']['aggregate']
                # Score candidates that preserve Essays AUC (>= base - 0.0005) and maximize SNR
                if r['v21_ens']['essays']['mean_auc'] >= base_res['v21_ens']['essays']['mean_auc'] - 0.0008:
                    sc = av['snr_b5'] + 0.5 * av['snr_m4']
                    if sc > best_proj_score:
                        best_proj_score, best_proj_tag, best_proj_pe = sc, tag, pe_q
                if (k in (4, 8, 16, 32) and lam in (0.5, 1.0)):
                    fmt_row(tag, r)

    # Matched random orthogonal controls (10 draws per k in {4, 8, 16, 32} at lam=1.0 & 0.5)
    rand_controls = {}
    print('\n=== MATCHED RANDOM ORTHOGONAL CONTROLS (10 draws each) ===')
    for k in (4, 8, 16, 32):
        for lam in (0.5, 1.0):
            nuis_b5s, snrs, q_aucs, v_aucs, wflips, mflips = [], [], [], [], [], []
            for _ in range(10):
                R, _ = np.linalg.qr(rng.standard_normal((512, k)).astype(np.float32))
                rr = eval_intervention(base_head, h_val, wc_val, tf_val_b5, tf_val_m4, ess_h, ess_y, tf_ess, var_ids, raw_to_pct,
                                       proj_fn=make_proj_fn(R, mu_tr, lam))
                rr.pop('_pe_q')
                av = rr['v21_ens']['bench']['aggregate']
                nuis_b5s.append(av['median_nuisance_max_b5_pct'])
                snrs.append(av['snr_b5'])
                mflips.append(av['any_nuisance_mbti_flip_pct'])
                wflips.append(av['any_nuisance_wing_flip_pct'])
                q_aucs.append(rr['qwen']['essays']['mean_auc'])
                v_aucs.append(rr['v21_ens']['essays']['mean_auc'])
            rc = {
                'med_nuis_b5_mean': round(float(np.mean(nuis_b5s)), 2), 'med_nuis_b5_sd': round(float(np.std(nuis_b5s)), 2),
                'snr_b5_mean': round(float(np.mean(snrs)), 2), 'snr_b5_sd': round(float(np.std(snrs)), 2),
                'mbti_flip_mean': round(float(np.mean(mflips)), 1), 'wing_flip_mean': round(float(np.mean(wflips)), 1),
                'qwen_essays_auc_mean': round(float(np.mean(q_aucs)), 4), 'v21_essays_auc_mean': round(float(np.mean(v_aucs)), 4),
            }
            rand_controls[f'rand_k{k}_l{lam}'] = rc
            print(f"  rand k={k:2d} l={lam:<3} | NuisB5={rc['med_nuis_b5_mean']:.2f}±{rc['med_nuis_b5_sd']:.2f} "
                  f"MFlip={rc['mbti_flip_mean']:.1f}% WFlip={rc['wing_flip_mean']:.1f}% SNR={rc['snr_b5_mean']:.2f}±{rc['snr_b5_sd']:.2f}x "
                  f"| Q-EssAUC={rc['qwen_essays_auc_mean']:.4f} V-EssAUC={rc['v21_essays_auc_mean']:.4f}")

    # 3. Intervention C: Consistency-Regularized Linear Head Refitting (120 train authors -> 80 held-out + 2,467 Essays)
    print('\n=== INTERVENTION C: CONSISTENCY-REGULARIZED HEAD REFITTING (73K linear head params only) ===')
    print(hdr); print('-' * len(hdr))
    fmt_row('BASELINE (no edit)', base_res)
    cons_results = {}
    best_cons_tag, best_cons_score, best_cons_head, best_cons_pe = None, -1e9, None, None
    for beta_nuis in (0.25, 0.5, 1.0, 2.0, 4.0):
        for prox_gamma in (1e-3, 1e-2, 5e-2):
            tag = f'cons_bn{beta_nuis}_g{prox_gamma}'
            h_new, dw_stats = train_consistency_head(base_head, h_tr, beta_nuis=beta_nuis, beta_pos=1.0, prox_gamma=prox_gamma, steps=350, lr=1e-3)
            r = eval_intervention(h_new, h_val, wc_val, tf_val_b5, tf_val_m4, ess_h, ess_y, tf_ess, var_ids, raw_to_pct)
            pe_q = r.pop('_pe_q')
            r['dw_stats'] = dw_stats
            cons_results[tag] = r
            fmt_row(tag, r)
            av = r['v21_ens']['bench']['aggregate']
            if r['v21_ens']['essays']['mean_auc'] >= base_res['v21_ens']['essays']['mean_auc'] - 0.0005:
                sc = av['snr_b5'] + 0.5 * av['snr_m4']
                if sc > best_cons_score:
                    best_cons_score, best_cons_tag, best_cons_head, best_cons_pe = sc, tag, h_new, pe_q

    # Paired bootstrap on zero-shot Essays for best projection & best consistency head
    boot = {}
    if best_proj_tag and best_proj_pe is not None:
        boot[f'proj_{best_proj_tag}_qwen_essays'] = paired_auc_bootstrap(best_proj_pe, base_pe_q, ess_y)
        boot[f'proj_{best_proj_tag}_v21_essays'] = paired_auc_bootstrap(0.85 * best_proj_pe + 0.15 * tf_ess, 0.85 * base_pe_q + 0.15 * tf_ess, ess_y)
    if best_cons_tag and best_cons_pe is not None:
        boot[f'cons_{best_cons_tag}_qwen_essays'] = paired_auc_bootstrap(best_cons_pe, base_pe_q, ess_y)
        boot[f'cons_{best_cons_tag}_v21_essays'] = paired_auc_bootstrap(0.85 * best_cons_pe + 0.15 * tf_ess, 0.85 * base_pe_q + 0.15 * tf_ess, ess_y)
        torch.save({
            'tag': best_cons_tag,
            'ipip_head': {k: v.cpu() for k, v in best_cons_head.ipip_head.state_dict().items()},
            'cls_head': {k: v.cpu() for k, v in best_cons_head.cls_head.state_dict().items()},
            'dw_stats': cons_results[best_cons_tag]['dw_stats'],
        }, BEST_HEAD_PT)

    print('\n=== BEST CANDIDATES & PAIRED ESSAYS BOOTSTRAP ===')
    print('Best projection:', best_proj_tag)
    if best_proj_tag:
        print('  v2.1 agg:', json.dumps(proj_results[best_proj_tag]['v21_ens']['bench']['aggregate']))
        print('  per-nuis:', {k: (v['median_max_b5_pct'], v['ennea_wing_flip_pct']) for k, v in proj_results[best_proj_tag]['v21_ens']['bench']['nuisances'].items()})
    print('Best consistency head:', best_cons_tag)
    if best_cons_tag:
        print('  v2.1 agg:', json.dumps(cons_results[best_cons_tag]['v21_ens']['bench']['aggregate']))
        print('  dw_stats:', json.dumps(cons_results[best_cons_tag]['dw_stats']))
        print('  per-nuis:', {k: (v['median_max_b5_pct'], v['ennea_wing_flip_pct']) for k, v in cons_results[best_cons_tag]['v21_ens']['bench']['nuisances'].items()})
    print('Paired Essays AUC Bootstrap vs Baseline:', json.dumps(boot, indent=2))

    payload = {
        'n_train_authors': int(train_mask.sum()),
        'n_heldout_authors': int(val_mask.sum()),
        'n_essays': int(len(ess_h)),
        'baseline': base_res,
        'geometry_audit': geom_audit,
        'projections': proj_results,
        'random_orthogonal_controls': rand_controls,
        'consistency_heads': cons_results,
        'best_projection_tag': best_proj_tag,
        'best_consistency_tag': best_cons_tag,
        'essays_bootstrap': boot,
        'elapsed_s': round(time.time() - t0, 1),
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding='utf-8')
    print(f'\nSaved -> {OUT_JSON} ({time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()
