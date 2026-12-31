"""Export reversible v2.2 head checkpoint (rank-4 spectral edit on O/N + consistency cls_head)
and recalibrated Gen-Pop domain norms without modifying the original v2.0/v2.1 artifacts.

Produces:
  - data/stage2/v2_cloud/qwen35_4b_distilled/psych_heads_v22.pt
  - data/stage2/v2_cloud/genpop_calibration_v22.json

Originals preserved untouched:
  - data/stage2/v2_cloud/qwen35_4b_distilled/psych_heads.pt
  - data/stage2/v2_cloud/genpop_calibration.json
"""
from __future__ import annotations

import copy, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'src'))

from train_cloud_distill import eval_essays
import run_loop2_ablation as l2
from validate_spectral_head_edit import make_per_trait_edited_head

V2_DIR = ROOT / 'data/stage2/v2_cloud'
Q_DIR = V2_DIR / 'qwen35_4b_distilled'
BASE_HEAD_PT = Q_DIR / 'psych_heads.pt'
OUT_HEAD_PT = Q_DIR / 'psych_heads_v22.pt'
BASE_CAL_JSON = V2_DIR / 'genpop_calibration.json'
OUT_CAL_JSON = V2_DIR / 'genpop_calibration_v22.json'
LOOP2_NPZ = V2_DIR / 'loop2_pooled_cache.npz'
FULL_NPZ = V2_DIR / 'pdb1583_on_pos_pooled.npz'
CONS_HEAD_PT = Q_DIR / 'loop2_candidate_head.pt'

LAMS_V22 = [0.75, 0.0, 0.0, 0.0, 0.50]  # [O, C, E, A, N]


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    z2 = np.load(LOOP2_NPZ, allow_pickle=True)
    zf = np.load(FULL_NPZ, allow_pickle=True)

    train_mask = z2['train_mask'].astype(bool)
    h_tr = z2['bench_pooled'][train_mask].astype(np.float32)  # (120, 11, 512)
    mu_tr = h_tr[:, 0, :].mean(axis=0)
    D_tr = (h_tr[:, 1:7, :] - h_tr[:, 0:1, :]).reshape(-1, 512)
    _, _, Vt_nuis = np.linalg.svd(D_tr, full_matrices=False)
    U4_nuis = Vt_nuis[:4].T  # (512, 4)

    base_ckpt = torch.load(BASE_HEAD_PT, map_location='cpu', weights_only=False)
    cons_ckpt = torch.load(CONS_HEAD_PT, map_location='cpu', weights_only=False)
    base_head = l2.HeadStack(base_ckpt['heads'], base_ckpt['meta']).to(dev)
    edited_head = make_per_trait_edited_head(base_head, U4_nuis, mu_tr, LAMS_V22, cons_ckpt['cls_head'])

    # Clone full heads dict (preserving layer_pool, tok_pool, facet_head, rnc_proj verbatim)
    new_heads = {k: v.clone() for k, v in base_ckpt['heads'].items()}
    for k, v in edited_head.ipip_head.state_dict().items():
        new_heads[f'ipip_head.{k}'] = v.cpu()
    for k, v in edited_head.cls_head.state_dict().items():
        new_heads[f'cls_head.{k}'] = v.cpu()

    new_meta = copy.deepcopy(base_ckpt['meta'])
    new_meta['v22_edit'] = {
        'name': 'nuis_U4_O0.75_N0.5_plus_cons_cls',
        'ipip_lams_OCEAN': LAMS_V22,
        'subspace_rank': 4,
        'subspace_source': '120 train counterfactual nuisance shifts (U4_nuis)',
        'cls_head_source': cons_ckpt['tag'],
        'cls_head_dw_stats': cons_ckpt['dw_stats'],
        'reversible_base': 'psych_heads.pt',
    }
    torch.save({
        'heads': new_heads,
        'meta': new_meta,
        'v22_projection': {'U4_nuis': U4_nuis.astype(np.float32), 'mu_tr': mu_tr.astype(np.float32), 'lams': LAMS_V22},
    }, OUT_HEAD_PT)

    # Verify exact zero-shot Essays parity directly from saved psych_heads_v22.pt
    reloaded = torch.load(OUT_HEAD_PT, map_location='cpu', weights_only=False)
    ver_head = l2.HeadStack(reloaded['heads'], reloaded['meta']).to(dev)
    pe_q = ver_head.predict_np(z2['essays_pooled'].astype(np.float32))['big5']
    pe_v = 0.85 * pe_q + 0.15 * z2['essays_tfidf_big5']
    ev_q = eval_essays(pe_q, z2['essays_y'])
    ev_v = eval_essays(pe_v, z2['essays_y'])
    print(f'[export_v22] Saved {OUT_HEAD_PT.name} ({OUT_HEAD_PT.stat().st_size/1e6:.2f} MB)')
    print(f"[export_v22] Verified Essays Qwen: AUC={ev_q['mean_auc']:.4f} Acc={ev_q['mean_acc']*100:.2f}% | per_trait={ev_q['per_trait_auc']}")
    print(f"[export_v22] Verified Essays v2.2: AUC={ev_v['mean_auc']:.4f} Acc={ev_v['mean_acc']*100:.2f}% | per_trait={ev_v['per_trait_auc']}")
    assert ev_q['mean_auc'] >= 0.6305 and ev_v['mean_auc'] >= 0.6312

    # Recalibrate Gen-Pop domain norms on the 1,583 v2.2 PDB crop distribution (keeping facets & sex offsets intact)
    p_pdb_q = ver_head.predict_np(zf['pdb_pooled'].astype(np.float32))['big5']
    p_pdb_v = 0.85 * p_pdb_q + 0.15 * zf['pdb_tfidf_big5'].astype(np.float32)
    cal = json.loads(BASE_CAL_JSON.read_text(encoding='utf-8'))
    cal['about'] = (
        'v2.2 General-population calibration mapping v2.2 per-task ensemble (rank-4 edited O=0.75/N=0.5 '
        '+ 15% Clean TF-IDF v2) PDB crop distribution (N=1,583) to Johnson N=619,150 IPIP-NEO-120 norms. '
        'Sex offsets from Kajonius & Johnson (2018).'
    )
    for k, d in enumerate('OCEAN'):
        cal['domains'][d]['pdb_pred_mu'] = round(float(p_pdb_v[:, k].mean()), 3)
        cal['domains'][d]['pdb_pred_sd'] = round(float(p_pdb_v[:, k].std()), 3)
    OUT_CAL_JSON.write_text(json.dumps(cal, indent=2), encoding='utf-8')
    print(f'[export_v22] Saved recalibrated {OUT_CAL_JSON.name}:')
    for d in 'OCEAN':
        c = cal['domains'][d]
        print(f"  {d}: pdb_mu={c['pdb_pred_mu']:.2f} pdb_sd={c['pdb_pred_sd']:.2f} -> genpop_mu={c['genpop_mu']:.2f} genpop_sd={c['genpop_sd']:.2f}")


if __name__ == '__main__':
    main()
