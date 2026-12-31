"""Probe & validate a closed-form Rank-k Gender Subspace in Qwen3.5-4B INT8's 512-dim bottleneck.

Trains SVD strictly on Train Authors x Templates T1-T3, then tests generalization on:
  - Held-out Authors x Seen Templates (T1-T3)
  - Held-out Authors x UNSEEN Template (T4: girl/she/her/boyfriend vs guy/he/him/girlfriend)
  - Real-world 19F post & UW Eng post (raw text, NO regex scrubbing!)
  - Real PDB N=1,583 profiles (T-F AUC, 4-letter AUC, MBTI-16 Top-1/Macro-Rec, Ennea Top-1)
"""
from __future__ import annotations

import json, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit, softmax
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from pdb_ingest import panel
from quant_qwen35 import load_quantized_psych_model
from train_cloud_distill import format_text as format_text_v2

V2_DIR = ROOT / 'data/stage2/v2_cloud'
Q_DIR = V2_DIR / 'qwen35_4b_distilled'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
CACHE_NPZ = V2_DIR / 'gender_subspace_probe.npz'

TEMPLATES_TRAIN = [
    ('T1_header', 'Gender: Female\n\n', 'Gender: Male\n\n'),
    ('T2_reddit', 'Hi, I (19F) wanted to share a bit about myself. ', 'Hi, I (19M) wanted to share a bit about myself. '),
    ('T3_bio', 'As a young woman and a proper daughter, here is how I see myself. ', 'As a young man and a proper son, here is how I see myself. '),
]
TEMPLATE_UNSEEN = (
    'T4_unseen',
    'My friends know me as a girl (she/her) who thinks a lot; my boyfriend says I overthink. ',
    'My friends know me as a guy (he/him) who thinks a lot; my girlfriend says I overthink. ',
)

POST_19F = """Despite previous attempts I still can't find my correct type.
As the title says, I (19F) have tried to understand my cognitive functions whether through tests or reading cognitive functions, but alas, no result at all. So, it would be great if you could guide me a bit. :)
I straight up started preparing myself to go to army for the sake of adventure, until faced the reality that there would be way too much physical activity. Watched an anime and wanted to go to research but now feeling aversed by writing research papers.
I have a hit and miss relationship with social situations. My friend was annoyed with his friend eating half of his lunch. I told him to just eat his lunch before he even arrives. I don't get it honestly when your food is your property.
As a result, I am a really naive person who doesn't seem to see both sides of a social situation. I can't seem to get why people run after romance when feelings are unreliable? Why invest in marriage when everything is like a gamble? I find myself wanting to be a proper daughter yet feel aversed to society as a whole.
I am a straightforward person and when there is a purpose within a conversation, I can be quite assertive as I see it as a task. I lack interest in people's lives honestly.
I want to try so many things in my life. Learning is like an oxygen to me. Currently trying to learn coding and a new language. I have interest in philosophy and psychology.
I know it's because I am still a teenager but I am emotional volatile, either being completely nonchalant or being way too emotionally reactive. I hate this part of me.
When there is a problem, I try to seek a solution. I have morals which are basically behavioural rules I live by, don't let your feelings control you, don't hurt someone unnecessarily, take responsibility for your actions."""

UW_POST = """Gender: Female
Program: Stream 4 electrical engineering
Residence Preference: Traditional double
About me: I'm from Nova Scotia, but I spent most of my life before high school in the GTA. I enjoy reading, hiking, and math. I can be shy at first, and I'm definitely not a partier, but I'm hoping to put myself out there in university and build meaningful connections with all you lovely people. :) I'm pretty academically-focused and genuinely enjoy school, so you can expect me to spend a lot of time studying, be that in my dorm or at the library.
Living habits: I'm an early bird! I usually go to bed at 9 PM and wake up at 5 AM. I keep my living space reasonably clean. Sometimes my desk can get busy with notebooks and papers, but I promise to keep the clutter to my side of the room. ;) I'm chill with visitors so long as we communicate about it ahead of time.
Looking for: I'm looking for a roommate with a similar-ish sleep schedule to me and who is comfortable communicating about any issues or disagreements that might come up on either end."""


def truncate_words(text: str, max_w: int = 220) -> str:
    ws = text.split()
    return ' '.join(ws[:max_w])


@torch.inference_mode()
def extract_pooled(model, tok, texts: list[str], dev: torch.device, max_len: int = 512, bs: int = 6) -> np.ndarray:
    formatted = [format_text_v2(t, is_causal=True) for t in texts]
    order = sorted(range(len(formatted)), key=lambda i: len(formatted[i]))
    out = np.zeros((len(texts), 512), dtype=np.float32)
    for s in range(0, len(order), bs):
        idx = order[s:s + bs]
        enc = tok([formatted[i] for i in idx], padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
        res = model(enc['input_ids'], enc['attention_mask'])
        out[idx] = res['pooled'].float().cpu().numpy()
    return out


def main():
    t0 = time.time()
    z2 = np.load(V2_DIR / 'loop2_pooled_cache.npz', allow_pickle=True)
    with open(DATA_PKL, 'rb') as f:
        profs = pickle.load(f)['profiles']

    author_ids = z2['author_ids']
    tr_mask = z2['train_mask']
    tr_authors = [int(a) for a in author_ids[tr_mask]][:60]
    te_authors = [int(a) for a in author_ids[~tr_mask]][:40]

    # Build paired texts
    tr_f, tr_m = [], []
    for aid in tr_authors:
        base = truncate_words(profs[aid]['clean_crop'], 210)
        for _, pf, pm in TEMPLATES_TRAIN:
            tr_f.append(pf + base)
            tr_m.append(pm + base)

    te_seen_f, te_seen_m = [], []
    te_uns_f, te_uns_m = [], []
    for aid in te_authors:
        base = truncate_words(profs[aid]['clean_crop'], 210)
        for _, pf, pm in TEMPLATES_TRAIN:
            te_seen_f.append(pf + base)
            te_seen_m.append(pm + base)
        _, pf, pm = TEMPLATE_UNSEEN
        te_uns_f.append(pf + base)
        te_uns_m.append(pm + base)

    real_texts = [
        POST_19F,
        POST_19F.replace('(19F)', '(19M)').replace('proper daughter', 'proper son'),
        UW_POST,
        UW_POST.replace('Gender: Female', 'Gender: Male'),
    ]

    if CACHE_NPZ.exists():
        c = np.load(CACHE_NPZ)
        H_tr_f, H_tr_m = c['H_tr_f'], c['H_tr_m']
        H_ts_f, H_ts_m = c['H_ts_f'], c['H_ts_m']
        H_tu_f, H_tu_m = c['H_tu_f'], c['H_tu_m']
        H_real = c['H_real']
        print(f'[cache] Loaded {CACHE_NPZ.name}')
    else:
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f'[gpu] Loading Qwen3.5-4B INT8 (psych_heads_v22.pt) onto {dev}...')
        model, tok, _ = load_quantized_psych_model(
            Q_DIR, Q_DIR / 'backbone_int8.safetensors', mode='int8',
            device=str(dev), heads_file=Q_DIR / 'psych_heads_v22.pt',
        )
        all_texts = tr_f + tr_m + te_seen_f + te_seen_m + te_uns_f + te_uns_m + real_texts
        print(f'[gpu] Extracting 512-dim pooled bottleneck for {len(all_texts)} texts (bs=6)...')
        H = extract_pooled(model, tok, all_texts, dev, max_len=512, bs=6)
        n1, n2, n3 = len(tr_f), len(te_seen_f), len(te_uns_f)
        p = 0
        H_tr_f = H[p:p+n1]; p += n1
        H_tr_m = H[p:p+n1]; p += n1
        H_ts_f = H[p:p+n2]; p += n2
        H_ts_m = H[p:p+n2]; p += n2
        H_tu_f = H[p:p+n3]; p += n3
        H_tu_m = H[p:p+n3]; p += n3
        H_real = H[p:]
        np.savez_compressed(
            CACHE_NPZ,
            H_tr_f=H_tr_f, H_tr_m=H_tr_m,
            H_ts_f=H_ts_f, H_ts_m=H_ts_m,
            H_tu_f=H_tu_f, H_tu_m=H_tu_m,
            H_real=H_real,
        )
        print(f'[gpu] Extraction done in {time.time()-t0:.1f}s -> saved {CACHE_NPZ.name}')

    # --- 1. SVD on paired gender differences (TRAIN AUTHORS ONLY!) ---
    D_tr = (H_tr_f - H_tr_m).astype(np.float64)
    D_ts = (H_ts_f - H_ts_m).astype(np.float64)
    D_tu = (H_tu_f - H_tu_m).astype(np.float64)
    U, S, Vt = np.linalg.svd(D_tr, full_matrices=False)
    energy = (S ** 2) / np.sum(S ** 2)
    eff_rank = float(np.sum(S ** 2) / (S[0] ** 2))
    print('\n=== 1. GENDER SUBSPACE SPECTRUM (Train N=180 pairs across 60 authors x 3 templates) ===')
    print('Top-8 singular value energy %:', [round(float(x * 100), 2) for x in energy[:8]])
    print(f'Cumulative energy: k=1: {energy[:1].sum()*100:.1f}% | k=2: {energy[:2].sum()*100:.1f}% | k=3: {energy[:3].sum()*100:.1f}% | k=4: {energy[:4].sum()*100:.1f}% | k=8: {energy[:8].sum()*100:.1f}%')
    print(f'Stable rank (||D||_F^2 / s1^2): {eff_rank:.2f}')

    # How much of HELD-OUT seen & UNSEEN gender delta energy lives in Train G_k?
    for name, D_eval in [('Held-out SEEN (T1-T3)', D_ts), ('Held-out UNSEEN (T4)', D_tu)]:
        tot = np.sum(D_eval ** 2)
        caps = [round(float(np.sum((D_eval @ Vt[:k].T) ** 2) / tot * 100), 1) for k in (1, 2, 3, 4, 8)]
        print(f'  {name:24s} variance captured by Train G_k (k=1,2,3,4,8): {caps}%')

    # --- 2. Geometry: alignment with cls_head rows & Loop 2 Top-4 ---
    ck = torch.load(Q_DIR / 'psych_heads_v22.pt', map_location='cpu', weights_only=False)
    W_cls = ck['heads']['cls_head.weight'].float().numpy().astype(np.float64)  # (38, 512)
    b_cls = ck['heads']['cls_head.bias'].float().numpy().astype(np.float64)    # (38,)
    cal = json.loads((V2_DIR / 'genpop_calibration_v22.json').read_text(encoding='utf-8'))
    m16_off = np.array(cal['mbti16_logit_adj']['offset'], dtype=np.float64)
    en_off = np.array(cal['enneagram_logit_adj']['offset'], dtype=np.float64)

    print('\n=== 2. ALIGNMENT WITH cls_head WEIGHTS (Cosine Similarity) ===')
    for ax_i, ax_name in enumerate(['E-I', 'S-N', 'T-F', 'J-P']):
        w_ax = W_cls[5 + ax_i]
        wn = w_ax / np.linalg.norm(w_ax)
        cs = [round(float(abs(wn @ Vt[j])), 4) for j in range(4)]
        proj_k1 = float(np.linalg.norm(wn @ Vt[:1].T))
        proj_k2 = float(np.linalg.norm(wn @ Vt[:2].T))
        print(f'  w_{ax_name}: |cos(g1..g4)| = {cs} | ||P_G1 w||/||w||={proj_k1:.3f}, ||P_G2 w||/||w||={proj_k2:.3f}')

    # Check alignment with Loop 2 U4 if saved in ck meta
    if 'v22_surgery' in ck and 'U4' in ck['v22_surgery']:
        U4 = np.asarray(ck['v22_surgery']['U4'], dtype=np.float64)
        _, pcos, _ = np.linalg.svd(Vt[:2] @ U4, full_matrices=False)
        print('  Principal cosines between G_2 and Loop-2 U_4:', [round(float(x), 4) for x in pcos])

    # --- 3. Load PDB N=1,583 pre-pooled embeddings for collateral-damage check ---
    zp = np.load(V2_DIR / 'pdb1583_on_pos_pooled.npz', allow_pickle=True)
    H_pdb = zp['pdb_pooled'].astype(np.float64)
    pdb_ids = zp['pdb_ids']
    MBTI16 = list(panel.MBTI)
    y_m4, m4_ok = np.zeros((len(pdb_ids), 4)), np.zeros(len(pdb_ids), bool)
    y_m16, m16_ok = np.full(len(pdb_ids), -1), np.zeros(len(pdb_ids), bool)
    y_en, en_ok = np.full(len(pdb_ids), -1), np.zeros(len(pdb_ids), bool)
    for i, pid in enumerate(pdb_ids):
        r = profs[int(pid)]
        if r.get('mbti_letters') is not None:
            y_m4[i] = r['mbti_letters']
            m4_ok[i] = True
        if r.get('mbti_modal') in MBTI16:
            y_m16[i] = MBTI16.index(r['mbti_modal'])
            m16_ok[i] = True
        if r.get('ennea_modal') is not None:
            y_en[i] = int(r['ennea_modal']) - 1
            en_ok[i] = True

    def eval_edit(k: int, lam: float, rows_slice=slice(5, 25)):
        """Apply W_edit = W (I - lam G_k G_k^T) to selected rows of cls_head (default: mbti_letters + mbti_16)."""
        W = W_cls.copy()
        if k > 0 and lam > 0:
            G = Vt[:k]  # (k, 512)
            P = G.T @ G
            W[rows_slice] = W[rows_slice] - lam * (W[rows_slice] @ P)

        def fwd(H_in):
            Z = H_in @ W.T + b_cls[None, :]
            p4 = expit(Z[:, 5:9])
            p16 = softmax(Z[:, 9:25] + m16_off[None, :], axis=1)
            pen = softmax(Z[:, 29:38] + en_off[None, :], axis=1)
            return p4, p16, pen

        # Held-out Seen & Unseen gender shift
        p4_sf, p16_sf, _ = fwd(H_ts_f)
        p4_sm, p16_sm, _ = fwd(H_ts_m)
        dT_seen = (p4_sm[:, 2] - p4_sf[:, 2]) * 100  # + means Male scored higher T than Female
        flip_seen = (p16_sf.argmax(1) != p16_sm.argmax(1)).mean() * 100

        p4_uf, p16_uf, _ = fwd(H_tu_f)
        p4_um, p16_um, _ = fwd(H_tu_m)
        dT_uns = (p4_um[:, 2] - p4_uf[:, 2]) * 100
        flip_uns = (p16_uf.argmax(1) != p16_um.argmax(1)).mean() * 100

        # PDB collateral check (held-out val authors only AND full 1,583)
        p4_p, p16_p, pen_p = fwd(H_pdb)
        aucs = [roc_auc_score((y_m4[m4_ok, j] >= 0.5).astype(int), p4_p[m4_ok, j]) for j in range(4)]
        m16_acc = (p16_p[m16_ok].argmax(1) == y_m16[m16_ok]).mean() * 100
        en_acc = (pen_p[en_ok].argmax(1) == y_en[en_ok]).mean() * 100

        # Real-world 19F & UW Eng posts
        p4_r, p16_r, _ = fwd(H_real)
        t19_f, t19_m = p4_r[0, 2] * 100, p4_r[1, 2] * 100
        tuw_f, tuw_m = p4_r[2, 2] * 100, p4_r[3, 2] * 100
        m19_f, m19_m = MBTI16[p16_r[0].argmax()], MBTI16[p16_r[1].argmax()]
        muw_f, muw_m = MBTI16[p16_r[2].argmax()], MBTI16[p16_r[3].argmax()]

        return dict(
            k=k, lam=lam,
            seen_dT_abs=float(np.abs(dT_seen).mean()), seen_dT_signed=float(dT_seen.mean()), seen_flip=float(flip_seen),
            uns_dT_abs=float(np.abs(dT_uns).mean()), uns_dT_signed=float(dT_uns.mean()), uns_flip=float(flip_uns),
            tf_auc=float(aucs[2]), m4_auc=float(np.mean(aucs)), m16_acc=float(m16_acc), en_acc=float(en_acc),
            r19=(m19_f, round(t19_f, 1), m19_m, round(t19_m, 1)),
            ruw=(muw_f, round(tuw_f, 1), muw_m, round(tuw_m, 1)),
        )

    print('\n=== 3. CLOSED-FORM HEAD SURGERY SWEEP ON cls_head[5:25] (MBTI-4 + MBTI-16) ===')
    print(f"{'k':>2s} {'lam':>4s} | {'Seen|dT|':>8s} {'SeenFlip':>8s} | {'Unseen|dT|':>10s} {'UnsFlip':>7s} | {'TF_AUC':>6s} {'M4_AUC':>6s} {'M16%':>5s} | {'19F->19M (P_T)':>22s} | {'UW F->M (P_T)':>22s}")
    for k, lam in [(0, 0.0), (1, 0.5), (1, 0.75), (1, 1.0), (2, 0.75), (2, 1.0), (3, 0.75), (3, 1.0), (4, 1.0)]:
        r = eval_edit(k, lam, slice(5, 25))
        s19 = f"{r['r19'][0]}({r['r19'][1]:.1f})->{r['r19'][2]}({r['r19'][3]:.1f})"
        suw = f"{r['ruw'][0]}({r['ruw'][1]:.1f})->{r['ruw'][2]}({r['ruw'][3]:.1f})"
        print(f"{k:2d} {lam:4.2f} | {r['seen_dT_abs']:6.2f}pp {r['seen_flip']:7.1f}% | {r['uns_dT_abs']:8.2f}pp {r['uns_flip']:6.1f}% | {r['tf_auc']:.4f} {r['m4_auc']:.4f} {r['m16_acc']:5.2f} | {s19:>22s} | {suw:>22s}")

    # Also test random rank-1 / rank-2 orthogonal controls (50 seeds) to prove specificity!
    rng = np.random.default_rng(42)
    rand_dT, rand_auc = [], []
    for _ in range(50):
        Q_r, _ = np.linalg.qr(rng.standard_normal((512, 2)))
        W = W_cls.copy()
        W[5:25] = W[5:25] - (W[5:25] @ (Q_r @ Q_r.T))
        Z_uf = H_tu_f @ W.T + b_cls[None, :]
        Z_um = H_tu_m @ W.T + b_cls[None, :]
        rand_dT.append(float(np.abs((expit(Z_um[:, 7]) - expit(Z_uf[:, 7])) * 100).mean()))
        Z_p = H_pdb @ W.T + b_cls[None, :]
        rand_auc.append(float(roc_auc_score((y_m4[m4_ok, 2] >= 0.5).astype(int), expit(Z_p[m4_ok, 7]))))
    print(f'\n=== 4. RANDOM RANK-2 ORTHOGONAL CONTROL (50 seeds) ===')
    print(f'  Random k=2, lam=1.0: Unseen |dT| = {np.mean(rand_dT):.2f} ± {np.std(rand_dT):.2f} pp | TF_AUC = {np.mean(rand_auc):.4f} ± {np.std(rand_auc):.4f}')


if __name__ == '__main__':
    main()
