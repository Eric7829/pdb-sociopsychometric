"""Extract & cache 512-dim pooled activations from Qwen3.5-4B INT8 for Loop 2 research.

Caches:
  - 200 stratified English PDB authors x 11 counterfactual variants -> (200, 11, 512)
    with a strict stratified 120-train / 80-held-out author split.
  - All 2,467 untouched human Essays-Big5 texts -> (2467, 512) for blind transfer gating.
  - Clean TF-IDF v2 predictions on both sets so both Qwen-only and v2.1 Ensemble can be gated.

Uses length-sorted bs=6 batching on CUDA to avoid Windows WDDM VRAM spill and cut padding ~2x.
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

from train_cloud_distill import format_text as format_text_v2, load_essays
from quant_qwen35 import load_quantized_psych_model
from counterfactual_transforms import generate_live_probes
from run_counterfactual_bench import select_200_authors, predict_tfidf
from vigilante_panel import scrub_with_diff

V2_DIR = ROOT / 'data/stage2/v2_cloud'
DATA_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
ESSAYS_DIR = ROOT / 'data/external/essays-big5'
OUT_NPZ = V2_DIR / 'loop2_pooled_cache.npz'


@torch.no_grad()
def extract_pooled_sorted(model, tok, texts: list[str], dev: torch.device, bs: int = 6, max_len: int = 512, tag: str = '') -> np.ndarray:
    """Length-sorted bs=6 extraction of float32 512-d pooled vectors (exact index order restored)."""
    fmt = [format_text_v2(t, True) for t in texts]
    order = np.argsort([len(x) for x in fmt])
    N = len(fmt)
    out = np.empty((N, 512), dtype=np.float32)
    t0 = time.time()
    n_batches = (N + bs - 1) // bs
    for b_idx, i in enumerate(range(0, N, bs)):
        idxs = order[i:i + bs]
        batch_txt = [fmt[j] for j in idxs]
        enc = tok(batch_txt, padding=True, truncation=True, max_length=max_len, return_tensors='pt').to(dev)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(dev.type == 'cuda')):
            res = model(enc['input_ids'], enc['attention_mask'])
        out[idxs] = res['pooled'].float().cpu().numpy()
        if (b_idx + 1) % 60 == 0 or (b_idx + 1) == n_batches:
            el = time.time() - t0
            rate = (i + len(idxs)) / max(el, 1e-3)
            eta = (N - (i + len(idxs))) / max(rate, 1e-3)
            print(f'[extract {tag}] {b_idx+1}/{n_batches} ({i+len(idxs)}/{N}) | {rate:.2f} txt/s | elapsed {el:.1f}s | eta {eta:.1f}s', flush=True)
    return out


def make_stratified_author_split(authors: list[int], profs: dict, n_train: int = 120, seed: int = 123) -> np.ndarray:
    """Exact stratified 120-train / 80-held-out split across MBTI types."""
    rng = np.random.default_rng(seed)
    by_t = defaultdict(list)
    for i, aid in enumerate(authors):
        by_t[profs[aid]['mbti_modal']].append(i)
    train_idx = []
    val_idx = []
    for mt in sorted(by_t):
        idxs = list(by_t[mt])
        rng.shuffle(idxs)
        k = int(round(len(idxs) * (n_train / len(authors))))
        k = max(1, min(len(idxs) - 1, k)) if len(idxs) >= 2 else len(idxs)
        train_idx.extend(idxs[:k])
        val_idx.extend(idxs[k:])
    # Adjust to exact n_train
    while len(train_idx) > n_train:
        val_idx.append(train_idx.pop())
    while len(train_idx) < n_train:
        train_idx.append(val_idx.pop())
    mask = np.zeros(len(authors), dtype=bool)
    mask[train_idx] = True
    return mask


def main():
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = pickle.loads(DATA_PKL.read_bytes())
    profs, ids = data['profiles'], data['labeled_ids']

    authors = select_200_authors(profs, ids, n_target=200, seed=42)
    train_mask = make_stratified_author_split(authors, profs, n_train=120, seed=123)
    print(f'[extract] 200 authors: {int(train_mask.sum())} train / {int((~train_mask).sum())} held-out', flush=True)

    flat_texts, flat_wcs = [], []
    var_ids = None
    for aid in authors:
        probes = generate_live_probes(profs[aid]['clean_crop'], include_positive_controls=True)
        if var_ids is None:
            var_ids = [p['id'] for p in probes]
        for p in probes:
            c = scrub_with_diff(p['text'])['cleaned']
            flat_texts.append(c)
            flat_wcs.append(len(c.split()))
    n_authors, n_vars = len(authors), len(var_ids)

    essays_texts, essays_y = load_essays(ESSAYS_DIR)
    print(f'[extract] Benchmark={len(flat_texts)} texts, Essays={len(essays_texts)} texts', flush=True)

    # Clean TF-IDF v2 predictions on both sets (CPU, ~2s)
    tf = pickle.loads((V2_DIR / 'clean_tfidf_v2.pkl').read_bytes())
    tf_bench = predict_tfidf(tf, flat_texts)
    tf_ess = predict_tfidf(tf, essays_texts)

    # Qwen3.5-4B INT8 512-dim pooled extraction
    q_dir = V2_DIR / 'qwen35_4b_distilled'
    m_q, tok_q, meta_q = load_quantized_psych_model(q_dir, q_dir / 'backbone_int8.safetensors', mode='int8', device=str(dev))
    m_q.eval()

    bench_h = extract_pooled_sorted(m_q, tok_q, flat_texts, dev, bs=6, max_len=512, tag='bench')
    essays_h = extract_pooled_sorted(m_q, tok_q, essays_texts, dev, bs=6, max_len=512, tag='essays')

    np.savez_compressed(
        OUT_NPZ,
        author_ids=np.array(authors, dtype=np.int64),
        train_mask=train_mask,
        var_ids=np.array(var_ids),
        bench_pooled=bench_h.reshape(n_authors, n_vars, 512),
        bench_word_counts=np.array(flat_wcs, dtype=np.int32).reshape(n_authors, n_vars),
        bench_tfidf_big5=tf_bench['big5'].reshape(n_authors, n_vars, 5).astype(np.float32),
        bench_tfidf_m4=tf_bench['mbti_letters'].reshape(n_authors, n_vars, 4).astype(np.float32),
        essays_pooled=essays_h,
        essays_y=essays_y.astype(np.int8),
        essays_tfidf_big5=tf_ess['big5'].astype(np.float32),
    )
    print(f'[extract] Saved -> {OUT_NPZ} ({OUT_NPZ.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
