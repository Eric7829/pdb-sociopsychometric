"""Vigilante-themed Psychometric Lab: live multi-model inference (Qwen3-1.7B LoRA + GTE-FT + Clean TF-IDF),
sentence leave-one-out weakness attribution, scrubbing diff, held-out OOF error explorer, and live crawl telemetry.

127.0.0.1 only. Hot-loads newly finished checkpoints from data/stage2/live_models/ without restarting!
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
os.environ['OPENBLAS_NUM_THREADS'] = '4'
os.environ['MKL_NUM_THREADS'] = '4'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
import duckdb
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from pdb_ingest import panel
from pdb_ingest.battery import load_ipip
from pdb_ingest.encoder_text import EXTRA_JARGON, clean
from pdb_ingest.quality import is_non_english, normalize_text
from pdb_ingest.text import JARGON, words
from finetune_pdb import LLM_PREFIX, LLM_SUFFIX, MultiTaskPsychModel, format_text
from train_cloud_distill import PsychModelV2, format_text as format_text_v2
from quant_qwen35 import load_quantized_psych_model
from counterfactual_transforms import generate_live_probes

STATIC_DIR = Path(__file__).resolve().parent / 'vigilante_static'
VIGILANTE_PUBLIC = Path(r'C:\dev\Vigilante-main\public')
LIVE_DIR = ROOT / 'data/stage2/live_models'
V2_DIR = ROOT / 'data/stage2/v2_cloud'
EXP_DIR = ROOT / 'data/stage2/finetune_exp'
CLEAN_PKL = ROOT / 'data/stage2/clean_pdb_v1.pkl'
CLEAN_V2_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
DB_PATH = ROOT / 'data/pdb-top.duckdb'
CAL_V22_JSON = V2_DIR / 'genpop_calibration_v22.json'
CAL_JSON = CAL_V22_JSON if CAL_V22_JSON.exists() else (V2_DIR / 'genpop_calibration.json')
NARANJO_PKL = ROOT / 'data/stage2/big5_ennea_v4_naranjo_model.pkl'

FACET_NAMES = {
    'O1': 'Imagination', 'O2': 'Artistic Interests', 'O3': 'Emotionality', 'O4': 'Adventurousness', 'O5': 'Intellect', 'O6': 'Liberalism',
    'C1': 'Self-Efficacy', 'C2': 'Orderliness', 'C3': 'Dutifulness', 'C4': 'Achievement-Striving', 'C5': 'Self-Discipline', 'C6': 'Cautiousness',
    'E1': 'Friendliness', 'E2': 'Gregariousness', 'E3': 'Assertiveness', 'E4': 'Activity Level', 'E5': 'Excitement-Seeking', 'E6': 'Cheerfulness',
    'A1': 'Trust', 'A2': 'Morality', 'A3': 'Altruism', 'A4': 'Cooperation', 'A5': 'Modesty', 'A6': 'Sympathy',
    'N1': 'Anxiety', 'N2': 'Anger', 'N3': 'Depression', 'N4': 'Self-Consciousness', 'N5': 'Immoderation', 'N6': 'Vulnerability',
}
ENNEA_NAMES = {
    1: 'Reformer', 2: 'Helper', 3: 'Achiever', 4: 'Individualist', 5: 'Investigator',
    6: 'Loyalist', 7: 'Enthusiast', 8: 'Challenger', 9: 'Peacemaker',
}


def ennea_wing_for_core(probs_9: np.ndarray, core_1based: int) -> dict:
    """Valid adjacent Enneagram wing (+/-1 circular on 1..9: 1<->9/2, 4<->3/5, 9<->8/1)."""
    left = 9 if core_1based == 1 else core_1based - 1
    right = 1 if core_1based == 9 else core_1based + 1
    pl, pr = float(probs_9[left - 1]), float(probs_9[right - 1])
    if pl >= pr:
        wing, alt = left, right
        share = pl / max(pl + pr, 1e-8)
    else:
        wing, alt = right, left
        share = pr / max(pl + pr, 1e-8)
    return {'wing': wing, 'code': f'{core_1based}w{wing}', 'alt_code': f'{core_1based}w{alt}', 'wing_share': round(share, 3)}
URL_RE = re.compile(r'https?://\S+', re.I)
EXTRA_LEAK_RE = re.compile(r'(?<!\w)(?:[1-8][FTNS][ie]|(?i:core\s*[1-9]|e[1-9](?:w[1-9])?|type\s*[1-9]w[1-9]))(?!\w)')
DEMOGRAPHIC_RES = (
    (re.compile(r'(?im)^\s*(?:gender|sex|pronouns|age(?:\s*/\s*(?:gender|sex))?)\s*[:=-]\s*[^\n]+$'), ' ', 0),
    (re.compile(r'[\(\[]\s*(?:(?:1[2-9]|[2-7]\d)\s*(?:[fFmM]|nb|NB)|[fFmM]\s*(?:1[2-9]|[2-7]\d))\s*[\)\]]'), ' ', 0),
    (re.compile(r'(?i)(\b(?:i\'m|im|am|i)\s*,?\s*)((?:1[2-9]|[2-7]\d)\s*[fFmM])\b,?'), r'\1', 2),
    (re.compile(r'(?i)\b(?:she/her(?:/hers)?|he/him(?:/his)?|they/them(?:/theirs)?|she/they|he/they)\b'), ' ', 0),
)
SENT_SPLIT_RE = re.compile(r'(?<=[.!?])\s+|\n+')


def scrub_with_diff(raw_text: str, scrub_demographics: bool = True):
    """Return cleaned text plus exact removed tokens and diagnostic flags."""
    nfkc = unicodedata.normalize('NFKC', raw_text or '')
    urls = URL_RE.findall(nfkc)
    no_url = URL_RE.sub(' ', nfkc)
    removed_demo = []
    work = no_url
    if scrub_demographics:
        for rx, repl, grp in DEMOGRAPHIC_RES:
            for m in rx.finditer(work):
                tok = m.group(grp).strip()
                if tok and tok not in removed_demo:
                    removed_demo.append(tok)
            work = rx.sub(repl, work)
    removed = []
    for rx in (JARGON, EXTRA_JARGON, EXTRA_LEAK_RE):
        for m in rx.finditer(work):
            tok = m.group(0).strip()
            if tok and tok not in removed:
                removed.append(tok)
    cleaned = clean(work, True)
    cleaned = EXTRA_LEAK_RE.sub('', cleaned)
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    fp, rep = panel.style_stats(nfkc)
    return {
        'cleaned': cleaned,
        'word_count': words(cleaned),
        'raw_word_count': words(nfkc),
        'removed_tokens': removed[:40],
        'removed_demographics': removed_demo[:20],
        'scrub_demographics': bool(scrub_demographics),
        'removed_urls': len(urls),
        'first_person_ratio': round(fp, 4),
        'repeat_ratio': round(rep, 4),
        'non_english': is_non_english(cleaned),
    }


def split_chunks(text: str, words_per_chunk=300, max_chunks=8):
    ws = text.split()
    if not ws:
        return ['']
    if len(ws) <= int(words_per_chunk * 1.2):
        return [text]
    step = int(words_per_chunk * 0.85)
    out = [' '.join(ws[i:i + words_per_chunk]) for i in range(0, len(ws), step)]
    return [c for c in out if len(c.split()) >= 20][:max_chunks] or [text]


class LiveEngine:
    """Thread-safe hot-reloading engine hosting Qwen3.5-4B INT8 Distilled + GTE-ModernBERT Distilled + Clean TF-IDF."""
    def __init__(self):
        self.lock = threading.Lock()
        self.whisper_lock = threading.Lock()
        self.whisper_model = None
        self.dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tfidf = None
        self.neural = {}  # name -> {'model', 'tok', 'meta', 'mtime', 'is_v2'}
        self.oof_cache = None
        self.game_cache = None
        self.comp_cache = None
        self.pct_curves = self._load_pct_curves()
        self.genpop_cal = json.loads(CAL_JSON.read_text(encoding='utf-8')) if CAL_JSON.exists() else None
        self.naranjo_art = self._load_naranjo_v4()
        self.refresh_models()

    def _load_naranjo_v4(self):
        if not NARANJO_PKL.exists():
            return None
        try:
            import big5_to_ennea_v4_naranjo as v4
            import __main__
            __main__.HierarchicalNaranjoLR = v4.HierarchicalNaranjoLR
            __main__.NaranjoGaussian27 = v4.NaranjoGaussian27
            art = pickle.loads(NARANJO_PKL.read_bytes())
            print('[panel] Loaded Naranjo v4 27-subtype model', flush=True)
            return art
        except Exception as e:
            print(f'[panel] Skipping Naranjo v4 ({e})', flush=True)
            return None

    def _load_pct_curves(self):
        ipip = load_ipip()
        norms = ipip.load_norms()['scales']
        curves = {}
        for key, s in norms.items():
            xs = np.arange(s['minimum'], s['maximum'] + 1, dtype=float)
            ys = np.array([ipip.midrank_percentile(int(r), s['counts'], s['minimum']) for r in xs], dtype=float)
            curves[key] = (xs, ys)
        return curves

    def to_pct(self, scale: str, raw_val: float) -> float:
        xs, ys = self.pct_curves[scale]
        return round(float(np.interp(float(raw_val), xs, ys)), 1)

    def _calibrate_raw(self, key: str, raw_val: float, sex: str = 'combined', n_chunks: int = 1) -> float:
        if not self.genpop_cal:
            return raw_val
        tbl = self.genpop_cal['domains'] if key in 'OCEAN' else self.genpop_cal['facets']
        c = tbl.get(key)
        if not c:
            return raw_val
        sd = float(c['pdb_pred_sd'])
        if key in 'OCEAN' and n_chunks > 1:
            ratios = self.genpop_cal.get('multi_chunk_sd_ratio')
            if ratios and key in ratios:
                # Smoothly interpolate single-chunk SD -> empirical multi-chunk SD over 1..5 chunks
                alpha = min(1.0, (n_chunks - 1) / 4.0)
                sd = sd * (1.0 - (1.0 - float(ratios[key])) * alpha)
        z = (float(raw_val) - c['pdb_pred_mu']) / max(sd, 1e-4)
        # Gentle 0.85x spread calibration prevents clipping tails while removing PDB mean skew
        val = c['genpop_mu'] + 0.85 * z * c['genpop_sd']
        if sex in ('male', 'female') and key in 'OCEAN':
            d_fm = self.genpop_cal.get('sex_d_f_minus_m', {}).get(key, 0.0)
            # If user is male (lower pop mean by d/2), same raw score sits HIGHER relative to male peers -> add +d/2 SD!
            shift = (+0.5 * d_fm if sex == 'male' else -0.5 * d_fm) * c['genpop_sd']
            val += shift
        return val

    def _adjust_ennea_probs(self, ennea_probs: np.ndarray, ennea_logit: np.ndarray | None) -> np.ndarray:
        """Apply OOF-verified Enneagram logit prior calibration (fixes 2.2x Type 1 / 2.0x Type 8 training skew)."""
        if ennea_logit is None or not self.genpop_cal:
            return ennea_probs
        adj = self.genpop_cal.get('enneagram_logit_adj')
        if not adj:
            return ennea_probs
        z = np.asarray(ennea_logit, dtype=np.float64) / float(adj.get('T', 1.0)) + np.asarray(adj['offset'], dtype=np.float64)
        z = z - np.max(z)
        e = np.exp(z)
        return (e / np.clip(e.sum(), 1e-12, None)).astype(np.float64)

    def _adjust_mbti16_probs(self, mbti_probs: np.ndarray, mbti_logit: np.ndarray | None) -> np.ndarray:
        """Apply OOF-verified MBTI-16 prior adjustment (removes PDB 71% Intuitive skew so Sensors aren't crushed)."""
        if mbti_logit is None or not self.genpop_cal:
            return mbti_probs
        adj = self.genpop_cal.get('mbti16_logit_adj')
        if not adj:
            return mbti_probs
        z = np.asarray(mbti_logit, dtype=np.float64) / float(adj.get('T', 1.0)) + np.asarray(adj['offset'], dtype=np.float64)
        z = z - np.max(z)
        e = np.exp(z)
        return (e / np.clip(e.sum(), 1e-12, None)).astype(np.float64)

    def _predict_naranjo_27(self, facet_pct_map: dict, dom_pct_map: dict):
        if not self.naranjo_art:
            return None
        try:
            import big5_to_ennea_v2 as v2
            import big5_to_ennea_v4_naranjo as v4
            from scipy.special import softmax
            art = self.naranjo_art
            fac_vec = np.array([[facet_pct_map[k] for k in art['facets']]], dtype=float)
            dom_vec = np.array([[dom_pct_map[k] for k in art['domains']]], dtype=float)
            X_p = v4.probit(fac_vec)
            X_ps = np.hstack([X_p, X_p - X_p.mean(axis=1, keepdims=True)])
            X_f = v2.build_features(fac_vec, dom_vec)
            p_hf = art['hier_lr_f'].predict_proba(X_f)
            p_hp = art['hier_lr_p'].predict_proba(X_ps)
            p_ng = art['naranjo_g27'].predict_proba(X_p)
            ws = art['weights']
            p_pdb = softmax(ws[0]*np.log(np.clip(p_hf,1e-6,1)) + ws[1]*np.log(np.clip(p_hp,1e-6,1)) + ws[2]*np.log(np.clip(p_ng,1e-6,1)), axis=1)[0]
            prior27 = np.clip(art['prior_27'], 1e-5, 1.0)
            p_flat = p_pdb / (prior27 ** art.get('flat_power', 0.70))
            p_flat /= p_flat.sum()
            d = art['naranjo_g27'].dists(X_p)[0]
            d_min = float(d.min())
            d95 = float(art['naranjo_g27'].d95)
            idx = np.argsort(-p_flat)[:5]
            return {
                'top': [
                    {'code': art['subtypes'][int(i)], 'name': v4.THEORY['subtypes'][art['subtypes'][int(i)]]['name'], 'prob': round(float(p_flat[i]), 4)}
                    for i in idx
                ],
                'off_map': bool(d_min > d95),
                'dist': round(d_min, 2),
                'd95': round(d95, 2),
            }
        except Exception:
            return None

    def refresh_models(self):
        with self.lock:
            tf_p = (V2_DIR / 'clean_tfidf_v2.pkl') if (V2_DIR / 'clean_tfidf_v2.pkl').exists() else (LIVE_DIR / 'clean_tfidf.pkl')
            if tf_p.exists():
                tf_mtime = (str(tf_p), tf_p.stat().st_mtime)
                if self.tfidf is None or getattr(self, '_tfidf_tag', None) != tf_mtime:
                    self.tfidf = pickle.loads(tf_p.read_bytes())
                    self._tfidf_tag = tf_mtime
                    print(f'[panel] Loaded {tf_p.name}', flush=True)

            # 1) Prefer v2 Distilled GTE-ModernBERT (0.6 GB VRAM)
            gte_v2 = V2_DIR / 'gte_ft_distilled.pt'
            if gte_v2.exists():
                mtime = gte_v2.stat().st_mtime
                if 'gte_distilled' not in self.neural or self.neural['gte_distilled']['mtime'] != mtime:
                    try:
                        from transformers import AutoModel, AutoTokenizer
                        print('[panel] Loading v2 distilled GTE-ModernBERT onto', self.dev, flush=True)
                        ckpt = torch.load(gte_v2, map_location='cpu', weights_only=False)
                        meta = ckpt['meta']
                        tok = AutoTokenizer.from_pretrained(meta['backbone'])
                        enc = AutoModel.from_pretrained(meta['backbone'], dtype=torch.float32)
                        model = PsychModelV2(enc, int(meta['hidden_size']), is_causal=False, neftune_alpha=0.0)
                        model.load_state_dict(ckpt['state_dict'], strict=True)
                        model.eval().to(self.dev)
                        self.neural['gte_distilled'] = {'model': model, 'tok': tok, 'mtime': mtime, 'meta': meta, 'is_v2': True, 'is_causal': False}
                        print('[panel] Ready: gte_distilled', flush=True)
                    except Exception as e:
                        print(f'[panel] Deferring gte_distilled ({e})', flush=True)

            # 2) Prefer v2 Distilled Qwen3.5-4B INT8 + reversible v2.2 head surgery (5.15 GB VRAM)
            q_dir = V2_DIR / 'qwen35_4b_distilled'
            q_int8 = q_dir / 'backbone_int8.safetensors'
            q_heads = (q_dir / 'psych_heads_v22.pt') if (q_dir / 'psych_heads_v22.pt').exists() else (q_dir / 'psych_heads.pt')
            if q_int8.exists() and q_heads.exists():
                mtime = (q_int8.stat().st_mtime, q_heads.name, q_heads.stat().st_mtime)
                if 'qwen35_4b_int8' not in self.neural or self.neural['qwen35_4b_int8']['mtime'] != mtime:
                    can_load = True
                    if self.dev.type == 'cuda':
                        free_b, _ = torch.cuda.mem_get_info()
                        if free_b / (1024**3) < 5.3:
                            print(f'[panel] Deferring qwen35_4b_int8 (free VRAM={free_b/(1024**3):.2f} GB)', flush=True)
                            can_load = False
                    if can_load:
                        try:
                            print(f'[panel] Loading Qwen3.5-4B INT8 ({q_heads.name}) onto', self.dev, flush=True)
                            model, tok, meta = load_quantized_psych_model(q_dir, q_int8, mode='int8', device=str(self.dev), heads_file=q_heads)
                            self.neural['qwen35_4b_int8'] = {'model': model, 'tok': tok, 'mtime': mtime, 'meta': meta, 'is_v2': True, 'is_causal': True, 'heads_name': q_heads.name}
                            print(f'[panel] Ready: qwen35_4b_int8 ({q_heads.name})', flush=True)
                        except Exception as e:
                            print(f'[panel] Deferring qwen35_4b_int8 ({e})', flush=True)

            # Fallback to v1 models only if v2 models aren't present on disk
            if not q_int8.exists() and not gte_v2.exists():
                for name in ('gte_ft', 'qwen3_1.7b_lora'):
                    p = LIVE_DIR / f'{name}.pt'
                    if not p.exists():
                        continue
                    mtime = p.stat().st_mtime
                    if name in self.neural and self.neural[name]['mtime'] == mtime:
                        continue
                    from transformers import AutoTokenizer
                    ckpt = torch.load(p, map_location='cpu', weights_only=False)
                    tok = AutoTokenizer.from_pretrained(ckpt['backbone'])
                    if tok.pad_token is None: tok.pad_token = tok.eos_token
                    tok.padding_side = 'right'
                    model = MultiTaskPsychModel(ckpt['backbone'], use_lora=ckpt['lora'], lora_r=ckpt['lora_r'] or 16, pooling=ckpt['pooling'], dropout=0.0)
                    model.load_state_dict(ckpt['state_dict'], strict=False)
                    model.eval().to(self.dev)
                    self.neural[name] = {
                        'model': model, 'tok': tok, 'mtime': mtime, 'is_v2': False, 'is_causal': bool(ckpt['lora']),
                        'meta': {k: ckpt[k] for k in ('name', 'backbone', 'lora', 'max_len', 'facet_keys', 'ipip_mu', 'ipip_sd', 'fac_mu', 'fac_sd', 'fm_mu', 'fm_sd')},
                    }

    def status(self):
        q_ent = self.neural.get('qwen35_4b_int8')
        v22_active = bool(q_ent and q_ent.get('heads_name') == 'psych_heads_v22.pt')
        return {
            'device': str(self.dev),
            'version': 'v2.2-head-surgery' if v22_active else 'v2.1-distilled',
            'heads_file': q_ent.get('heads_name') if q_ent else None,
            'calibration_file': CAL_JSON.name if CAL_JSON.exists() else None,
            'loaded': {
                'qwen35_4b_int8': 'qwen35_4b_int8' in self.neural,
                'gte_distilled': 'gte_distilled' in self.neural,
                'clean_tfidf': self.tfidf is not None,
                'naranjo_v4': self.naranjo_art is not None,
            },
            'available_on_disk': {
                'qwen35_4b_int8': (V2_DIR / 'qwen35_4b_distilled/backbone_int8.safetensors').exists(),
                'gte_distilled': (V2_DIR / 'gte_ft_distilled.pt').exists(),
                'clean_tfidf': (V2_DIR / 'clean_tfidf_v2.pkl').exists() or (LIVE_DIR / 'clean_tfidf.pkl').exists(),
                'naranjo_v4': NARANJO_PKL.exists(),
            },
        }

    def _predict_tfidf(self, cleaned_text: str):
        if self.tfidf is None:
            return None
        tf = self.tfidf
        zb = tf['tf_b'].transform([cleaned_text])
        zm = tf['tf_m'].transform([cleaned_text])
        ze = tf['tf_e'].transform([cleaned_text])
        b5 = np.array([float(m.predict(zb)[0]) for m in tf['m_b5']])
        m4 = np.array([float(m.predict_proba(zm)[0, 1]) for m in tf['m_m4']])
        m16 = np.zeros(16)
        m16[tf['m_m16'].classes_] = tf['m_m16'].predict_proba(zm)[0]
        m16 = (m16 + 1e-4) / (m16 + 1e-4).sum()
        en = np.zeros(9)
        en[tf['m_en'].classes_] = tf['m_en'].predict_proba(ze)[0]
        return {'big5': b5, 'mbti_letters': m4, 'mbti_16': m16, 'ennea': en, 'nnz': int(min(zb.nnz, zm.nnz))}

    @torch.no_grad()
    def _predict_neural_batch(self, name: str, texts: list[str]):
        entry = self.neural.get(name)
        if entry is None:
            return None
        model, tok, meta = entry['model'], entry['tok'], entry['meta']
        is_causal = bool(entry.get('is_causal', meta.get('is_causal', meta.get('lora', False))))
        fmt = [format_text_v2(t, is_causal) if entry.get('is_v2') else format_text(t, is_causal) for t in texts]
        out_b5, out_fac, out_sl, out_m4, out_m16, out_fm, out_en = [], [], [], [], [], [], []
        out_m4_l, out_m16_l, out_en_l = [], [], []
        max_w = max((len(t.split()) for t in texts), default=0)
        bs = (6 if max_w <= 320 else 4) if is_causal else 16
        for i in range(0, len(fmt), bs):
            enc = tok(fmt[i:i + bs], padding=True, truncation=True, max_length=int(meta.get('max_len', 512)), return_tensors='pt').to(self.dev)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(self.dev.type == 'cuda')):
                o = model(enc['input_ids'], enc['attention_mask'])
            out_b5.append(o['ipip'].float().cpu().numpy() * np.array(meta['ipip_sd']) + np.array(meta['ipip_mu']))
            out_fac.append(o['facets'].float().cpu().numpy() * np.array(meta['fac_sd']) + np.array(meta['fac_mu']))
            out_sl.append(torch.sigmoid(o['sloan']).float().cpu().numpy())
            m4l = o['mbti_letters'].float().cpu().numpy()
            m16l = o['mbti_16'].float().cpu().numpy()
            enl = o['ennea'].float().cpu().numpy()
            out_m4_l.append(m4l); out_m16_l.append(m16l); out_en_l.append(enl)
            out_m4.append(torch.sigmoid(o['mbti_letters']).float().cpu().numpy())
            out_m16.append(torch.softmax(o['mbti_16'], dim=-1).float().cpu().numpy())
            out_fm.append(o['formm'].float().cpu().numpy() * np.array(meta['fm_sd']) + np.array(meta['fm_mu']))
            out_en.append(torch.softmax(o['ennea'], dim=-1).float().cpu().numpy())
        return {
            'big5': np.concatenate(out_b5, 0),
            'facets': np.concatenate(out_fac, 0),
            'sloan': np.concatenate(out_sl, 0),
            'mbti_letters': np.concatenate(out_m4, 0),
            'mbti_letters_logit': np.concatenate(out_m4_l, 0),
            'mbti_16': np.concatenate(out_m16, 0),
            'mbti_16_logit': np.concatenate(out_m16_l, 0),
            'formm': np.concatenate(out_fm, 0),
            'ennea': np.concatenate(out_en, 0),
            'ennea_logit': np.concatenate(out_en_l, 0),
            'facet_keys': meta['facet_keys'],
        }

    def _format_pred(self, pred: dict, n_words: int, n_chunks: int = 1):
        b5 = np.clip(pred['big5'], 24.0, 120.0)
        m4 = np.clip(pred['mbti_letters'], 1e-4, 1 - 1e-4)
        m16 = self._adjust_mbti16_probs(pred['mbti_16'], pred.get('mbti_16_logit'))
        en = self._adjust_ennea_probs(pred['ennea'], pred.get('ennea_logit'))
        w = float(panel.letter_weight(np, n_words))
        lt = panel.letters_to_types(np, m4[None, :])[0]
        p16 = panel.pool(np, lt[None, :], np.clip(m16[None, :], 1e-6, 1.0), w)[0]
        top_idx = np.argsort(-p16)
        mbti_type = panel.MBTI[int(top_idx[0])]
        en_idx = np.argsort(-en)
        # Dichotomy clarity (Vigilante CI 0-60 style)
        dichs = []
        for k, (a, b) in enumerate(panel.LETTERS):
            p = float(m4[k])
            pref = a if p >= 0.5 else b
            conf = abs(p - 0.5) * 2.0  # 0..1
            ci = round(conf * 60.0, 1)
            clarity = 'Crystal' if ci >= 52 else ('Defined' if ci >= 32 else ('Variable' if ci >= 12 else 'Diffuse'))
            dichs.append({'pair': f'{a}-{b}', 'left': a, 'right': b, 'p_left': round(p, 4), 'winner': pref, 'ci': ci, 'clarity': clarity})
        big5_out = {}
        dom_pdb_pct = {}
        for k, d in enumerate('OCEAN'):
            r_pdb = float(b5[k])
            p_pdb = self.to_pct(d, r_pdb)
            dom_pdb_pct[d] = p_pdb
            r_gp = float(np.clip(self._calibrate_raw(d, r_pdb, 'combined', n_chunks=n_chunks), 24.0, 120.0))
            r_m = float(np.clip(self._calibrate_raw(d, r_pdb, 'male', n_chunks=n_chunks), 24.0, 120.0))
            r_f = float(np.clip(self._calibrate_raw(d, r_pdb, 'female', n_chunks=n_chunks), 24.0, 120.0))
            big5_out[d] = {
                'raw': round(r_gp, 1),
                'raw_pdb': round(r_pdb, 2),           # Pre-calibration raw PDB score (24..120)
                'pct': self.to_pct(d, r_gp),          # General-Pop calibrated default!
                'pct_pdb': p_pdb,
                'pct_male': self.to_pct(d, r_m),
                'pct_female': self.to_pct(d, r_f),
            }
        en_list = []
        for i in en_idx:
            c1 = int(i + 1)
            wi = ennea_wing_for_core(en, c1)
            en_list.append({
                'core': c1, 'wing': wi['wing'], 'code': wi['code'], 'alt_code': wi['alt_code'],
                'wing_share': wi['wing_share'], 'name': ENNEA_NAMES[c1], 'prob': round(float(en[i]), 4),
            })
        top_en = en_list[0]
        res = {
            'mbti_type': mbti_type,
            'letter_type': ''.join(a if m4[k] >= 0.5 else b for k, (a, b) in enumerate(panel.LETTERS)),
            'dichotomies': dichs,
            'mbti_top5': [{'type': panel.MBTI[int(i)], 'prob': round(float(p16[i]), 4)} for i in top_idx[:5]],
            'mbti_all16': {panel.MBTI[i]: round(float(p16[i]), 4) for i in range(16)},
            'big5': big5_out,
            'enneagram': en_list,
            'ennea_wing': top_en['code'],
            'ennea_wing_share': top_en['wing_share'],
            'ennea_top': f"{top_en['code']} · {top_en['name']}",
        }
        if pred.get('mbti_letters_logit') is not None:
            res['logits'] = {
                'mbti_letters': [round(float(x), 4) for x in pred['mbti_letters_logit']],
                'mbti_16': [round(float(x), 4) for x in pred['mbti_16_logit']],
                'ennea': [round(float(x), 4) for x in pred['ennea_logit']],
            }
        if 'facets' in pred and pred['facets'] is not None:
            fvals = np.clip(pred['facets'], 4.0, 20.0)
            fac_pdb_pct = {}
            flist = []
            for i, fk in enumerate(pred['facet_keys']):
                rp = float(fvals[i])
                pp = self.to_pct(fk, rp)
                fac_pdb_pct[fk] = pp
                rgp = float(np.clip(self._calibrate_raw(fk, rp, 'combined'), 4.0, 20.0))
                flist.append({'key': fk, 'domain': fk[0], 'name': FACET_NAMES.get(fk, fk), 'raw': round(rgp, 1), 'pct': self.to_pct(fk, rgp), 'pct_pdb': pp})
            res['facets'] = flist
            nar = self._predict_naranjo_27(fac_pdb_pct, dom_pdb_pct)
            if nar:
                res['naranjo_subtypes'] = nar
        if 'sloan' in pred and pred['sloan'] is not None:
            res['sloan'] = {d: round(float(pred['sloan'][k]), 4) for k, d in enumerate('OCEAN')}
        if 'formm' in pred and pred['formm'] is not None:
            res['formm_theta'] = {p: round(float(pred['formm'][k]), 3) for k, p in enumerate(['EI', 'SN', 'TF', 'JP'])}
        return res

    def _assemble_ensemble(self, per_model_raw: dict):
        """Data-validated v2.2 per-task blend (shared by /api/assess and /api/assess_batch).
        Auto-gates Clean TF-IDF to 0% when <5 vocabulary terms match (e.g. CJK / non-Latin scripts).
        """
        tf_nnz = per_model_raw['clean_tfidf'].get('nnz', 999) if 'clean_tfidf' in per_model_raw else 0
        tf_ok = ('clean_tfidf' in per_model_raw) and (tf_nnz >= 5)
        v22 = bool(self.neural.get('qwen35_4b_int8', {}).get('heads_name') == 'psych_heads_v22.pt')
        if 'qwen35_4b_int8' in per_model_raw and tf_ok:
            b5_q_vec = np.array([1.0, 0.85, 0.85, 0.85, 0.85]) if v22 else np.array([0.85, 0.85, 0.85, 0.85, 0.85])
            task_w = {
                'big5': {'qwen35_4b_int8': b5_q_vec, 'clean_tfidf': 1.0 - b5_q_vec},
                'mbti_letters': {'qwen35_4b_int8': 0.90, 'clean_tfidf': 0.10},
                'mbti_16': {'qwen35_4b_int8': 1.0},
                'ennea': {'qwen35_4b_int8': 1.0},
            }
            neural_w = {'qwen35_4b_int8': 1.0}
            ens_label = (
                'v2.2.2 Per-Task Ensemble (Qwen3.5-4B INT8 + Rank-4 Surgery · MBTI16 & Ennea Prior Cal · O 100%Q · CEAN 85/15)'
                if v22 else
                'v2.1 Per-Task Ensemble (Qwen3.5-4B INT8 + TF-IDF · B5 85/15 · MBTI4 90/10 · Types/Ennea 100% Qwen)'
            )
            weights = {
                'big5': {'qwen35_4b_int8': [round(float(x), 2) for x in b5_q_vec], 'clean_tfidf': [round(float(1.0 - x), 2) for x in b5_q_vec]},
                'mbti_letters': task_w['mbti_letters'], 'mbti_16': task_w['mbti_16'], 'ennea': task_w['ennea'],
                'gte_distilled': 0.0, 'tfidf_nnz': int(tf_nnz),
            }
        elif 'qwen35_4b_int8' in per_model_raw:
            task_w = {k: {'qwen35_4b_int8': 1.0} for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
            neural_w = {'qwen35_4b_int8': 1.0}
            oov_note = f'TF-IDF auto-gated ({tf_nnz} vocab hits)' if 'clean_tfidf' in per_model_raw else 'GTE diagnostic-only'
            ens_label = f"{'v2.2' if v22 else 'v2.1'} Qwen3.5-4B INT8 (100% · {oov_note})"
            weights = {'qwen35_4b_int8': 1.0, 'clean_tfidf': 0.0, 'gte_distilled': 0.0, 'tfidf_oov_gated': ('clean_tfidf' in per_model_raw), 'tfidf_nnz': int(tf_nnz)}
        elif 'gte_distilled' in per_model_raw and 'clean_tfidf' in per_model_raw:
            w = {'gte_distilled': 0.80, 'clean_tfidf': 0.20}
            task_w = {k: w for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
            neural_w = {'gte_distilled': 1.0}
            ens_label = 'GTE-ModernBERT Distilled + TF-IDF (80/20 · Qwen not loaded)'
            weights = w
        elif 'qwen3_1.7b_lora' in per_model_raw and 'gte_ft' in per_model_raw and 'clean_tfidf' in per_model_raw:
            w = {'qwen3_1.7b_lora': 0.50, 'gte_ft': 0.30, 'clean_tfidf': 0.20}
            task_w = {k: w for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
            neural_w = {'qwen3_1.7b_lora': 0.625, 'gte_ft': 0.375}
            ens_label = 'Phase (b) Ensemble (50% Qwen3-1.7B + 30% GTE-FT + 20% TF-IDF)'
            weights = w
        else:
            only = next(iter(per_model_raw))
            w = {only: 1.0}
            task_w = {k: w for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea')}
            neural_w = {only: 1.0} if only in self.neural else {}
            ens_label = f'{only}'
            weights = w

        ens_raw = {}
        for k in ('big5', 'mbti_letters', 'mbti_16', 'ennea'):
            ens_raw[k] = sum(w * per_model_raw[m][k] for m, w in task_w[k].items())
        if neural_w:
            nsum = sum(neural_w.values())
            for k in ('facets', 'sloan', 'formm'):
                ens_raw[k] = sum((w / nsum) * per_model_raw[m][k] for m, w in neural_w.items())
            for lk in ('mbti_letters_logit', 'mbti_16_logit', 'ennea_logit'):
                if all(per_model_raw[m].get(lk) is not None for m in neural_w):
                    ens_raw[lk] = sum((w / nsum) * per_model_raw[m][lk] for m, w in neural_w.items())
            ens_raw['facet_keys'] = per_model_raw[next(iter(neural_w))]['facet_keys']
        return ens_raw, weights, ens_label

    def _get_whisper(self):
        if self.whisper_model is None:
            from faster_whisper import WhisperModel
            print('[panel] Loading faster-whisper small (INT8 CPU)...', flush=True)
            self.whisper_model = WhisperModel('small', device='cpu', compute_type='int8', cpu_threads=4)
            print('[panel] Ready: whisper_small_cpu', flush=True)
        return self.whisper_model

    def transcribe(self, audio_bytes: bytes, content_type: str = '') -> dict:
        """Transcribe browser-recorded audio locally on CPU with faster-whisper small INT8 (0 GPU VRAM)."""
        t0 = time.time()
        if not audio_bytes or len(audio_bytes) < 256:
            return {'error': 'No audio recorded. Hold/click Talk and speak for at least a second.'}
        if len(audio_bytes) > 25 * 1024 * 1024:
            return {'error': 'Audio clip too large (25 MB max).'}
        ffmpeg_bin = shutil.which('ffmpeg') or (r'C:\ffmpeg\bin\ffmpeg.exe' if Path(r'C:\ffmpeg\bin\ffmpeg.exe').exists() else None)
        if not ffmpeg_bin:
            return {'error': 'ffmpeg not found on PATH; cannot decode browser audio.'}
        ct = (content_type or '').lower()
        ext = '.webm'
        if 'mp4' in ct or 'm4a' in ct or 'aac' in ct:
            ext = '.mp4'
        elif 'ogg' in ct:
            ext = '.ogg'
        elif 'wav' in ct:
            ext = '.wav'
        elif 'mpeg' in ct or 'mp3' in ct:
            ext = '.mp3'
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                tf.write(audio_bytes)
                tmp_path = tf.name
            proc = subprocess.run(
                [ffmpeg_bin, '-hide_banner', '-loglevel', 'error', '-y', '-i', tmp_path,
                 '-vn', '-ac', '1', '-ar', '16000', '-f', 'f32le', 'pipe:1'],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30,
            )
            if proc.returncode != 0 or not proc.stdout:
                err_msg = proc.stderr.decode('utf-8', 'ignore').strip() or 'Empty audio decode'
                return {'error': f'Audio decode failed: {err_msg[:180]}'}
            audio = np.frombuffer(proc.stdout, dtype=np.float32).copy()
            dur_s = len(audio) / 16000.0
            if dur_s < 0.15:
                return {'error': 'Recording too short to transcribe.'}
            with self.whisper_lock:
                model = self._get_whisper()
                segs, info = model.transcribe(audio, beam_size=3, vad_filter=True)
                text = ' '.join(s.text.strip() for s in segs if s.text and s.text.strip()).strip()
            return {
                'text': text,
                'language': getattr(info, 'language', 'en'),
                'language_prob': round(float(getattr(info, 'language_probability', 0.0)), 3),
                'duration_s': round(dur_s, 2),
                'latency_ms': round((time.time() - t0) * 1000, 1),
            }
        except Exception as e:
            return {'error': f'Transcription failed: {e}'}
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    def assess(self, raw_text: str, scrub_demographics: bool = True):
        self.refresh_models()
        t0 = time.time()
        diag = scrub_with_diff(raw_text, scrub_demographics=scrub_demographics)
        cleaned = diag['cleaned']
        if not cleaned:
            return {'error': 'Please enter at least a few words of text.'}
        chunks = split_chunks(cleaned, 300, 8)
        per_model_raw = {}
        with self.lock:
            tf_p = self._predict_tfidf(cleaned)
            if tf_p is not None:
                per_model_raw['clean_tfidf'] = tf_p
            for name in ('gte_distilled', 'qwen35_4b_int8', 'gte_ft', 'qwen3_1.7b_lora'):
                if name in self.neural:
                    batch = self._predict_neural_batch(name, chunks)
                    per_model_raw[name] = {
                        k: (v.mean(0) if isinstance(v, np.ndarray) else v)
                        for k, v in batch.items()
                    }
        if not per_model_raw:
            return {'error': 'Models are still loading. Refresh shortly!', 'status': self.status()}

        ens_raw, weights, ens_label = self._assemble_ensemble(per_model_raw)

        n_ch = len(chunks)
        models_out = {'ensemble': self._format_pred(ens_raw, diag['word_count'], n_chunks=n_ch)}
        for m, raw in per_model_raw.items():
            models_out[m] = self._format_pred(raw, diag['word_count'], n_chunks=(1 if m == 'clean_tfidf' else n_ch))

        # Disagreement telemetry across available models (great for spotting instability!)
        disagree = {}
        if len(per_model_raw) >= 2:
            b5_stack = np.stack([per_model_raw[m]['big5'] for m in per_model_raw], 0)
            m4_stack = np.stack([per_model_raw[m]['mbti_letters'] for m in per_model_raw], 0)
            disagree['big5_spread'] = {d: round(float(b5_stack[:, k].max() - b5_stack[:, k].min()), 3) for k, d in enumerate('OCEAN')}
            disagree['mbti_spread'] = {p: round(float(m4_stack[:, k].max() - m4_stack[:, k].min()), 3) for k, p in enumerate(['EI', 'SN', 'TF', 'JP'])}
            disagree['mbti_types'] = {m: models_out[m]['mbti_type'] for m in per_model_raw}

        return {
            'ensemble_label': ens_label,
            'weights': weights,
            'latency_ms': round((time.time() - t0) * 1000, 1),
            'chunks': len(chunks),
            'diagnostics': diag,
            'models': models_out,
            'disagreement': disagree,
            'status': self.status(),
        }

    def assess_batch(self, items: list[dict], baseline_id: str | None = None, model_filter: list[str] | None = None, scrub_demographics: bool = True):
        """Loop 1 fast batched counterfactual scoring on shared clean/chunk/aggregate path.

        Scores all items' chunks in a single batched pass per model, returning raw_pdb,
        calibrated pct, logits, wing confidence, deltas vs baseline, sensitivity bands,
        and instability flags across nuisance variants.
        """
        self.refresh_models()
        t0 = time.time()
        if not items:
            return {'error': 'Provide at least one item to score.'}
        if len(items) > 24:
            return {'error': 'Maximum 24 items per /api/assess_batch call.'}

        diags, flat_chunks, spans = [], [], []
        for idx, it in enumerate(items):
            d = scrub_with_diff(it.get('text', ''), scrub_demographics=scrub_demographics)
            if not d['cleaned']:
                return {'error': f"Item '{it.get('id', idx)}' has no scorable text after cleaning."}
            cs = split_chunks(d['cleaned'], 300, 8)
            s0 = len(flat_chunks)
            flat_chunks.extend(cs)
            spans.append((s0, len(flat_chunks)))
            diags.append(d)

        want = set(model_filter) if model_filter else None
        per_model_flat = {}
        with self.lock:
            if self.tfidf is not None and (want is None or 'clean_tfidf' in want):
                per_model_flat['clean_tfidf'] = [self._predict_tfidf(d['cleaned']) for d in diags]
            for name in ('qwen35_4b_int8', 'gte_distilled', 'qwen3_1.7b_lora', 'gte_ft'):
                if name in self.neural and (want is None or name in want):
                    per_model_flat[name] = self._predict_neural_batch(name, flat_chunks)

        if not per_model_flat:
            return {'error': 'Models are still loading. Refresh shortly!', 'status': self.status()}

        # Re-aggregate each item identically to assess()
        scored_items = []
        weights, ens_label = {}, ''
        for i, it in enumerate(items):
            s0, s1 = spans[i]
            per_model_raw = {}
            for name, data in per_model_flat.items():
                if name == 'clean_tfidf':
                    per_model_raw[name] = data[i]
                else:
                    per_model_raw[name] = {
                        k: (v[s0:s1].mean(0) if isinstance(v, np.ndarray) else v)
                        for k, v in data.items()
                    }
            ens_raw, weights, ens_label = self._assemble_ensemble(per_model_raw)
            n_ch = s1 - s0
            models_out = {'ensemble': self._format_pred(ens_raw, diags[i]['word_count'], n_chunks=n_ch)}
            for m, raw in per_model_raw.items():
                models_out[m] = self._format_pred(raw, diags[i]['word_count'], n_chunks=(1 if m == 'clean_tfidf' else n_ch))
            scored_items.append({
                'id': str(it.get('id', f'item_{i}')),
                'kind': it.get('kind', 'baseline' if i == 0 else 'nuisance'),
                'label': it.get('label', str(it.get('id', f'item_{i}'))),
                'desc': it.get('desc', ''),
                'pair': it.get('pair'),
                'pole': it.get('pole'),
                'word_count': diags[i]['word_count'],
                'chunks': s1 - s0,
                'models': models_out,
            })

        # Compute deltas vs baseline_id (defaults to first item)
        base_item = next((x for x in scored_items if x['id'] == baseline_id), scored_items[0])
        model_keys = list(base_item['models'].keys())
        for x in scored_items:
            deltas = {}
            for m in model_keys:
                bm, xm = base_item['models'][m], x['models'][m]
                db5_pct = {d: round(xm['big5'][d]['pct'] - bm['big5'][d]['pct'], 1) for d in 'OCEAN'}
                db5_raw = {d: round(xm['big5'][d]['raw_pdb'] - bm['big5'][d]['raw_pdb'], 2) for d in 'OCEAN'}
                dm4_pp = {
                    bm['dichotomies'][k]['pair']: round((xm['dichotomies'][k]['p_left'] - bm['dichotomies'][k]['p_left']) * 100.0, 2)
                    for k in range(4)
                }
                deltas[m] = {
                    'big5_pct': db5_pct,
                    'big5_raw_pdb': db5_raw,
                    'mbti4_pp': dm4_pp,
                    'max_abs_b5_pct': round(max(abs(v) for v in db5_pct.values()), 1),
                    'max_abs_b5_raw': round(max(abs(v) for v in db5_raw.values()), 2),
                    'max_abs_m4_pp': round(max(abs(v) for v in dm4_pp.values()), 2),
                    'mbti_flipped': bool(xm['mbti_type'] != bm['mbti_type']),
                    'wing_flipped': bool(xm['ennea_wing'] != bm['ennea_wing']),
                    'mbti_pair': f"{bm['mbti_type']} → {xm['mbti_type']}",
                    'wing_pair': f"{bm['ennea_wing']} → {xm['ennea_wing']}",
                }
            x['deltas'] = deltas

        # Sensitivity summary across nuisance items (keeping baseline estimate primary)
        nuis = [x for x in scored_items if x['id'] != base_item['id'] and x['kind'] == 'nuisance']
        summary = {}
        for m in model_keys:
            pool_items = [base_item] + nuis
            b5_bands = {}
            for d in 'OCEAN':
                pcts = [x['models'][m]['big5'][d]['pct'] for x in pool_items]
                raws = [x['models'][m]['big5'][d]['raw_pdb'] for x in pool_items]
                b5_bands[d] = {
                    'base_pct': base_item['models'][m]['big5'][d]['pct'],
                    'min_pct': round(min(pcts), 1),
                    'max_pct': round(max(pcts), 1),
                    'span_pct': round(max(pcts) - min(pcts), 1),
                    'base_raw_pdb': base_item['models'][m]['big5'][d]['raw_pdb'],
                    'span_raw_pdb': round(max(raws) - min(raws), 2),
                }
            m4_bands = {}
            for k in range(4):
                pair = base_item['models'][m]['dichotomies'][k]['pair']
                ps = [round(x['models'][m]['dichotomies'][k]['p_left'] * 100.0, 1) for x in pool_items]
                m4_bands[pair] = {'base_p': ps[0], 'min_p': min(ps), 'max_p': max(ps), 'span_pp': round(max(ps) - min(ps), 1)}
            mbti_flips = sum(1 for x in nuis if x['deltas'][m]['mbti_flipped'])
            wing_flips = sum(1 for x in nuis if x['deltas'][m]['wing_flipped'])
            worst_b5 = max((x['deltas'][m]['max_abs_b5_pct'] for x in nuis), default=0.0)
            worst_m4 = max((x['deltas'][m]['max_abs_m4_pp'] for x in nuis), default=0.0)
            flags = []
            if worst_b5 >= 15.0:
                flags.append(f'BIG5_SENSITIVE (±{worst_b5:.1f} pct pts)')
            if mbti_flips > 0:
                flags.append(f'MBTI_UNSTABLE ({mbti_flips}/{len(nuis)} flips)')
            if wing_flips > 0:
                flags.append(f'WING_UNSTABLE ({wing_flips}/{len(nuis)} flips)')
            summary[m] = {
                'n_nuisance': len(nuis),
                'big5_bands': b5_bands,
                'mbti4_bands': m4_bands,
                'mbti_flips': mbti_flips,
                'wing_flips': wing_flips,
                'worst_abs_b5_pct': round(worst_b5, 1),
                'worst_abs_m4_pp': round(worst_m4, 2),
                'flags': flags,
                'stable': len(flags) == 0,
            }

        return {
            'ensemble_label': ens_label,
            'weights': weights,
            'baseline_id': base_item['id'],
            'total_chunks': len(flat_chunks),
            'latency_ms': round((time.time() - t0) * 1000, 1),
            'items': scored_items,
            'summary': summary,
        }

    def stress_test_sentences(self, raw_text: str, model_pref: str | None = None, scrub_demographics: bool = True):
        """Leave-one-sentence-out attribution using deployed v2.1 ensemble (Qwen3.5-4B INT8 + TF-IDF) or requested model."""
        self.refresh_models()
        diag = scrub_with_diff(raw_text, scrub_demographics=scrub_demographics)
        cleaned = diag['cleaned']
        sents = [s.strip() for s in SENT_SPLIT_RE.split(cleaned) if len(s.strip().split()) >= 3]
        if len(sents) < 2:
            return {'error': 'Enter at least 2 sentences to run leave-one-sentence-out attribution.'}
        sents = sents[:18]  # cap at 18 sentences for responsive LOO attribution
        loo_texts = [' '.join(sents[:i] + sents[i + 1:]) for i in range(len(sents))]
        all_texts = [' '.join(sents)] + loo_texts
        pref = (model_pref or '').strip()

        with self.lock:
            if pref in self.neural:
                target = pref
                res = self._predict_neural_batch(target, all_texts)
                b5_all, m4_all = res['big5'], res['mbti_letters']
            elif pref == 'clean_tfidf' and self.tfidf is not None:
                target = 'clean_tfidf'
                preds = [self._predict_tfidf(t) for t in all_texts]
                b5_all = np.stack([p['big5'] for p in preds], 0)
                m4_all = np.stack([p['mbti_letters'] for p in preds], 0)
            elif pref in ('', 'ensemble') and 'qwen35_4b_int8' in self.neural and self.tfidf is not None:
                res_q = self._predict_neural_batch('qwen35_4b_int8', all_texts)
                preds_t = [self._predict_tfidf(t) for t in all_texts]
                if preds_t[0].get('nnz', 0) >= 5:
                    target = 'ensemble (qwen35_4b_int8 + clean_tfidf)'
                    tb5 = np.stack([p['big5'] for p in preds_t], 0)
                    tm4 = np.stack([p['mbti_letters'] for p in preds_t], 0)
                    b5_qw = np.array([1.0, 0.85, 0.85, 0.85, 0.85])
                    b5_all = b5_qw * res_q['big5'] + (1.0 - b5_qw) * tb5
                    m4_all = 0.90 * res_q['mbti_letters'] + 0.10 * tm4
                else:
                    target = 'qwen35_4b_int8 (TF-IDF OOV-gated)'
                    b5_all, m4_all = res_q['big5'], res_q['mbti_letters']
            else:
                target = next((k for k in ('qwen35_4b_int8', 'qwen3_1.7b_lora', 'gte_distilled', 'gte_ft') if k in self.neural), None)
                if target:
                    res = self._predict_neural_batch(target, all_texts)
                    b5_all, m4_all = res['big5'], res['mbti_letters']
                elif self.tfidf is not None:
                    target = 'clean_tfidf'
                    preds = [self._predict_tfidf(t) for t in all_texts]
                    b5_all = np.stack([p['big5'] for p in preds], 0)
                    m4_all = np.stack([p['mbti_letters'] for p in preds], 0)
                else:
                    return {'error': 'No model loaded yet.'}

        base_b5, base_m4 = b5_all[0], m4_all[0]
        rows = []
        for i, s in enumerate(sents):
            # Positive delta means this sentence PUSHED the score UP
            db5 = base_b5 - b5_all[i + 1]
            dm4 = base_m4 - m4_all[i + 1]
            impact = float(np.abs(db5 / 96.0).mean() + np.abs(dm4).mean())
            top_b5_k = int(np.argmax(np.abs(db5)))
            top_m4_k = int(np.argmax(np.abs(dm4)))
            a, b = panel.LETTERS[top_m4_k]
            rows.append({
                'index': i, 'text': s, 'impact': round(impact, 4),
                'delta_big5': {d: round(float(db5[k]), 2) for k, d in enumerate('OCEAN')},
                'delta_mbti': {p: round(float(dm4[k]), 3) for k, p in enumerate(['EI', 'SN', 'TF', 'JP'])},
                'top_big5_driver': f"{'+' if db5[top_b5_k] >= 0 else ''}{db5[top_b5_k]:.1f} {'OCEAN'[top_b5_k]}",
                'top_mbti_driver': f"→ {a if dm4[top_m4_k] >= 0 else b} ({abs(dm4[top_m4_k])*100:.1f}%)",
            })
        return {'model_used': target, 'sentences': rows}

    def get_oof_weaknesses(self):
        if self.oof_cache is not None:
            return self.oof_cache
        if not (CLEAN_PKL.exists() and (EXP_DIR / 'baseline.npz').exists() and (EXP_DIR / 'qwen3_1.7b_lora.npz').exists()):
            return {'error': 'OOF experiment artifacts not found.'}
        raw = pickle.loads(CLEAN_PKL.read_bytes())
        profs = raw['profiles']
        base = np.load(EXP_DIR / 'baseline.npz')
        q = np.load(EXP_DIR / 'qwen3_1.7b_lora.npz')
        g = np.load(EXP_DIR / 'gte_ft.npz')
        ids = [int(x) for x in base['ids']]
        has_gte = base['has_gte']
        comp = json.loads((EXP_DIR / 'comparison.json').read_text(encoding='utf-8')) if (EXP_DIR / 'comparison.json').exists() else {}

        items = []
        for i, n in enumerate(ids):
            if not has_gte[i]:
                continue
            d = profs[n]
            # Ensemble clean_crop prediction
            ens_b5 = 0.5 * q['clean_crop_big5'][i] + 0.3 * g['clean_crop_big5'][i] + 0.2 * base['ctf_clean_crop_big5'][i]
            prod_b5 = base['prod_orig_crop_big5'][i]
            ens_m4 = 0.5 * q['clean_crop_mbti_letters'][i] + 0.3 * g['clean_crop_mbti_letters'][i] + 0.2 * base['ctf_clean_crop_mbti_letters'][i]
            prod_m4 = base['prod_orig_crop_mbti_letters'][i]
            ens_en = 0.5 * q['clean_crop_ennea'][i] + 0.3 * g['clean_crop_ennea'][i] + 0.2 * base['ctf_clean_crop_ennea'][i]

            b5_mae = float(np.mean(np.abs(ens_b5 - np.array(d['ipip'])))) if d['ipip'] is not None else None
            prod_b5_mae = float(np.mean(np.abs(prod_b5 - np.array(d['ipip'])))) if d['ipip'] is not None else None
            pred_mbti = ''.join(a if ens_m4[k] >= 0.5 else b for k, (a, b) in enumerate(panel.LETTERS))
            prod_mbti = ''.join(a if prod_m4[k] >= 0.5 else b for k, (a, b) in enumerate(panel.LETTERS))
            mbti_wrong = sum(pred_mbti[k] != d['mbti_modal'][k] for k in range(4)) if d['mbti_modal'] else None
            pred_ennea = int(np.argmax(ens_en)) + 1
            true_ennea = int(d['ennea_modal']) + 1 if d['ennea_modal'] is not None else None
            items.append({
                'id': n,
                'non_en': bool(d['is_non_en']),
                'words': int(d['clean_words']),
                'excerpt': (d['clean_crop'] or '')[:420],
                'true_mbti': d['mbti_modal'], 'pred_mbti': pred_mbti, 'prod_mbti': prod_mbti, 'mbti_wrong': mbti_wrong,
                'true_ennea': true_ennea, 'pred_ennea': pred_ennea, 'ennea_wrong': (true_ennea != pred_ennea) if true_ennea else None,
                'b5_mae': round(b5_mae, 3) if b5_mae is not None else None,
                'prod_b5_mae': round(prod_b5_mae, 3) if prod_b5_mae is not None else None,
                'true_b5': [round(float(x), 2) for x in d['ipip']] if d['ipip'] is not None else None,
                'pred_b5': [round(float(x), 2) for x in ens_b5],
            })
        self.oof_cache = {
            'total': len(items),
            'worst_big5': sorted([x for x in items if x['b5_mae'] is not None], key=lambda x: -x['b5_mae'])[:25],
            'worst_mbti': sorted([x for x in items if x['mbti_wrong'] is not None], key=lambda x: (-x['mbti_wrong'], -(x['b5_mae'] or 0)))[:25],
            'worst_non_en': sorted([x for x in items if x['non_en'] and x['b5_mae'] is not None], key=lambda x: -x['b5_mae'])[:20],
            'biggest_wins': sorted([x for x in items if x['b5_mae'] is not None and x['prod_b5_mae'] is not None], key=lambda x: -(x['prod_b5_mae'] - x['b5_mae']))[:20],
            'comparison': comp,
        }
        return self.oof_cache

    def _load_game_cache(self):
        if self.game_cache is not None:
            return self.game_cache
        if not (CLEAN_V2_PKL.exists() and (V2_DIR / 'student_oof.npz').exists() and (V2_DIR / 'gte_oof.npz').exists()):
            return None
        d = pickle.loads(CLEAN_V2_PKL.read_bytes())
        profs, ids = d['profiles'], d['labeled_ids']
        zs = np.load(V2_DIR / 'student_oof.npz', allow_pickle=True)
        zg = np.load(V2_DIR / 'gte_oof.npz', allow_pickle=True)
        zt = np.load(V2_DIR / 'teacher_oof.npz', allow_pickle=True) if (V2_DIR / 'teacher_oof.npz').exists() else None
        ztf = np.load(V2_DIR / 'clean_tfidf_oof.npz', allow_pickle=True) if (V2_DIR / 'clean_tfidf_oof.npz').exists() else None
        id_to_idx = {int(n): i for i, n in enumerate(ids)}
        eligible = [
            int(n) for n in ids
            if profs[n].get('mbti_modal') in panel.MBTI
            and (profs[n].get('clean_words') or 0) >= 120
            and len((profs[n].get('clean_doc') or '').strip()) >= 400
        ]
        self.game_cache = {
            'profs': profs, 'ids': ids, 'id_to_idx': id_to_idx, 'eligible': eligible,
            'fkeys': d['facet_keys'], 'zs': zs, 'zg': zg, 'zt': zt, 'ztf': ztf,
        }
        return self.game_cache

    def get_game_next(self, mode: str = 'full', flt: str = 'en', seen_csv: str = ''):
        gc = self._load_game_cache()
        if not gc:
            return {'error': 'v2 OOF dataset not found for Typing Arena.'}
        seen = {int(x) for x in seen_csv.split(',') if x.strip().isdigit()}
        profs = gc['profs']
        pool = []
        for n in gc['eligible']:
            if n in seen:
                continue
            p = profs[n]
            if flt == 'en' and p.get('is_non_en'):
                continue
            if flt == 'hard':
                if p.get('is_non_en'):
                    continue
                # Hard mode: rarer S/J/E types or high crowd entropy
                if p['mbti_modal'] in ('INFP', 'INTP', 'INFJ', 'ENTP') and (p.get('mbti_entropy') or 0) < 0.9:
                    continue
            pool.append(n)
        if not pool:
            pool = [n for n in gc['eligible'] if not (flt in ('en', 'hard') and profs[n].get('is_non_en'))]
        pick = int(np.random.default_rng().choice(pool))
        p = profs[pick]
        txt = (p.get('clean_crop') or p.get('clean_doc')) if mode == 'crop' else (p.get('clean_doc') or '')
        return {
            'id': pick,
            'mode': mode,
            'filter': flt,
            'text': txt[:6000],
            'truncated': len(txt) > 6000,
            'words': int(p.get('clean_crop_words') or words(txt)) if mode == 'crop' else int(p.get('clean_words') or words(txt)),
            'is_non_en': bool(p.get('is_non_en')),
            'pool_size': len(pool),
        }

    def reveal_game(self, profile_id: int, guess: str, mode: str = 'full'):
        gc = self._load_game_cache()
        if not gc:
            return {'error': 'v2 OOF dataset not found.'}
        idx = gc['id_to_idx'].get(int(profile_id))
        if idx is None:
            return {'error': f'Unknown profile id {profile_id}'}
        p = gc['profs'][int(profile_id)]
        guess = (guess or '').strip().upper()
        if guess not in panel.MBTI:
            return {'error': f'Invalid MBTI guess: {guess}'}
        view = 'crop' if mode == 'crop' else 'full'
        zs, zt, ztf = gc['zs'], gc['zt'], gc.get('ztf')

        def _sig(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
        def _sm(x):
            e = np.exp(x - np.max(x))
            return e / np.clip(e.sum(), 1e-12, None)

        # Leak-free out-of-fold v2.1 Per-Task Ensemble (matching live engine: B5 85/15 Qwen+TF-IDF, M4 90/10, Types/Ennea/Facets 100% Qwen)
        q_b5 = zs[f'{view}_big5'][idx]
        q_m4 = _sig(zs[f'{view}_mbti_letters_logits'][idx])
        b5_qw = np.array([1.0, 0.85, 0.85, 0.85, 0.85])
        en_logit = zs[f'{view}_ennea_logits'][idx]
        ai_raw = {
            'big5': (b5_qw * q_b5 + (1.0 - b5_qw) * ztf[f'{view}_big5'][idx]) if ztf is not None else q_b5,
            'facets': zs[f'{view}_facets'][idx],
            'facet_keys': gc['fkeys'],
            'mbti_letters': (0.90 * q_m4 + 0.10 * ztf[f'{view}_mbti_letters'][idx]) if ztf is not None else q_m4,
            'mbti_16': _sm(zs[f'{view}_mbti_16_logits'][idx]),
            'ennea': _sm(en_logit),
            'ennea_logit': en_logit,
        }
        n_w = int(p.get('clean_crop_words') or 250) if view == 'crop' else int(p.get('clean_words') or 500)
        n_ch = 1 if view == 'crop' else min(8, max(1, len(p.get('clean_chunks') or [1])))
        ai_fmt = self._format_pred(ai_raw, n_w, n_chunks=n_ch)

        teacher_mbti = None
        if zt is not None:
            t_m4 = _sig(zt[f'{view}_mbti_letters_logits'][idx])
            t_m16 = _sm(zt[f'{view}_mbti_16_logits'][idx])
            lt = panel.letters_to_types(np, t_m4[None, :])[0]
            tp16 = panel.pool(np, lt[None, :], np.clip(t_m16[None, :], 1e-6, 1.0), float(panel.letter_weight(np, n_w)))[0]
            teacher_mbti = panel.MBTI[int(np.argmax(tp16))]

        true_mbti = p['mbti_modal']
        soft16 = np.array(p['mbti_soft16'], dtype=float)
        top_crowd_idx = np.argsort(-soft16)[:3]
        crowd_top3 = [{'type': panel.MBTI[int(i)], 'prob': round(float(soft16[i]), 3)} for i in top_crowd_idx]
        crowd_ennea = None
        if p.get('ennea_soft9') is not None:
            es9 = np.array(p['ennea_soft9'], dtype=float)
            c1 = int(np.argmax(es9)) + 1
            wi = ennea_wing_for_core(es9, c1)
            crowd_ennea = {'code': wi['code'], 'core': c1, 'name': ENNEA_NAMES[c1], 'votes': int(p.get('ennea_n') or 0), 'share': round(float(es9[c1 - 1]), 3)}

        user_letters = [guess[k] == true_mbti[k] for k in range(4)]
        ai_letters = [ai_fmt['mbti_type'][k] == true_mbti[k] for k in range(4)]
        return {
            'id': int(profile_id),
            'mode': view,
            'user_guess': guess,
            'crowd': {
                'mbti': true_mbti,
                'mbti_votes': int(p.get('mbti_n') or 0),
                'mbti_top3': crowd_top3,
                'enneagram': crowd_ennea,
            },
            'ai': ai_fmt,
            'teacher_mbti': teacher_mbti,
            'score': {
                'user_exact': bool(guess == true_mbti),
                'ai_exact': bool(ai_fmt['mbti_type'] == true_mbti),
                'user_letters': int(sum(user_letters)),
                'ai_letters': int(sum(ai_letters)),
                'user_letter_hits': user_letters,
                'ai_letter_hits': ai_letters,
                'user_agreed_ai': bool(guess == ai_fmt['mbti_type']),
            },
        }

    def get_crawl_telemetry(self):
        try:
            c = duckdb.connect(str(DB_PATH), read_only=True)
            try:
                samples = c.execute('''
                    SELECT sample, count(*) AS queued,
                           sum(CASE WHEN complete THEN 1 ELSE 0 END) AS complete,
                           sum(CASE WHEN unavailable THEN 1 ELSE 0 END) AS skipped
                    FROM crawl_queue GROUP BY 1 ORDER BY 1
                ''').fetchall()
                posts = c.execute('SELECT count(DISTINCT profile_num), count(*), coalesce(sum(word_count),0) FROM user_posts').fetchone()
                bf = c.execute("SELECT count(*), sum(CASE WHEN status='AVAILABLE' THEN 1 ELSE 0 END) FROM external_bigfive_results").fetchone()
                segs = c.execute('SELECT count(DISTINCT profile_num), count(*), coalesce(sum(word_count),0) FROM text_segments').fetchone()
            finally:
                c.close()
            return {
                'samples': [{'sample': r[0], 'queued': r[1], 'complete': r[2], 'skipped': r[3]} for r in samples],
                'user_posts': {'profiles': posts[0], 'posts': posts[1], 'words': int(posts[2])},
                'bigfive_links': {'found': bf[0], 'available': bf[1] or 0},
                'segments': {'profiles': segs[0], 'segments': segs[1], 'words': int(segs[2])},
            }
        except Exception as e:
            return {'busy': True, 'note': f'DB busy writing crawl batch ({type(e).__name__}); refresh in a moment.'}


def make_handler(engine: LiveEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args): pass

        def send_json(self, obj, code=200):
            data = json.dumps(obj, ensure_ascii=False).encode('utf-8')
            self.send_response(code)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def send_file(self, path: Path):
            if not path.exists() or not path.is_file():
                self.send_error(404); return
            ct, _ = mimetypes.guess_type(str(path))
            if path.suffix == '.otf': ct = 'font/otf'
            elif path.suffix == '.ttf': ct = 'font/ttf'
            elif path.suffix == '.svg': ct = 'image/svg+xml'
            data = path.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', ct or 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store' if path.suffix == '.html' else 'public, max-age=3600')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/' or path == '/index.html':
                self.send_file(STATIC_DIR / 'index.html')
            elif path.startswith('/vassets/'):
                rel = path[len('/vassets/'):].lstrip('/')
                target = (VIGILANTE_PUBLIC / rel).resolve()
                if str(target).startswith(str(VIGILANTE_PUBLIC.resolve())):
                    self.send_file(target)
                else:
                    self.send_error(403)
            elif path == '/api/status':
                engine.refresh_models()
                self.send_json(engine.status())
            elif path == '/api/weaknesses':
                self.send_json(engine.get_oof_weaknesses())
            elif path == '/api/crawl':
                self.send_json(engine.get_crawl_telemetry())
            elif path == '/api/game/next':
                from urllib.parse import parse_qs, urlparse
                qs = parse_qs(urlparse(self.path).query)
                self.send_json(engine.get_game_next(
                    mode=qs.get('mode', ['full'])[0],
                    flt=qs.get('filter', ['en'])[0],
                    seen_csv=qs.get('seen', [''])[0],
                ))
            else:
                self.send_error(404)

        def do_POST(self):
            path = self.path.split('?', 1)[0]
            n = int(self.headers.get('Content-Length', '0'))
            if path == '/api/transcribe':
                raw_audio = self.rfile.read(n) if n else b''
                self.send_json(engine.transcribe(raw_audio, self.headers.get('Content-Type', '')))
                return
            body = json.loads(self.rfile.read(n).decode('utf-8')) if n else {}
            if path == '/api/assess':
                self.send_json(engine.assess(body.get('text', ''), scrub_demographics=bool(body.get('scrub_demographics', True))))
            elif path == '/api/assess_batch':
                if body.get('auto_probes') and body.get('text'):
                    items = generate_live_probes(body['text'], include_positive_controls=bool(body.get('include_positive_controls')))
                elif 'items' in body:
                    items = body['items']
                elif 'texts' in body:
                    items = [{'id': f'item_{i}', 'kind': 'baseline' if i == 0 else 'nuisance', 'text': t} for i, t in enumerate(body['texts'])]
                else:
                    items = []
                self.send_json(engine.assess_batch(items, body.get('baseline_id'), body.get('models'), scrub_demographics=bool(body.get('scrub_demographics', True))))
            elif path == '/api/stress':
                self.send_json(engine.stress_test_sentences(body.get('text', ''), body.get('model'), scrub_demographics=bool(body.get('scrub_demographics', True))))
            elif path == '/api/game/reveal':
                self.send_json(engine.reveal_game(body.get('id'), body.get('guess', ''), body.get('mode', 'full')))
            else:
                self.send_error(404)
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', type=int, default=8788)
    args = p.parse_args()
    engine = LiveEngine()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(engine))
    print(json.dumps({'event': 'panel_ready', 'url': f'http://127.0.0.1:{args.port}', 'status': engine.status()}), flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
