"""Build clean_pdb_v2.pkl from data/pdb-top.duckdb (all samples + user_posts + rationales).

Strictly PDB-only (never touches Essays/PANDORA/Kaggle for training). Preserves exact top+top2
orig_fold assignments (seed 42) for apples-to-apples Phase (b) comparison, and assigns new
top3/es/bal_* creators across folds 0..4 stratified by modal MBTI with zero creator leakage.

Usage:
    .venv/Scripts/python -X utf8 tools/build_clean_v2.py [--pack-cloud]
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import re
import sys
import tarfile
import time
import unicodedata
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tools'))

from pdb_ingest import panel
from pdb_ingest.encoder_text import clean
from pdb_ingest.store import snapshot_from_dict
from pdb_ingest.text import segment_spans, words

OUT_PKL = ROOT / 'data/stage2/clean_pdb_v2.pkl'
CLOUD_TAR = ROOT / 'data/stage2/cloud_bundle_v2.tar.gz'

URL_RE = re.compile(r'https?://\S+', re.I)
EXTRA_LEAK_RE = re.compile(r'(?<!\w)(?:[1-8][FTNS][ie]|(?i:core\s*[1-9]|e[1-9](?:w[1-9])?|type\s*[1-9]w[1-9]))(?!\w)')
FP_RE = re.compile(r"\b(i|me|my|mine|myself|i'm|i've|i'd|i'll)\b", re.I)
BOOK_RE = re.compile(
    r'\b(chapter\s+\d|claudio\s+naranjo|naranjo|ichazo|17\s+u\.s\.\s+code|bibliography|table\s+of\s+contents|'
    r'subtype\s+descriptions|character\s+and\s+neurosis|typology\s+links|masterdoc|enneagram\s+books|'
    r'the\s+owl\s+house|lost\s+in\s+wander|guide\s+to\s+dimensionality|conscious\s+orientation)\b', re.I)
CHECKLIST_RE = re.compile(r'([✅❌✔️✖️☑️💔❤️🩵💛🧡💚💜🤍🖤☀️💐👍👎🟢🔴⚪⚫⭕]|=\s*yes|=\s*no|yes\s*/\s*no|\b\d{1,3}%\s*[✅❌💔])', re.I)
BANTER_RE = re.compile(r'^\s*(?:tysm|ty|thanks|thank\s+you|thx|np|yw|lol|lmao|haha+|same|real|fr|valid|agreed|bump|vote\s*back|v4v|t4t)[!.\s💞💖❤️✨🙏😭💀]*$', re.I)
ES_PT_RE = re.compile(r'\b(que|para|como|pero|más|porque|también|muy|estoy|soy|mi|mis|não|você|muito|com|uma|isso|eu|sou|meu|minha|les|des|est|suis|avec|pour|dans|mais|pas|ich|und|nicht|bin|das|ist|ein|aku|yang|dan|tidak|dari)\b', re.I)
EN_RE = re.compile(r'\b(the|and|that|have|with|this|but|from|they|about|would|like|just|know|people|think|really|feel)\b', re.I)


def scrub_text(txt: str) -> str:
    txt = unicodedata.normalize('NFKC', txt or '')
    txt = URL_RE.sub(' ', txt)
    txt = clean(txt, True)
    txt = EXTRA_LEAK_RE.sub('', txt)
    return re.sub(r'\s+', ' ', txt).strip()


def is_non_english(txt: str) -> bool:
    en_h = len(EN_RE.findall(txt))
    non_en_h = len(ES_PT_RE.findall(txt))
    non_ascii = sum(1 for ch in txt if ord(ch) > 127)
    w = words(txt)
    return (non_en_h > en_h and non_en_h >= 15) or (non_ascii / max(len(txt), 1) > 0.15 and w >= 20)


def is_book_or_guide_gdoc(text: str, shared_keys: set[str], key: str) -> bool:
    if key in shared_keys:
        return True
    wc = words(text)
    if wc >= 300:
        toks = re.findall(r"[a-z']+", text.lower())
        fp = len(FP_RE.findall(text)) / max(len(toks), 1)
        if fp < 0.015:
            return True
    if BOOK_RE.search(text[:3000]):
        return True
    return False


def build_clean_segment_text(orig_text: str, spans, ctx_text: str | None = None) -> str:
    parts = []
    if ctx_text:
        c = scrub_text(ctx_text)
        cw = c.split()
        if cw:
            parts.append('[CTX] ' + ' '.join(cw[:35]) + ' [/CTX]')
    for kind, a, b in spans:
        piece = orig_text[a:b]
        if kind in ('ANSWER_LABEL', 'QUOTE'):
            continue
        if kind == 'PROMPT':
            q = scrub_text(piece)
            qw = q.split()
            if 2 <= len(qw) <= 35:
                parts.append('[Q] ' + ' '.join(qw) + ' [/Q]')
        else:
            body = scrub_text(piece)
            if body:
                parts.append(body)
    return ' '.join(parts).strip()


def make_chunks(ordered_texts: list[str], target_words: int = 380, max_chunks: int = 24) -> list[str]:
    chunks, buf, buf_w = [], [], 0
    for txt in ordered_texts:
        wlist = txt.split()
        if not wlist:
            continue
        if len(wlist) > target_words * 1.3:
            if buf and buf_w >= 40:
                chunks.append(' '.join(buf))
                buf, buf_w = [], 0
            step = int(target_words * 0.8)
            for i in range(0, len(wlist), step):
                piece = ' '.join(wlist[i:i + target_words])
                if len(piece.split()) >= 30:
                    chunks.append(piece)
                if len(chunks) >= max_chunks:
                    return chunks
        else:
            if buf_w + len(wlist) > target_words and buf_w >= 80:
                chunks.append(' '.join(buf))
                buf, buf_w = [], 0
                if len(chunks) >= max_chunks:
                    return chunks
            buf.append(txt)
            buf_w += len(wlist)
    if buf:
        if chunks and buf_w < 60:
            chunks[-1] = chunks[-1] + ' ' + ' '.join(buf)
        else:
            chunks.append(' '.join(buf))
    return chunks[:max_chunks]


def parse_sloan(counts: dict[str, int]):
    tot = sum(counts.values())
    if tot < 5:
        return None, tot
    e = sum(v for k, v in counts.items() if len(k) == 5 and k[0] == 'S') / tot
    n = sum(v for k, v in counts.items() if len(k) == 5 and k[1] == 'L') / tot
    c = sum(v for k, v in counts.items() if len(k) == 5 and k[2] == 'O') / tot
    a = sum(v for k, v in counts.items() if len(k) == 5 and k[3] == 'A') / tot
    o = sum(v for k, v in counts.items() if len(k) == 5 and k[4] == 'I') / tot
    return [o, c, e, a, n], tot


def build_dataset(db_path: Path, out_path: Path):
    t0 = time.time()
    con = duckdb.connect(str(db_path), read_only=True)

    snapshots = dict(con.execute('SELECT profile_num, snapshot_json FROM profiles WHERE complete').fetchall())
    spans_map = defaultdict(list)
    for n, t, r, k, a, b in con.execute(
        'SELECT profile_num,source_type,source_ref,kind,start_pos,end_pos FROM text_spans ORDER BY ordinal'
    ).fetchall():
        spans_map[(n, t, str(r))].append((k, a, b))
    ctx_map = {str(cid): txt for cid, txt in con.execute('SELECT comment_id, context_text FROM reply_context').fetchall()}
    shared_gdocs = {
        r[0] for r in con.execute(
            "SELECT source_ref FROM text_segments WHERE source_type='GOOGLE_DOC' GROUP BY 1 HAVING count(DISTINCT profile_num) > 1"
        ).fetchall()
    }
    sample_map = dict(con.execute("SELECT profile_num, coalesce(sample,'top') FROM crawl_queue").fetchall())

    # User posts (naturalistic non-questionnaire creator posts!)
    posts_map = defaultdict(list)
    for n, pid, title, orig_t in con.execute(
        'SELECT profile_num, post_id, title, original_text FROM user_posts ORDER BY profile_num, post_id'
    ).fetchall():
        posts_map[n].append((str(pid), title or '', orig_t or ''))

    # Vote distributions + Shannon entropy
    votes_map = defaultdict(dict)
    for n, sysname, cnt_json, tot, ent, elig in con.execute(
        'SELECT profile_num, system_name, vote_counts_json, total_system_votes, shannon_entropy, training_eligible FROM vote_distributions'
    ).fetchall():
        if sysname in ('MBTI', 'ENNEAGRAM', 'BIG5_SLOAN'):
            votes_map[n][sysname] = (json.loads(cnt_json), int(tot), float(ent) if ent is not None else None, bool(elig))

    # Stage 3 DeepSeek IPIP domains, 30 facets, Form M continuous, and scrubbed rationale
    ipip_map, facets_map, formm_agent_map, rationale_map = {}, {}, {}, {}
    facet_keys = None
    for n, dom_j, fac_j, fm_t, fm_c, rat in con.execute("""
        SELECT r.profile_num, e.ipip_domains_json, e.ipip_facets_json,
               e.form_m_mbti, e.form_m_continuous, e.self_typing_rationale
        FROM agent_runs r JOIN psychometric_evaluations e ON e.run_id=r.run_id
        WHERE r.complete AND r.prompt_version='stage3-v1' AND r.model='deepseek/deepseek-v4-flash'
          AND r.text_view IN ('raw', 'raw_clean')
        ORDER BY r.seed, r.finished_at DESC NULLS LAST, r.run_id DESC
    """).fetchall():
        if n not in ipip_map:
            dom = json.loads(dom_j)
            fac = json.loads(fac_j)
            ipip_map[n] = [float(dom[k]['raw']) for k in 'OCEAN']
            if facet_keys is None:
                facet_keys = sorted(fac.keys())
            facets_map[n] = [float(fac[k]['raw']) for k in facet_keys]
            if fm_c:
                fc = json.loads(fm_c)
                if all(k in fc for k in ('E-I', 'S-N', 'T-F', 'J-P')):
                    formm_agent_map[n] = (fm_t, [float(fc[k]) for k in ('E-I', 'S-N', 'T-F', 'J-P')])
            if rat and len(rat.strip()) > 20:
                rationale_map[n] = scrub_text(rat)

    # Prefer scrubbed Form M v3b where available (avoids self-claim leakage on top500)
    formm_v3b = {}
    v3b_dir = ROOT / 'data/stage2/formm-v3b-cap8k'
    if v3b_dir.exists():
        for f in v3b_dir.glob('*.json'):
            d = json.loads(f.read_text(encoding='utf-8'))
            sc = d['scored']
            th = [float(sc['dichotomyResults'][pair]['theta']) for pair in ('E-I', 'S-N', 'T-F', 'J-P')]
            formm_v3b[int(f.stem)] = (sc['type'], th)

    stats = Counter()
    profiles = {}
    for n in sorted(snapshots):
        samp = sample_map.get(n, 'top')
        snap = snapshot_from_dict(json.loads(snapshots[n]))
        cid = snap.profile.creator_id or f'profile:{n}'
        cm = {c.comment_id: c for c in snap.creator_match.comments}

        tier0, tier1, tier2, tier3 = [], [], [], []
        seen_norm = set()

        bio = scrub_text(snap.profile.bio_quote or '')
        if words(bio) >= 5:
            tier0.append(bio)
            seen_norm.add(bio.lower())
            stats['added_bio'] += 1

        seg_items = []
        for s in snap.segments:
            if s.source_type == 'GOOGLE_DOC':
                if is_book_or_guide_gdoc(s.original_text, shared_gdocs, s.source_ref):
                    stats['dropped_book_gdoc'] += 1
                    continue
                sp = spans_map.get((n, s.source_type, str(s.source_ref))) or [(x.kind, x.start, x.end) for x in segment_spans(s.original_text)]
                seg_items.append((1, 0, 'GOOGLE_DOC', s.original_text, sp, None))
            else:
                if len(CHECKLIST_RE.findall(s.raw_text)) >= 4:
                    stats['dropped_checklist'] += 1
                    continue
                sp = spans_map.get((n, s.source_type, str(s.source_ref))) or [(x.kind, x.start, x.end) for x in segment_spans(s.original_text)]
                c = cm.get(s.source_ref)
                cid_int = int(s.source_ref) if str(s.source_ref).isdigit() else 0
                if s.source_type == 'PINNED_COMMENT':
                    seg_items.append((1, cid_int, 'PINNED', s.original_text, sp, None))
                else:
                    is_other_reply = bool(c and c.parent_id and c.reply_to_user_id != cid and c.parent_id not in cm)
                    if is_other_reply:
                        seg_items.append((3, cid_int, 'OTHER_REPLY', s.original_text, sp, ctx_map.get(str(s.source_ref))))
                    else:
                        seg_items.append((2, cid_int, 'SELF_THREAD', s.original_text, sp, None))

        seg_items.sort(key=lambda x: (x[0], x[1]))
        for tier, _, kind, orig_t, sp, ctx_t in seg_items:
            if BANTER_RE.match(orig_t):
                stats['dropped_banter'] += 1
                continue
            author_only = ' '.join(scrub_text(orig_t[a:b]) for k_, a, b in sp if k_ not in ('ANSWER_LABEL', 'QUOTE', 'PROMPT')).strip()
            w_author = words(author_only)
            if w_author < 3:
                continue
            if tier == 3 and w_author < 20:
                stats['dropped_short_other_reply'] += 1
                continue
            norm_key = author_only.lower()
            if norm_key in seen_norm:
                stats['dropped_duplicate_seg'] += 1
                continue
            seen_norm.add(norm_key)
            txt = build_clean_segment_text(orig_t, sp, ctx_t)
            if not txt:
                continue
            if tier == 1:
                tier1.append(txt)
            elif tier == 2:
                tier2.append(txt)
            else:
                tier3.append(txt)

        # Naturalistic creator community posts (tier2, capped per profile to avoid single-user domination)
        post_texts = []
        post_words_added = 0
        for pid, title, orig_t in posts_map.get(n, []):
            if BANTER_RE.match(orig_t) or len(CHECKLIST_RE.findall(orig_t)) >= 4:
                continue
            cleaned = scrub_text(orig_t)
            w_c = words(cleaned)
            if w_c < 8:
                continue
            nk = cleaned.lower()
            if nk in seen_norm:
                continue
            seen_norm.add(nk)
            post_texts.append(cleaned)
            post_words_added += w_c
            stats['added_user_post'] += 1
            if post_words_added >= 4500:
                break

        ordered = tier0 + tier1 + tier2 + post_texts + tier3
        clean_doc = ' '.join(ordered)
        clean_chunks = make_chunks(ordered, target_words=380, max_chunks=24)
        crop_src = tier1 + tier2 + post_texts + tier0 + tier3
        clean_crop = ' '.join(' '.join(crop_src).split()[:250])

        # Targets
        v_mbti = votes_map[n].get('MBTI')
        mbti_soft16 = mbti_letters = mbti_modal = mbti_entropy = None
        mbti_n = 0
        if v_mbti and v_mbti[3]:
            cnts, _, ent, _ = v_mbti
            vec = np.array([float(cnts.get(t, 0)) for t in panel.MBTI])
            if vec.sum() >= 10:
                mbti_n = int(vec.sum())
                mbti_soft16 = (vec / vec.sum()).tolist()
                mbti_modal = panel.MBTI[int(vec.argmax())]
                mbti_entropy = ent
                mbti_letters = [
                    float(vec[[j for j, t in enumerate(panel.MBTI) if t[i] == a]].sum() / vec.sum())
                    for i, (a, _) in enumerate(panel.LETTERS)
                ]

        v_ennea = votes_map[n].get('ENNEAGRAM')
        ennea_soft9 = ennea_modal = ennea_entropy = None
        ennea_n = 0
        if v_ennea and v_ennea[3]:
            cnts, _, ent, _ = v_ennea
            cvec = np.zeros(9)
            for lbl, v in cnts.items():
                if lbl and lbl[0] in '123456789':
                    cvec[int(lbl[0]) - 1] += v
            if cvec.sum() >= 10:
                ennea_n = int(cvec.sum())
                ennea_soft9 = (cvec / cvec.sum()).tolist()
                ennea_modal = int(cvec.argmax())
                ennea_entropy = ent

        v_sloan = votes_map[n].get('BIG5_SLOAN')
        sloan_5, sloan_n = parse_sloan(v_sloan[0]) if v_sloan else (None, 0)

        fm = formm_v3b.get(n) or formm_agent_map.get(n)
        profiles[n] = {
            'id': n,
            'sample': samp,
            'creator': cid,
            'clean_doc': clean_doc,
            'clean_crop': clean_crop,
            'clean_chunks': clean_chunks,
            'clean_words': words(clean_doc),
            'user_post_words': post_words_added,
            'clean_crop_words': words(clean_crop),
            'is_non_en': is_non_english(clean_doc),
            'ipip': ipip_map.get(n),
            'facets': facets_map.get(n),
            'sloan': sloan_5, 'sloan_n': sloan_n,
            'mbti_modal': mbti_modal, 'mbti_letters': mbti_letters, 'mbti_soft16': mbti_soft16,
            'mbti_n': mbti_n, 'mbti_entropy': mbti_entropy,
            'ennea_modal': ennea_modal, 'ennea_soft9': ennea_soft9, 'ennea_n': ennea_n, 'ennea_entropy': ennea_entropy,
            'formm_type': fm[0] if fm else None, 'formm_theta': fm[1] if fm else None,
            'rationale': rationale_map.get(n),
        }

    # 1. Exact legacy top+top2 creator-grouped 5-fold CV (seed 42)
    top_ids = sorted(n for n, d in profiles.items() if d['sample'] in ('top', 'top2'))
    top_creators = sorted({profiles[n]['creator'] for n in top_ids})
    perm = np.random.default_rng(42).permutation(len(top_creators))
    c2f = {top_creators[idx]: int(i % 5) for i, idx in enumerate(perm)}

    # 2. Stratified creator-grouped assignment for all remaining creators (top3, es, bal_*)
    extra_by_creator = defaultdict(list)
    for n, d in profiles.items():
        if d['creator'] not in c2f and d['clean_words'] >= 30:
            extra_by_creator[d['creator']].append(d)
    # Group extra creators by primary modal MBTI so rare S/J types spread evenly across all 5 folds
    by_mbti = defaultdict(list)
    for cid, plist in sorted(extra_by_creator.items()):
        mtype = next((p['mbti_modal'] for p in plist if p['mbti_modal']), 'NONE')
        by_mbti[mtype].append(cid)
    fold_counts = [sum(1 for c, f in c2f.items() if f == k) for k in range(5)]
    rng = np.random.default_rng(1337)
    for mtype in sorted(by_mbti):
        cids = list(by_mbti[mtype])
        rng.shuffle(cids)
        for cid in cids:
            # Put into least-populated fold to maintain exact balance
            f = int(np.argmin(fold_counts))
            c2f[cid] = f
            fold_counts[f] += 1

    for n, d in profiles.items():
        d['orig_fold'] = c2f[d['creator']] if d['sample'] in ('top', 'top2') else -1
        d['fold'] = c2f.get(d['creator'], -1)

    labeled_ids = sorted(
        n for n, d in profiles.items()
        if d['clean_words'] >= 30 and (d['ipip'] is not None or d['mbti_modal'] is not None or d['ennea_modal'] is not None)
    )
    unlabeled_ids = sorted(
        n for n, d in profiles.items()
        if d['clean_words'] >= 150 and (d['ipip'] is None or d['mbti_modal'] is None)
    )

    payload = {
        'version': 2,
        'profiles': profiles,
        'labeled_ids': labeled_ids,
        'unlabeled_ids': unlabeled_ids,
        'facet_keys': facet_keys,
        'stats': dict(stats),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(pickle.dumps(payload))
    con.close()

    print(f'Built {out_path} in {time.time()-t0:.1f}s ({out_path.stat().st_size/1e6:.1f} MB)')
    print(f'  Total complete profiles: {len(profiles)}')
    print(f'  Labeled (>=30w):         {len(labeled_ids)}')
    print(f'  Unlabeled pool (>=150w): {len(unlabeled_ids)}')
    print(f'  IPIP labeled:            {sum(profiles[n]["ipip"] is not None for n in labeled_ids)}')
    print(f'  With rationales:         {sum(profiles[n]["rationale"] is not None for n in labeled_ids)}')
    print(f'  MBTI (>=10) labeled:     {sum(profiles[n]["mbti_modal"] is not None for n in labeled_ids)}')
    print(f'  Enneagram (>=10):        {sum(profiles[n]["ennea_modal"] is not None for n in labeled_ids)}')
    print(f'  With user_posts:         {sum(profiles[n]["user_post_words"] > 0 for n in labeled_ids)}')
    print(f'  Fold distribution:       {Counter(profiles[n]["fold"] for n in labeled_ids)}')
    print(f'  Cleanup stats:           {dict(stats)}')


def pack_cloud_bundle(out_tar: Path):
    items = [
        (OUT_PKL, 'data/stage2/clean_pdb_v2.pkl'),
        (ROOT / 'tools/train_cloud_distill.py', 'train_cloud_distill.py'),
        (ROOT / 'tools/cloud_requirements.txt', 'cloud_requirements.txt'),
    ]
    essays_dir = ROOT / 'data/external/essays-big5'
    for p in sorted(essays_dir.glob('*.parquet')):
        items.append((p, f'data/external/essays-big5/{p.name}'))
    with tarfile.open(out_tar, 'w:gz') as tf:
        for src, arc in items:
            if not src.exists():
                raise FileNotFoundError(f'Missing required file for cloud bundle: {src}')
            tf.add(src, arcname=arc)
    print(f'Packed clean cloud bundle: {out_tar} ({out_tar.stat().st_size/1e6:.1f} MB, {len(items)} files, 0 secrets)')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--db', default=str(ROOT / 'data/pdb-top.duckdb'))
    ap.add_argument('--out', default=str(OUT_PKL))
    ap.add_argument('--pack-cloud', action='store_true')
    args = ap.parse_args()
    build_dataset(Path(args.db), Path(args.out))
    if args.pack_cloud:
        pack_cloud_bundle(CLOUD_TAR)
