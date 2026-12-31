"""Build a cleaned, offline PDB-only corpus + multi-task targets for fine-tuning experiments.

Read-only on data/pdb-top.duckdb and data/run-top/pdb.jsonl. Writes data/stage2/clean_pdb_v1.pkl.
Recovers already-downloaded creator comments dropped by max_comments=25, removes non-self-description
Google Docs (textbooks/guides/shared templates), emoji checklists, spam, URLs, fancy Unicode, and
short banter replies; fixes int(comment_id) ordering; includes bio_quote; preserves scrubbed [Q]/[CTX].
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import unicodedata
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_stage2 import readonly_store
from pdb_ingest import embed, panel
from pdb_ingest.adapters import parse_comment
from pdb_ingest.capture import jsonl_rows
from pdb_ingest.encoder_text import clean, encoder_view
from pdb_ingest.store import snapshot_from_dict
from pdb_ingest.text import make_segment, segment_spans, words

OUT = Path('data/stage2/clean_pdb_v1.pkl')
URL_RE = re.compile(r'https?://\S+', re.I)
# Extra residual typology leaks observed in audit (e.g. "4Fi", "3Te", "e4", "sx7", "sp5")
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


def scrub_text(txt):
    txt = unicodedata.normalize('NFKC', txt or '')
    txt = URL_RE.sub(' ', txt)
    txt = clean(txt, True)
    txt = EXTRA_LEAK_RE.sub('', txt)
    return re.sub(r'\s+', ' ', txt).strip()


def is_non_english(txt):
    en_h = len(EN_RE.findall(txt))
    non_en_h = len(ES_PT_RE.findall(txt))
    non_ascii = sum(1 for ch in txt if ord(ch) > 127)
    w = words(txt)
    return (non_en_h > en_h and non_en_h >= 15) or (non_ascii / max(len(txt), 1) > 0.15 and w >= 20)


def is_book_or_guide_gdoc(text, shared_keys, key):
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


def recover_dropped_comments(capture_dirs, creator_by_prof):
    """Recover creator top-level comments at index >= 25 already downloaded in offset=0 pages of pdb.jsonl."""
    recovered = defaultdict(dict)  # profile_num -> {comment_id: Comment}
    for d in capture_dirs:
        p = Path(d) / 'pdb.jsonl'
        if not p.exists():
            continue
        for row in jsonl_rows(p):
            m = re.search(r'/api/v1/comments/(\d+)\?', row.get('url', ''))
            if not m or 'offset=0' not in row['url']:
                continue
            pnum = int(m.group(1))
            cid = creator_by_prof.get(pnum)
            if cid is None:
                continue
            pay = row.get('payload')
            if not isinstance(pay, dict) or not isinstance(pay.get('comments'), list):
                continue
            for c_raw in pay['comments'][25:]:
                if str(c_raw.get('user_id')) == str(cid):
                    c = parse_comment(c_raw)
                    if c.text.strip():
                        recovered[pnum][c.comment_id] = c
    return recovered


def build_clean_segment_text(orig_text, spans, ctx_text=None):
    """Keep scrubbed [Q] (<=30w) and [CTX] (<=35w) inline with author answers, drop [QUOTE] and ANSWER_LABEL."""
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


def make_chunks(ordered_texts, target_words=320, max_chunks=24):
    """Pack clean segments into ~320-word chunks; split long docs into overlapping windows."""
    chunks = []
    buf = []
    buf_w = 0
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


def parse_sloan(counts):
    """Convert BIG5_SLOAN counts dict -> ([O, C, E, A, N] high-pole shares, total_votes)."""
    tot = sum(counts.values())
    if tot < 5:
        return None, tot
    # SLOAN positions: 0=S/R (E), 1=L/C (N), 2=O/U (C), 3=A/E (A), 4=I/N (O)
    e = sum(v for k, v in counts.items() if len(k) == 5 and k[0] == 'S') / tot
    n = sum(v for k, v in counts.items() if len(k) == 5 and k[1] == 'L') / tot
    c = sum(v for k, v in counts.items() if len(k) == 5 and k[2] == 'O') / tot
    a = sum(v for k, v in counts.items() if len(k) == 5 and k[3] == 'A') / tot
    o = sum(v for k, v in counts.items() if len(k) == 5 and k[4] == 'I') / tot
    return [o, c, e, a, n], tot


def main():
    t0 = time.time()
    db = Path('data/pdb-top.duckdb')
    store = readonly_store(db)
    con = store.connection

    # Load snapshots, spans, contexts into memory for speed
    snapshots = dict(con.execute('SELECT profile_num, snapshot_json FROM profiles WHERE complete').fetchall())
    spans_map = defaultdict(list)
    for n, t, r, k, a, b in con.execute('SELECT profile_num,source_type,source_ref,kind,start_pos,end_pos FROM text_spans ORDER BY ordinal').fetchall():
        spans_map[(n, t, str(r))].append((k, a, b))
    ctx_map = {str(cid): txt for cid, txt in con.execute('SELECT comment_id, context_text FROM reply_context').fetchall()}

    # Shared Google Doc keys across >1 profile
    shared_gdocs = {r[0] for r in con.execute("SELECT source_ref FROM text_segments WHERE source_type='GOOGLE_DOC' GROUP BY 1 HAVING count(DISTINCT profile_num) > 1").fetchall()}

    # Load samples
    sample_map = dict(con.execute("SELECT profile_num, coalesce(sample,'top') FROM crawl_queue").fetchall())
    creator_by_prof = dict(con.execute('SELECT profile_num, creator_id FROM profiles WHERE complete').fetchall())

    # Recover dropped creator top-level comments offline from captures!
    recovered = recover_dropped_comments(['data/run-top', 'data/run'], creator_by_prof)
    print(f'Recovered offline dropped comments for {len(recovered)} profiles ({sum(len(v) for v in recovered.values())} comments)', flush=True)

    # Load vote distributions (MBTI, ENNEAGRAM, BIG5_SLOAN)
    votes_map = defaultdict(dict)
    for n, sysname, cnt_json, tot, elig in con.execute('SELECT profile_num, system_name, vote_counts_json, total_system_votes, training_eligible FROM vote_distributions').fetchall():
        if sysname in ('MBTI', 'ENNEAGRAM', 'BIG5_SLOAN'):
            votes_map[n][sysname] = (json.loads(cnt_json), int(tot), bool(elig))

    # Load Stage 3 IPIP domains & 30 facets (explicitly stage3-v1 raw, matching panel.load_rows)
    ipip_map = {}
    facets_map = {}
    facet_keys = None
    for n, dom_j, fac_j in con.execute("""
        SELECT r.profile_num, e.ipip_domains_json, e.ipip_facets_json
        FROM agent_runs r JOIN psychometric_evaluations e ON e.run_id=r.run_id
        WHERE r.complete AND r.prompt_version='stage3-v1' AND r.model='deepseek/deepseek-v4-flash' AND r.text_view='raw'
        ORDER BY r.seed, r.finished_at DESC NULLS LAST, r.run_id DESC
    """).fetchall():
        if n not in ipip_map:
            dom = json.loads(dom_j)
            fac = json.loads(fac_j)
            ipip_map[n] = [float(dom[k]['raw']) for k in 'OCEAN']
            if facet_keys is None:
                facet_keys = sorted(fac.keys())
            facets_map[n] = [float(fac[k]['raw']) for k in facet_keys]

    # Load Form M v3b (scrubbed!)
    formm_v3b = {}
    for f in Path('data/stage2/formm-v3b-cap8k').glob('*.json'):
        d = json.loads(f.read_text(encoding='utf-8'))
        sc = d['scored']
        t = sc['type']
        th = [float(sc['dichotomyResults'][pair]['theta']) for pair in ('E-I', 'S-N', 'T-F', 'J-P')]
        formm_v3b[int(f.stem)] = (t, th)

    # Load DeepSeek scrubbed voter teacher labels (optional auxiliary)
    llm_voter = {}
    vdir = Path('data/stage2/llm-voter')
    if vdir.exists():
        for f in vdir.glob('pdb*_scrubbed_s0.json'):
            m = re.match(r'pdb(\d+)_scrubbed_s0\.json', f.name)
            if not m:
                continue
            d = json.loads(f.read_text(encoding='utf-8'))
            llm_voter[int(m.group(1))] = {
                'mbti_probs': d.get('probabilities'),
                'big5': [float(d['big_five'][k]) for k in 'OCEAN'] if d.get('big_five') else None,
            }

    # FastStore wrapper for exact production encoder_view reproducibility
    parsed_snaps = {}
    def get_snap(n):
        if n not in parsed_snaps:
            parsed_snaps[n] = snapshot_from_dict(json.loads(snapshots[n]))
        return parsed_snaps[n]
    class Rows:
        def __init__(self, r): self.r = r
        def fetchall(self): return self.r
        def fetchone(self): return self.r[0] if self.r else None
    class FastConn:
        def execute(self, sql, params=None):
            if sql.startswith('SELECT kind,start_pos,end_pos FROM text_spans'): return Rows(spans_map.get((params[0], params[1], str(params[2])), []))
            if sql.startswith('SELECT context_text FROM reply_context'): return Rows([(ctx_map[str(params[0])],)] if str(params[0]) in ctx_map else [])
            return con.execute(sql, params) if params is not None else con.execute(sql)
    class FastStore:
        connection = FastConn()
        def load_snapshot(self, n): return get_snap(n)
    fast = FastStore()

    cache_gte = Path('data/stage2/emb/Alibaba-NLP--gte-modernbert-base/main')
    crops_npz = np.load('data/stage2/excerpt_vectors_Alibaba-NLP--gte-modernbert-base.npz')

    stats = Counter()
    profiles = {}
    for n in sorted(snapshots):
        samp = sample_map.get(n, 'top')
        snap = get_snap(n)
        cid = snap.profile.creator_id or f'profile:{n}'
        cm = {c.comment_id: c for c in snap.creator_match.comments}

        # Exact production views & crops
        views = encoder_view(fast, n)
        sha = hashlib.sha256(json.dumps(views, ensure_ascii=False).encode('utf-8')).hexdigest()[:16]
        pooled = [' '.join(t[a:b] for a, b in rs) for t, rs in views]
        orig_doc = ' '.join(pooled)
        own = ' '.join(p for s, p in zip(snap.segments, pooled) if s.source_type in ('PINNED_COMMENT', 'GOOGLE_DOC')).split() or ' '.join(pooled).split()
        orig_crop = ' '.join(own[:250])
        fg = cache_gte / f'{n}_{sha}.npy'
        ckey = hashlib.sha256(orig_crop.encode()).hexdigest()[:20]

        # Build CLEAN tiered segments
        tier0, tier1, tier2, tier3 = [], [], [], []
        seen_norm = set()

        bio = scrub_text(snap.profile.bio_quote or '')
        if words(bio) >= 5:
            tier0.append(bio)
            seen_norm.add(bio.lower())
            stats['added_bio'] += 1

        # Existing segments (sorted cleanly by int(comment_id) within source type!)
        existing_refs = {s.source_ref for s in snap.segments if s.source_type != 'GOOGLE_DOC'}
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

        # Add recovered offline creator comments!
        for rec_id, rc in recovered.get(n, {}).items():
            if rec_id in existing_refs:
                continue
            seg_obj = make_segment('PINNED_COMMENT' if rc.is_pinned else 'AUTHOR_COMMENT', rec_id, rc.text)
            if len(CHECKLIST_RE.findall(seg_obj.raw_text)) >= 4:
                stats['dropped_checklist'] += 1
                continue
            sp = [(x.kind, x.start, x.end) for x in segment_spans(rc.text)]
            tier = 1 if rc.is_pinned else 2
            seg_items.append((tier, int(rec_id) if rec_id.isdigit() else 0, 'RECOVERED', rc.text, sp, None))
            stats['recovered_comments_added'] += 1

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

        ordered = tier0 + tier1 + tier2 + tier3
        if not ordered and scrub_text(orig_doc):
            ordered = [scrub_text(orig_doc)]

        clean_doc = ' '.join(ordered)
        clean_chunks = make_chunks(ordered, target_words=320, max_chunks=24)
        # Clean 250-word excerpt: use best self-description tiers (never stuck on <50w stub pin!)
        crop_src = tier1 + tier2 + tier0 + tier3
        clean_crop_words = ' '.join(crop_src).split()[:250]
        clean_crop = ' '.join(clean_crop_words)

        # Targets
        v_mbti = votes_map[n].get('MBTI')
        mbti_soft16 = mbti_letters = mbti_modal = None
        mbti_n = 0
        if v_mbti and v_mbti[2]:
            cnts, tot, _ = v_mbti
            vec = np.array([float(cnts.get(t, 0)) for t in panel.MBTI])
            if vec.sum() >= 10:
                mbti_n = int(vec.sum())
                mbti_soft16 = (vec / vec.sum()).tolist()
                mbti_modal = panel.MBTI[int(vec.argmax())]
                mbti_letters = [float(vec[[j for j, t in enumerate(panel.MBTI) if t[i] == a]].sum() / vec.sum()) for i, (a, _) in enumerate(panel.LETTERS)]

        v_ennea = votes_map[n].get('ENNEAGRAM')
        ennea_soft9 = ennea_modal = None
        ennea_n = 0
        if v_ennea and v_ennea[2]:
            cnts, _, _ = v_ennea
            cvec = np.zeros(9)
            for lbl, v in cnts.items():
                if lbl and lbl[0] in '123456789':
                    cvec[int(lbl[0]) - 1] += v
            if cvec.sum() >= 10:
                ennea_n = int(cvec.sum())
                ennea_soft9 = (cvec / cvec.sum()).tolist()
                ennea_modal = int(cvec.argmax())

        v_sloan = votes_map[n].get('BIG5_SLOAN')
        sloan_5, sloan_n = parse_sloan(v_sloan[0]) if v_sloan else (None, 0)

        fm = formm_v3b.get(n)
        profiles[n] = {
            'id': n, 'sample': samp, 'creator': cid,
            'orig_doc': orig_doc, 'orig_crop': orig_crop,
            'clean_doc': clean_doc, 'clean_crop': clean_crop, 'clean_chunks': clean_chunks,
            'clean_words': words(clean_doc), 'orig_crop_words': words(orig_crop), 'clean_crop_words': words(clean_crop),
            'is_non_en': is_non_english(clean_doc or orig_doc),
            'gte_vec': np.load(fg).astype('float32') if fg.exists() else None,
            'crop_gte_vec': crops_npz[ckey].astype('float32') if ckey in crops_npz else None,
            'ipip': ipip_map.get(n),
            'facets': facets_map.get(n),
            'sloan': sloan_5, 'sloan_n': sloan_n,
            'mbti_modal': mbti_modal, 'mbti_letters': mbti_letters, 'mbti_soft16': mbti_soft16, 'mbti_n': mbti_n,
            'ennea_modal': ennea_modal, 'ennea_soft9': ennea_soft9, 'ennea_n': ennea_n,
            'formm_type': fm[0] if fm else None, 'formm_theta': fm[1] if fm else None,
            'llm_voter': llm_voter.get(n),
        }

    # Assign unified creator-grouped 5-fold CV over top+top2
    top_ids = sorted(n for n, d in profiles.items() if d['sample'] in ('top', 'top2'))
    creators = sorted({profiles[n]['creator'] for n in top_ids})
    perm = np.random.default_rng(42).permutation(len(creators))
    c2f = {creators[idx]: int(i % 5) for i, idx in enumerate(perm)}
    for n, d in profiles.items():
        d['fold'] = c2f.get(d['creator'], -1)  # -1 for 'es' extra profiles (never in top+top2 test!)

    payload = {'profiles': profiles, 'facet_keys': facet_keys, 'stats': dict(stats)}
    import pickle
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(pickle.dumps(payload))
    store.connection.close()

    top_p = [profiles[n] for n in top_ids]
    print(f'\nBuilt {OUT} in {time.time()-t0:.1f}s ({len(profiles)} total profiles, {len(top_p)} top+top2)')
    print('Cleanup stats:', dict(stats))
    print(f'top+top2 summary:')
    print(f'  with clean_chunks >= 1: {sum(len(d["clean_chunks"]) > 0 for d in top_p)}')
    print(f'  total clean chunks:     {sum(len(d["clean_chunks"]) for d in top_p)}')
    print(f'  orig_crop < 50w:        {sum(d["orig_crop_words"] < 50 for d in top_p)} -> clean_crop < 50w: {sum(d["clean_crop_words"] < 50 for d in top_p)}')
    print(f'  non-English:            {sum(d["is_non_en"] for d in top_p)}')
    print(f'  IPIP labeled:           {sum(d["ipip"] is not None for d in top_p)}')
    print(f'  SLOAN (>=5) labeled:    {sum(d["sloan"] is not None for d in top_p)}')
    print(f'  MBTI (>=10) labeled:    {sum(d["mbti_modal"] is not None for d in top_p)}')
    print(f'  Enneagram (>=10):       {sum(d["ennea_modal"] is not None for d in top_p)}')
    print(f'  Form M v3b labeled:     {sum(d["formm_type"] is not None for d in top_p)}')


if __name__ == '__main__':
    main()
