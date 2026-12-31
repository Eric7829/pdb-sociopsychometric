"""Reusable corpus hygiene filters; never mutates stored original_text."""
from __future__ import annotations
import hashlib
import re
import unicodedata
from .models import Segment
from .text import make_segment, words

URL_RE=re.compile(r'https?://\S+',re.I)
FP_RE=re.compile(r"\b(i|me|my|mine|myself|i'm|i've|i'd|i'll)\b",re.I)
BOOK_RE=re.compile(
    r'\b(chapter\s+\d|claudio\s+naranjo|naranjo|ichazo|17\s+u\.s\.\s+code|bibliography|table\s+of\s+contents|'
    r'subtype\s+descriptions|character\s+and\s+neurosis|typology\s+links|masterdoc|enneagram\s+books|'
    r'the\s+owl\s+house|lost\s+in\s+wander|guide\s+to\s+dimensionality|conscious\s+orientation)\b',re.I)
CHECKLIST_RE=re.compile(r'([✅❌✔️✖️☑️💔❤️🩵💛🧡💚💜🤍🖤☀️💐👍👎🟢🔴⚪⚫⭕]|=\s*yes|=\s*no|yes\s*/\s*no|\b\d{1,3}%\s*[✅❌💔])',re.I)
BANTER_RE=re.compile(r'^\s*(?:tysm|ty|thanks|thank\s+you|thx|np|yw|lol|lmao|haha+|same|real|fr|valid|agreed|bump|vote\s*back|v4v|t4t)[!.\s💞💖❤️✨🙏😭💀]*$',re.I)
ES_PT_RE=re.compile(r'\b(que|para|como|pero|más|porque|también|muy|estoy|soy|mi|mis|não|você|muito|com|uma|isso|eu|sou|meu|minha|les|des|est|suis|avec|pour|dans|mais|pas|ich|und|nicht|bin|das|ist|ein|aku|yang|dan|tidak|dari)\b',re.I)
EN_RE=re.compile(r'\b(the|and|that|have|with|this|but|from|they|about|would|like|just|know|people|think|really|feel)\b',re.I)

def comment_sort_key(c):
    """Pinned first, then chronological numeric comment_id (falling back safely for non-numeric test IDs)."""
    cid=str(c.comment_id)
    return (not c.is_pinned,0 if cid.isdigit() else 1,int(cid) if cid.isdigit() else 0,cid)

def normalize_text(text):
    t=unicodedata.normalize('NFKC',text or '')
    t=URL_RE.sub(' ',t)
    return re.sub(r'[ \t]+',' ',t).strip()

def is_non_english(text):
    en=len(EN_RE.findall(text)); ne=len(ES_PT_RE.findall(text))
    non_ascii=sum(1 for ch in text if ord(ch)>127)
    return (ne>en and ne>=15) or (non_ascii/max(len(text),1)>0.15 and words(text)>=20)

def is_non_self_doc(text,*,shared=False):
    if shared: return True
    if words(text)>=300:
        toks=re.findall(r"[a-z']+",text.lower())
        if len(FP_RE.findall(text))/max(len(toks),1)<0.015: return True
    return bool(BOOK_RE.search(text[:3000]))

def is_emoji_checklist(text):
    lines=[ln.strip() for ln in (text or '').splitlines() if ln.strip()]
    hits=sum(1 for ln in lines if CHECKLIST_RE.search(ln))
    return hits>=6 and hits/max(len(lines),1)>=0.25

def is_banter_comment(text,*,is_reply=False):
    t=normalize_text(text)
    if not t: return True
    w=words(t)
    if BANTER_RE.match(t): return True
    if is_reply and w<=15: return True
    if w<=2 and len(t)<15: return True
    return False

def clean_segments(snapshot,*,reply_ids=(),shared_doc_keys=(),include_bio=True,extra_posts=()):
    """Return filtered, NFKC-normalized, deduplicated segments (plus bio_quote and optional UserPost entries)
    for Stage 3 assess (--clean-corpus) and Stage 2 training. Never mutates stored DB segments."""
    reply_set=set(reply_ids); shared=set(shared_doc_keys)
    out=[]; seen=set()
    if include_bio and snapshot.profile.bio_quote:
        bio=normalize_text(snapshot.profile.bio_quote)
        if words(bio)>=6 and not BANTER_RE.match(bio):
            out.append(make_segment('PINNED_COMMENT','bio_quote',bio))
    for s in snapshot.segments:
        if s.source_type=='GOOGLE_DOC' and is_non_self_doc(s.original_text,shared=s.source_ref in shared):
            continue
        if is_emoji_checklist(s.original_text):
            continue
        if s.source_type=='AUTHOR_COMMENT' and is_banter_comment(s.raw_text,is_reply=s.source_ref in reply_set):
            continue
        norm=normalize_text(s.original_text)
        if not norm: continue
        h=hashlib.sha1(norm[:500].lower().encode('utf-8')).hexdigest()
        if h in seen: continue
        seen.add(h)
        out.append(make_segment(s.source_type,s.source_ref,norm))
    for p in extra_posts:
        body=normalize_text(((p.title or '')+'\n\n'+(p.text or '')).strip())
        if words(body)<15 or is_emoji_checklist(body): continue
        h=hashlib.sha1(body[:500].lower().encode('utf-8')).hexdigest()
        if h in seen: continue
        seen.add(h)
        out.append(make_segment('AUTHOR_COMMENT',f'post:{p.post_id}',body))
    return out
