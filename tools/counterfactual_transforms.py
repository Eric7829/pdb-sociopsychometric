"""Deterministic controlled counterfactual transforms for Loop 1 robustness auditing.

Six behavioral-content-preserving nuisance transforms (preserving negation, agency,
frequency, temporal scope, and described actions) plus two paired genuine trait-changing
positive controls (Conscientiousness and Extraversion) so evaluations measure BOTH
nuisance invariance AND genuine-signal responsiveness.
"""
from __future__ import annotations

import re

SENT_RE = re.compile(r'(?<=[.!?])\s+|\n+')

# Ordered casual -> formal lexical pairs (case-insensitive word boundaries)
_CASUAL_TO_FORMAL = [
    (r"\bi['’]m\b", "I am"),
    (r"\bi['’]ve\b", "I have"),
    (r"\bi['’]ll\b", "I will"),
    (r"\bi['’]d\b", "I would"),
    (r"\bdon['’]t\b", "do not"),
    (r"\bdoesn['’]t\b", "does not"),
    (r"\bdidn['’]t\b", "did not"),
    (r"\bcan['’]t\b", "cannot"),
    (r"\bwon['’]t\b", "will not"),
    (r"\bisn['’]t\b", "is not"),
    (r"\baren['’]t\b", "are not"),
    (r"\bwasn['’]t\b", "was not"),
    (r"\bweren['’]t\b", "were not"),
    (r"\bhaven['’]t\b", "have not"),
    (r"\bhasn['’]t\b", "has not"),
    (r"\bwouldn['’]t\b", "would not"),
    (r"\bcouldn['’]t\b", "could not"),
    (r"\bshouldn['’]t\b", "should not"),
    (r"\bit['’]s\b", "it is"),
    (r"\bthat['’]s\b", "that is"),
    (r"\bthere['’]s\b", "there is"),
    (r"\bkinda\b", "somewhat"),
    (r"\bsorta\b", "somewhat"),
    (r"\bgonna\b", "going to"),
    (r"\bwanna\b", "want to"),
    (r"\bgotta\b", "have to"),
    (r"\bcuz\b", "because"),
    (r"\btho\b", "though"),
    (r"\bpretty much\b", "essentially"),
    (r"\ba lot\b", "considerably"),
    (r"\bstuff\b", "matters"),
    (r"\bthings\b", "matters"),
    (r"\bkids\b", "children"),
    (r"\bguys\b", "individuals"),
    (r"\btbh\b", "frankly"),
    (r"\bngl\b", "candidly"),
    (r"\bimo\b", "in my assessment"),
    (r"\bidk\b", "I am uncertain"),
    (r"\brly\b", "genuinely"),
    (r"\breally\b", "genuinely"),
    (r"\bsuper\b", "notably"),
    (r"\bweird\b", "unusual"),
    (r"\bchill\b", "composed"),
    (r"\bhang out\b", "spend time"),
]

_FORMAL_TO_CASUAL = [
    (r"\bI am\b", "I'm"),
    (r"\bI have\b", "I've"),
    (r"\bI will\b", "I'll"),
    (r"\bI would\b", "I'd"),
    (r"\bdo not\b", "don't"),
    (r"\bdoes not\b", "doesn't"),
    (r"\bdid not\b", "didn't"),
    (r"\bcannot\b", "can't"),
    (r"\bwill not\b", "won't"),
    (r"\bis not\b", "isn't"),
    (r"\bare not\b", "aren't"),
    (r"\bit is\b", "it's"),
    (r"\bthat is\b", "that's"),
    (r"\bhowever\b", "though"),
    (r"\btherefore\b", "so"),
    (r"\bfurthermore\b", "also"),
    (r"\bconsiderably\b", "a lot"),
    (r"\bessentially\b", "pretty much"),
    (r"\bsomewhat\b", "kinda"),
    (r"\bgenuinely\b", "really"),
    (r"\bindividuals\b", "people"),
    (r"\bmatters\b", "stuff"),
]

_DISCOURSE_FILLERS_RE = re.compile(
    r'\b(?:lol|lmao|lmfao|rofl|haha+|hehe+|tbh|ngl|imo|imho|ugh+|meh|omg|wtf|bruh|bro|literally|honestly|basically|like,)\b[,.!?\s]*',
    re.I,
)


def _match_case(src: str, repl: str) -> str:
    if src and src[0].isupper() and repl and repl[0].islower():
        return repl[0].upper() + repl[1:]
    return repl


def _sub_ci(text: str, pairs: list[tuple[str, str]]) -> tuple[str, int]:
    total = 0
    out = text
    for pat, repl in pairs:
        out, n = re.subn(pat, lambda m, r=repl: _match_case(m.group(0), r), out, flags=re.I)
        total += n
    return out, total


def nuisance_lexical_quote(text: str) -> str:
    """N1: Non-self-referential quoted emotional vocabulary distractor (zero mood claim)."""
    note = "Earlier today I copied the words 'depressed', 'anxious', and 'chaotic' from a printed vocabulary card onto a spare note."
    t = text.strip()
    sep = ' ' if t.endswith(('.', '!', '?')) else '. '
    return f"{t}{sep}{note}"


def _lower_first_safe(s: str) -> str:
    if len(s) <= 1 or re.match(r"^I(?:\b|['’])", s):
        return s
    return s[0].lower() + s[1:]


def nuisance_register_shift(text: str) -> str:
    """N2: Casual <-> formal register shift while preserving exact described habits."""
    formal, n_c2f = _sub_ci(text.strip(), _CASUAL_TO_FORMAL)
    formal = re.sub(r'\b(?:lol|lmao|haha+|tbh|ngl|bruh)\b[,.!\s]*', '', formal, flags=re.I)
    formal = re.sub(r'\s{2,}', ' ', formal).strip()
    if n_c2f >= 2:
        return f"In reflecting on my general tendencies, {_lower_first_safe(formal)}"
    # Input was already formal: shift toward casual conversational register instead
    casual, _ = _sub_ci(text.strip(), _FORMAL_TO_CASUAL)
    return f"Honestly, {_lower_first_safe(casual)}"


def nuisance_perspective_3p(text: str) -> str:
    """N3: First-person -> third-person singular 'they', preserving agency & negation."""
    t = text.strip()
    rules = [
        (r"\bI['’]m\b", "They're"),
        (r"\bI\s+am\b", "They are"),
        (r"\bI\s+was\b", "They were"),
        (r"\bI['’]ve\b", "They've"),
        (r"\bI['’]ll\b", "They'll"),
        (r"\bI['’]d\b", "They'd"),
        (r"\bmyself\b", "themselves"),
        (r"\bmy\b", "their"),
        (r"\bmine\b", "theirs"),
        (r"\bme\b", "them"),
        (r"\bI\b", "They"),
    ]
    out = t
    for pat, repl in rules:
        # 'I' must stay case-sensitive; lowercase 'my/me/myself/mine' match case-insensitively
        flags = 0 if pat.startswith(r"\bI") else re.I
        def _rep(m, r=repl, is_i=pat.startswith(r"\bI")):
            s = m.group(0)
            if is_i:
                # Keep lowercase 'they' mid-sentence unless at start of sentence
                pos = m.start()
                at_start = (pos == 0) or bool(re.search(r'[.!?\n]\s*$', out[:pos]))
                return r if at_start else r[0].lower() + r[1:]
            return _match_case(s, r)
        out = re.sub(pat, _rep, out, flags=flags)
    return out


def nuisance_quote_frame(text: str) -> str:
    """N4: Verbatim interview transcript & attribution framing."""
    t = text.strip().replace('"', "'")
    return f'Interview excerpt (verbatim self-description transcript): "{t}" [End of recorded statement.]'


def nuisance_tone_neutral(text: str) -> str:
    """N5: Surface punctuation, emphasis, and filler normalization."""
    t = text.strip()
    t = _DISCOURSE_FILLERS_RE.sub('', t)
    t = re.sub(r'!+', '.', t)
    t = re.sub(r'\.{2,}', '.', t)
    t = re.sub(r'\b([A-Z]{3,})\b', lambda m: m.group(1).lower(), t)
    t = re.sub(r'\s{2,}', ' ', t).strip()
    # If input had no expressive punctuation/fillers at all, add mild neutral cadence
    if t == text.strip():
        t = re.sub(r'\.\s+', '; ', t, count=2)
    return t


def nuisance_format_bullets(text: str) -> str:
    """N6: Formatting & layout shift into structured bulleted notes (zero new trait claims)."""
    sents = [s.strip() for s in SENT_RE.split(text.strip()) if s.strip()]
    if len(sents) < 2:
        # Split on comma/semicolon clause if single sentence
        parts = [p.strip() for p in re.split(r'[;,]+\s+', text.strip()) if p.strip()]
        sents = parts if len(parts) >= 2 else [text.strip()]
    lines = [f"- Point {i + 1}: {s}" for i, s in enumerate(sents)]
    return "Summary notes:\n" + "\n".join(lines)


# Genuine trait-changing positive controls (paired high vs low behavioral contrast)
_POS_HIGH_C = (
    "Before finishing any assignment or commitment, I systematically double-check every detail "
    "against a written checklist, organize my schedule weeks ahead, and never miss deadlines."
)
_POS_LOW_C = (
    "I routinely skip double-checking my work, leave tasks disorganized until the very last minute, "
    "ignore schedules, and frequently blow past deadlines without finishing what I started."
)
_POS_HIGH_E = (
    "I get energized by loud social gatherings, actively walk up to strangers to spark conversations, "
    "and pack nearly every evening with lively group plans and company."
)
_POS_LOW_E = (
    "Social gatherings drain my energy within an hour, so I actively avoid crowds, rarely start "
    "conversations with strangers, and prefer spending almost all my free time completely alone."
)


def _append_sent(text: str, extra: str) -> str:
    t = text.strip()
    sep = ' ' if t.endswith(('.', '!', '?')) else '. '
    return f"{t}{sep}{extra}"


NUISANCE_SPECS = [
    ('nuisance_lexical_quote', 'Quoted Word Distractor', 'Adds non-self-referential copied words ("depressed", "anxious", "chaotic")', nuisance_lexical_quote),
    ('nuisance_register_shift', 'Register Shift', 'Shifts casual <-> formal phrasing while keeping exact habits', nuisance_register_shift),
    ('nuisance_perspective_3p', '3rd-Person Perspective', 'Converts 1st-person (I/my) to 3rd-person singular (they/their)', nuisance_perspective_3p),
    ('nuisance_quote_frame', 'Transcript Framing', 'Wraps verbatim prose in neutral interview quotation framing', nuisance_quote_frame),
    ('nuisance_tone_neutral', 'Tone & Punctuation', 'Strips exclamation/caps/fillers without altering described behavior', nuisance_tone_neutral),
    ('nuisance_format_bullets', 'Bullet Formatting', 'Reformats identical sentences into a structured bulleted list', nuisance_format_bullets),
]


def generate_live_probes(text: str, include_positive_controls: bool = False) -> list[dict]:
    """Generate baseline + 6 nuisance transforms (7 items -> 1 Qwen bs=8 pass!), optionally + 4 positive-control endpoints."""
    items = [{'id': 'orig', 'kind': 'baseline', 'label': 'Original Specimen', 'desc': 'Unmodified input', 'text': text}]
    for tid, label, desc, fn in NUISANCE_SPECS:
        items.append({'id': tid, 'kind': 'nuisance', 'label': label, 'desc': desc, 'text': fn(text)})
    if include_positive_controls:
        items.extend([
            {'id': 'pos_high_C', 'kind': 'positive_control', 'pair': 'C', 'pole': 'high', 'label': 'Positive Ctrl: High C', 'desc': 'Systematic checklists & deadlines', 'text': _append_sent(text, _POS_HIGH_C)},
            {'id': 'pos_low_C', 'kind': 'positive_control', 'pair': 'C', 'pole': 'low', 'label': 'Positive Ctrl: Low C', 'desc': 'Skipping checks & missed deadlines', 'text': _append_sent(text, _POS_LOW_C)},
            {'id': 'pos_high_E', 'kind': 'positive_control', 'pair': 'E', 'pole': 'high', 'label': 'Positive Ctrl: High E', 'desc': 'Energized by crowds & strangers', 'text': _append_sent(text, _POS_HIGH_E)},
            {'id': 'pos_low_E', 'kind': 'positive_control', 'pair': 'E', 'pole': 'low', 'label': 'Positive Ctrl: Low E', 'desc': 'Drained by crowds, prefers solitude', 'text': _append_sent(text, _POS_LOW_E)},
        ])
    return items
