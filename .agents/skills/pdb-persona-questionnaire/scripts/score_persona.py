"""Hygiene validator and optional live Vigilante Lab v2.2 scorer for generated personas.

Usage:
  python score_persona.py path/to/persona_clean.txt [--url http://127.0.0.1:8788] [--batch] [--no-score]
"""
from __future__ import annotations

import argparse, json, re, sys, urllib.error, urllib.request
from pathlib import Path

# Typology leak patterns (mirrors pdb_ingest scrubbing rules; stdlib-only so it works anywhere)
TYPOLOGY_PATTERNS = [
    r'\b[IE][NS][TF][JP](?:-[AT])?\b',
    r'\b[1-9]w[1-9]\b',
    r'\b(?:sp|so|sx)/(?:sp|so|sx)(?:/(?:sp|so|sx))?\b',
    r'\b(?:Ni|Ne|Si|Se|Ti|Te|Fi|Fe)\b',
    r'\b(?:MBTI|Enneagram|Socionics|Big\s*Five|IPIP|SLOAN|RLOAI|RLOEI|RCOEI|SCOAI|tritype|instinctual\s+variant|cognitive\s+functions?)\b',
    r'\b(?:INTJ|INTP|ENTJ|ENTP|INFJ|INFP|ENFJ|ENFP|ISTJ|ISFJ|ESTJ|ESFJ|ISTP|ISFP|ESTP|ESFP)\b',
    r'\b(?:LII|ILE|ESE|SEI|EIE|IEI|SLE|LSI|SEE|ILI|LIE|ESI|LSE|EII|IEE|SLI)\b',
]
AI_SLOP_PHRASES = [
    'authentic connections', 'meaningful connections', 'deeply resonant',
    'delve into', 'tapestry of', 'navigating the complexities',
]


CASE_SENSITIVE_PATTERNS = {
    r'\b[IE][NS][TF][JP](?:-[AT])?\b',
    r'\b(?:Ni|Ne|Si|Se|Ti|Te|Fi|Fe)\b',
    r'\b(?:LII|ILE|ESE|SEI|EIE|IEI|SLE|LSI|SEE|ILI|LIE|ESI|LSE|EII|IEE|SLI)\b',
}


def audit_hygiene(text: str) -> dict:
    leaks = []
    for pat in TYPOLOGY_PATTERNS:
        flags = 0 if pat in CASE_SENSITIVE_PATTERNS else re.I
        for m in re.finditer(pat, text, flags=flags):
            leaks.append(m.group(0))
    leaks = sorted(set(leaks))
    words = text.split()
    first_p = len(re.findall(r"\b(?:I|I'm|I've|I'll|I'd|me|my|mine|myself)\b", text, re.I))
    slop = [p for p in AI_SLOP_PHRASES if p in text.lower()]
    return {
        'word_count': len(words),
        'first_person_ratio': round(first_p / max(len(words), 1), 4),
        'typology_leaks': leaks,
        'ai_slop_hits': slop,
        'clean': (len(leaks) == 0 and len(words) >= 200),
    }


def post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode('utf-8'))


def main():
    ap = argparse.ArgumentParser(description='Validate and optionally score a clean PDB 21-question persona.')
    ap.add_argument('path', type=Path, help='Path to clean answers-only persona text file')
    ap.add_argument('--url', default='http://127.0.0.1:8788', help='Vigilante Lab base URL')
    ap.add_argument('--batch', action='store_true', help='Also run 6x Loop 1 counterfactual stability probe')
    ap.add_argument('--no-score', action='store_true', help='Run offline hygiene audit only')
    ap.add_argument('--json-out', type=Path, default=None, help='Optional path to write JSON output')
    args = ap.parse_args()

    text = args.path.read_text(encoding='utf-8').strip()
    hyg = audit_hygiene(text)
    print('=== HYGIENE AUDIT ===')
    print(f"Words: {hyg['word_count']} | 1st-person ratio: {hyg['first_person_ratio']*100:.1f}% | Clean: {hyg['clean']}")
    if hyg['typology_leaks']:
        print(f"FAIL — Typology leaks found: {hyg['typology_leaks']}")
    if hyg['ai_slop_hits']:
        print(f"WARN — Generic AI phrases detected: {hyg['ai_slop_hits']}")

    result = {'file': str(args.path), 'hygiene': hyg}
    if not args.no_score:
        try:
            assess = post_json(f"{args.url.rstrip('/')}/api/assess", {'text': text})
            ens = assess['models']['ensemble']
            result['assess'] = {
                'ensemble_label': assess.get('ensemble_label'),
                'latency_ms': assess.get('latency_ms'),
                'mbti_type': ens['mbti_type'],
                'mbti_top3': ens['mbti_top5'][:3],
                'dichotomies': {d['pair']: {'winner': d['winner'], 'p_left': d['p_left'], 'clarity': d['clarity']} for d in ens['dichotomies']},
                'ennea_wing': ens['ennea_wing'],
                'ennea_top3': [{'code': e['code'], 'prob': e['prob']} for e in ens['enneagram'][:3]],
                'big5_genpop_pct': {k: ens['big5'][k]['pct'] for k in 'OCEAN'},
                'big5_raw_pdb': {k: ens['big5'][k]['raw_pdb'] for k in 'OCEAN'},
                'naranjo_top3': ens.get('naranjo_subtypes', {}).get('top', [])[:3],
                'naranjo_off_map': ens.get('naranjo_subtypes', {}).get('off_map'),
            }
            print('\n=== VIGILANTE LAB v2.2 READOUT ===')
            print(f"Engine:   {assess.get('ensemble_label')}")
            print(f"MBTI:     {ens['mbti_type']} | top3={[(x['type'], round(x['prob']*100,1)) for x in ens['mbti_top5'][:3]]}")
            print(f"Dichs:    " + ' · '.join(f"{d['pair']}={d['winner']}({d['p_left']*100:.0f}%)" for d in ens['dichotomies']))
            print(f"Ennea:    {ens['ennea_top']} | top3={[(e['code'], round(e['prob']*100,1)) for e in ens['enneagram'][:3]]}")
            print(f"Big5 %:   " + ' · '.join(f"{k}:{ens['big5'][k]['pct']:.1f}%" for k in 'OCEAN'))
            if ens.get('naranjo_subtypes'):
                nar = ens['naranjo_subtypes']
                print(f"Naranjo:  {[(x['code'], round(x['prob']*100,1)) for x in nar['top'][:3]]} (off_map={nar['off_map']})")

            if args.batch:
                batch = post_json(f"{args.url.rstrip('/')}/api/assess_batch", {'text': text, 'auto_probes': True})
                sm = batch['summary']['ensemble']
                result['counterfactual'] = sm
                print('\n=== LOOP 1 COUNTERFACTUAL STABILITY (6×) ===')
                print(f"Stable: {sm['stable']} | worst_b5=±{sm['worst_abs_b5_pct']} pct | mbti_flips={sm['mbti_flips']}/6 | wing_flips={sm['wing_flips']}/6")
                if sm['flags']:
                    print(f"Flags:  {sm['flags']}")
        except urllib.error.URLError as e:
            print(f"\n[score_persona] Vigilante Lab not reachable at {args.url} ({e}); hygiene-only mode completed.")

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'\nWrote JSON -> {args.json_out}')

    if not hyg['clean']:
        sys.exit(1)


if __name__ == '__main__':
    main()
