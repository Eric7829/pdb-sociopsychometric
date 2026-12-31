"""Minimal, high-impact SVG charts for README.md (production models focus).

All metrics verified from:
  - docs/results/2026-12-30-v2-engineering-log.md
  - docs/results/2026-12-30-big5-enneagram-v2.md
  - data/stage2/v2_cloud/comparison_v2.json
  - data/stage2/v2_cloud/spectral_head_validation.json
  - data/stage2/v2_cloud/counterfactual_bench_200.json

Run:
  .venv/Scripts/python tools/readme_charts.py
"""
from __future__ import annotations

from html import escape
from pathlib import Path

OUT = Path('docs/img')
BG = '#fcfcfb'
CARD = '#ffffff'
BORDER = '#e4e3dc'
INK = '#0f172a'
INK2 = '#475569'
MUTED = '#7c8492'
GRID = '#ebeae4'

QWEN_BLUE = '#082dff'
MINT = '#10b981'
INDIGO = '#6366f1'
ORANGE = '#ea580c'
RED = '#dc2626'
SLATE = '#cbd5e1'
SLATE_DARK = '#94a3b8'

FONT = "font-family='-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica,Arial,sans-serif'"
MONO = "font-family='ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'"


def svg_wrap(w: int, h: int, body: str, title: str) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' "
        f"{FONT} role='img' aria-label='{escape(title)}'>"
        "<defs>"
        "<linearGradient id='qwenGrad' x1='0' y1='0' x2='1' y2='0'>"
        f"<stop offset='0%' stop-color='{QWEN_BLUE}'/><stop offset='100%' stop-color='#4f46e5'/>"
        "</linearGradient>"
        "<linearGradient id='mintGrad' x1='0' y1='0' x2='1' y2='0'>"
        "<stop offset='0%' stop-color='#059669'/><stop offset='100%' stop-color='#10b981'/>"
        "</linearGradient>"
        "<pattern id='hatch' width='8' height='8' patternUnits='userSpaceOnUse' patternTransform='rotate(45)'>"
        f"<rect width='8' height='8' fill='{BG}'/><line x1='0' y1='0' x2='0' y2='8' stroke='{ORANGE}' stroke-width='3'/>"
        "</pattern>"
        "</defs>"
        f"<rect x='0.75' y='0.75' width='{w-1.5}' height='{h-1.5}' rx='14' fill='{BG}' stroke='{BORDER}' stroke-width='1.5'/>"
        f"{body}</svg>"
    )


def txt(x, y, s, size=13, fill=INK, anchor='start', weight=400, mono=False):
    ff = f" {MONO}" if mono else ''
    return f"<text x='{x}' y='{y}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}'{ff}>{escape(str(s))}</text>"


def rbar(x, y, w, h, r=6):
    if w <= r:
        return f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(w,1):.1f}' height='{h:.1f}' rx='2'/>"
    return f"M{x:.1f},{y:.1f} h{w-r:.1f} a{r},{r} 0 0 1 {r},{r} v{h-2*r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w-r:.1f} z"


def chart_essays_big5():
    """Clean 4-bar production chart: Zero-shot Essays-Big5 (N=2,467)."""
    w, h = 800, 312
    left, right = 235, 700
    top, bh, gap = 82, 34, 16
    vmin, vmax = 45.0, 61.5

    def sx(v): return left + (right - left) * (v - vmin) / (vmax - vmin)

    rows = [
        ('Baseline (Majority)', 51.40, SLATE, False),
        ('Majumder (Trained)', 58.80, SLATE_DARK, False),
        ('Qwen3-14B Teacher', 58.98, INDIGO, False),
        ('Qwen3.5-4B INT8 (Prod)', 59.34, 'url(#qwenGrad)', True),
    ]

    b = [
        txt(28, 38, 'Zero-Shot Big Five Accuracy (2,467 Essays)', 19, INK, weight=700),
        txt(28, 59, 'Prod 4B INT8 · 0.632 AUC · 5.15 GB VRAM', 12.5, MUTED, mono=True),
    ]

    for t in [45, 50, 55, 60]:
        x = sx(t)
        b.append(f"<line x1='{x:.1f}' y1='{top-8}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-10}' stroke='{GRID}'/>")
        b.append(txt(x, top + len(rows)*(bh+gap) + 8, f'{t}%', 11, MUTED, 'middle', mono=True))

    # Majumder reference line
    xm = sx(58.8)
    b.append(f"<line x1='{xm:.1f}' y1='{top-12}' x2='{xm:.1f}' y2='{top+len(rows)*(bh+gap)-10}' stroke='{ORANGE}' stroke-width='1.5' stroke-dasharray='4,3'/>")

    for i, (lab, v, fill, hi) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        if hi:
            b.append(f"<rect x='16' y='{y-6}' width='{w-32}' height='{bh+12}' rx='10' fill='#eef2ff' stroke='#c7d2fe'/>")
        b.append(txt(left - 14, y + 22, lab, 13.5, QWEN_BLUE if hi else INK, 'end', 700 if hi else 500))
        b.append(f"<path d='{rbar(left, y, bw, bh, 6)}' fill='{fill}'/>")
        b.append(txt(sx(v) + 10, y + 22, f'{v:.2f}%', 14, QWEN_BLUE if hi else INK, 'start', 700, mono=True))

    (OUT / 'essays-big5.svg').write_text(svg_wrap(w, h, ''.join(b), 'Zero-shot Big Five accuracy on 2,467 Essays'), encoding='utf-8')


def chart_loop2_head_surgery():
    """Clean 2-bar-per-trait chart: Production 4B Before vs After Rank-4 Surgery."""
    w, h = 800, 320
    traits = ['Openness', 'Conscientious.', 'Extraversion', 'Agreeableness', 'Neuroticism']
    before = [0.604, 0.610, 0.612, 0.644, 0.603]
    after  = [0.672, 0.611, 0.617, 0.643, 0.618]

    left, right, top, bottom = 64, 768, 92, 266
    ymin, ymax = 0.55, 0.70

    def sy(v): return bottom - (bottom - top) * (v - ymin) / (ymax - ymin)

    b = [
        txt(28, 38, 'Rank-4 Weight Surgery: Zero-Shot Essays AUC', 19, INK, weight=700),
        f"<rect x='28' y='54' width='12' height='12' rx='3' fill='{SLATE_DARK}'/>",
        txt(46, 64, 'Before Surgery', 12, INK2, weight=600),
        f"<rect x='165' y='54' width='12' height='12' rx='3' fill='{QWEN_BLUE}'/>",
        txt(183, 64, 'After Surgery (Prod · 0 ms cost)', 12, QWEN_BLUE, weight=700),
    ]

    for tv in [0.55, 0.60, 0.65, 0.70]:
        y = sy(tv)
        b.append(f"<line x1='{left}' y1='{y:.1f}' x2='{right}' y2='{y:.1f}' stroke='{GRID}'/>")
        b.append(txt(left - 10, y + 4, f'{tv:.2f}', 11, MUTED, 'end', mono=True))

    gw = (right - left) / 5
    bw = 38
    for i, tr in enumerate(traits):
        cx = left + i * gw + gw / 2
        if i in (0, 4):
            b.append(f"<rect x='{left + i*gw + 10:.1f}' y='{top-4}' width='{gw-20:.1f}' height='{bottom-top+8}' rx='10' fill='#eef2ff' opacity='0.65'/>")
        for k, (val, col) in enumerate([(before[i], SLATE_DARK), (after[i], QWEN_BLUE)]):
            x = cx - bw - 3 + k * (bw + 6)
            y = sy(val)
            b.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw}' height='{bottom-y:.1f}' rx='6' fill='{col}'/>")
            b.append(txt(x + bw / 2, y - 6, f'{val:.3f}', 11, col if k == 1 else INK2, 'middle', 700 if k == 1 else 500, mono=True))
        if i == 0:
            b.append(txt(cx, top + 14, '+0.068', 11.5, MINT, 'middle', 700, mono=True))
        elif i == 4:
            b.append(txt(cx, top + 14, '+0.015', 11.5, MINT, 'middle', 700, mono=True))
        b.append(txt(cx, bottom + 24, tr, 12.5, INK, 'middle', 700 if i in (0, 4) else 500))

    (OUT / 'loop2-head-surgery.svg').write_text(svg_wrap(w, h, ''.join(b), 'Rank-4 Weight Surgery Essays AUC'), encoding='utf-8')


def chart_counterfactual_snr():
    """Clean 2-panel production benchmark: Signal-to-Nuisance Ratio & MBTI Flip Rate."""
    w, h = 800, 285
    b = [
        txt(28, 38, 'Counterfactual Stress Test (200 Authors · 2,200 Evals)', 19, INK, weight=700),
    ]

    # Left: SNR (Higher = better)
    lx0, lx1, ly0 = 28, 380, 96
    b.append(txt(lx0, 72, 'Signal-to-Nuisance Ratio (higher is better)', 12.5, INK2, weight=600))
    snr_rows = [
        ('Qwen3.5-4B INT8', 11.52, 'url(#qwenGrad)', True),
        ('Prod Ensemble', 11.12, 'url(#mintGrad)', True),
        ('GTE-149M (Dropped)', 5.69, ORANGE, False),
        ('TF-IDF Alone', 1.65, SLATE_DARK, False),
    ]
    bh, gap = 28, 16
    for i, (lab, v, col, hi) in enumerate(snr_rows):
        y = ly0 + i * (bh + gap)
        bw = (lx1 - lx0 - 175) * (v / 13.0)
        b.append(txt(lx0 + 132, y + 19, lab, 12, QWEN_BLUE if i == 0 else INK, 'end', 700 if hi else 500))
        b.append(f"<path d='{rbar(lx0 + 142, y, bw, bh, 5)}' fill='{col}'/>")
        b.append(txt(lx0 + 142 + bw + 8, y + 19, f'{v:.1f}×', 12.5, QWEN_BLUE if i == 0 else INK, 'start', 700, mono=True))

    # Divider
    b.append(f"<line x1='408' y1='64' x2='408' y2='{h-24}' stroke='{BORDER}'/>")

    # Right: MBTI Nuisance Flip Rate (Lower = better)
    rx0, rx1 = 434, 770
    b.append(txt(rx0, 72, 'MBTI Flip Rate on Rewrites (lower is better)', 12.5, INK2, weight=600))
    flip_rows = [
        ('Prod v2.2 (Surgery)', 23.8, 'url(#mintGrad)', True),
        ('Prod v2.1 (Pre)', 31.5, INDIGO, False),
        ('GTE-149M (Dropped)', 53.5, RED, False),
    ]
    for i, (lab, v, col, hi) in enumerate(flip_rows):
        y = ly0 + i * (bh + gap + 6)
        bw = (rx1 - rx0 - 185) * (v / 60.0)
        b.append(txt(rx0 + 136, y + 19, lab, 12, '#047857' if hi else INK, 'end', 700 if hi else 500))
        b.append(f"<path d='{rbar(rx0 + 146, y, bw, bh, 5)}' fill='{col}'/>")
        b.append(txt(rx0 + 146 + bw + 8, y + 19, f'{v:.1f}%', 12.5, '#047857' if hi else INK, 'start', 700, mono=True))

    (OUT / 'counterfactual-snr.svg').write_text(svg_wrap(w, h, ''.join(b), 'Counterfactual Signal-to-Nuisance Benchmark'), encoding='utf-8')


def chart_enneagram_comparison():
    """Clean 4-bar chart: Big Five -> Enneagram vs Paid Tests."""
    w, h = 800, 312
    left, right = 235, 700
    top, bh, gap = 84, 34, 16
    vmax = 50.0

    def sx(v): return left + (right - left) * v / vmax

    rows = [
        ('Random Chance', 11.1, SLATE, False),
        ('RHETI (Paid Test)', 27.0, SLATE_DARK, False),
        ('WEPSS (Paid Test)', 33.0, SLATE_DARK, False),
        ('Prod · Big5 → Ennea', 43.8, 'url(#qwenGrad)', True),
    ]

    b = [
        txt(28, 38, 'Enneagram Top-1 Accuracy From Big Five Alone', 19, INK, weight=700),
        txt(28, 59, 'Prod Top-3: 74.4% · Naranjo 27-Subtypes Top-3: 51.1%', 12.5, MUTED, mono=True),
    ]
    for t in [0, 10, 20, 30, 40, 50]:
        x = sx(t)
        b.append(f"<line x1='{x:.1f}' y1='{top-8}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-10}' stroke='{GRID}'/>")
        b.append(txt(x, top + len(rows)*(bh+gap) + 8, f'{t}%', 11, MUTED, 'middle', mono=True))

    # RHETI <-> WEPSS agreement line (42%)
    xa = sx(42.0)
    b.append(f"<line x1='{xa:.1f}' y1='{top-12}' x2='{xa:.1f}' y2='{top+len(rows)*(bh+gap)-10}' stroke='{ORANGE}' stroke-width='1.5' stroke-dasharray='4,3'/>")
    b.append(txt(xa, top - 16, '42% Test Agreement', 10.5, ORANGE, 'middle', 700, mono=True))

    for i, (lab, v, fill, hi) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        if hi:
            b.append(f"<rect x='16' y='{y-6}' width='{w-32}' height='{bh+12}' rx='10' fill='#eef2ff' stroke='#c7d2fe'/>")
        b.append(txt(left - 14, y + 22, lab, 13.5, QWEN_BLUE if hi else INK, 'end', 700 if hi else 500))
        b.append(f"<path d='{rbar(left, y, bw, bh, 6)}' fill='{fill}'/>")
        b.append(txt(sx(v) + 10, y + 22, f'{v:.1f}%', 14, QWEN_BLUE if hi else INK, 'start', 700, mono=True))

    (OUT / 'enneagram-vs-rheti.svg').write_text(svg_wrap(w, h, ''.join(b), 'Big Five to Enneagram vs RHETI and WEPSS'), encoding='utf-8')


def chart_mbti_accuracy():
    """Clean 4-bar chart: Exact 16-Type MBTI & Self-Label Leak Warning."""
    w, h = 800, 312
    left, right = 235, 700
    top, bh, gap = 84, 34, 16
    vmax = 55.0

    def sx(v): return left + (right - left) * v / vmax

    rows = [
        ('Random Guess (1/16)', 6.3, SLATE, False),
        ('Qwen3.5-4B INT8 (Prod)', 25.9, 'url(#qwenGrad)', True),
        ('Qwen3-14B Teacher', 31.5, INDIGO, False),
        ('Unscrubbed Leak (Fake)', 48.0, 'url(#hatch)', False),
    ]

    b = [
        txt(28, 38, 'Exact 16-Type MBTI Match (All 4 Letters)', 19, INK, weight=700),
        txt(28, 59, 'Prod Top-3: 54.9% · Sensor Recall: 15.7% (2× after prior cal)', 12.5, MUTED, mono=True),
    ]
    for t in [0, 10, 20, 30, 40, 50]:
        x = sx(t)
        b.append(f"<line x1='{x:.1f}' y1='{top-8}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-10}' stroke='{GRID}'/>")
        b.append(txt(x, top + len(rows)*(bh+gap) + 8, f'{t}%', 11, MUTED, 'middle', mono=True))

    for i, (lab, v, fill, hi) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        stroke = f" stroke='{ORANGE}' stroke-width='1.5'" if fill == 'url(#hatch)' else ''
        if hi:
            b.append(f"<rect x='16' y='{y-6}' width='{w-32}' height='{bh+12}' rx='10' fill='#eef2ff' stroke='#c7d2fe'/>")
        b.append(txt(left - 14, y + 22, lab, 13.5, QWEN_BLUE if hi else (ORANGE if stroke else INK), 'end', 700 if hi else 500))
        b.append(f"<path d='{rbar(left, y, bw, bh, 6)}' fill='{fill}'{stroke}/>")
        b.append(txt(sx(v) + 10, y + 22, f'{v:.1f}%', 14, QWEN_BLUE if hi else (ORANGE if stroke else INK), 'start', 700, mono=True))

    (OUT / 'mbti-accuracy.svg').write_text(svg_wrap(w, h, ''.join(b), 'Exact 16-type MBTI match'), encoding='utf-8')


def chart_heatmap():
    cores = [
        ('1 · Reformer', [70, 60, 33, 34, 64]),
        ('2 · Helper', [89, 31, 58, 51, 73]),
        ('3 · Achiever', [77, 43, 61, 23, 68]),
        ('4 · Individualist', [90, 20, 28, 45, 88]),
        ('5 · Investigator', [80, 39, 22, 28, 73]),
        ('6 · Loyalist', [75, 31, 23, 42, 82]),
        ('7 · Enthusiast', [91, 15, 61, 36, 74]),
        ('8 · Challenger', [71, 34, 68, 11, 55]),
        ('9 · Peacemaker', [78, 29, 30, 61, 74]),
    ]
    dom = ['Openness', 'Conscient.', 'Extraversion', 'Agreeable.', 'Neuroticism']
    left, top, cw, ch = 175, 82, 118, 32
    w, h = left + 5 * cw + 35, top + 9 * ch + 36
    lo, hi = (238, 242, 255), (15, 45, 168)

    def col(v):
        t = v / 100
        return '#%02x%02x%02x' % tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))

    b = [
        txt(28, 38, 'Enneagram Big Five Fingerprints (Mean Percentile)', 19, INK, weight=700),
    ]
    for j, d in enumerate(dom):
        b.append(txt(left + j * cw + cw / 2, top - 12, d, 12, INK2, 'middle', 600))
    for i, (nm, vals) in enumerate(cores):
        y = top + i * ch
        b.append(txt(left - 12, y + ch / 2 + 5, nm, 12.5, INK, 'end', 600))
        for j, v in enumerate(vals):
            x = left + j * cw
            b.append(f"<rect x='{x+2}' y='{y+2}' width='{cw-4}' height='{ch-4}' rx='5' fill='{col(v)}'/>")
            b.append(txt(x + cw / 2, y + ch / 2 + 5, v, 13, '#ffffff' if v >= 55 else INK, 'middle', 700 if v >= 85 or v <= 15 else 500, mono=True))
    (OUT / 'enneagram-big5.svg').write_text(svg_wrap(w, h, ''.join(b), 'Enneagram Big Five heatmap'), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chart_essays_big5()
    chart_loop2_head_surgery()
    chart_counterfactual_snr()
    chart_enneagram_comparison()
    chart_mbti_accuracy()
    chart_heatmap()
    print('Generated 6 minimal production SVG charts in', OUT)


if __name__ == '__main__':
    main()
