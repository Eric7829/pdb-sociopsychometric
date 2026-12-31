"""Static publication-grade SVG charts for README.md (zero plotting dependencies).

All numbers are verified from:
  - docs/results/2026-12-30-v2-engineering-log.md
  - docs/results/2026-12-30-big5-enneagram-v2.md
  - data/stage2/v2_cloud/comparison_v2.json
  - data/stage2/v2_cloud/spectral_head_validation.json
  - data/stage2/v2_cloud/counterfactual_bench_200.json
  - tools/fit_v23_calibration.py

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
GRID = '#e8e7e1'

QWEN_BLUE = '#082dff'      # Official Qwen electric blue
PDB_MINT = '#10b981'       # PDB / positive highlight emerald-mint
INDIGO = '#4f46e5'
TEAL = '#0d9488'
ORANGE = '#ea580c'
RED = '#dc2626'
SLATE = '#94a3b8'
SOFT_BLUE = '#dbeafe'
SOFT_MINT = '#d1fae5'

FONT = "font-family='-apple-system,BlinkMacSystemFont,Segoe UI,Inter,Helvetica,Arial,sans-serif'"
MONO = "font-family='ui-monospace,SFMono-Regular,Menlo,Consolas,monospace'"


def svg_wrap(w: int, h: int, body: str, title: str) -> str:
    return (
        f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' "
        f"{FONT} role='img' aria-label='{escape(title)}'>"
        "<defs>"
        "<linearGradient id='qwenGrad' x1='0' y1='0' x2='1' y2='0'>"
        f"<stop offset='0%' stop-color='{QWEN_BLUE}'/><stop offset='100%' stop-color='#6366f1'/>"
        "</linearGradient>"
        "<linearGradient id='mintGrad' x1='0' y1='0' x2='1' y2='0'>"
        "<stop offset='0%' stop-color='#059669'/><stop offset='100%' stop-color='#10b981'/>"
        "</linearGradient>"
        "<pattern id='hatch' width='7' height='7' patternUnits='userSpaceOnUse' patternTransform='rotate(45)'>"
        f"<rect width='7' height='7' fill='{BG}'/><line x1='0' y1='0' x2='0' y2='7' stroke='{ORANGE}' stroke-width='2.6'/>"
        "</pattern>"
        "</defs>"
        f"<rect x='0.75' y='0.75' width='{w-1.5}' height='{h-1.5}' rx='14' fill='{BG}' stroke='{BORDER}' stroke-width='1.5'/>"
        f"{body}</svg>"
    )


def txt(x, y, s, size=13, fill=INK, anchor='start', weight=400, mono=False):
    ff = f" {MONO}" if mono else ''
    return f"<text x='{x}' y='{y}' font-size='{size}' fill='{fill}' text-anchor='{anchor}' font-weight='{weight}'{ff}>{escape(str(s))}</text>"


def hbar_path(x, y, w, h, r=5):
    if w <= r:
        return f"<rect x='{x:.1f}' y='{y:.1f}' width='{max(w,1):.1f}' height='{h:.1f}' rx='2'/>"
    return f"M{x:.1f},{y:.1f} h{w-r:.1f} a{r},{r} 0 0 1 {r},{r} v{h-2*r:.1f} a{r},{r} 0 0 1 -{r},{r} h-{w-r:.1f} z"


def chart_essays_big5():
    """Zero-shot Essays-Big5 (N=2,467) accuracy + per-trait AUC breakdown."""
    w, h = 840, 448
    left, right = 295, 760
    top, bh, gap = 92, 26, 15
    vmin, vmax = 45.0, 62.0

    def sx(v):
        return left + (right - left) * (v - vmin) / (vmax - vmin)

    rows = [
        ('Majority baseline', 51.40, SLATE, 'class-frequency floor', False),
        ('PeeDeeBert-TF-IDF v0.3 (ours)', 56.30, '#64748b', 'zero-shot · frozen 149M encoder', False),
        ('Mairesse et al. (JAIR 2007)', 56.70, SLATE, 'supervised · trained on Essays', False),
        ('Majumder et al. (IEEE 2017)', 58.80, '#94a3b8', 'supervised · trained on Essays (best/trait)', False),
        ('v2.0 Qwen3-14B-Base Teacher (ours)', 58.98, INDIGO, 'zero-shot · PDB-only · 0.6285 AUC', False),
        ('v2.2.2 Qwen3.5-4B INT8 + Surgery (ours)', 59.34, 'url(#qwenGrad)', 'zero-shot · 5.15 GB VRAM · 0.6324 AUC', True),
        ('DeepSeek v4 Flash Agent (100-essay pilot)', 59.80, 'url(#mintGrad)', 'zero-shot · cloud API teacher pilot', False),
    ]

    b = [
        txt(28, 36, 'Zero-Shot Big Five on 2,467 Real Human Essays (essays-big5)', 18, INK, weight=700),
        txt(28, 58, 'Median-split accuracy vs. writers’ own self-report questionnaires · Never trained on a single essay', 12.5, INK2),
        f"<rect x='{w-230}' y='22' width='202' height='26' rx='13' fill='{SOFT_BLUE}'/>",
        txt(w-129, 39, '4B INT8 beats 14B & Majumder', 11, QWEN_BLUE, 'middle', 700),
    ]

    # Grid lines
    for t in [45, 50, 55, 58.8, 60]:
        x = sx(t)
        is_maj = (t == 58.8)
        col = ORANGE if is_maj else GRID
        dash = " stroke-dasharray='4,3'" if is_maj else ''
        b.append(f"<line x1='{x:.1f}' y1='{top-10}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-6}' stroke='{col}' stroke-width='{1.4 if is_maj else 1}'{dash}/>")
        if is_maj:
            b.append(txt(x, top - 15, '58.8% (Majumder SOTA)', 10.5, ORANGE, 'middle', 700, mono=True))
        else:
            b.append(txt(x, top + len(rows)*(bh+gap) + 10, f'{int(t)}%', 10.5, MUTED, 'middle', 400, mono=True))

    for i, (lab, v, fill, note, hi) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        if hi:
            b.append(f"<rect x='16' y='{y-5}' width='{w-32}' height='{bh+14}' rx='8' fill='#eef2ff' stroke='#c7d2fe' stroke-width='1'/>")
        b.append(txt(left - 12, y + 14, lab, 12.5, QWEN_BLUE if hi else INK, 'end', 700 if hi else 500))
        b.append(txt(left - 12, y + 27, note, 10, INK2 if hi else MUTED, 'end'))
        b.append(f"<path d='{hbar_path(left, y, bw, bh, 5)}' fill='{fill}'/>")
        b.append(txt(sx(v) + 8, y + 18, f'{v:.2f}%', 12.5, QWEN_BLUE if hi else INK, 'start', 700, mono=True))

    # Footer pill strip: per-trait zero-shot AUC of v2.2.2
    fy = h - 38
    b.append(f"<rect x='24' y='{fy-6}' width='{w-48}' height='30' rx='8' fill='{CARD}' stroke='{BORDER}'/>")
    b.append(txt(38, fy + 13, 'v2.2.2 Zero-Shot Essays ROC AUC (N=2,467):', 11.5, INK2, weight=600))
    traits = [('O', '0.672', QWEN_BLUE), ('A', '0.643', PDB_MINT), ('N', '0.618', '#e11d48'), ('E', '0.617', '#d97706'), ('C', '0.611', TEAL), ('Mean', '0.6324', INK)]
    tx = 325
    for k, val, col in traits:
        b.append(f"<rect x='{tx}' y='{fy-1}' width='76' height='20' rx='6' fill='{BG}' stroke='{BORDER}'/>")
        b.append(txt(tx + 38, fy + 13, f'{k} {val}', 11, col, 'middle', 700, mono=True))
        tx += 83

    (OUT / 'essays-big5.svg').write_text(svg_wrap(w, h, ''.join(b), 'Zero-shot Big Five accuracy on 2,467 Essays'), encoding='utf-8')


def chart_loop2_head_surgery():
    """Closed-form Rank-4 Head Surgery: Top-4 vs Orth-508 vs Full v2.1 vs v2.2 Surgery on Essays AUC."""
    w, h = 840, 410
    traits = ['Openness (O)', 'Conscientious. (C)', 'Extraversion (E)', 'Agreeableness (A)', 'Neuroticism (N)']
    # Exact verified numbers from docs/results/2026-12-30-v2-engineering-log.md & fit_v23_calibration.py
    top4 = [0.5214, 0.6128, 0.6118, 0.6379, 0.5830]
    orth = [0.6642, 0.4890, 0.5220, 0.5268, 0.5889]
    v21  = [0.6040, 0.6104, 0.6123, 0.6442, 0.6034]
    v22  = [0.6723, 0.6109, 0.6174, 0.6434, 0.6181]

    left, right, top, bottom = 64, 808, 108, 326
    ymin, ymax = 0.45, 0.70

    def sy(v):
        return bottom - (bottom - top) * (v - ymin) / (ymax - ymin)

    b = [
        txt(28, 36, 'Closed-Form Rank-4 Weight-Space Surgery: R⁵¹² = Top-4 ⊕ Orth-508', 18, INK, weight=700),
        txt(28, 58, 'Zero-shot Essays-Big5 ROC AUC (N = 2,467) · Folding W\' = W(I − λ U₄U₄ᵀ) directly into ipip_head (zero extra latency)', 12.5, INK2),
    ]

    # Legend
    legs = [('Top-4 ONLY (82.8% norm)', ORANGE), ('Orth-508 ONLY (17.2% norm)', TEAL), ('v2.1 Before Surgery', SLATE), ('v2.2.2 After Surgery (λ_O=0.75, λ_N=0.50)', QWEN_BLUE)]
    lx = 28
    for lbl, col in legs:
        b.append(f"<rect x='{lx}' y='74' width='12' height='12' rx='3' fill='{col}'/>")
        b.append(txt(lx + 17, 84, lbl, 11.5, INK2, weight=500))
        lx += len(lbl) * 6.4 + 34

    # Grid & 0.50 chance line
    for tv in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        y = sy(tv)
        is_ch = (tv == 0.50)
        b.append(f"<line x1='{left}' y1='{y:.1f}' x2='{right}' y2='{y:.1f}' stroke='{RED if is_ch else GRID}' stroke-dasharray='{'4,3' if is_ch else ''}'/>")
        b.append(txt(left - 8, y + 4, f'{tv:.2f}', 11, RED if is_ch else MUTED, 'end', 600 if is_ch else 400, mono=True))

    gw = (right - left) / 5
    bw = 24
    for i, tr in enumerate(traits):
        cx = left + i * gw + gw / 2
        vals = [(top4[i], ORANGE), (orth[i], TEAL), (v21[i], SLATE), (v22[i], QWEN_BLUE)]
        if i in (0, 4):
            b.append(f"<rect x='{left + i*gw + 6:.1f}' y='{top-4}' width='{gw-12:.1f}' height='{bottom-top+8}' rx='8' fill='#eef2ff' opacity='0.55'/>")
        start_x = cx - 2 * bw - 4.5
        for k, (val, col) in enumerate(vals):
            x = start_x + k * (bw + 3)
            y = sy(val)
            hh = bottom - y
            b.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw}' height='{hh:.1f}' rx='4' fill='{col}'/>")
            if k == 3 or (i == 0 and k in (0, 1)) or (i == 4 and k == 2):
                b.append(txt(x + bw / 2, y - 5, f'{val:.3f}', 9.5, col if k != 2 else INK2, 'middle', 700, mono=True))
        b.append(txt(cx, bottom + 20, tr, 12, INK, 'middle', 700 if i in (0, 4) else 500))

    # Callout annotations for Openness & Neuroticism
    b.append(f"<rect x='24' y='{h-52}' width='{w-48}' height='36' rx='8' fill='{CARD}' stroke='{BORDER}'/>")
    b.append(txt(38, h - 30, 'Key Discovery: Top-4 injected A/E cross-talk (0.607/0.594) into O while burying Orth-508 (0.664). Surgery: O +0.068 AUC, O→A cross-talk −61%.', 11, INK, weight=600))

    (OUT / 'loop2-head-surgery.svg').write_text(svg_wrap(w, h, ''.join(b), 'Closed-form Rank-4 Weight-Space Surgery'), encoding='utf-8')


def chart_counterfactual_snr():
    """Loop 1 200-Author Counterfactual Benchmark (2,200 evals): Nuisance Drift vs Positive-Control Shift & SNR."""
    w, h = 840, 390
    # Left panel: scatter (Nuisance Drift X vs Pos-Ctrl Shift Y). Right panel: SNR bars.
    models = [
        ('Qwen3.5-4B INT8', 4.34, 49.99, 11.52, 32.5, QWEN_BLUE),
        ('v2.1 Per-Task Ens', 4.04, 44.99, 11.12, 31.5, PDB_MINT),
        ('Old Ens (65/25/10)', 4.19, 45.17, 10.78, 33.5, INDIGO),
        ('GTE-Distilled (149M)', 6.99, 39.80, 5.69, 53.5, ORANGE),
        ('Clean TF-IDF v2', 5.31, 8.79, 1.65, 23.0, SLATE),
    ]

    b = [
        txt(28, 36, 'Loop 1 Counterfactual Benchmark: Invariance vs. Responsiveness', 18, INK, weight=700),
        txt(28, 58, '200 stratified PDB authors × 11 variants (2,200 evals): 6 behavior-preserving nuisances + paired high/low trait controls', 12.5, INK2),
    ]

    # Left scatter box
    sx0, sx1, sy0, sy1 = 72, 430, 96, 316
    b.append(f"<rect x='{sx0}' y='{sy0}' width='{sx1-sx0}' height='{sy1-sy0}' rx='8' fill='{CARD}' stroke='{BORDER}'/>")
    # Ideal quadrant highlight (top-left: low nuisance, high pos-ctrl)
    b.append(f"<rect x='{sx0+2}' y='{sy0+2}' width='168' height='98' rx='6' fill='{SOFT_MINT}' opacity='0.5'/>")
    b.append(txt(sx0 + 12, sy0 + 18, 'IDEAL: High Signal, Low Drift', 10.5, '#047857', weight=700))

    def px(v): return sx0 + (sx1 - sx0) * (v - 2.5) / (8.0 - 2.5)
    def py(v): return sy1 - (sy1 - sy0) * (v - 0.0) / (62.0 - 0.0)

    for xv in [3, 4, 5, 6, 7, 8]:
        x = px(xv)
        b.append(f"<line x1='{x:.1f}' y1='{sy0}' x2='{x:.1f}' y2='{sy1}' stroke='{GRID}'/>")
        b.append(txt(x, sy1 + 16, f'{xv}', 10.5, MUTED, 'middle', mono=True))
    for yv in [0, 15, 30, 45, 60]:
        y = py(yv)
        b.append(f"<line x1='{sx0}' y1='{y:.1f}' x2='{sx1}' y2='{y:.1f}' stroke='{GRID}'/>")
        b.append(txt(sx0 - 8, y + 4, f'+{yv}', 10.5, MUTED, 'end', mono=True))

    b.append(txt((sx0+sx1)/2, sy1 + 34, 'Median Nuisance Drift (pct, lower = more invariant)', 11, INK2, 'middle', 600))
    b.append(f"<text x='22' y='{(sy0+sy1)/2:.0f}' font-size='11' fill='{INK2}' text-anchor='middle' font-weight='600' transform='rotate(-90 22 {(sy0+sy1)/2:.0f})'>Positive-Control B5 Shift (pct, higher = better)</text>")

    offsets = {
        'Qwen3.5-4B INT8': (10, 4),
        'v2.1 Per-Task Ens': (-10, 18),
        'Old Ens (65/25/10)': (10, 2),
        'GTE-Distilled (149M)': (-10, 18),
        'Clean TF-IDF v2': (10, 4),
    }
    for nm, dr, pc, snr, fl, col in models:
        cx, cy = px(dr), py(pc)
        b.append(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='7' fill='{col}' stroke='#fff' stroke-width='2'/>")
        ox, oy = offsets[nm]
        anc = 'end' if ox < 0 else 'start'
        b.append(txt(cx + ox, cy + oy, nm, 11, col if col != SLATE else INK2, anc, 700))

    # Right panel: Signal-to-Nuisance Ratio bars
    rx0, rx1, ry0 = 468, 795, 112
    b.append(txt(rx0, 96, 'Signal-to-Nuisance Ratio (B5 SNR)', 13, INK, weight=700))
    bh, gap = 28, 16
    for i, (nm, dr, pc, snr, fl, col) in enumerate(models):
        y = ry0 + i * (bh + gap)
        bw = (rx1 - rx0 - 70) * (snr / 13.0)
        b.append(txt(rx0, y - 4, f'{nm} · MBTI flips {fl:.1f}%', 11, INK2, weight=600))
        b.append(f"<rect x='{rx0}' y='{y+2}' width='{rx1-rx0-70}' height='{bh-8}' rx='4' fill='{GRID}'/>")
        b.append(f"<path d='{hbar_path(rx0, y+2, bw, bh-8, 4)}' fill='{col}'/>")
        b.append(txt(rx0 + bw + 8, y + 17, f'{snr:.2f}×', 12.5, col if col != SLATE else INK2, 'start', 700, mono=True))

    b.append(f"<rect x='24' y='{h-36}' width='{w-48}' height='24' rx='6' fill='{CARD}' stroke='{BORDER}'/>")
    b.append(txt(38, h - 20, 'Result: GTE-Distilled (5.69× SNR, 53.5% flips) dropped to 0% weight; TF-IDF alone (1.65×) is nearly blind to behavioral edits.', 11, INK2, weight=600))

    (OUT / 'counterfactual-snr.svg').write_text(svg_wrap(w, h, ''.join(b), 'Loop 1 Counterfactual SNR Benchmark'), encoding='utf-8')


def chart_v2_progression():
    """3-Panel Engineering Progression: v0.3 -> v2.2.2 (Crop Big5 rho, Enneagram Top-1, Sensor Recall)."""
    w, h = 840, 310
    b = [
        txt(28, 34, 'Model Evolution: From Frozen Embeddings (v0.3) to Calibrated 4B INT8 (v2.2.2)', 18, INK, weight=700),
        txt(28, 55, 'Strictly held-out 5-fold cross-validation on PDB community profiles (all gains paired-bootstrap p < 0.0001)', 12.5, INK2),
    ]

    panels = [
        (
            '250w Crop Big Five ρ', 'Identical N=807 excerpts',
            [('v0.3 Frozen', 0.331, SLATE), ('Qwen3-1.7B', 0.468, INDIGO), ('v2 4B INT8', 0.557, QWEN_BLUE), ('Full Doc', 0.676, PDB_MINT)],
            0.78, lambda v: f'{v:.3f}'
        ),
        (
            'Enneagram Core Top-1', 'Nested 5-fold OOF (N=1,317)',
            [('Chance', 11.1, SLATE), ('v2.0 4B Raw', 32.0, INDIGO), ('14B Teacher', 33.2, '#64748b'), ('v2.2.2 4B', 33.3, QWEN_BLUE)],
            40.0, lambda v: f'{v:.1f}%'
        ),
        (
            'MBTI Sensor 8-Type Recall', 'v2.2.2 Prior Cal (N=1,454)',
            [('Raw 16-cls', 1.4, RED), ('v2.2.1 Pool', 8.7, ORANGE), ('v2.2.2 Cal', 15.7, QWEN_BLUE), ('4-Let Agr.', 59.6, PDB_MINT)],
            68.0, lambda v: f'{v:.1f}%'
        ),
    ]

    pw = 252
    for pi, (ptitle, psub, items, vmax, fmt) in enumerate(panels):
        px0 = 24 + pi * (pw + 18)
        py0, py1 = 76, 286
        b.append(f"<rect x='{px0}' y='{py0}' width='{pw}' height='{py1-py0}' rx='10' fill='{CARD}' stroke='{BORDER}'/>")
        b.append(txt(px0 + 14, py0 + 22, ptitle, 13, INK, weight=700))
        b.append(txt(px0 + 14, py0 + 37, psub, 10.5, MUTED))
        base_y = py1 - 34
        top_y = py0 + 58
        bw = 38
        step = (pw - 28) / len(items)
        for bi, (lbl, val, col) in enumerate(items):
            cx = px0 + 14 + bi * step + step / 2
            hh = max(4, (base_y - top_y) * (val / vmax))
            y = base_y - hh
            b.append(f"<rect x='{cx - bw/2:.1f}' y='{y:.1f}' width='{bw}' height='{hh:.1f}' rx='5' fill='{col}'/>")
            b.append(txt(cx, y - 5, fmt(val), 10.5, col if col != SLATE else INK2, 'middle', 700, mono=True))
            b.append(txt(cx, base_y + 15, lbl, 9.5, INK2, 'middle', 500))

    (OUT / 'v2-progression.svg').write_text(svg_wrap(w, h, ''.join(b), 'v0.3 to v2.2.2 Engineering Progression'), encoding='utf-8')


def chart_mbti_accuracy():
    """Exact 16-type MBTI match across local models, 14B teacher, recalibrated Form M agent, and leak probe."""
    w, h = 840, 415
    left, right = 295, 760
    top, bh, gap = 88, 26, 15
    vmax = 55.0

    def sx(v): return left + (right - left) * v / vmax

    rows = [
        ('Random guess (16 types)', 6.3, SLATE, 'uniform 1/16 baseline'),
        ('v0.3 PeeDeeBert-TF-IDF', 16.0, '#64748b', 'frozen 149M encoder + TF-IDF'),
        ('v2.2.2 Qwen3.5-4B INT8 (local)', 25.9, 'url(#qwenGrad)', '5-fold OOF · 54.9% Top-3 · 15.7% Sensor rec'),
        ('DeepSeek v4 Flash "PDB voter" agent', 29.8, INDIGO, 'scrubbed text · 785 profiles · 56.4% Top-3'),
        ('v2.0 Qwen3-14B-Base Teacher', 31.5, 'url(#mintGrad)', '5-fold OOF · 59.4% Top-3 · 69.4% letters'),
        ('Recalibrated Form M IRT Agent', 38.3, TEAL, 'LLM-fit IRT thresholds vs crowd (35.6% self)'),
        ('Same agent, self-typing left in', 48.0, 'url(#hatch)', 'the leak shortcut most "AI typed me" demos hide'),
    ]

    b = [
        txt(28, 36, 'Exact 16-Type MBTI Matching From Scrubbed Writing', 18, INK, weight=700),
        txt(28, 58, 'All 4 letters must match the crowd vote (1 wrong letter = miss) · Typology jargon stripped before scoring', 12.5, INK2),
    ]
    for t in [0, 10, 20, 30, 40, 50]:
        x = sx(t)
        b.append(f"<line x1='{x:.1f}' y1='{top-10}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-6}' stroke='{GRID}'/>")
        b.append(txt(x, top + len(rows)*(bh+gap) + 12, f'{t}%', 11, MUTED, 'middle', mono=True))

    for i, (lab, v, fill, note) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        stroke = f" stroke='{ORANGE}' stroke-width='1.5'" if fill == 'url(#hatch)' else ''
        b.append(txt(left - 12, y + 13, lab, 12.5, QWEN_BLUE if i == 2 else INK, 'end', 700 if i in (2, 4, 5) else 500))
        b.append(txt(left - 12, y + 25, note, 10, MUTED, 'end'))
        b.append(f"<path d='{hbar_path(left, y, bw, bh, 5)}' fill='{fill}'{stroke}/>")
        b.append(txt(sx(v) + 8, y + 17, f'{v:.1f}%', 12.5, QWEN_BLUE if i == 2 else INK, 'start', 700, mono=True))

    (OUT / 'mbti-accuracy.svg').write_text(svg_wrap(w, h, ''.join(b), 'Exact 16-type MBTI accuracy across models'), encoding='utf-8')


def chart_enneagram_comparison():
    """Big Five -> Enneagram v3.1 vs Commercial RHETI/WEPSS + Naranjo 27-Subtype Proof."""
    w, h = 840, 412
    left, right = 315, 760
    top, bh, gap = 88, 26, 15
    vmax = 52.0

    def sx(v): return left + (right - left) * v / vmax

    rows = [
        ('Random chance (9 cores)', 11.1, SLATE, 'uniform 1/9 baseline'),
        ('Riso-Hudson RHETI (144-pair test)', 27.0, '#94a3b8', 'commercial Enneagram test (independent eval)'),
        ('Wagner WEPSS (Likert test)', 33.0, '#94a3b8', 'commercial Enneagram test (independent eval)'),
        ('v3.1 Big5→Ennea (Zero-Talk Leak Control)', 33.7, TEAL, 'N=279 profiles with ZERO Enneagram mentions'),
        ('RHETI ↔ WEPSS Cross-Test Agreement', 42.0, ORANGE, 'Dameyer (2001): two commercial tests agreeing'),
        ('v3.1 Big5→Ennea Ensemble (N=1,278)', 43.8, 'url(#qwenGrad)', '30 IPIP facets only · 74.4% Top-3 · 40.3% macro'),
        ('v3.1 Subtype-Eligible Core (N=881)', 45.4, 'url(#mintGrad)', '77.2% Top-3 · Naranjo 27-subtypes 51.1% Top-3'),
    ]

    b = [
        txt(28, 36, 'Predicting Enneagram Strictly From Big Five (Zero Enneagram Questions)', 18, INK, weight=700),
        txt(28, 58, 'Creator-grouped 5-fold CV × 5 repeats · Beats commercial RHETI (27%), WEPSS (33%), and their agreement (42%)', 12.5, INK2),
    ]
    for t in [0, 10, 20, 30, 40, 50]:
        x = sx(t)
        b.append(f"<line x1='{x:.1f}' y1='{top-10}' x2='{x:.1f}' y2='{top+len(rows)*(bh+gap)-6}' stroke='{GRID}'/>")
        b.append(txt(x, top + len(rows)*(bh+gap) + 12, f'{t}%', 11, MUTED, 'middle', mono=True))

    for i, (lab, v, fill, note) in enumerate(rows):
        y = top + i * (bh + gap)
        bw = sx(v) - left
        b.append(txt(left - 12, y + 13, lab, 12.2, QWEN_BLUE if i == 5 else INK, 'end', 700 if i in (5, 6) else 500))
        b.append(txt(left - 12, y + 25, note, 10, MUTED, 'end'))
        b.append(f"<path d='{hbar_path(left, y, bw, bh, 5)}' fill='{fill}'/>")
        b.append(txt(sx(v) + 8, y + 17, f'{v:.1f}%', 12.5, QWEN_BLUE if i == 5 else INK, 'start', 700, mono=True))

    (OUT / 'enneagram-vs-rheti.svg').write_text(svg_wrap(w, h, ''.join(b), 'Big Five to Enneagram v3.1 vs RHETI and WEPSS'), encoding='utf-8')


def chart_heatmap():
    cores = [
        ('1', 'Perfectionist', [70, 60, 33, 34, 64]),
        ('2', 'Helper', [89, 31, 58, 51, 73]),
        ('3', 'Achiever', [77, 43, 61, 23, 68]),
        ('4', 'Individualist', [90, 20, 28, 45, 88]),
        ('5', 'Investigator', [80, 39, 22, 28, 73]),
        ('6', 'Loyalist', [75, 31, 23, 42, 82]),
        ('7', 'Enthusiast', [91, 15, 61, 36, 74]),
        ('8', 'Challenger', [71, 34, 68, 11, 55]),
        ('9', 'Peacemaker', [78, 29, 30, 61, 74]),
    ]
    dom = ['Openness', 'Conscientious.', 'Extraversion', 'Agreeable.', 'Neuroticism']
    left, top, cw, ch = 195, 92, 118, 34
    w, h = left + 5 * cw + 30, top + 9 * ch + 56
    lo, hi = (238, 242, 255), (15, 45, 168)

    def col(v):
        t = v / 100
        return '#%02x%02x%02x' % tuple(round(a + (b - a) * t) for a, b in zip(lo, hi))

    b = [
        txt(24, 34, 'Each Enneagram Type Has a Distinct Big Five Fingerprint', 18, INK, weight=700),
        txt(24, 56, 'Mean Big Five percentile by crowd-voted Enneagram core · Naranjo Core × Instinct interaction ANOVA F(16,854) = 4.26', 12.5, INK2),
    ]
    for j, d in enumerate(dom):
        b.append(txt(left + j * cw + cw / 2, top - 12, d, 12, INK2, 'middle', 600))
    for i, (c, nm, vals) in enumerate(cores):
        y = top + i * ch
        b.append(txt(left - 12, y + ch / 2 + 5, f'{c} · {nm}', 13, INK, 'end', 600))
        for j, v in enumerate(vals):
            x = left + j * cw
            b.append(f"<rect x='{x+2}' y='{y+2}' width='{cw-4}' height='{ch-4}' rx='5' fill='{col(v)}'/>")
            b.append(txt(x + cw / 2, y + ch / 2 + 5, v, 13, '#ffffff' if v >= 55 else INK, 'middle', 700 if v >= 85 or v <= 15 else 500, mono=True))
    b.append(txt(24, h - 16, 'Darker = higher percentile. Bold = extreme (≥85 or ≤15). Full 27-subtype breakdown in docs/results/2026-12-30-big5-enneagram-v2.md.', 11, MUTED))
    (OUT / 'enneagram-big5.svg').write_text(svg_wrap(w, h, ''.join(b), 'Enneagram Big Five heatmap'), encoding='utf-8')


def chart_flips():
    cats = ['E/I flip', 'S/N flip', 'T/F flip', 'J/P flip']
    crowd = [30, 26, 23, 20]
    model = [29, 16, 21, 34]
    w, h = 840, 385
    left, top, bottom = 70, 96, 322
    gw, bw, vmax = (w - left - 40) / 4, 42, 40

    b = [
        txt(28, 34, 'PDB Voters Think in Cognitive Functions. Text Models Think in Letters.', 18, INK, weight=700),
        txt(28, 56, 'Share of near-miss types differing by one letter (crowd runner-up vs. text-model errors)', 12.5, INK2),
        f"<rect x='{w-330}' y='66' width='12' height='12' rx='3' fill='{QWEN_BLUE}'/>", txt(w-312, 77, "Crowd's runner-up vote", 12, INK, weight=600),
        f"<rect x='{w-155}' y='66' width='12' height='12' rx='3' fill='{ORANGE}'/>", txt(w-137, 77, 'Model errors', 12, INK, weight=600),
    ]
    for t in range(0, vmax + 1, 10):
        y = bottom - (bottom - top) * t / vmax
        b.append(f"<line x1='{left}' y1='{y:.1f}' x2='{w-30}' y2='{y:.1f}' stroke='{GRID}'/>")
        b.append(txt(left - 8, y + 4, f'{t}%', 11, MUTED, 'end', mono=True))
    for i, c in enumerate(cats):
        cx = left + i * gw + gw / 2
        for k, (v, colr) in enumerate(((crowd[i], QWEN_BLUE), (model[i], ORANGE))):
            x = cx - bw - 2 + k * (bw + 4)
            hh = (bottom - top) * v / vmax
            y = bottom - hh
            b.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bw}' height='{hh:.1f}' rx='5' fill='{colr}'/>")
            b.append(txt(x + bw / 2, y - 6, f'{v}%', 12, colr, 'middle', 700, mono=True))
        b.append(txt(cx, bottom + 22, c, 13, INK, 'middle', 600))
    b.append(txt(28, h - 14, 'In Jungian function theory, E/I flips keep both functions (INTP↔ENTP) while J/P flips invert every single function (INTP↔INTJ).', 11, MUTED))
    (OUT / 'function-flips.svg').write_text(svg_wrap(w, h, ''.join(b), 'Crowd vs model near-miss structure'), encoding='utf-8')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    chart_essays_big5()
    chart_v2_progression()
    chart_loop2_head_surgery()
    chart_counterfactual_snr()
    chart_mbti_accuracy()
    chart_enneagram_comparison()
    chart_heatmap()
    chart_flips()
    print('Generated 8 SVG charts in', OUT)


if __name__ == '__main__':
    main()
