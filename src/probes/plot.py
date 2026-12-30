"""Minimal dependency-free SVG line charts (for figures without matplotlib)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Sequence

PALETTE = {"ccs": "#d62728", "ccs_varnorm": "#ff7f0e", "random": "#7f7f7f", "pca": "#8c564b",
           "lr": "#1f77b4", "lr_stmt": "#17becf", "verbal": "#2ca02c"}


def _nice_ticks(lo: float, hi: float, target: int = 6) -> list[float]:
    span = hi - lo or 1.0
    step = 10 ** (len(str(int(span))) - 1)
    for mult in (1, 2, 5, 10):
        if span / (step * mult) <= target:
            step *= mult
            break
    start = int(lo / step) * step
    ticks = []
    v = start
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            ticks.append(round(v, 10))
        v += step
    return ticks


def line_chart(path: Path, title: str, xlabel: str, ylabel: str, series: Sequence[dict],
               xlim: tuple[float, float] | None = None, ylim: tuple[float, float] | None = None,
               xticks: Sequence[float] | None = None, width: int = 760, height: int = 450,
               bands: Sequence[tuple[list[float], list[float], list[float], str, str]] = ()) -> None:
    """series: list of {label, x, y, color, dash?, marker?, band?}; bands: (x, lo, hi, color, opacity)
    drawn as shaded regions (e.g. a null band)."""
    ml, mr, mt, mb = 70, 180, 55, 55
    pw, ph = width - ml - mr, height - mt - mb
    all_x = [v for s in series for v in s["x"]]
    all_y = [v for s in series for v in s["y"]] + [v for b in bands for v in b[1] + b[2]]
    all_y += [v for s in series if s.get("lo") for v in s["lo"] + s["hi"]]
    x0, x1 = xlim or (min(all_x), max(all_x))
    y0, y1 = ylim or (min(all_y), max(all_y))
    pad = (y1 - y0) * 0.06
    if ylim is None:
        y0, y1 = y0 - pad, y1 + pad

    def px(x: float) -> float:
        return ml + (x - x0) / (x1 - x0 or 1) * pw

    def py(y: float) -> float:
        return mt + ph - (y - y0) / (y1 - y0 or 1) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'font-family="sans-serif" font-size="12">',
           f'<rect width="{width}" height="{height}" fill="white"/>',
           f'<text x="{width/2:.0f}" y="24" text-anchor="middle" font-size="14" font-weight="bold">{html.escape(title)}</text>']
    for t in _nice_ticks(y0, y1):
        y = py(t)
        out += [f'<line x1="{ml}" y1="{y:.1f}" x2="{ml+pw}" y2="{y:.1f}" stroke="#e5e5e5"/>',
                f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end">{t:g}</text>']
    for t in (xticks or _nice_ticks(x0, x1, 10)):
        if x0 <= t <= x1:
            x = px(t)
            out += [f'<line x1="{x:.1f}" y1="{mt}" x2="{x:.1f}" y2="{mt+ph}" stroke="#f2f2f2"/>',
                    f'<text x="{x:.1f}" y="{mt+ph+18}" text-anchor="middle">{t:g}</text>']
    out.append(f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="none" stroke="#333"/>')
    for bx, blo, bhi, color, op in bands:
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(bx, bhi))
        pts += " " + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(reversed(bx), reversed(blo)))
        out.append(f'<polygon points="{pts}" fill="{color}" opacity="{op}"/>')
    for s in series:
        dash = ' stroke-dasharray="5,4"' if s.get("dash") else ""
        color = s["color"]
        if s.get("lo"):
            pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(s["x"], s["hi"]))
            pts += " " + " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(reversed(s["x"]), reversed(s["lo"])))
            out.append(f'<polygon points="{pts}" fill="{color}" opacity="0.18" stroke="none"/>')
        pts = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(s["x"], s["y"]))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
        if s.get("markers", True):
            for x, y in zip(s["x"], s["y"]):
                out.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="2.6" fill="{color}"/>')
    for i, s in enumerate(series):
        y = mt + 16 * i
        dash = ' stroke-dasharray="5,4"' if s.get("dash") else ""
        out += [f'<line x1="{ml+pw+14}" y1="{y}" x2="{ml+pw+40}" y2="{y}" stroke="{s["color"]}" stroke-width="2"{dash}/>',
                f'<text x="{ml+pw+45}" y="{y+4}" font-size="11">{html.escape(s["label"])}</text>']
    out.append(f'<text x="{ml+pw/2:.0f}" y="{height-12}" text-anchor="middle">{html.escape(xlabel)}</text>')
    out.append(f'<text x="18" y="{mt+ph/2:.0f}" text-anchor="middle" transform="rotate(-90 18 {mt+ph/2:.0f})">{html.escape(ylabel)}</text>')
    out.append("</svg>\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out))
