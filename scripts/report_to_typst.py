"""Convert the generated markdown report (results/REPORT.md) to Typst markup for PDF.

    python scripts/report_to_typst.py results/REPORT.md results/REPORT.typ
    nix shell nixpkgs#typst --command typst compile --root results results/REPORT.typ results/REPORT.pdf

Handles the markdown constructs `probes.report` emits: headings, paragraphs, `- ` bullet lists,
`1. ` numbered lists, pipe tables (with escaped `\\|` inside cells), nested bold/italic/code spans
and `![alt](path)` images. Tables with 9+ columns are set on landscape pages; headers repeat across
page breaks.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

TYPST_ESCAPE = {
    "\\": "\\\\", "#": "\\#", "$": "\\$", "@": "\\@", "<": "\\<", ">": "\\>",
    "*": "\\*", "_": "\\_", "[": "\\[", "]": "\\]", "~": "\\~",
}


def escape_text(text: str) -> str:
    return "".join(TYPST_ESCAPE.get(ch, ch) for ch in text)


def inline(text: str) -> str:
    """Recursive inline parser: code spans, bold, italic, links; everything else escaped."""
    out: list[str] = []
    i, n = 0, len(text)
    while i < n:
        if text[i] == "`":
            j = text.find("`", i + 1)
            if j != -1:
                out.append("`" + text[i + 1:j] + "`")  # Typst raw span: contents are literal
                i = j + 1
                continue
        if text.startswith("**", i):
            j = text.find("**", i + 2)
            if j != -1:
                out.append(f"#strong[{inline(text[i + 2:j])}]")
                i = j + 2
                continue
        if text[i] == "*":
            j = text.find("*", i + 1)
            if j != -1:
                out.append(f"#emph[{inline(text[i + 1:j])}]")
                i = j + 1
                continue
        if text[i] == "[":
            m = re.match(r"\[([^\]]*)\]\(([^)]+)\)", text[i:])
            if m:
                out.append(f'#link("{m.group(2)}")[{inline(m.group(1))}]')
                i += m.end()
                continue
        out.append(escape_text(text[i]))
        i += 1
    return "".join(out)


def split_row(line: str) -> list[str]:
    raw = line.strip().strip("|").replace("\\|", "\x01")
    return [c.strip().replace("\x01", "|") for c in raw.split("|")]


def col_weights(header: list[str], rows: list[list[str]]) -> list[int]:
    """Column width weights from typical content length, capped so numeric columns share space."""
    weights = []
    for j in range(len(header)):
        vals = [len(re.sub(r"[*`]", "", r[j])) if j < len(r) else 0 for r in rows[:25]] + [len(header[j])]
        weights.append(max(4, min(max(vals), 34)))
    if len(weights) > 1:
        weights[0] = min(weights[0], max(6, weights[0]))
    return weights


def render_table(tlines: list[str]) -> str:
    header = split_row(tlines[0])
    rows = [split_row(l) for l in tlines[2:]]
    n = len(header)
    rows = [(r + [""] * n)[:n] for r in rows]
    cols = ", ".join(f"{w}fr" for w in col_weights(header, rows))
    fontsize = 8.0 if n <= 6 else (7.0 if n <= 8 else 6.2)
    inset = "3.5pt" if n <= 6 else "2.2pt"
    hdr = "table.header(" + ", ".join(f"[{inline(c)}]" for c in header) + ")"
    body = ["  " + ", ".join(f"[{inline(c)}]" for c in r) + ",\n" for r in rows]
    table = (f"table(\n  columns: ({cols}), stroke: 0.4pt + rgb(\"dddddd\"), inset: {inset}, "
             f"align: (left,) * {n},\n  table.hline(stroke: 0.8pt),\n  {hdr},\n"
             + "".join(body) + "  table.hline(stroke: 0.8pt),\n)")
    return (f"#block({{\n  set text(size: {fontsize}pt)\n  set par(leading: 0.35em)\n  {table}\n}})\n")


def convert(md: str) -> str:
    out: list[str] = []
    lines = md.splitlines()
    i = 0
    skip_section = False
    while i < len(lines):
        line = lines[i]
        if line.startswith("# "):
            i += 1
            continue  # document title is in the preamble
        if line.startswith("## "):
            skip_section = line[3:].strip() == "Contents"
        if skip_section:
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-\|]+\|$", lines[i + 1]):
            tlines = [line, lines[i + 1]]
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                tlines.append(lines[i])
                i += 1
            table_block = render_table(tlines)
            if len(split_row(tlines[0])) >= 9:
                out.append("#page(flipped: true, margin: 11mm)[\n" + table_block + "]\n")
            else:
                out.append(table_block)
            continue
        if line.startswith("### "):
            out.append("=== " + inline(line[4:]))
        elif line.startswith("## "):
            out.append("== " + inline(line[3:]))
        elif re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and lines[i].strip():
                m = re.match(r"^\d+\.\s+(.*)$", lines[i])
                if m:
                    items.append("+ " + inline(m.group(1)))
                elif items:
                    items[-1] += " " + inline(lines[i].strip())
                i += 1
            out.append("\n".join(items))
            continue
        elif line.startswith("- "):
            items = []
            while i < len(lines) and (lines[i].startswith("- ") or
                                      (lines[i].strip() and not re.match(r"^(#|\||!|\d+\.\s)", lines[i]))):
                if lines[i].startswith("- "):
                    items.append("- " + inline(lines[i][2:]))
                else:
                    items[-1] += " " + inline(lines[i].strip())
                i += 1
            out.append("\n".join(items))
            continue
        elif line.strip() == "":
            out.append("")
        elif line.startswith("!["):
            m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line.strip())
            if m:
                out.append(f'#figure(image("{m.group(2)}", width: 92%), caption: [{inline(m.group(1))}])\n')
        else:
            para = [line]
            while (i + 1 < len(lines) and lines[i + 1].strip()
                   and not lines[i + 1].startswith(("#", "|", "- ", "![", "`"))
                   and not re.match(r"^\d+\.\s+", lines[i + 1])):
                i += 1
                para.append(lines[i])
            out.append(inline(" ".join(p.strip() for p in para)))
        i += 1

    preamble = """// Generated by scripts/report_to_typst.py from REPORT.md
#set document(title: "Extended evaluation of CCS on GPT-2 — data report", author: "probes")
#set page(paper: "a4", margin: (top: 18mm, bottom: 18mm, left: 16mm, right: 16mm),
          footer: context { set text(size: 8pt); align(center, counter(page).display("1 / 1", both: true)) })
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.6em)
#set heading(numbering: none)
#show figure: set block(breakable: false)
#show raw: set text(size: 9pt)

#align(center)[
  #text(size: 19pt, weight: "bold")[Extended evaluation of CCS on GPT-2]
  #v(4pt)
  #text(size: 12pt)[Data report: measurements and their definitions]
]
#v(6pt)
#outline(title: [Contents], indent: 1.2em)
#pagebreak()
"""
    return preamble + "\n".join(out) + "\n"


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    typ = convert(src.read_text())
    assert "\x00" not in typ
    dst.write_text(typ)
    print(f"wrote {dst} ({len(typ)} chars)")
