#!/usr/bin/env bash
# Build the PDF data report from the CSVs in results/, using Typst from a nix shell.
#
#   bash scripts/build_pdf.sh                 # regenerates REPORT.md/TABLES.md from CSVs, then PDF
#   bash scripts/build_pdf.sh --pdf-only      # skip regenerating REPORT.md from CSVs
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/bin/python}"
if [ "${1:-}" != "--pdf-only" ]; then
  "$PY" -m probes.report --results results
fi
"$PY" scripts/report_to_typst.py results/REPORT.md results/REPORT.typ
nix shell nixpkgs#typst --command typst compile --root results results/REPORT.typ results/REPORT.pdf
echo "wrote results/REPORT.pdf"
