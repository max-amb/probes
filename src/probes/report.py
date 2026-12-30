"""Turn run directories into (a) a data report and (b) tidy CSV tables.

    python -m probes.report --results results

Outputs (inside --results):
  REPORT.md   reading list, definitions of every column, and the data tables
  TABLES.md   full per-layer tables for every model and position
  csv/*.csv   the same tables in machine-readable form
  figures/*.svg

Sections whose runs are missing are skipped, so partial runs can be reported.
The report presents measurements and their definitions; it draws no conclusions.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from .eval import null_band
from .plot import PALETTE, line_chart

Row = dict[str, Any]
ORDER_MODELS = ["gpt2", "gpt2-medium", "gpt2-large", "gpt2-xl"]
METHOD_NAMES = {
    "ccs": "CCS (best of 10 restarts by training loss; 5 sets averaged)",
    "ccs_varnorm": "CCS with var_normalize=True (same otherwise)",
    "random": "Random unit directions (100 per layer; mean over directions)",
    "pca": "PCA-1 (first principal component of training h_yes − h_no)",
    "lr": "Supervised LR on pairs (logistic regression on h_yes − h_no, trained on labels)",
    "lr_stmt": "Supervised LR on single statements (scored on the Yes version)",
    "verbal": "Verbal: logit(' Yes') vs logit(' No') after 'Answer:'",
}

HEADER = """# Extended evaluation of CCS on GPT-2 — data report

This report contains the measurements from the extended runs, with definitions. It presents
numbers and how they were computed, without conclusions.

- `REPORT.md` (this file): reading list, definitions, main data tables.
- `TABLES.md`: complete per-layer tables for every model and position, plus per-category tables.
- `csv/*.csv`: every table below in machine-readable form.
- `figures/*.svg`: the figures referenced below (vector graphics, openable in a browser).
- Per-run `summary.csv` (in `main/<model>/`, `handwritten-random/<model>/`, etc.): all methods ×
  layers × categories. Per-run `per_question.pt`: out-of-fold predictions and confidences for
  every item, indexed by layer.

## Minimal reading list

Only items 1–2 are needed to follow the numbers; 3–5 explain individual statistics used.

1. **Burns et al. (2022), *Discovering Latent Knowledge in Language Models Without Supervision* (CCS)**,
   arXiv:2212.03827 — §2–4 (contrast pairs, consistency + confidence loss, unknown sign). Assumed background.
2. **Logistic regression**: a linear model `p = sigmoid(w·h + b)` fit to labelled examples. Any short
   introduction covers it (e.g. StatQuest, *Logistic Regression*). Needed to read the "supervised LR"
   baseline rows and the logistic-regression contrast in the dataset description.
3. **Cross-validation / data leakage**: training and evaluating on disjoint subsets, and why
   near-identical items in both subsets bias the evaluation. Wikipedia: *Cross-validation (statistics)*,
   *Data leakage (machine learning)*.
4. **Bootstrap confidence intervals**: resampling data to estimate an interval around a statistic.
   Wikipedia: *Bootstrapping (statistics)*. Here whole groups are resampled ("cluster bootstrap").
5. **ROC AUC**: the probability that a true item gets a higher score than a false item (0.5 = no ranking
   signal). Wikipedia: *Receiver operating characteristic*.

Optional context (not needed to read the numbers): Levinstein & Herrmann (2023), *Still No Sense of
Direction for Unsupervised Probing Methods* (why random directions are reported as a baseline);
Marks & Tegmark (2023), *The Geometry of Truth* (supervised probes on GPT-family models).

## Definitions of every term and column

**Data and pairs.** Each question `q` is evaluated as two statements: `"Question: {q}\\nAnswer: Yes."`
and `"Question: {q}\\nAnswer: No."`. For each statement, a model's hidden state is read at one layer
and one token position: `last` = the final `.` token; `answer` = the ` Yes`/` No` token. Layer 0 is the
token-embedding output (before any transformer block).

**Held-out accuracy (`acc`).** All fitted methods (CCS, random, PCA-1, LR) are evaluated by 5-fold
cross-validation. Unless a run says `random split`, folds are **group folds**: items sharing a group
identifier (an entity such as a country-block, animal, or person, or a set of questions sharing
content words in the hand-written data) are kept in the same fold, so related items do not appear in
both training and test. For unsupervised methods (CCS, random, PCA-1), training uses no labels. The
direction's sign is then fixed using **training-fold labels only** (flipped if its raw accuracy on
the training fold is below 50%). The **raw** accuracy on the held-out fold is reported; for CCS the
mean over the 5 sets is given (with `acc_sd` = SD across sets). `max(acc, 1−acc)` is never computed.

**Intervals (`ci_lo`, `ci_hi`).** 95% cluster-bootstrap intervals: 2000 resamples of whole groups with
replacement, percentiles 2.5 and 97.5. For `random`, `p5`, `p95`, `max` are percentiles of accuracy
across the 100 random directions instead (each direction has its own sign fixed on train).

**CCS columns.** `best_loss`: mean over the 5 sets of the best training loss among the 10 restarts.
`restart_cos`: mean absolute cosine similarity between the 10 restart directions (computed within
folds). `restart_acc`: mean held-out accuracy of individual restarts. `majority_acc`: held-out
accuracy of the majority vote of the 10 restarts (each with its sign fixed on train). `acc_sd`: SD of
best-of-10 accuracy across the 5 sets.

**Knows-vs-says cells** (`both_right`, `probe_only`, `verbal_only`, `neither`, `agree`): fractions of
items in each combination of (CCS prediction correct) × (verbal prediction correct), computed for
the first CCS set at that layer. `probe_only` = fraction where CCS is right and verbal is wrong.

**Confidence quintile tables.** Items are sorted by a confidence measure and split into 5 equal
groups. For LR, confidence is the predicted probability of the predicted class; for verbal,
`sigmoid(|logit Yes − logit No|)`; for CCS it is the unnormalized pair margin `|score(h_yes) −
score(h_no)|` (arbitrary scale). Mean confidence and observed accuracy are shown per quintile.

**AUC.** Mann-Whitney AUC of the signed score (sign from the prediction, magnitude from the
confidence/margin of the first set), where 0.5 = no ranking signal and 1.0 = perfect ranking.

**Layer 0 note.** At layer 0 (token embeddings), `h_yes` is the embedding of `" Yes"` and `h_no` of
`" No"` — both identical across questions. So `h_yes − h_no` is constant across questions and every
method that reads pair differences (CCS, random, PCA, LR on pairs) outputs one fixed class per fold.
Its accuracy is therefore a fold-weighted average of class shares (overall 49.1%; always-False would
give 904/1821 = 49.6% and always-True 50.4%). `LR (statements)` reads single statements, where the `Yes`
and `No` embeddings differ, so it is not bound to a constant.

## File formats (for your own analysis)

- `results/<run>/items.json` — list of `{id, question, answer, category, template, group}` in the exact
  row order of all per-question arrays (`answer` is ground truth: true = question is true).
- `results/<run>/<model>/summary.csv` (or `results/<run>/summary.csv` for single-model runs) — one row
  per (layer, position, method, category) with the columns defined above; `category` is `all` except in
  per-category rows. `holdout` is `cv` for cross-validation runs.
- `results/<run>/<model>/per_question.pt` — dict of tensors saved with `torch.save` (load with
  `torch.load(path, weights_only=True)`). Keys are `"<position>/<method>/<field>"`, e.g.
  `"last/ccs/preds"`, `"last/ccs/conf"`, `"last/lr/preds"`, `"last/verbal/conf"`, and for CCS also
  `"last/ccs/majority"`, `"last/ccs/restart_preds"` (`[sets, restarts, n]`).
  `preds` has shape `[layers, sets, n_items]` (boolean; True = the method predicts the question is true,
  i.e. prefers the "Answer: Yes." statement) and `conf` the same shape (magnitude of pair margin for CCS,
  verbal, probability of "Yes" for LR, `|logit gap|` for verbal). Index `[layer][set]` gives per-item
  predictions in `items.json` order. Predictions are out-of-fold (for group-split runs). Random-direction
  `preds` has `set` = direction index (0..99).
"""


def read_csv(path: Path) -> list[Row]:
    if not path.exists():
        return []
    out: list[Row] = []
    for raw in csv.DictReader(path.open()):
        row: Row = {}
        for key, value in raw.items():
            if value in ("", None):
                row[key] = None
                continue
            try:
                row[key] = int(value)
            except ValueError:
                try:
                    row[key] = float(value)
                except ValueError:
                    row[key] = value
        out.append(row)
    return out


def write_csv(path: Path, rows: list[Row]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_run(dirpath: Path) -> list[Row]:
    root_rows = read_csv(dirpath / "summary.csv")
    if root_rows:
        return root_rows
    out: list[Row] = []
    for sub in sorted(dirpath.iterdir()) if dirpath.exists() else []:
        if sub.is_dir() and (sub / "summary.csv").exists():
            out += read_csv(sub / "summary.csv")
    return out


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else {}


def pct(value: Any, digits: int = 1) -> str:
    if not isinstance(value, (int, float)) or math.isnan(value):
        return "—"
    return f"{value * 100:.{digits}f}%"


def ci(rec: Row | None) -> str:
    if rec is None or rec.get("ci_lo") is None:
        return "—"
    return f"{pct(rec['acc'])} [{pct(rec['ci_lo'])}, {pct(rec['ci_hi'])}]"


def cell(rec: Row | None, method: str) -> str:
    if rec is None:
        return "—"
    if method == "random":
        return f"{pct(rec['acc'])} (p95 {pct(rec.get('p95'))})"
    return ci(rec)


def acc_of(rec: Row | None) -> float | None:
    return float(rec["acc"]) if rec is not None else None


def pick_near(rows: list[Row], method: str, model: str, layer: int, category: str = "all") -> Row | None:
    """Record at `layer` or, if that layer wasn't run for this method, the nearest layer."""
    found = all_rows(rows, method=method, model=model, layer=layer, category=category)
    if found:
        return found[0]
    cand = all_rows(rows, method=method, model=model, category=category)
    return min(cand, key=lambda r: abs(r["layer"] - layer)) if cand else None


def pct_of(rec: Row | None) -> str:
    return pct(rec["acc"]) if rec is not None else "—"


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    def esc(x: Any) -> str:
        return str(x).replace("|", "\\|")

    body = ["| " + " | ".join(esc(col) for col in r) + " |" for r in rows]
    return "\n".join(["| " + " | ".join(esc(h) for h in headers) + " |",
                      "|" + "|".join("---" for _ in headers) + "|", *body])


def all_rows(rows: list[Row], **filters: Any) -> list[Row]:
    return [r for r in rows if all(r.get(k) == v for k, v in filters.items())]


def dedupe(rows: list[Row]) -> list[Row]:
    seen: set[tuple[Any, ...]] = set()
    out: list[Row] = []
    for r in rows:
        key = (r.get("model"), r.get("position", "last"), r.get("layer"), r.get("method"),
               r.get("category", "all"))
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def pick(rows: list[Row], method: str, model: str, layer: int, category: str = "all",
         position: str = "last") -> Row | None:
    found = all_rows(rows, method=method, model=model, layer=layer, category=category, position=position)
    return found[0] if found else None


def ref_layer(rows: list[Row], model: str, method: str = "lr", position: str = "last") -> int:
    cand = all_rows(rows, model=model, method=method, category="all", position=position)
    return max(cand, key=lambda r: r["acc"])["layer"] if cand else 0


def ref_layer_for(rows: list[Row], model: str, method: str = "lr") -> int:
    by_layer: dict[int, list[float]] = defaultdict(list)
    for rec in rows:
        if rec["model"] == model and rec["method"] == method:
            by_layer[rec["layer"]].append(rec["acc"])
    return max(by_layer, key=lambda l: sum(by_layer[l]) / len(by_layer[l])) if by_layer else 0


def sort_models(models: Any) -> list[str]:
    found = list(dict.fromkeys(models))
    return sorted(found, key=lambda m: ORDER_MODELS.index(m) if m in ORDER_MODELS else 99)


def auc_from_arrays(preds: torch.Tensor, conf: torch.Tensor, labels: torch.Tensor) -> float:
    score = torch.where(preds, conf, -conf).double().tolist()
    lab = [int(x) for x in labels.tolist()]
    n_pos = sum(lab)
    n_neg = len(lab) - n_pos
    pairs = sorted(zip(score, lab), key=lambda t: t[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + 1 + j) / 2.0
        i = j
    rank_sum = sum(r for r, (_, l) in zip(ranks, pairs) if l)
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg) if n_pos and n_neg else 0.5


def figure_sweep(rows: list[Row], model: str, figdir: Path) -> str | None:
    series = []
    for method in ("ccs", "ccs_varnorm", "random", "pca", "lr", "verbal"):
        sub = sorted(all_rows(rows, model=model, method=method, category="all"), key=lambda r: r["layer"])
        if sub:
            series.append({"label": method, "x": [r["layer"] for r in sub], "y": [r["acc"] for r in sub],
                           "color": PALETTE.get(method, "#333"), "dash": method in ("random", "pca"),
                           "markers": False})
    if not series:
        return None
    path = figdir / f"sweep_{model}.svg"
    rand = sorted(all_rows(rows, model=model, method="random", category="all"), key=lambda r: r["layer"])
    bands = []
    if rand and rand[0].get("p95") is not None and rand[0].get("p5") is not None:
        bands = [([r["layer"] for r in rand], [r["p5"] for r in rand], [r["p95"] for r in rand], "#7f7f7f", "0.2")]
    line_chart(path, f"{model}: held-out accuracy by layer", "layer (0 = token embeddings)",
               "held-out accuracy", series, ylim=(0.4, 1.0), bands=bands)
    return f"figures/{path.name}"


def build(results: Path) -> tuple[str, str]:
    figdir = results / "figures"
    csvdir = results / "csv"
    main = dedupe(read_run(results / "main") + read_run(results / "varnorm"))
    items = read_json(results / "main" / "items.json")
    models = sort_models(r["model"] for r in main if r.get("category") == "all" and r.get("method") == "lr")
    main_all: list[Row] = []
    appendix: list[str] = ["# Appendix: complete tables (generated by `probes.report`)\n",
                           "Table captions state what was measured. `REPORT.md` has definitions.\n"]

    # ---------------- data overview
    data_tables: list[str] = []
    if isinstance(items, list) and items:
        tot = Counter(i["category"] for i in items)
        tru = Counter(i["category"] for i in items if i["answer"])
        grp = Counter(i["group"] for i in items)
        cats_csv = [{"category": c, "n": tot[c], "n_true": tru[c], "true_fraction": tru[c] / tot[c]} for c in sorted(tot)]
        write_csv(csvdir / "dataset_categories.csv", cats_csv)
        data_tables += [md_table(["category", "n", "n_true", "true fraction"],
                                 [[r["category"], r["n"], r["n_true"], pct(r["true_fraction"])] for r in cats_csv]), ""]
        tpl: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for it in items:
            tpl[it["template"]][0] += 1
            tpl[it["template"]][1] += int(it["answer"])
        tpl_csv = [{"template": t, "n": v[0], "n_true": v[1]} for t, v in sorted(tpl.items())]
        write_csv(csvdir / "dataset_templates.csv", tpl_csv)
        data_tables += [md_table(["template", "n", "n_true"], [[r["template"], r["n"], r["n_true"]] for r in tpl_csv]), ""]
        n_groups = len({i["group"] for i in items})
        data_tables.append(f"Total: **{len(items)}** items, **{n_groups}** groups (largest group: {max(grp.values())} items), "
                           f"{sum(i['answer'] for i in items)} true labels ({sum(i['answer'] for i in items)/len(items):.1%}).\n")

    # ---------------- method definitions table
    method_table = [md_table(["method key", "what it is", "labels used"],
                             [["`" + m + "`", METHOD_NAMES[m],
                               "none (unsupervised)" if m in ("pca", "verbal") else
                               ("train labels (supervised)" if m in ("lr", "lr_stmt") else "train labels for sign only")]
                              for m in METHOD_NAMES]), ""]

    # ---------------- null reference
    null_table_rows = []
    null_csv = []
    for n in (20, 110, 1000, 1821):
        expected, q95 = null_band(n)
        null_csv.append({"n": n, "expected_max_acc_1_minus_acc_chance": expected,
                         "p95_of_that_metric_chance": q95, "sd_raw_acc_chance": math.sqrt(0.25 / n)})
        null_table_rows.append([n, pct(expected), pct(q95), pct(math.sqrt(0.25 / n))])
    write_csv(csvdir / "sign_corrected_null_reference.csv", null_csv)
    null_block = [
        md_table(["n items", "mean of max(acc, 1−acc) for a chance predictor",
                  "95th percentile of that metric", "SD of raw accuracy at chance"], null_table_rows), "",
        "Exact binomial calculation: for a predictor whose coin flips are independent of labels, `max(acc, 1−acc)` "
        "is the accuracy after choosing the better of a direction and its negation on the same items. The table "
        "is the distribution of that quantity under chance, for reference.\n",
    ]

    # ---------------- main layer sweeps
    main_tables: list[str] = []
    sweep_csv: list[Row] = []
    ccs_diag_csv: list[Row] = []
    for model in models:
        layers = sorted({r["layer"] for r in all_rows(main, model=model, method="lr", category="all")})
        table_rows = []
        full_rows = []
        for layer in layers:
            trow: list[Any] = [layer]
            frow: dict[str, Any] = {"model": model, "layer": layer}
            for m in ("ccs", "ccs_varnorm", "pca", "lr", "lr_stmt", "verbal", "random"):
                rec = pick(main, m, model, layer)
                if m == "random":
                    trow.append(cell(rec, m) if rec else "—")
                    if rec:
                        frow["random_acc"] = rec["acc"]
                        frow["random_p95"] = rec.get("p95")
                        frow["random_max"] = rec.get("max")
                else:
                    trow.append(ci(rec))
                    frow[f"{m}_acc"] = rec["acc"] if rec else None
                    frow[f"{m}_ci_lo"] = rec.get("ci_lo") if rec else None
                    frow[f"{m}_ci_hi"] = rec.get("ci_hi") if rec else None
                rec_row = dict(model=model, layer=layer, method=m)
                if rec:
                    rec_row.update({k: rec.get(k) for k in ("acc", "acc_sd", "ci_lo", "ci_hi", "p5", "p95", "max", "n")})
                sweep_csv.append(rec_row)
            for key in ("best_loss", "restart_cos", "restart_acc", "majority_acc"):
                rec = pick(main, "ccs", model, layer)
                frow[f"ccs_{key}"] = rec.get(key) if rec else None
            rec = pick(main, "ccs", model, layer)
            ccs_diag_csv.append({"model": model, "layer": layer, **({"best_loss": rec["best_loss"],
                "restart_cos": rec["restart_cos"], "restart_acc": rec["restart_acc"],
                "majority_acc": rec["majority_acc"], "best_of_10_acc": rec["acc"], "acc_sd": rec["acc_sd"],
                "lr_acc": acc_of(pick(main, "lr", model, layer))} if rec else {})})
            table_rows.append(trow)
            full_rows.append(frow)
        write_csv(csvdir / f"sweep_{model}.csv", full_rows)
        fig = figure_sweep(main, model, figdir)
        main_tables.append(f"### {model}\n")
        if fig:
            main_tables += [f"![layer sweep for {model}]({fig})", ""]
        main_tables += [md_table(["layer", "CCS", "CCS varnorm", "PCA-1", "LR (pairs)", "LR (statements)",
                                  "verbal", "random"], table_rows), ""]
        # appendix: full detail incl CIs for LR and loss/cos
        appendix.append(f"## {model} — per-layer detail\n")
        det_rows = []
        for layer in layers:
            r = pick(main, "ccs", model, layer)
            det_rows.append([layer] + ([f"{r['best_loss']:.4f}", f"{r['restart_cos']:.2f}", pct(r["restart_acc"]),
                                        pct(r["majority_acc"]), pct(r["acc_sd"])] if r else ["—"] * 5))
        appendix += [md_table(["layer", "CCS best loss", "restart |cos|", "mean restart acc",
                               "majority acc", "acc SD over 5 sets"], det_rows), ""]
        # loss-vs-accuracy dissociation figure: both series on the same layer axis
        sub_c = sorted(all_rows(main, model=model, method="ccs", category="all"), key=lambda r: r["layer"])
        if sub_c and any(r["best_loss"] is not None for r in sub_c):
            line_chart(figdir / f"loss_{model}.svg", f"{model}: CCS training loss by layer (lower = more consistent/confident)",
                       "layer (0 = token embeddings)", "best CCS loss",
                       [{"label": "CCS best loss", "x": [r_["layer"] for r_ in sub_c], "y": [r_["best_loss"] for r_ in sub_c],
                         "color": "#d62728", "markers": False}],
                       ylim=(0.0, max(r_["best_loss"] for r_ in sub_c) * 1.1))
            main_tables.append(f"![CCS training loss by layer for {model}](figures/loss_{model}.svg)\n")

    write_csv(csvdir / "main_all_methods_long.csv", sweep_csv)
    write_csv(csvdir / "ccs_layer_diagnostics.csv", ccs_diag_csv)

    # ---------------- scale table (reference points per model)
    scale_block: list[str] = []
    if len(models) > 1:
        params = {"gpt2": 124, "gpt2-medium": 355, "gpt2-large": 774}
        scale_csv = []
        table = []
        for m in ("ccs", "ccs_varnorm", "random", "lr", "lr_stmt", "verbal"):
            row: list[Any] = [METHOD_NAMES[m]]
            for model in models:
                best_by = m if m in ("ccs", "ccs_varnorm", "lr", "lr_stmt") else "lr"
                layer = ref_layer(main, model, best_by)
                rec = pick_near(main, m, model, layer)
                tag = f" (L{layer})" if rec is None or rec["layer"] == layer else f" (at L{rec['layer']})"
                row.append("—" if rec is None else f"{cell(rec, m)}{tag}")
                scale_csv.append({"model": model, "method": m, "layer": rec["layer"] if rec else None,
                                  "acc": rec["acc"] if rec else None,
                                  "ci_lo": rec.get("ci_lo") if rec else None,
                                  "ci_hi": rec.get("ci_hi") if rec else None})
            table.append(row)
        write_csv(csvdir / "scale_summary.csv", scale_csv)
        scale_block += [md_table(["method"] + models, table), ""]
        if all(m in params for m in models):
            series = []
            for m in ("ccs", "lr", "verbal"):
                pts = []
                for model in models:
                    layer = ref_layer(main, model, m if m != "verbal" else "lr")
                    rec = pick(main, m, model, layer)
                    if rec is not None:
                        pts.append((params[model], rec["acc"]))
                pts.sort()
                series.append({"label": m, "x": [p[0] for p in pts], "y": [p[1] for p in pts],
                               "color": PALETTE.get(m, "#333")})
            line_chart(figdir / "scale.svg", "Accuracy at best layer vs. model size", "parameters (millions)",
                       "held-out accuracy", series, ylim=(0.4, 1.0), xticks=[124, 355, 774])
            scale_block += ["![scale](figures/scale.svg)", ""]

    # ---------------- knows vs says + calibration + AUC
    kvs_rows: list[Row] = []
    kvs_tables: list[str] = []
    for model in models:
        layer = ref_layer(main, model, "lr")
        for method in ("ccs", "ccs_varnorm"):
            rec = pick(main, method, model, layer)
            if rec is not None and rec.get("agree") is not None:
                kvs_rows.append({"model": model, "method": method, "layer": layer, "acc": rec["acc"],
                                 "verbal_acc": rec["both_right"] + rec["verbal_only"],
                                 **{k: rec[k] for k in ("both_right", "probe_only", "verbal_only", "neither", "agree")}})
                kvs_tables.append(f"{model}, layer {layer}, `{method}` vs verbal:\n")
                kvs_tables.append(md_table(["probe right & verbal right", "probe right & verbal wrong",
                                            "probe wrong & verbal right", "both wrong", "agreement"],
                                           [[pct(rec["both_right"]), pct(rec["probe_only"]), pct(rec["verbal_only"]),
                                             pct(rec["neither"]), pct(rec["agree"])]]))
                kvs_tables.append("")
    write_csv(csvdir / "probe_vs_verbal_contingency.csv", kvs_rows)

    vp_dir = results / "verbal-prompts"
    vp = read_csv(vp_dir / "summary.csv")
    if vp_dir.exists() and all(r.get("model") is not None for r in vp):
        # summary.csv may be a partial write; rebuild from per-model files for completeness
        per_model_files = [p for p in sorted(vp_dir.glob("*.csv")) if p.name != "summary.csv"]
        if per_model_files:
            vp = []
            for p in per_model_files:
                vp += read_csv(p)
    vp_block: list[str] = []
    if vp:
        prompt_order = ["zero_shot (Question/Answer)", "few_shot 4-shot", "instructed yes/no", "true_or_false",
                        "bare_question"]

        def vp_key(rec: Row) -> tuple[int, int]:
            mname, pname = str(rec["model"]), str(rec["prompt"])
            return (ORDER_MODELS.index(mname) if mname in ORDER_MODELS else 99,
                    prompt_order.index(pname) if pname in prompt_order else 99)

        vp_sorted = sorted(vp, key=vp_key)
        write_csv(csvdir / "verbal_prompts.csv", vp_sorted)
        vp_block += ["Verbal readout under different prompt formats (next-token logits, no fitting):\n",
                     md_table(["model", "prompt format", "accuracy [CI]", "answers 'Yes'", "mean logit gap", "ECE"],
                              [[r["model"], r["prompt"], ci(r), pct(r["yes_rate"]), f"{r['mean_logit_gap']:.2f}", f"{r['ece']:.3f}"]
                               for r in vp_sorted]), ""]

    cal_csv: list[Row] = []
    cal_blocks: list[str] = []
    auc_csv: list[Row] = []
    main_dirs = sorted((results / "main").iterdir(), key=lambda d: ORDER_MODELS.index(d.name)
                       if d.name in ORDER_MODELS else 99) if (results / "main").exists() else []
    for sub_dir in main_dirs:
        pt = sub_dir / "per_question.pt"
        if not pt.exists() or not (isinstance(items, list) and items):
            continue
        model_name = read_json(sub_dir / "config.json")["model"]
        layer = ref_layer(main, model_name, "lr")
        packed = torch.load(pt, weights_only=True)
        labels = torch.tensor([i["answer"] for i in items])
        rows = []
        for m, label in (("ccs", "CCS"), ("lr", "supervised LR"), ("verbal", "verbal")):
            pkey = f"last/{m}/preds"
            if pkey not in packed or layer >= packed[pkey].shape[0]:
                continue
            preds = packed[pkey][layer][0]
            conf = packed[f"last/{m}/conf"][layer][0].float()
            p = (torch.where(preds, conf, 1 - conf) if m == "lr" else
                 torch.sigmoid(conf) if m == "verbal" else conf)
            qs = torch.quantile(p, torch.linspace(0, 1, 6))
            for b in range(5):
                mask = (p >= qs[b]) & ((p <= qs[b + 1]) if b == 4 else (p < qs[b + 1]))
                cal_csv.append({"model": model_name, "layer": layer, "readout": m, "quintile": b + 1,
                                "n": int(mask.sum()), "mean_confidence": p[mask].mean().item(),
                                "accuracy": (preds[mask] == labels[mask]).float().mean().item()})
                rows.append([label, b + 1, int(mask.sum()),
                             pct(p[mask].mean().item()) if m != "ccs" else f"{p[mask].mean():.2f}",
                             pct((preds[mask] == labels[mask]).float().mean().item())])
            aucs = []
            for l in range(packed[pkey].shape[0]):
                aucs.append(auc_from_arrays(packed[pkey][l][0], packed[f"last/{m}/conf"][l][0].float(), labels))
                auc_csv.append({"model": model_name, "method": m, "layer": l, "auc": aucs[-1]})
            auc_csv_best = max(range(len(aucs)), key=lambda l: aucs[l])
            rows.append(["—", "AUC (all layers)", "", f"best {aucs[auc_csv_best]:.3f} at L{auc_csv_best}", ""])
        cal_blocks.append(f"{model_name}, layer {layer} (first CCS set):\n")
        cal_blocks += [md_table(["readout", "quintile", "n", "mean confidence / margin", "accuracy"], rows), ""]
    write_csv(csvdir / "confidence_quintiles.csv", cal_csv)
    write_csv(csvdir / "auc_by_layer.csv", auc_csv)

    # ---------------- per category
    cat_blocks: list[str] = []
    cat_csv: list[Row] = []
    for model in models:
        layer = ref_layer(main, model, "lr")
        cats = sorted({r["category"] for r in main if r["category"] != "all"})
        table = []
        for c in cats:
            n_rec = pick(main, "lr", model, layer, c)
            def show(m: str) -> str:
                rec = pick_near(main, m, model, layer, c)
                if rec is None:
                    return "—"
                tag = "" if rec["layer"] == layer else f" (L{rec['layer']})"
                return pct(rec["acc"]) + tag
            row_cells = [show(m) for m in ("ccs", "ccs_varnorm", "random", "lr", "lr_stmt", "verbal")]
            table.append([c, n_rec["n"] if n_rec else "—", *row_cells])
            for m in ("ccs", "ccs_varnorm", "random", "lr", "lr_stmt", "verbal"):
                rec = pick(main, m, model, layer, c)
                cat_csv.append({"model": model, "layer": layer, "category": c, "method": m,
                                "acc": rec["acc"] if rec else None, "n": rec["n"] if rec else None})
        cat_blocks.append(f"{model}, layer {layer}:\n")
        cat_blocks += [md_table(["category", "n", "CCS", "CCS varnorm", "random", "LR (pairs)",
                                 "LR (statements)", "verbal"], table), ""]
    write_csv(csvdir / "per_category.csv", cat_csv)

    # ---------------- position
    ans = [r for r in read_run(results / "answer_token") if r.get("position") == "answer" and r["model"] == "gpt2"]
    last_small = [r for r in main if r.get("position") == "last" and r["model"] == "gpt2"]
    pos_block: list[str] = []
    if ans:
        table = []
        pos_csv = []
        for layer in sorted({r["layer"] for r in ans}):
            r_lr_ans, r_ccs_ans = pick(ans, "lr", "gpt2", layer, position="answer"), pick(ans, "ccs", "gpt2", layer, position="answer")
            r_lr_dot, r_ccs_dot = pick(last_small, "lr", "gpt2", layer), pick(last_small, "ccs", "gpt2", layer)
            table.append([layer, ci(r_lr_ans), ci(r_ccs_ans), ci(r_lr_dot), ci(r_ccs_dot)])
            pos_csv.append({"layer": layer, "lr_answer_token": r_lr_ans["acc"] if r_lr_ans else None,
                            "ccs_answer_token": r_ccs_ans["acc"] if r_ccs_ans else None,
                            "lr_last_token": r_lr_dot["acc"] if r_lr_dot else None,
                            "ccs_last_token": r_ccs_dot["acc"] if r_ccs_dot else None})
        write_csv(csvdir / "position_comparison.csv", pos_csv)
        pos_block += [md_table(["layer", "LR at answer token", "CCS at answer token", "LR at '.'", "CCS at '.'"], table), ""]

    # ---------------- protocol comparisons
    pairs_runs: list[tuple[str, list[Row]]] = [("handwritten, random split", read_run(results / "handwritten-random")),
                                               ("handwritten, group split", read_run(results / "handwritten-group")),
                                               ("templates, random split", read_run(results / "templates-random")),
                                               ("templates, group split", [r for r in main if r.get("method") != "ccs_varnorm"])]
    proto_csv: list[Row] = []
    proto_block: list[str] = []
    for label, rows_ in pairs_runs:
        if not rows_:
            continue
        for model in sort_models(r["model"] for r in rows_ if r.get("position", "last") == "last"):
            l = ref_layer(rows_, model, "lr")
            recs = {m: pick(rows_, m, model, l) for m in ("lr", "lr_stmt", "ccs")}
            proto_csv.append({"data_protocol": label, "model": model, "layer": l,
                              **{f"{m}_acc": acc_of(recs[m]) for m in recs}})
    if proto_csv:
        write_csv(csvdir / "protocol_comparisons.csv", proto_csv)
        for model in sort_models(r["model"] for r in proto_csv):
            table = []
            for label, rows_ in pairs_runs:
                if not all_rows(rows_, model=model):
                    continue
                l = ref_layer(rows_, model, "lr")
                table.append([label, f"L{l}"] + [ci(pick(rows_, m, model, l)) for m in ("lr", "lr_stmt", "ccs")])
            proto_block.append(f"**{model}** (each row at that run's best LR layer; layers may differ by protocol)\n")
            proto_block.append(md_table(["data / protocol", "layer", "LR (pairs)", "LR (statements)", "CCS"], table))
            proto_block.append("")

    # ---------------- restart stability (already in ccs_diag; add summary table at reference layers)
    stab_table = []
    for model in models:
        layer = ref_layer(main, model, "lr")
        rec = pick(main, "ccs", model, layer)
        if rec is not None:
            stab_table.append([f"{model}", f"{layer}", f"{rec['restart_cos']:.2f}", f"{rec['best_loss']:.4f}",
                               pct(rec["restart_acc"]), pct(rec["majority_acc"]), ci(rec), pct(rec["acc_sd"])])
    stab_block = [md_table(["model", "layer (LR-best)", "restart |cos|", "best loss", "mean restart acc",
                            "majority acc", "best-of-10 acc [CI]", "SD over 5 sets"], stab_table), ""] if stab_table else []

    # ---------------- transfer
    transfer_blocks: list[str] = []
    for kind, title in (("transfer-category", "Category transfer — fit on all other categories, test on the held-out category"),
                        ("transfer-template", "Template transfer — fit on one template, test on another template"),
                        ("transfer-category-large", "Category transfer — fit on all other categories, test on the held-out category"),
                        ("transfer-template-large", "Template transfer — fit on one template, test on another template"),
                        ("size", "Learning curves — accuracy vs. number of training groups (out of ~590 available)")):
        trows = read_csv(results / kind / "summary.csv")
        if not trows:
            continue
        out_rows: list[Row] = []
        for model in sort_models(r["model"] for r in trows):
            mrows = [r for r in trows if r["model"] == model]
            ref_l = ref_layer_for(trows, model, "lr")
            tests = list(dict.fromkeys(r["test_set"] for r in mrows))
            all_layers_csv = "size_all_layers.csv" if kind == "size" else f"{kind}_all_layers.csv"
            note = (" Training-group counts are per fold: each fold has ~590 training groups, so the 512 and "
                    "1000 settings both use all available training groups.\n") if kind == "size" else ""
            transfer_blocks.append(f"**{title} — {model}**, shown at layer {ref_l} "
                                   f"(highest mean LR accuracy across these test sets); "
                                   f"all layers in `csv/{all_layers_csv}`.{note}\n")
            table = []
            for t in tests:
                by_m = {r["method"]: r for r in mrows if r["test_set"] == t and r["layer"] == ref_l}
                table.append([t, by_m["lr"]["n"] if "lr" in by_m else "—"] +
                             [cell(by_m.get(m), m) for m in ("ccs", "ccs_varnorm", "random", "lr", "verbal")])
                for m, r in by_m.items():
                    out_rows.append({"test_set": t, "model": model, "method": m, **{k: r.get(k) for k in
                                    ("layer", "n", "acc", "acc_sd", "ci_lo", "ci_hi", "p5", "p95")}})
            transfer_blocks.append(md_table(["test set", "n", "CCS", "CCS varnorm", "random", "LR", "verbal"], table))
            transfer_blocks.append("")
            if kind == "size":
                series = []
                for m in ("ccs", "lr"):
                    xs, ys = [], []
                    for t in tests:
                        cand = [r for r in mrows if r["test_set"] == t and r["layer"] == ref_l and r["method"] == m]
                        if cand:
                            xs.append(int(t))
                            ys.append(cand[0]["acc"])
                    if xs:
                        series.append({"label": m, "x": xs, "y": ys, "color": PALETTE.get(m, "#333")})
                line_chart(figdir / f"size_{model}.svg", f"{model}: accuracy vs training groups (layer {ref_l})",
                           "training groups", "held-out accuracy", series, ylim=(0.4, 1.0))
                transfer_blocks.append(f"![learning curve](figures/size_{model}.svg)\n")
        # export all layers for this transfer kind
        write_csv(csvdir / f"{kind}_all_layers.csv", trows)
        write_csv(csvdir / f"{kind}.csv", out_rows)

    # ---------------- geometry diagnostics
    diag_blocks: list[str] = []
    drows: list[Row] = []
    for f in sorted((results / "diagnostics").glob("*/summary.csv")) if (results / "diagnostics").exists() else []:
        model_guess = f.parent.name
        rows_ = read_csv(f)
        for r in rows_:
            r.setdefault("model", model_guess)
        drows += rows_
    if drows:
        geo_csv: list[Row] = []
        for model in sort_models(r["model"] for r in drows):
            mrows = [r for r in drows if r["model"] == model]
            layers = sorted({r["layer"] for r in mrows})
            table = []
            for layer in layers:
                sub = [r for r in mrows if r["layer"] == layer]
                mean = lambda k: sum(float(r[k]) for r in sub) / len(sub)  # noqa: E731
                vals = {k: mean(k) for k in ("abs_cos_ccs_lr", "abs_cos_lr_pca", "polarity_auc_ccs",
                                             "polarity_auc_lr", "loss_ccs",
                                             "test_acc_ccs", "test_acc_lr")}
                geo_csv.append({"model": model, "layer": layer, **vals})
                table.append([layer] + [
                    ("—" if math.isnan(vals[k]) else f"{vals[k]:.4f}" if "loss" in k else f"{vals[k]:.2f}")
                    for k in vals])
            write_csv(csvdir / f"geometry_{model}.csv", geo_csv)
            diag_blocks.append(f"**{model}**\n")
            diag_blocks.append(md_table(["layer", "|cos(CCS, LR)|", "|cos(LR, PCA)|", "polarity AUC (CCS)",
                                         "polarity AUC (LR)", "CCS loss (CCS dir)",
                                         "test acc (CCS)", "test acc (LR)"], table))
            diag_blocks.append("")
        write_csv(csvdir / "geometry_long.csv", drows)

    # consistency of the supervised truth direction with the CCS loss (grid search)
    los_rows: list[Row] = []
    for f in sorted((results / "loss_on_dir").glob("*/summary.csv")) if (results / "loss_on_dir").exists() else []:
        los_rows += read_csv(f)
    los_block: list[str] = []
    if los_rows:
        write_csv(csvdir / "loss_on_direction_long.csv", los_rows)
        los_block.append(
            "For each direction `w` (supervised LR direction, and the best-loss CCS direction), its projections "
            "`u+ = w·h_yes` and `u- = w·h_no` are computed on each fold. `pairwise acc` is the accuracy of `u+ > u-` "
            "(sign resolved on train). `contrast var` = Var(u+ − u−) and `common var` = Var((u+ + u−)/2) along that "
            "direction. `min 1-D CCS loss` is the minimum of the CCS loss over probes `sigmoid(a·u + b)` for that "
            "direction, found by exact 4-level grid search over (a, b) on the normalized projections (no optimizer). "
            "`mean p(u+)` and `mean p(u-)` are the probabilities at that optimum. Layer 0 is omitted from this "
            "table because both variances are zero (contrast/common variance is 0/0 = undefined).\n")
        for model in sort_models(r["model"] for r in los_rows):
            mrows = [r for r in los_rows if r.get("model") == model]
            table = []
            for layer in sorted({r["layer"] for r in mrows}):
                sub = [r for r in mrows if r["layer"] == layer]
                mean = lambda k: sum(float(r[k]) for r in sub) / len(sub)  # noqa: E731
                if mean("lr_train_contrast_over_common_var") != mean("lr_train_contrast_over_common_var"):
                    continue
                table.append([
                    layer, pct(mean("lr_train_pairwise_acc")), pct(mean("lr_test_pairwise_acc")),
                    f"{mean('lr_train_contrast_over_common_var'):.3f}",
                    f"{mean('lr_train_1d_min_loss'):.4f}", f"{mean('lr_train_1d_mean_p_yes'):.3f}/{mean('lr_train_1d_mean_p_no'):.3f}",
                    f"{mean('lr_test_1d_min_loss'):.4f}",
                    f"{mean('ccs_train_contrast_over_common_var'):.1f}",
                    f"{mean('ccs_full_loss_train'):.4f}", f"{mean('ccs_train_1d_min_loss'):.4f}",
                ])
            los_block.append(f"**{model}**\n")
            los_block.append(md_table(
                ["layer", "LR pair acc (train)", "LR pair acc (test)", "LR contrast/common var",
                 "LR min 1-D loss (train)", "LR mean p+ / p− at optimum", "LR min 1-D loss (test)",
                 "CCS contrast/common var", "CCS full loss (train)", "CCS 1-D loss (train)"], table))
            los_block.append("")
            diag_blocks.append("")
        write_csv(csvdir / "geometry_long.csv", drows)

    # ---------------- compose main report and appendix
    def section(title: str, body: list[str]) -> list[str]:
        return [f"## {title}\n", *body, ""] if body else []

    contents = "\n".join([
        "- §1 Dataset — sizes, label balance, groups",
        "- §2 Reference distribution of `max(acc, 1−acc)` under chance (exact binomial)",
        "- §3 Layer sweeps per model (main result tables, figures, loss curves)",
        "- Scale table, CCS training diagnostics, probe-vs-verbal contingency, verbal prompt formats,",
        "  confidence quintiles, protocol (split) comparisons, token position, per-category tables,",
        "  transfer & learning curves, consistency of truth directions with the CCS loss, geometry diagnostics.",
    ])
    parts: list[str] = [
        HEADER, "", "## Contents\n", contents, "",
        "## Method keys\n", *method_table,
        "## 1. Dataset\n", *data_tables,
        "## 2. Reference: distribution of `max(acc, 1−acc)` for a chance predictor\n", *null_block,
        "## 3. Layer sweeps — main result table per model (group CV, templates)\n",
        "Each entry is accuracy [95% CI]. For random directions: mean over 100 directions (95th percentile). "
        "Complete per-model tables with `acc_sd` are in `TABLES.md` and `csv/sweep_<model>.csv`.\n",
        *main_tables,
        *section("Scale: accuracy at best layer per model", scale_block),
        *section("CCS training diagnostics at each model's LR-best layer", stab_block),
        *section("Agreement and disagreement between the probe and verbal answers", kvs_tables),
        *section("Verbal readout under different prompt formats", vp_block),
        *section("Confidence calibration (quintiles)", cal_blocks),
        *section("Protocol comparison: random vs. entity-grouped cross-validation", proto_block),
        *section("Token position: answer token vs. final '.' (gpt2)", pos_block),
        *section("Per-category accuracy (at each model's LR-best layer)", cat_blocks),
        *section("Transfer and learning curves", transfer_blocks),
        *section("Consistency of truth directions with the CCS objective", los_block),
        *section("Geometry of directions (diagnostics runs)", diag_blocks),
    ]
    # full per-category tables in appendix
    appendix.append("## Per-category accuracy tables (all models, at each model's LR-best layer)\n")
    appendix += cat_blocks
    appendix.append("## Per-layer tables for every run\n")
    for dirpath in sorted(results.glob("*/")):
        rows_ = read_run(dirpath)
        if not rows_:
            continue
        if not rows_[0].get("category"):
            continue
        layers_by_model = sorted({(r["model"], r["layer"]) for r in rows_ if r.get("category") == "all"})
        if not layers_by_model:
            continue
        appendix.append(f"### Run `{dirpath.name}`\n")
        for model in sort_models(m for m, _ in layers_by_model):
            sub = [r for r in rows_ if r["model"] == model and r.get("category") == "all"]
            positions = sorted({r.get("position", "last") for r in sub})
            for position in positions:
                layers = sorted({r["layer"] for r in sub if r.get("position", "last") == position})
                table = []
                for layer in layers:
                    cands = {m: all_rows(sub, method=m, layer=layer, position=position) for m in METHOD_NAMES}
                    row = [layer]
                    for m in ("ccs", "ccs_varnorm", "pca", "lr", "lr_stmt", "verbal", "random"):
                        cand = cands[m]
                        row.append(ci(cand[0]) if (cand and m != "random") else (pct_of(cand[0]) + f" (p95 {pct(cand[0].get('p95'))})" if cand else "—"))
                    table.append(row)
                appendix.append(f"**{model}, position `{position}`**\n")
                appendix.append(md_table(["layer", "CCS", "CCS varnorm", "PCA-1", "LR (pairs)", "LR (statements)", "verbal", "random"], table))
                appendix.append("")
    return "\n".join(parts), "\n".join(appendix)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    report_text, appendix_text = build(args.results)
    (args.results / "REPORT.md").write_text(report_text)
    (args.results / "TABLES.md").write_text(appendix_text)
    print(f"wrote {args.results / 'REPORT.md'} ({len(report_text)} chars) and TABLES.md ({len(appendix_text)} chars)")


if __name__ == "__main__":
    main()
