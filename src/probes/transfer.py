"""Transfer and data-size experiments (on cached hidden states).

  --kind category   leave-one-category-out: fit on the other categories, test on one
  --kind template   fit on one template, test on a paraphrase of it
  --kind size       learning curve: accuracy vs. number of training pairs (whole groups
                    subsampled, so training stays entity-disjoint from test)

Each produces summary rows; 'transfer' rows record the test set in `test_set`.
"""

from __future__ import annotations

import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .data import Item, load_items
from .eval import Result, accuracy, bootstrap_ci, evaluate
from .extract import Hidden, get_hidden
from .run import ROOT, load_dataset, parse_layers
from .eval import Dataset, encode

HIDDEN: Hidden | None = None
PAIRS: list[tuple[str, str]] = [
    ("capitals", "capitals_city"), ("capitals", "capitals_stmt"),
    ("capitals_city", "capitals_stmt"), ("animal_class", "animal_class_b"),
    ("capitals", "animal_class"),  # cross-domain in the same phrasing (control)
]


def splits_for(kind: str, items: list[Item], ds: Dataset) -> dict[str, list[tuple[Tensor, Tensor]]]:
    if kind == "category":
        out = {}
        for c, name in enumerate(ds.category_names):
            test = (ds.categories == c).nonzero().squeeze(1)
            train = (ds.categories != c).nonzero().squeeze(1)
            out[name] = [(train, test)]
        return out
    if kind == "template":
        templates = [i["template"] for i in items]
        out = {}
        for a, b in PAIRS:
            train = torch.tensor([i for i, t in enumerate(templates) if t == a])
            test = torch.tensor([i for i, t in enumerate(templates) if t == b])
            if len(train) and len(test):
                out[f"{a} -> {b}"] = [(train, test)]
        return out
    raise ValueError(kind)


def size_splits(ds: Dataset, sizes: list[int]) -> dict[str, list[tuple[Tensor, Tensor]]]:
    """For each training size, subsample whole groups from each CV fold's training side."""
    out: dict[str, list[tuple[Tensor, Tensor]]] = {str(m): [] for m in sizes}
    for train, test in ds.cv_splits():
        tr_groups = ds.groups[train]
        uniq = tr_groups.unique()
        for m in sizes:
            chosen = uniq[torch.randperm(len(uniq), generator=torch.Generator().manual_seed(0))[:m]]
            sub = train[torch.isin(tr_groups, chosen)]
            out[str(m)].append((sub, test))
    return out


def rows_for(name: str, res: Result, labels: Tensor, test: Tensor, groups: Tensor,
             context: dict[str, Any], bootstrap: bool = True) -> list[dict[str, Any]]:
    correct = (res.preds[:, test] == labels[test])
    accs = accuracy(res.preds[:, test], labels[test])
    row: dict[str, Any] = dict(context, method=name, n=int(test.numel()), acc=accs.mean().item(),
                               acc_sd=accs.std().item() if accs.shape[0] > 1 else 0.0)
    if name == "random":
        row.update(p5=accs.quantile(0.05).item(), p95=accs.quantile(0.95).item(), max=accs.max().item())
    elif bootstrap:
        row["ci_lo"], row["ci_hi"] = bootstrap_ci(correct[0], groups[test], int(groups.max()) + 1)
    for key, val in res.info.items():
        if key == "restart_cos":
            row[key] = val.item()
        elif key == "best_loss":
            row[key] = val.mean().item()
        elif key == "majority":
            row["majority_acc"] = (val[:, test] == labels[test]).float().mean().item()
    return [row]


def run_job(layer: int, named: dict[str, list[tuple[Tensor, Tensor]]], ds: Dataset,
            labels: Tensor, groups: Tensor, sets: int, varnorm: str = "none") -> list[dict[str, Any]]:
    assert HIDDEN is not None
    torch.set_num_threads(1)
    h_pos, h_neg = HIDDEN.pair(layer, "last")
    rows: list[dict[str, Any]] = []
    for test_name, splits in named.items():
        results = evaluate(h_pos, h_neg, HIDDEN.gap, ds, splits, sets=sets, var_normalize=varnorm)
        test = torch.cat([t for _, t in splits])
        for m, res in results.items():
            rows += rows_for(m, res, labels, test, groups, {"layer": layer, "test_set": test_name})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kind", choices=["category", "template", "size"], required=True)
    parser.add_argument("--data", choices=["templates", "handwritten"], default="templates")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--models", nargs="+", default=["gpt2"])
    parser.add_argument("--layers", default="all")
    parser.add_argument("--sizes", default="32,64,128,256,512,1000", help="--kind size: group counts")
    parser.add_argument("--sets", type=int, default=5)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--varnorm", choices=["none", "both", "only"], default="none")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    global HIDDEN
    items, ds = load_dataset(args)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "items.json").write_text(__import__("json").dumps(items, ensure_ascii=False))
    rows: list[dict[str, Any]] = []
    for model in args.models:
        t0 = time.perf_counter()
        HIDDEN = get_hidden(model, items, args.cache)
        layers = parse_layers(args.layers, HIDDEN.layers)
        if args.kind == "size":
            named = size_splits(ds, [int(x) for x in args.sizes.split(",")])
        else:
            named = splits_for(args.kind, items, ds)
        with ProcessPoolExecutor(args.workers) as ex:
            futures = [ex.submit(run_job, l, named, ds, ds.labels, ds.groups, args.sets, args.varnorm)
                       for l in layers]
            for f in futures:
                rows += [dict(r, model=model) for r in f.result()]
        print(f"{model} ({args.kind}): {len(layers)} layers in {time.perf_counter()-t0:.0f}s", flush=True)

    keys = sorted({k for r in rows for k in r})
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
