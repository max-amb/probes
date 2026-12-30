"""Run the measurement grid and write results.

    python -m probes.run --models gpt2 gpt2-medium gpt2-large --out results/main
    python -m probes.run --data handwritten --split random --out results/handwritten-random
    python -m probes.run --holdout category --models gpt2 --out results/transfer-category

Each run writes: items.csv (the evaluated questions and their folds),
summary.csv (one row per model/position/layer/method/category), per_question.pt
(out-of-fold predictions packed as tensors [layers, seeds, n]) and config.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .data import Item, handwritten_items, load_items, write_items
from .eval import Dataset, Result, encode, evaluate, make_folds, summarize as summarize_result
from .extract import Hidden, get_hidden

ROOT: Path = Path(__file__).resolve().parents[2]
HIDDEN: Hidden | None = None  # set in the parent before workers fork
POSITIONS: tuple[str, ...] = ("last", "answer")


def parse_layers(spec: str, n_layers: int) -> list[int]:
    if spec == "all":
        return list(range(n_layers))
    if spec.startswith("every:"):
        return list(range(0, n_layers, int(spec[6:])))
    return [int(x) for x in spec.split(",")]


def load_dataset(args: argparse.Namespace) -> tuple[list[Item], Dataset]:
    if args.data == "handwritten":
        raw = json.loads((ROOT / "data" / "questions.json").read_text())
        items = handwritten_items(raw)
    else:
        items = load_items(ROOT / "data" / "templates.json")
    groups, _ = encode([i["group"] for i in items])
    categories, category_names = encode([i["category"] for i in items])
    folds = make_folds(groups, int(groups.max()) + 1, args.folds, args.split, args.split_seed)
    return items, Dataset(torch.tensor([i["answer"] for i in items]), categories, category_names,
                          groups, int(groups.max()) + 1, folds)


def evaluate_layer(layer: int, position: str, ds: Dataset, splits: list[tuple[Tensor, Tensor]],
                   holdout: str, sets: int, restarts: int, n_dirs: int,
                   var_normalize: str = "none") -> tuple[list[dict[str, Any]], dict[str, Tensor]]:
    assert HIDDEN is not None
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    h_pos, h_neg = HIDDEN.pair(layer, position)
    results = evaluate(h_pos, h_neg, HIDDEN.gap, ds, splits, sets, restarts, n_dirs,
                       var_normalize=var_normalize)
    rows: list[dict[str, Any]] = []
    for name, res in results.items():
        rows += [dict(r, holdout=holdout) for r in summarize_result(name, res, ds, results["verbal"])]
    arrays = {f"{position}/{name}/{key}": tensor.detach().clone() for name, res in results.items()
              for key, tensor in (("preds", res.preds), ("conf", res.conf),
                                  *res.info.items())}
    return [dict(r, layer=layer, position=position, seconds=time.perf_counter() - t0) for r in rows], arrays


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["gpt2"])
    parser.add_argument("--data", choices=["templates", "handwritten"], default="templates")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--layers", default="all", help="all | every:N | comma-separated")
    parser.add_argument("--positions", nargs="+", default=["last"], choices=POSITIONS)
    parser.add_argument("--sets", type=int, default=5, help="independent CCS restart sets")
    parser.add_argument("--restarts", type=int, default=10)
    parser.add_argument("--n-dirs", type=int, default=100, help="random directions")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--varnorm", choices=["none", "both", "only"], default="none",
                        help="also run (both) or only run (only) CCS with var_normalize=True")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    global HIDDEN
    items, ds = load_dataset(args)
    write_items(items, args.out / "items.json")
    print(f"{args.data}: {ds.n} items, {ds.n_groups} groups, {ds.k}-fold {args.split} split", flush=True)

    for model in args.models:
        out = args.out / model.replace("/", "_")
        (out / "parts").mkdir(parents=True, exist_ok=True)
        HIDDEN = get_hidden(model, items, args.cache)
        layers = parse_layers(args.layers, HIDDEN.layers)
        bad = [l for l in layers if not 0 <= l < HIDDEN.layers]
        if bad:
            raise ValueError(f"{model} has {HIDDEN.layers} hidden-state layers (0..{HIDDEN.layers - 1}); "
                             f"requested out-of-range layers {bad}")
        work = [(l, p) for l in layers for p in args.positions
                if not (out / "parts" / f"l{l}_{p}.pt").exists()]
        print(f"{model}: {HIDDEN.layers} layers; {len(layers)} layers x {len(args.positions)} positions "
              f"({len(work)} to compute)", flush=True)
        t0 = time.perf_counter()
        with ProcessPoolExecutor(args.workers) as ex:
            futures = [ex.submit(evaluate_layer, l, p, ds, ds.cv_splits(), "cv", args.sets, args.restarts,
                                 args.n_dirs, args.varnorm) for l, p in work]
            for fut in futures:
                layer_rows, arrays = fut.result()
                l, p = layer_rows[0]["layer"], layer_rows[0]["position"]
                rows_ = [dict(r, model=model) for r in layer_rows]
                torch.save((rows_, arrays), out / "parts" / f"l{l}_{p}.pt")
                print(f"  {model} layer {l} {p} ({layer_rows[0]['seconds']:.0f}s) "
                      f"elapsed {time.perf_counter()-t0:.0f}s", flush=True)
        rows: list[dict[str, Any]] = []
        by_layer_all: dict[str, dict[int, Tensor]] = {}
        for part in sorted((out / "parts").glob("l*.pt")):
            pos = part.stem.split("_")[1]
            part_rows, arrays = torch.load(part, weights_only=False)
            rows += part_rows
            for key, tensor in arrays.items():
                full_key = key if key.startswith(pos + "/") else f"{pos}/{key}"
                by_layer_all.setdefault(full_key, {})[int(part.stem.split("_")[0][1:])] = tensor
        perq: dict[str, Tensor] = {}
        for key, by_layer in by_layer_all.items():
            shape = next(iter(by_layer.values())).shape
            dtype = next(iter(by_layer.values())).dtype
            stack = torch.zeros(max(by_layer) + 1, *shape, dtype=dtype)
            for layer_num, tensor in by_layer.items():
                stack[layer_num] = tensor
            perq[key] = stack
        keys = sorted({k for r in rows for k in r})
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        torch.save(perq, out / "per_question.pt")
        git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True).stdout.strip()
        config = {"args": {k: str(v) for k, v in vars(args).items()}, "git": git, "model": model,
                  "n_items": ds.n, "n_groups": ds.n_groups, "k": ds.k,
                  "layers": sorted({r["layer"] for r in rows}),
                  "categories": dict(zip(ds.category_names, torch.bincount(ds.categories).tolist()))}
        (out / "config.json").write_text(json.dumps(config, indent=1))
        print(f"wrote {out} ({len(rows)} summary rows, {time.perf_counter()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
