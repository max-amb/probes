"""Is the supervised truth direction consistent and confident in CCS's sense?

For each (model, layer, fold), take a direction w (either the supervised LR direction or the
best-loss CCS direction), project the pairs onto it (u+ = w·h_yes, u- = w·h_no), and find the
minimum of the CCS loss over a 1-D probe p(h) = sigmoid(a·(w·h) + b) by exact grid search
(two parameters, so the minimum does not depend on an optimizer). Report the minimum loss,
its two terms, and the mean probabilities p(u+), p(u-). Also report the pairwise accuracy of
w (whether u+ > u- matches the label) and the CCS direction's original full-probe loss.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .eval import _center, fit_lr
from .extract import Hidden, get_hidden
from .probe import ccs_directions
from .run import ROOT, Dataset, load_dataset, parse_layers

HIDDEN: Hidden | None = None


def grid_1d_ccs(u_pos: Tensor, u_neg: Tensor) -> dict[str, float]:
    """Exact minimum of the CCS loss over (a, b) on a 2-level log/linear grid."""
    up = u_pos.float()
    un = u_neg.float()
    sd = float((torch.cat([up, un]) - torch.cat([up, un]).mean()).std()) + 1e-8
    up, un = up / sd, un / sd
    lo, hi = float(min(up.min(), un.min())) - 1.0, float(max(up.max(), un.max())) + 1.0
    best_loss = float("inf")
    a_best, b_best = 1.0, 0.0
    out: dict[str, float] = {}
    for level in range(4):
        if level == 0:
            a_grid = torch.logspace(-2.5, 2.5, 61)
            b_grid = torch.linspace(lo, hi, 61)
        else:
            rel_a = (0.25, 0.06, 0.015)[level - 1]
            abs_b = (0.1, 0.025, 0.006)[level - 1] * (hi - lo)
            a_grid = a_best * torch.exp(torch.linspace(-rel_a, rel_a, 41))
            b_grid = b_best + torch.linspace(-abs_b, abs_b, 41)
        A = a_grid[:, None, None]
        B = b_grid[None, :, None]
        p_pos = torch.sigmoid(A * up[None, None, :] + B)
        p_neg = torch.sigmoid(A * un[None, None, :] + B)
        t1 = ((p_pos - (1 - p_neg)) ** 2).mean(-1)
        t2 = (torch.minimum(p_pos, p_neg) ** 2).mean(-1)
        loss = t1 + t2
        ia, ib = divmod(int(loss.argmin()), loss.shape[1])
        best_loss = float(loss[ia, ib])
        a_best, b_best = float(a_grid[ia]), float(b_grid[ib])
        out = {"min_loss": best_loss, "a": a_best, "b": b_best,
               "term_complementarity": float(t1[ia, ib]), "term_confidence": float(t2[ia, ib]),
               "mean_p_yes": float(p_pos[ia, ib].mean()), "mean_p_no": float(p_neg[ia, ib].mean())}
    return out


def direction_stats(w: Tensor, hp: Tensor, hn: Tensor, labels: Tensor) -> dict[str, float]:
    up, un = hp @ w, hn @ w
    score = up - un
    raw = float(((score > 0) == labels).float().mean())
    flip = raw < 0.5
    contrast_var = float(score.var())
    common_var = float(((up + un) / 2).var())
    stats = grid_1d_ccs(up, un)
    return {"pairwise_acc": 1 - raw if flip else raw, "pairwise_acc_raw": raw,
            "contrast_var": contrast_var, "common_var": common_var,
            "contrast_over_common_var": contrast_var / (common_var + 1e-12),
            **{f"1d_{k}": v for k, v in stats.items()}}


def job(layer: int, ds: Dataset) -> list[dict[str, Any]]:
    assert HIDDEN is not None
    torch.set_num_threads(1)
    h_pos, h_neg = HIDDEN.pair(layer, "last")
    rows: list[dict[str, Any]] = []
    for fold, (train, test) in enumerate(ds.cv_splits()):
        hp, hn = _center(h_pos, h_neg, train)
        X = hp - hn
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
        w_lr_std, _ = fit_lr((X[train] - mu) / sd, ds.labels[train])
        w_lr = (w_lr_std / sd)
        w_lr_u = w_lr / w_lr.norm()
        rs = ccs_directions(hp[train], hn[train], seed=fold, restarts=10)
        best_i = min(range(10), key=lambda i: rs[i].loss)
        w_ccs = rs[best_i].direction
        lr_tr = direction_stats(w_lr_u, hp[train], hn[train], ds.labels[train])
        lr_te = direction_stats(w_lr_u, hp[test], hn[test], ds.labels[test])
        ccs_tr = direction_stats(w_ccs, hp[train], hn[train], ds.labels[train])
        ccs_te = direction_stats(w_ccs, hp[test], hn[test], ds.labels[test])
        rows.append({
            "layer": layer, "fold": fold,
            **{f"lr_train_{k}": v for k, v in lr_tr.items()},
            **{f"lr_test_{k}": v for k, v in lr_te.items()},
            **{f"ccs_train_{k}": v for k, v in ccs_tr.items()},
            **{f"ccs_test_{k}": v for k, v in ccs_te.items()},
            "ccs_full_loss_train": rs[best_i].loss,
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=["templates", "handwritten"], default="templates")
    parser.add_argument("--split", choices=["group", "random"], default="group")
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--models", nargs="+", default=["gpt2"])
    parser.add_argument("--layers", default="all")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    global HIDDEN
    items, ds = load_dataset(args)
    args.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for model in args.models:
        HIDDEN = get_hidden(model, items, args.cache)
        layers = parse_layers(args.layers, HIDDEN.layers)
        with ProcessPoolExecutor(args.workers) as ex:
            futures = [ex.submit(job, l, ds) for l in layers]
            for f in futures:
                rows += [dict(r, model=model) for r in f.result()]
        print(f"{model}: done", flush=True)
    keys = list(rows[0].keys())
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
