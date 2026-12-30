"""Why does CCS find a chance-level direction? Geometry of CCS vs. the supervised truth direction.

For each (model, layer) and CV fold, on the training folds:
  - w_ccs: best-loss CCS direction (5 sets), w_lr: supervised logistic direction, w_pca: PCA-1.
  - cos(w, w_lr) between each pair of directions (aligns with truth?).
  - auc_yesno(w): AUC of w·h for distinguishing Yes-statements from No-statements — i.e. how much
    a direction reads surface answer polarity rather than truth (0.5 = none).
  - ccs_loss(w_lr): the unsupervised CCS loss that the supervised truth direction achieves,
    compared with the loss CCS optimizes to. If w_lr's loss is higher, the consistency+confidence
    objective actively prefers non-truth directions.
  - train / test accuracy of each direction (test = held-out fold, sign from train).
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
from .probe import ccs_directions, ccs_loss_many
from .run import ROOT, Dataset, load_dataset, parse_layers

HIDDEN: Hidden | None = None


def cos_sim(a: Tensor, b: Tensor) -> float:
    return float(torch.dot(a / a.norm(), b / b.norm()))


def auc_scores(scores: Tensor, labels: Tensor) -> float:
    """Mann-Whitney AUC: P(score of a positive > score of a negative)."""
    pos, neg = scores[labels], scores[~labels]
    return float(((pos[:, None] > neg[None]).float().mean()
                  + 0.5 * (pos[:, None] == neg[None]).float().mean()))


def single_ccs_loss(w: Tensor, hp: Tensor, hn: Tensor) -> float:
    with torch.no_grad():
        return float(ccs_loss_many((hp @ w)[:, None], (hn @ w)[:, None]).mean())


def polarity_auc(w: Tensor, hp: Tensor, hn: Tensor) -> float:
    """AUC of w·h for telling Yes-statements apart from No-statements (0.5 = none)."""
    scores = torch.cat([hp @ w, hn @ w])
    labels = torch.cat([torch.ones(hp.shape[0], dtype=torch.bool),
                        torch.zeros(hn.shape[0], dtype=torch.bool)])
    return auc_scores(scores, labels)


def job(layer: int, ds: Dataset, sets: int) -> list[dict[str, Any]]:
    assert HIDDEN is not None
    torch.set_num_threads(1)
    h_pos, h_neg = HIDDEN.pair(layer, "last")
    rows: list[dict[str, Any]] = []
    for fold, (train, test) in enumerate(ds.cv_splits()):
        hp, hn = _center(h_pos, h_neg, train)
        X = hp - hn
        mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
        w_lr_std, _ = fit_lr((X[train] - mu) / sd, ds.labels[train])
        w_lr = w_lr_std / sd
        _, _, Vt = torch.linalg.svd(X[train] - X[train].mean(0), full_matrices=False)
        w_pca = Vt[0]
        rs = ccs_directions(hp[train], hn[train], seed=fold, restarts=sets * 10)
        W = torch.stack([r.direction for r in rs]).view(sets, 10, -1)
        loss_lr = single_ccs_loss(w_lr, hp[train], hn[train])
        for s in range(sets):
            best = min(range(10), key=lambda r: rs[s * 10 + r].loss)
            w = W[s, best]
            m_ccs = hp @ w - hn @ w
            m_lr = hp @ w_lr - hn @ w_lr
            ccs_sign = -1 if ((m_ccs[train] > 0) != ds.labels[train]).float().mean() > 0.5 else 1
            rows.append({
                "layer": layer, "fold": fold, "set": s,
                "cos_ccs_lr": cos_sim(w, w_lr), "abs_cos_ccs_lr": abs(cos_sim(w, w_lr)),
                "cos_ccs_pca": cos_sim(w, w_pca), "abs_cos_lr_pca": abs(cos_sim(w_lr, w_pca)),
                "polarity_auc_ccs": polarity_auc(w, hp[train], hn[train]),
                "polarity_auc_lr": polarity_auc(w_lr, hp[train], hn[train]),
                "loss_ccs": rs[s * 10 + best].loss, "loss_lr_on_ccs_obj": loss_lr,
                "test_acc_ccs": float((((m_ccs[test] > 0) != (ccs_sign < 0)) == ds.labels[test]).float().mean()),
                "test_acc_lr": float(((m_lr[test] > 0) == ds.labels[test]).float().mean()),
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
    parser.add_argument("--sets", type=int, default=5)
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
            futures = [ex.submit(job, l, ds, args.sets) for l in layers]
            for f in futures:
                rows += [dict(r, model=model) for r in f.result()]
        print(f"{model}: done", flush=True)
    import json
    (args.out / "config.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}}))
    keys = list(rows[0].keys())
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
