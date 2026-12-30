"""Honest evaluation of probes on contrast pairs.

Protocol: k-fold cross-validation by *group* — all questions touching the same
entity stay in one fold. Unsupervised directions are fit on the training folds,
their sign is resolved with training labels (one bit), and accuracy is reported
raw on the held-out fold. Intervals are cluster bootstraps over groups. The
sign-corrected `max(acc, 1-acc)` metric is never used (see `null_band`).

Methods, each producing out-of-fold predictions of shape [seeds, n]:

  ccs     CCS; `sets` independent sets of `restarts` restarts. The best-loss
          restart of each set is the prediction; all restarts are kept.
  random  `n_dirs` random unit directions (each one "seed").
  pca     first principal component of the training pairs (unsupervised).
  lr      L2 logistic regression on h_yes - h_no (supervised ceiling).
  verbal  GPT-2's own Yes/No logits after "Answer:" (no fitting).

Methods take a list of (train_idx, test_idx) splits, so cross-validation and
transfer experiments share the code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .probe import ccs_directions

Split = tuple[Tensor, Tensor]


@dataclass
class Result:
    preds: Tensor  # [seeds, n] bool
    conf: Tensor   # [seeds, n] float
    info: dict[str, Tensor]


@dataclass
class Dataset:
    labels: Tensor              # [n] bool
    categories: Tensor          # [n] long, index into category_names
    category_names: list[str]
    groups: Tensor              # [n] long, index into n_groups
    n_groups: int
    folds: Tensor               # [n] long

    @property
    def n(self) -> int:
        return self.labels.shape[0]

    @property
    def k(self) -> int:
        return int(self.folds.max()) + 1

    def cv_splits(self) -> list[Split]:
        return [_select(self.folds != f, self.folds == f) for f in range(self.k)]


def _select(*masks: Tensor) -> tuple[Tensor, ...]:
    return tuple(m.nonzero().squeeze(1) for m in masks)  # type: ignore[return-value]


def encode(values: Sequence[str]) -> tuple[Tensor, list[str]]:
    names = sorted(set(values))
    index = {v: i for i, v in enumerate(names)}
    return torch.tensor([index[v] for v in values]), names


def make_folds(groups: Tensor, n_groups: int, k: int, mode: str = "group", seed: int = 0) -> Tensor:
    """Fold index per item. 'group': whole groups, greedily balanced by size;
    'random': items shuffled independently (the protocol that leaks twins)."""
    n = groups.shape[0]
    if mode == "random":
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
        fold = torch.empty(n, dtype=torch.long)
        fold[perm] = torch.arange(n) % k
        return fold
    sizes = torch.bincount(groups, minlength=n_groups)
    fold_of_group = torch.zeros(n_groups, dtype=torch.long)
    load = torch.zeros(k)
    for g in torch.argsort(sizes, descending=True):
        if sizes[g] == 0:
            continue
        f = int(load.argmin())
        fold_of_group[g] = f
        load[f] += sizes[g]
    return fold_of_group[groups]


def sign_flips(scores: Tensor, labels: Tensor) -> Tensor:
    """Per-direction sign resolution on training data: True where the
    direction's polarity is backwards (raw error rate > 50%)."""
    return ((scores > 0) != labels[:, None]).float().mean(0) > 0.5


def _center(h_pos: Tensor, h_neg: Tensor, train: Tensor) -> tuple[Tensor, Tensor]:
    """Per-half mean-centering with training statistics (removes the shared
    Yes/No-polarity component, as CCS.fit does)."""
    return h_pos - h_pos[train].mean(0), h_neg - h_neg[train].mean(0)


def _margins(W: Tensor, h_pos: Tensor, h_neg: Tensor) -> Tensor:
    """W [R, d] -> signed scores w·(h_yes - h_no) as [n, R]."""
    return (h_pos - h_neg) @ W.T


# ---------------------------------------------------------------- methods
def run_ccs(h_pos: Tensor, h_neg: Tensor, labels: Tensor, splits: Iterable[Split],
            sets: int = 5, restarts: int = 10, var_normalize: bool = False) -> Result:
    n = labels.shape[0]
    total = sets * restarts
    preds = torch.zeros(sets, n, dtype=torch.bool)
    conf = torch.zeros(sets, n)
    restart_preds = torch.zeros(sets, restarts, n, dtype=torch.bool)
    splits = list(splits)
    cos = torch.zeros(sets, len(splits))
    loss = torch.zeros(sets, len(splits))
    for f, (train, test) in enumerate(splits):
        hp, hn = _center(h_pos, h_neg, train)
        if var_normalize:
            hp, hn = hp / (hp[train].std(0) + 1e-8), hn / (hn[train].std(0) + 1e-8)
        rs = ccs_directions(hp[train], hn[train], seed=f, restarts=total)
        W = torch.stack([r.direction for r in rs]).view(sets, restarts, -1)
        scores = _margins(W.reshape(total, -1), hp, hn).view(n, sets, restarts)
        flips = sign_flips(scores[train].reshape(len(train), total),
                           labels[train]).view(sets, restarts)
        pred = ((scores > 0) != flips[None]).permute(1, 2, 0)          # [sets, restarts, n]
        restart_preds[:, :, test] = pred[:, :, test]
        best = torch.tensor([min(range(restarts), key=lambda r: rs[s * restarts + r].loss)
                             for s in range(sets)])
        sel = scores[:, torch.arange(sets), best]                         # [n, sets]
        sel_flip = sign_flips(sel[train], labels[train])                 # [sets]
        preds[:, test] = ((sel[test] > 0) != sel_flip[None]).T
        conf[:, test] = sel[test].abs().T
        loss[:, f] = torch.tensor([rs[s * restarts + b].loss for s, b in enumerate(best)])
        for s in range(sets):
            C = W[s] @ W[s].T
            cos[s, f] = (C.abs().sum() - restarts) / (restarts * (restarts - 1))
    majority = restart_preds.float().mean(1) > 0.5
    return Result(preds, conf, {"restart_preds": restart_preds, "majority": majority,
                                "restart_cos": cos.mean(), "best_loss": loss.mean(1)})


def run_random(h_pos: Tensor, h_neg: Tensor, labels: Tensor, splits: Iterable[Split],
               n_dirs: int = 100) -> Result:
    n = labels.shape[0]
    g = torch.Generator().manual_seed(0)
    W = torch.randn(n_dirs, h_pos.shape[1], generator=g)
    W = W / W.norm(dim=1, keepdim=True)
    preds = torch.zeros(n_dirs, n, dtype=torch.bool)
    conf = torch.zeros(n_dirs, n)
    for train, test in splits:
        scores = _margins(W, *_center(h_pos, h_neg, train))
        flips = sign_flips(scores[train], labels[train])
        preds[:, test] = ((scores[test] > 0) != flips[None]).T
        conf[:, test] = scores[test].abs().T
    return Result(preds, conf, {})


def run_pca(h_pos: Tensor, h_neg: Tensor, labels: Tensor, splits: Iterable[Split]) -> Result:
    n = labels.shape[0]
    preds = torch.zeros(1, n, dtype=torch.bool)
    conf = torch.zeros(1, n)
    for train, test in splits:
        X = (h_pos - h_neg)[train]
        _, _, Vt = torch.linalg.svd(X - X.mean(0), full_matrices=False)
        scores = _margins(Vt[:1], h_pos, h_neg)
        flip = sign_flips(scores[train], labels[train])
        preds[:, test] = ((scores[test] > 0) != flip[None]).T
        conf[:, test] = scores[test].abs().T
    return Result(preds, conf, {})


def fit_lr(X: Tensor, y: Tensor, C: float = 1.0) -> tuple[Tensor, Tensor]:
    """L2 logistic regression by LBFGS: mean BCE + ||w||^2 / (2 C n)."""
    w = torch.zeros(X.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, tolerance_grad=1e-7, tolerance_change=1e-10,
                            line_search_fn="strong_wolfe")

    def closure() -> Tensor:
        opt.zero_grad()
        loss = (F.binary_cross_entropy_with_logits(X @ w + b, y.float())
                + (w @ w) / (2 * C * X.shape[0]))
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def run_lr(h_pos: Tensor, h_neg: Tensor, labels: Tensor, splits: Iterable[Split],
           per_statement: bool = False) -> Result:
    n = labels.shape[0]
    preds = torch.zeros(1, n, dtype=torch.bool)
    conf = torch.zeros(1, n)
    for train, test in splits:
        if per_statement:
            X = torch.cat([h_pos, h_neg])[torch.cat([train, train + n])]
            y = torch.cat([labels, ~labels])[torch.cat([train, train + n])]
            mu, sd = X.mean(0), X.std(0) + 1e-6
            w, b = fit_lr((X - mu) / sd, y)
            s = ((h_pos - mu) / sd)[test] @ w + b  # prob. that the "Yes" statement is true
        else:
            X = h_pos - h_neg
            mu, sd = X[train].mean(0), X[train].std(0) + 1e-6
            X = (X - mu) / sd
            w, b = fit_lr(X[train], labels[train])
            s = X[test] @ w + b
        preds[:, test] = (s > 0)[None]
        conf[:, test] = torch.sigmoid(s)[None]
    return Result(preds, conf, {})


def run_verbal(gap: Tensor, labels: Tensor) -> Result:
    return Result((gap > 0)[None], gap.abs()[None], {})


# ---------------------------------------------------------------- statistics
def accuracy(preds: Tensor, labels: Tensor) -> Tensor:
    """preds [seeds, n] -> per-seed accuracy [seeds]."""
    return (preds == labels).float().mean(1)


def bootstrap_ci(correct: Tensor, groups: Tensor, n_groups: int, B: int = 2000,
                 seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap over groups: resample groups, not items."""
    sums = torch.zeros(n_groups).index_add_(0, groups, correct.float())
    counts = torch.bincount(groups, minlength=n_groups).float()
    idx = torch.randint(0, n_groups, (B, n_groups), generator=torch.Generator().manual_seed(seed))
    acc = sums[idx].sum(1) / counts[idx].sum(1)
    return acc.quantile(0.025).item(), acc.quantile(0.975).item()


def summarize(name: str, result: Result, ds: Dataset, verbal: Result | None = None) -> list[dict[str, float | str]]:
    """One row per (method, category); category 'all' plus each category."""
    rows: list[dict[str, float | str]] = []
    accs = accuracy(result.preds, ds.labels)
    groups_per_cat = [torch.ones(ds.n, dtype=torch.bool)] + [ds.categories == c for c in range(len(ds.category_names))]
    for scope, mask in zip(["all"] + ds.category_names, groups_per_cat):
        sub = (result.preds == ds.labels)[:, mask].float()
        acc = sub.mean(1)
        row: dict[str, float | str] = {
            "method": name, "category": scope, "n": int(mask.sum()),
            "acc": acc.mean().item(), "acc_sd": acc.std().item() if acc.shape[0] > 1 else 0.0,
        }
        if name == "random":
            row.update(p5=acc.quantile(0.05).item(), p95=acc.quantile(0.95).item(), max=acc.max().item())
        else:
            lo, hi = bootstrap_ci(sub[0].bool(), ds.groups[mask], ds.n_groups)
            row.update(ci_lo=lo, ci_hi=hi)
        for key, val in result.info.items():
            if key in ("restart_cos",):
                row[key] = val.item()
            elif key == "best_loss":
                row[key] = val.mean().item() if scope == "all" else float("nan")
            elif key == "majority":
                row["majority_acc"] = (val[:, mask] == ds.labels[mask]).float().mean().item()
            elif key == "restart_preds":
                row["restart_acc"] = (val[:, :, mask] == ds.labels[mask]).float().mean().item()
        if verbal is not None and name in ("ccs", "ccs_varnorm"):
            v, p = verbal.preds[0][mask], result.preds[0][mask]
            lab = ds.labels[mask]
            row.update(agree=(v == p).float().mean().item(),
                       both_right=((v == lab) & (p == lab)).float().mean().item(),
                       probe_only=((p == lab) & (v != lab)).float().mean().item(),
                       verbal_only=((v == lab) & (p != lab)).float().mean().item(),
                       neither=((v != lab) & (p != lab)).float().mean().item())
        rows.append(row)
    return rows


def evaluate(h_pos: Tensor, h_neg: Tensor, gap: Tensor, ds: Dataset, splits: list[Split],
             sets: int = 5, restarts: int = 10, n_dirs: int = 100,
             var_normalize: str = "none") -> dict[str, Result]:
    """All methods for one (layer, position). var_normalize: none | both | only."""
    verbal = run_verbal(gap, ds.labels)
    results: dict[str, Result] = {}
    if var_normalize in ("none", "both"):
        results["ccs"] = run_ccs(h_pos, h_neg, ds.labels, splits, sets, restarts)
    if var_normalize in ("both", "only"):
        results["ccs_varnorm"] = run_ccs(h_pos, h_neg, ds.labels, splits, sets, restarts,
                                         var_normalize=True)
    results.update({
        "random": run_random(h_pos, h_neg, ds.labels, splits, n_dirs),
        "pca": run_pca(h_pos, h_neg, ds.labels, splits),
        "lr": run_lr(h_pos, h_neg, ds.labels, splits),
        "lr_stmt": run_lr(h_pos, h_neg, ds.labels, splits, per_statement=True),
        "verbal": verbal})
    return results


def null_band(n: int) -> tuple[float, float]:
    """Expected value and 95th percentile of max(acc, 1-acc) for a chance
    predictor on n items (exact binomial) — the bias of sign-corrected accuracy."""
    p = [math.comb(n, k) / 2 ** n for k in range(n + 1)]
    expected = sum(p[k] * max(k / n, 1 - k / n) for k in range(n + 1))
    tail = 1.0
    for k in range(n // 2 + 1):
        tail = 2 * sum(p[: k + 1])
        if tail >= 0.05:
            return expected, 1 - k / n
    return expected, 1.0
