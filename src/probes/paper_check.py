"""Faithfulness check: implement the CCS recipe exactly as specified in Burns et al. (2022)
(paper text, arXiv:2212.03827v2 §2.2, §3.1, Appendix G) and in the reference repo code
(github.com/collin-burns/discovering_latent_knowledge, CCS.ipynb / evaluate.py), and run them
side by side with our pipeline's recipe on cached hidden states.

Per dataset (category), on 60/40 splits (group-disjoint to avoid twins), at the layer where
supervised LR is best for that dataset, we compare:

  ours_lr1e3          our recipe: lr 1e-3, wd 0.01, default init, mean-center, linear
  paper_lr0.01_unit   paper text: lr 0.01 (wd default 0.01), theta unit-norm incl. bias, mean-center
                              + divide by mean-norm*sqrt(d), linear
  ref_code_linear     reference code with --linear: lr 1e-3, wd 0.01, mean-center, test self-centering,
                              max(acc, 1-acc) on test
  ref_code_mlp        reference evaluate.py actual default: MLP(hidden 100, ReLU), same as above

Each run reports both the paper's metric (max(acc,1-acc) on test, sign chosen on test) and our honest
metric (sign fixed on train, raw accuracy on test). Supervised LR is run on the same splits as a ceiling.

Also verifies our loss function equals the paper's equation and the reference get_loss numerically.

    python -m probes.paper_check --models gpt2 gpt2-medium gpt2-large --out results/paper_check
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn

from .eval import bootstrap_ci, fit_lr
from .extract import Hidden, get_hidden
from .run import ROOT, Dataset, load_dataset


# ------------------------------------------------------------------ reference transcriptions
def reference_get_loss(p0: Tensor, p1: Tensor) -> Tensor:
    """Verbatim transcription of CCS.ipynb get_loss (input shape (n,) after squeeze)."""
    informative_loss = (torch.min(p0, p1) ** 2).mean(0)
    consistent_loss = ((p0 - (1 - p1)) ** 2).mean(0)
    return informative_loss + consistent_loss


def paper_loss_terms(p_pos: Tensor, p_neg: Tensor) -> Tensor:
    """Paper §2.2 verbatim: (1/n) sum_i [ L_consistency_i + L_confidence_i ], single probe, 1-D tensors."""
    l_cons = (p_pos - (1 - p_neg)) ** 2
    l_conf = torch.minimum(p_pos, p_neg) ** 2
    return (l_cons + l_conf).sum() / p_pos.shape[0]


def our_loss_from_probs(p_pos: Tensor, p_neg: Tensor) -> Tensor:
    """What probes.probe.ccs_loss_many computes."""
    return ((p_pos - (1 - p_neg)) ** 2).mean(-1) + (torch.minimum(p_pos, p_neg) ** 2).mean(-1)


# ------------------------------------------------------------------ paper / reference recipe
@dataclass(frozen=True)
class Recipe:
    name: str
    lr: float
    wd: float
    unit_init: bool          # unit-norm init on theta (with bias folded in via appended 1s)
    scale: str               # 'none' | 'paper' (divide by mean norm * sqrt(d)) | 'std'
    test_self_center: bool   # reference normalizes test with test's own mean/std
    mlp: bool                # reference MLP(hidden 100, ReLU)
    ensemble_prompts: bool = False  # train on paraphrase templates together (per-prompt normalization)


def normalize_half(h: Tensor, mean: Tensor, std: Tensor | None, scale: str, d: int) -> Tensor:
    x = h - mean
    if scale == "paper":
        norm_scale = (h.norm(dim=1).mean() * (d ** 0.5)).clamp_min(1e-8)  # paper G.1: mean norm of {phi(x+)} * sqrt(d)
        x = x / norm_scale
    elif scale == "std":
        x = x / (std if std is not None else (h.std(0) + 1e-8))
    return x


class MLPProbe(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d, 100)
        self.linear2 = nn.Linear(100, 1)

    def forward(self, x: Tensor) -> Tensor:
        return torch.sigmoid(self.linear2(F.relu(self.linear1(x))))


def fit_and_score(recipe: Recipe, hp_tr: Tensor, hn_tr: Tensor, y_tr: Tensor,
                  hp_te: Tensor, hn_te: Tensor, y_te: Tensor,
                  seed: int, restarts: int = 10, epochs: int = 1000) -> dict[str, float]:
    d = hp_tr.shape[1]
    mp, mn = hp_tr.mean(0), hn_tr.mean(0)
    sp = hp_tr.std(0, unbiased=False) + 1e-8 if recipe.scale == "std" else None
    sn = hn_tr.std(0, unbiased=False) + 1e-8 if recipe.scale == "std" else None
    tp = normalize_half(hp_tr, mp, sp, recipe.scale, d)
    tn = normalize_half(hn_tr, mn, sn, recipe.scale, d)
    if recipe.test_self_center:
        ep = normalize_half(hp_te, hp_te.mean(0), hp_te.std(0, unbiased=False) + 1e-8 if recipe.scale == "std" else None, recipe.scale, d)
        en = normalize_half(hn_te, hn_te.mean(0), hn_te.std(0, unbiased=False) + 1e-8 if recipe.scale == "std" else None, recipe.scale, d)
    else:
        ep = normalize_half(hp_te, mp, sp, recipe.scale, d)
        en = normalize_half(hn_te, mn, sn, recipe.scale, d)

    best_loss = float("inf")
    best_model: nn.Module | None = None
    for r in range(restarts):
        torch.manual_seed(seed * 1000 + r)
        if recipe.mlp:
            model: nn.Module = MLPProbe(d)
        elif recipe.unit_init:
            theta = torch.randn(d + 1)
            theta = theta / theta.norm()
            lin = nn.Linear(d, 1)
            with torch.no_grad():
                lin.weight.copy_(theta[:d][None])
                lin.bias.copy_(theta[d:])
            model = nn.Sequential(lin, nn.Sigmoid())
        else:
            model = nn.Sequential(nn.Linear(d, 1), nn.Sigmoid())
        opt = torch.optim.AdamW(model.parameters(), lr=recipe.lr, weight_decay=recipe.wd)
        for _ in range(epochs):
            p0 = model(tp).squeeze(-1)
            p1 = model(tn).squeeze(-1)
            loss = reference_get_loss(p0, p1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_model = model

    assert best_model is not None
    best_model.eval()
    with torch.no_grad():
        tr_pt = 0.5 * (best_model(tp).squeeze(-1) + (1 - best_model(tn).squeeze(-1)))
        te_pt = 0.5 * (best_model(ep).squeeze(-1) + (1 - best_model(en).squeeze(-1)))
    # positive label convention: y=1 means answer is Yes -> x+ ("Yes") is true -> p_tilde large is Yes.
    # (sign is resolved anyway, so global inversion only swaps accuracy with 1-accuracy.)
    tr_correct = (tr_pt > 0.5) == y_tr
    te_correct = (te_pt > 0.5) == y_te
    raw = float(te_correct.float().mean())
    honest = 1 - raw if float(tr_correct.float().mean()) < 0.5 else raw
    return {"acc_signcorrected_test": max(raw, 1 - raw), "acc_honest": honest,
            "loss": best_loss, "test_pos_rate": float((te_pt > 0.5).float().mean())}


RECIPES = [
    Recipe("ours_lr1e3", lr=1e-3, wd=0.01, unit_init=False, scale="none", test_self_center=False, mlp=False),
    Recipe("paper_lr0.01_unit", lr=0.01, wd=0.01, unit_init=True, scale="paper", test_self_center=False, mlp=False),
    Recipe("ref_code_linear", lr=1e-3, wd=0.01, unit_init=False, scale="none", test_self_center=True, mlp=False),
    Recipe("ref_code_mlp", lr=1e-3, wd=0.01, unit_init=False, scale="none", test_self_center=True, mlp=True),
]

DATA: Dataset
HIDDEN: Hidden


def eval_task(args: tuple[str, int, str, str]) -> list[dict[str, Any]]:
    """One (category, layer) task across 3 group-disjoint 60/40 splits for all recipes."""
    model_name, layer, cat, cat_group = args
    torch.set_num_threads(1)
    idx = (DATA.categories == DATA.category_names.index(cat)).nonzero().squeeze(1)
    y = DATA.labels[idx]
    h_pos_all, h_neg_all = HIDDEN.pair(layer, "last")
    hp, hn = h_pos_all[idx], h_neg_all[idx]
    # group-disjoint 60/40 splits
    g = DATA.groups[idx]
    uniq = g.unique()
    gmap = {int(u): i for i, u in enumerate(uniq)}
    gi = torch.tensor([gmap[int(v)] for v in g])
    rows: list[dict[str, Any]] = []
    for s in range(3):
        perm = torch.randperm(len(uniq), generator=torch.Generator().manual_seed(100 + s))
        ntr_g = int(0.6 * len(uniq))
        tr_groups = set(perm[:ntr_g].tolist())
        tr_mask = torch.tensor([int(v) in tr_groups for v in gi])
        te_mask = ~tr_mask
        if y[tr_mask].sum() == 0 or y[te_mask].sum() == 0:
            continue
        # supervised LR ceiling on pair differences (same centering as ours)
        hp_c = hp - hp[tr_mask].mean(0)
        hn_c = hn - hn[tr_mask].mean(0)
        X = (hp_c - hn_c)
        mu, sd = X[tr_mask].mean(0), X[tr_mask].std(0) + 1e-6
        w, b = fit_lr((X[tr_mask] - mu) / sd, y[tr_mask])
        with torch.no_grad():
            lr_pred = ((((X[te_mask] - mu) / sd) @ w + b) > 0)
            lr_te = float((lr_pred == y[te_mask]).float().mean())
        common = {"model": model_name, "category": cat, "layer": layer, "split": s,
                  "n_test": int(te_mask.sum()), "lr_acc": lr_te}
        for recipe in RECIPES:
            r = fit_and_score(recipe, hp[tr_mask], hn[tr_mask], y[tr_mask],
                              hp[te_mask], hn[te_mask], y[te_mask], seed=s, restarts=10, epochs=1000)
            rows.append(dict(common, recipe=recipe.name, **r))
    return rows


def check_losses() -> dict[str, float]:
    """Numerically confirm our loss == paper equation == reference get_loss."""
    torch.manual_seed(0)
    p = torch.rand(97, 10)  # 10 restarts
    q = torch.rand(97, 10)
    a = torch.stack([our_loss_from_probs(p[:, i], q[:, i]) for i in range(p.shape[1])])
    b = torch.stack([paper_loss_terms(p[:, i], q[:, i]) for i in range(p.shape[1])])
    ref = torch.stack([reference_get_loss(p[:, i], q[:, i]) for i in range(p.shape[1])])
    return {"max_abs_diff_paper_vs_ours": float((a - b).abs().max()),
            "max_abs_diff_ref_vs_ours": float((a - ref).abs().max())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["gpt2", "gpt2-medium", "gpt2-large"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    global DATA, HIDDEN
    loss_check = check_losses()
    print("loss equivalence check:", loss_check, flush=True)

    items, ds = load_dataset(argparse.Namespace(data="templates", split="group", split_seed=0, folds=5))
    DATA = ds
    cats = ds.category_names
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    for model_name in args.models:
        HIDDEN = get_hidden(model_name, items, ROOT / ".cache")
        # best LR layer per category, read from our saved CV summary.csv (method=lr, per-category rows)
        import csv as _csv
        summary_path = ROOT / "results" / "main" / model_name / "summary.csv"
        per_cat: dict[str, tuple[int, float]] = {}
        with summary_path.open() as f:
            for row in _csv.DictReader(f):
                if row["method"] == "lr" and row["category"] != "all" and row["position"] == "last":
                    cat, acc = row["category"], float(row["acc"])
                    if cat not in per_cat or acc > per_cat[cat][1]:
                        per_cat[cat] = (int(row["layer"]), acc)
        tasks: list[tuple[str, int, str, str]] = []
        for c, cat in enumerate(cats):
            best_l, best_acc = per_cat[cat]
            tasks.append((model_name, best_l, cat, str(c)))
            print(f"{model_name} {cat}: best LR layer {best_l} (CV acc {best_acc:.1%})", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            for rows in ex.map(eval_task, tasks):
                all_rows += rows
                print(f"  finished {rows[0]['category']}", flush=True)
        # write incrementally so partial runs survive
        keys = sorted({k for r in all_rows for k in r})
        with (args.out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(all_rows)
    (args.out / "loss_check.json").write_text(json.dumps(loss_check, indent=1))
    print(f"wrote {args.out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
