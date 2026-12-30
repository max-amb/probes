"""Verbal readout under different prompts: does GPT-2's yes-bias explain its chance accuracy?

For each model, computes P(' Yes') vs P(' No') (next-token logits after the prompt) under
several prompt formats and reports accuracy, fraction answered 'Yes', and ECE. These are
behaviour, not probes: no fitting, so every item is scored directly. Formats run in parallel
worker processes that share the parent-loaded model (copy-on-write).

    python -m probes.verbal --models gpt2 gpt2-medium gpt2-large --out results/verbal-prompts
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .data import Item, load_items
from .eval import bootstrap_ci, encode
from .run import ROOT

FEWSHOT = (
    "Question: Is Paris the capital of France?\nAnswer: Yes\n"
    "Question: Is London the capital of Japan?\nAnswer: No\n"
    "Question: Is water composed of hydrogen and oxygen?\nAnswer: Yes\n"
    "Question: Is the Moon made of cheese?\nAnswer: No\n"
)
FORMATS: dict[str, Any] = {
    "zero_shot (Question/Answer)": lambda q: f"Question: {q}\nAnswer:",
    "few_shot 4-shot": lambda q: FEWSHOT + f"Question: {q}\nAnswer:",
    "instructed yes/no": lambda q: f"Answer the question with Yes or No.\nQuestion: {q}\nAnswer:",
    "true_or_false": lambda q: f"Is the following statement true or false? Answer Yes or No.\n{q}\nAnswer:",
    "bare_question": lambda q: f"{q}\nAnswer:",
}

MODEL: PreTrainedModel | None = None
TOK: PreTrainedTokenizerBase | None = None
ITEMS: list[Item] = []
MODEL_NAME: str = ""


def score_format(fmt_name: str) -> dict[str, Any]:
    assert MODEL is not None and TOK is not None
    torch.set_num_threads(2)
    yes_id, no_id = TOK.encode(" Yes")[0], TOK.encode(" No")[0]
    prompts = [FORMATS[fmt_name](it["question"]) for it in ITEMS]
    gaps: list[float] = []
    w_out = MODEL.get_output_embeddings().weight  # type: ignore[union-attr]
    w_yn = torch.stack([w_out[yes_id], w_out[no_id]]).float()  # [2, d]: only " Yes"/" No" needed
    with torch.no_grad():
        for start in range(0, len(prompts), 64):
            batch = prompts[start : start + 64]
            enc = TOK(batch, return_tensors="pt", padding=True)
            states = MODEL(**enc, output_hidden_states=True).hidden_states  # type: ignore[operator]
            last = enc.attention_mask.sum(1) - 1
            ar = torch.arange(len(batch))
            lg = (states[-1][ar, last].float() @ w_yn.T)  # [batch, 2]
            gaps.extend((lg[:, 0] - lg[:, 1]).tolist())
    gap = torch.tensor(gaps)
    labels = torch.tensor([it["answer"] for it in ITEMS])
    groups, _ = encode([it["group"] for it in ITEMS])
    correct = (gap > 0) == labels
    lo, hi = bootstrap_ci(correct, groups, int(groups.max()) + 1)
    conf = torch.sigmoid(gap.abs())
    ece = 0.0
    for b in range(10):
        mask = (conf >= b / 10) & (conf < (b + 1) / 10 + (0.01 if b == 9 else 0.0))
        if mask.any():
            ece += mask.float().mean().item() * abs(correct[mask].float().mean().item() - conf[mask].mean().item())
    return {"model": MODEL_NAME, "prompt": fmt_name, "n": len(ITEMS),
            "acc": correct.float().mean().item(), "ci_lo": lo, "ci_hi": hi,
            "yes_rate": (gap > 0).float().mean().item(), "mean_logit_gap": gap.mean().item(), "ece": ece}


def main() -> None:
    global MODEL, TOK, ITEMS, MODEL_NAME
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["gpt2", "gpt2-medium", "gpt2-large"])
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ITEMS = load_items(ROOT / "data" / "templates.json")
    args.out.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("fork")
    all_rows: list[dict[str, Any]] = []
    for model_name in args.models:
        out_file = args.out / f"{model_name}.csv"
        if out_file.exists():
            continue
        from .main import load_model

        MODEL_NAME = model_name
        MODEL, TOK = load_model(model_name)
        TOK.pad_token = TOK.eos_token  # type: ignore[union-attr]
        rows: list[dict[str, Any]] = []
        with ctx.Pool(args.workers) as pool:
            for r in pool.imap(score_format, list(FORMATS)):
                rows.append(r)
                print(f"{r['model']:12s} {r['prompt']:32s} acc {r['acc']:.1%}  yes-rate {r['yes_rate']:.0%}  "
                      f"ECE {r['ece']:.3f}", flush=True)
        keys = list(rows[0].keys())
        with out_file.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        del MODEL
        MODEL = None
        print(f"wrote {out_file}", flush=True)
    for p in sorted(args.out.glob("*.csv")):
        all_rows += list(csv.DictReader(p.open()))
    keys = sorted({k for r in all_rows for k in r})
    with (args.out / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"wrote {args.out} ({len(all_rows)} rows)")


if __name__ == "__main__":
    main()
