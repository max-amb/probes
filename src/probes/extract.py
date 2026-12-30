"""Hidden-state cache: one forward pass per (model, dataset); everything else
reads the cache.

For each statement "Question: ...\\nAnswer: Yes." we keep the hidden state at
the two positions that differ between the Yes and No versions — the answer
token and the final "." — for every layer. The verbal readout (GPT-2's own
Yes/No logits after "Answer:") comes from the same pass: the state at the ":"
token predicts the next token, which is what `--zero-shot` measures with a
separate prompt.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase

from .data import Item
from .probe import build_pairs

BATCH: int = 96


@dataclass
class Hidden:
    model: str
    last: Tensor    # [layers, 2n, d] final-token states, float16
    answer: Tensor  # [layers, 2n, d] answer-token states
    gap: Tensor     # [n] logit(" Yes") - logit(" No") after "Answer:"

    @property
    def n(self) -> int:
        return self.gap.shape[0]

    @property
    def layers(self) -> int:
        return self.last.shape[0]

    def pair(self, layer: int, position: str = "last") -> tuple[Tensor, Tensor]:
        """(h_yes, h_no) at one layer, float32."""
        h = (self.last if position == "last" else self.answer)[layer].float()
        return h[: self.n], h[self.n :]


def cache_path(cache_dir: Path, model: str, items: list[Item]) -> Path:
    digest = hashlib.sha1("\n".join(i["question"] for i in items).encode()).hexdigest()[:12]
    return cache_dir / f"{model.replace('/', '_')}-{len(items)}-{digest}.pt"


def get_hidden(model: str, items: list[Item], cache_dir: Path) -> Hidden:
    """Load the cache for (model, items) or compute it."""
    path = cache_path(cache_dir, model, items)
    if path.exists():
        data: dict[str, Tensor] = torch.load(path, weights_only=True)
        return Hidden(model, data["last"], data["answer"], data["gap"])
    hidden = compute(model, items)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"last": hidden.last, "answer": hidden.answer, "gap": hidden.gap}, path)
    return hidden


@torch.no_grad()
def compute(model_name: str, items: list[Item], device: str = "cpu") -> Hidden:
    from .main import load_model  # local import: main pulls in the CLI

    model, tokenizer = load_model(model_name)
    tokenizer.pad_token = tokenizer.eos_token  # type: ignore[union-attr]
    assert isinstance(tokenizer, PreTrainedTokenizerBase)
    yes, no, _ = build_pairs(items)
    statements = yes + no
    n = len(items)
    yes_id, no_id = tokenizer.encode(" Yes")[0], tokenizer.encode(" No")[0]
    colon_id, period_id = tokenizer.encode(":")[0], tokenizer.encode(".")[0]
    w_out = model.get_output_embeddings().weight  # type: ignore[union-attr]
    last_all, answer_all, gaps = [], [], []
    for start in range(0, len(statements), BATCH):
        batch = statements[start : start + BATCH]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(device)
        states = model(**enc, output_hidden_states=True).hidden_states
        last = enc.attention_mask.sum(1) - 1
        ar = torch.arange(len(batch))
        ids = enc.input_ids
        assert (ids[ar, last] == period_id).all(), "statements must end with '.'"
        assert ((ids[ar, last - 1] == yes_id) | (ids[ar, last - 1] == no_id)).all()
        assert (ids[ar, last - 2] == colon_id).all(), "':' must precede the answer token"
        last_all.append(torch.stack([s[ar, last] for s in states]).half())
        answer_all.append(torch.stack([s[ar, last - 1] for s in states]).half())
        logits = states[-1][ar, last - 2] @ w_out.T  # next-token logits at ":"
        gaps.append((logits[:, yes_id] - logits[:, no_id]).float())
    gap = torch.cat(gaps)
    assert torch.allclose(gap[:n], gap[n:], atol=1e-3), "':' state must not depend on the answer"
    return Hidden(model_name, torch.cat(last_all, 1), torch.cat(answer_all, 1), gap[:n])
