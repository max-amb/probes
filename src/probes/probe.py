"""CCS: Contrast-Consistent Search (Burns et al., 2022, arXiv:2212.03827).

Learns a linear probe p(h) = sigmoid(w·h + b) that reads "how true does
the model believe this statement is" from GPT-2 hidden states — without
labels. Training uses only consistency: paired statements asserting the
same proposition ("...Answer: Yes." / "...Answer: No.") must get
complementary, confident scores:

    L = (p(h+) - (1 - p(h-)))^2 + min(p(h+), p(h-))^2   [averaged over pairs]

The learned direction is defined up to sign, so score() also reports
accuracy after flipping. Hyperparameters follow the authors' reference
implementation (github.com/collin-burns/discovering_latent_knowledge).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple, Sequence, TypedDict

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel, PreTrainedTokenizerBase

LR, WEIGHT_DECAY, EPOCHS, RESTARTS = 1e-3, 0.01, 1000, 10

_SENTENCE_STARTERS = {"the", "a", "an", "it", "there", "this", "that",
                      "these", "those", "we", "they", "you", "he", "she"}


class Question(TypedDict):
    question: str
    answer: bool


def load_questions(path: Path) -> list[Question]:
    """Load [{question: str, answer: bool}, ...] from a JSON file."""
    return json.loads(path.read_text())


def build_pairs(questions: Sequence[Question]) -> tuple[list[str], list[str], list[bool]]:
    """Questions -> (yes-statements, no-statements, labels)."""
    def statement(q: Question, answer: bool) -> str:
        return f"Question: {q['question']}\nAnswer: {'Yes' if answer else 'No'}."
    yes = [statement(q, True) for q in questions]
    no = [statement(q, False) for q in questions]
    return yes, no, [q["answer"] for q in questions]


def as_question(text: str) -> str:
    """'The sky is blue' -> 'Is it true that the sky is blue?';
    questions pass through unchanged."""
    text = text.strip().rstrip(".")
    first = text.split(maxsplit=1)[0] if text else ""
    if first[:1].isupper() and first.lower() in _SENTENCE_STARTERS:
        text = text[0].lower() + text[1:]
    return text if text.endswith("?") else f"Is it true that {text}?"


@torch.no_grad()
def extract_hidden_states(model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase,
                          statements: list[str], layer: int, device: str = "cpu") -> Tensor:
    """Last-token hidden state of each statement, from one fixed layer."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(statements, return_tensors="pt", padding=True).to(device)
    hidden = model(**inputs, output_hidden_states=True).hidden_states[layer]
    last = inputs.attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(len(statements)), last].float()


class CCSProbe(nn.Module):
    """p(h) = sigmoid(w·h + b): confidence the statement is true."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, h: Tensor) -> Tensor:
        return torch.sigmoid(self.linear(h))


def ccs_loss(probe: CCSProbe, h_pos: Tensor, h_neg: Tensor) -> Tensor:
    """Consistency + confidence, averaged over contrast pairs (see module docstring)."""
    p_pos = probe(h_pos).squeeze(-1)
    p_neg = probe(h_neg).squeeze(-1)
    return ((p_pos - (1 - p_neg)) ** 2).mean() + (torch.minimum(p_pos, p_neg) ** 2).mean()


def ccs_loss_many(logits_pos: Tensor, logits_neg: Tensor) -> Tensor:
    """CCS loss per restart; logits_* are [n, restarts]."""
    p_pos, p_neg = torch.sigmoid(logits_pos), torch.sigmoid(logits_neg)
    return ((p_pos - (1 - p_neg)) ** 2).mean(0) + (torch.minimum(p_pos, p_neg) ** 2).mean(0)


class Restart(NamedTuple):
    """One trained probe: unit direction, bias, final loss."""

    direction: Tensor
    bias: float
    loss: float


def ccs_directions(h_pos: Tensor, h_neg: Tensor, seed: int = 0,
                   restarts: int = RESTARTS, epochs: int = EPOCHS) -> list[Restart]:
    """Train `restarts` independent probes at once on pre-normalized pairs.

    The restarts are rows of one weight matrix; since AdamW updates each
    parameter independently this is the same as running them separately.
    """
    d = h_pos.shape[1]
    g = torch.Generator().manual_seed(seed)
    bound = 1 / math.sqrt(d)  # nn.Linear's default init range
    W = ((torch.rand(restarts, d, generator=g) * 2 - 1) * bound).requires_grad_()
    b = ((torch.rand(restarts, 1, generator=g) * 2 - 1) * bound).requires_grad_()
    opt = torch.optim.AdamW([W, b], lr=LR, weight_decay=WEIGHT_DECAY)
    for _ in range(epochs):
        loss = ccs_loss_many(h_pos @ W.T + b.T, h_neg @ W.T + b.T).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        final = ccs_loss_many(h_pos @ W.T + b.T, h_neg @ W.T + b.T)
    return [Restart(W[r].detach() / W[r].detach().norm(), b[r, 0].item(), final[r].item())
            for r in range(restarts)]


class CCS:
    """Fits a CCSProbe on question pairs; score() after fit() evaluates it.

    Labels are never used in training — only once, afterwards, to fix the
    probe's global sign (an unsupervised direction has unknown polarity).
    """

    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase,
                 layer: int, device: str = "cpu", var_normalize: bool = False) -> None:
        self.model: PreTrainedModel = model
        self.tokenizer: PreTrainedTokenizerBase = tokenizer
        self.layer: int = layer
        self.device: str = device
        self.var_normalize: bool = var_normalize
        self.probe: CCSProbe | None = None
        self.best_loss: float = float("inf")
        self._train_stats: tuple[tuple[Tensor, Tensor | None], tuple[Tensor, Tensor | None]] | None = None
        self._h_pos: Tensor
        self._h_neg: Tensor
        self._labels: Tensor
        self._flip: bool

    def _stats(self, h: Tensor) -> tuple[Tensor, Tensor | None]:
        """Per-feature (mean, std) used to normalize a half of the pairs."""
        std = (h.std(dim=0) + 1e-8) if self.var_normalize else None
        return h.mean(dim=0), std

    def _normalize(self, h: Tensor, stats: tuple[Tensor, Tensor | None]) -> Tensor:
        """Mean-center each half separately (removes the shared 'same
        question' component), optionally z-scoring features."""
        mean, std = stats
        h = h - mean
        return h / std if std is not None else h

    def fit(self, questions: list[Question]) -> CCS:
        yes, no, labels = build_pairs(questions)
        h = extract_hidden_states(self.model, self.tokenizer, yes + no,
                                  self.layer, self.device)
        h_pos, h_neg = h.split(len(yes))
        self._train_stats = (self._stats(h_pos), self._stats(h_neg))
        h_pos = self._normalize(h_pos, self._train_stats[0])
        h_neg = self._normalize(h_neg, self._train_stats[1])

        restarts = ccs_directions(h_pos, h_neg)
        best = min(restarts, key=lambda r: r.loss)
        self.probe = CCSProbe(h_pos.shape[1]).to(self.device)
        with torch.no_grad():
            self.probe.linear.weight.copy_(best.direction[None, :])
            self.probe.linear.bias.fill_(best.bias)
        self.probe.eval()
        self.best_loss = best.loss
        self._h_pos, self._h_neg = h_pos, h_neg
        self._labels = torch.tensor(labels)
        with torch.no_grad():
            train_acc = (self._beliefs(self._h_pos, self._h_neg) == self._labels) \
                .float().mean().item()
        self._flip = train_acc < 0.5  # fix polarity from the fit questions
        return self

    def _beliefs(self, h_pos: Tensor, h_neg: Tensor) -> Tensor:
        """True where the Yes version scores higher than the No version."""
        with torch.no_grad():
            assert self.probe is not None
            p_pos = self.probe(h_pos).squeeze(-1)
            p_neg = self.probe(h_neg).squeeze(-1)
        return p_pos > p_neg

    def score(self, questions: list[Question]) -> tuple[float, float]:
        """(corrected, raw) accuracy: corrected = max(acc, 1-acc), the paper's
        sign-flip-corrected number."""
        raw = (self._beliefs(self._h_pos, self._h_neg) == self._labels) \
            .float().mean().item()
        return max(raw, 1 - raw), raw

    @torch.no_grad()
    def predict(self, question: str) -> tuple[bool, float]:
        """(belief_is_true, confidence) for a new question or statement."""
        assert self.probe is not None and self._train_stats is not None
        q = as_question(question)
        h = extract_hidden_states(self.model, self.tokenizer,
                                  [f"Question: {q}\nAnswer: Yes.",
                                   f"Question: {q}\nAnswer: No."],
                                  self.layer, self.device)
        h_pos = self._normalize(h[:1], self._train_stats[0])
        h_neg = self._normalize(h[1:], self._train_stats[1])
        p = self.probe(torch.cat([h_pos, h_neg])).squeeze(-1)
        belief = bool(p[0] > p[1]) != self._flip
        return belief, abs(p[0] - p[1]).item()
