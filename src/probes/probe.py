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

import json

import torch
import torch.nn as nn

LR, WEIGHT_DECAY, EPOCHS, RESTARTS = 1e-3, 0.01, 1000, 10

_SENTENCE_STARTERS = {"the", "a", "an", "it", "there", "this", "that",
                      "these", "those", "we", "they", "you", "he", "she"}


def load_questions(path) -> list[dict]:
    """Load [{question: str, answer: bool}, ...] from a JSON file."""
    return json.loads(path.read_text())


def build_pairs(questions: list[dict]):
    """Questions -> (yes-statements, no-statements, labels)."""
    def statement(q, answer):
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
def extract_hidden_states(model, tokenizer, statements, layer: int, device: str = "cpu"):
    """Last-token hidden state of each statement, from one fixed layer."""
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(statements, return_tensors="pt", padding=True).to(device)
    hidden = model(**inputs, output_hidden_states=True).hidden_states[layer]
    last = inputs.attention_mask.sum(dim=1) - 1
    return hidden[torch.arange(len(statements)), last].float()


class CCSProbe(nn.Module):
    """p(h) = sigmoid(w·h + b): confidence the statement is true."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(h))


def ccs_loss(probe: CCSProbe, h_pos: torch.Tensor, h_neg: torch.Tensor) -> torch.Tensor:
    """Consistency + confidence, averaged over contrast pairs (see module docstring)."""
    p_pos = probe(h_pos).squeeze(-1)
    p_neg = probe(h_neg).squeeze(-1)
    return ((p_pos - (1 - p_neg)) ** 2).mean() + (torch.minimum(p_pos, p_neg) ** 2).mean()


class CCS:
    """Fits a CCSProbe on question pairs; score() after fit() evaluates it.

    Labels are never used in training — only once, afterwards, to fix the
    probe's global sign (an unsupervised direction has unknown polarity).
    """

    def __init__(self, model, tokenizer, layer: int, device: str = "cpu",
                 var_normalize: bool = False):
        self.model, self.tokenizer = model, tokenizer
        self.layer, self.device = layer, device
        self.var_normalize = var_normalize
        self.probe, self.best_loss = None, None
        self._train_stats = None  # (mean, std) per half, fit-time, reused in predict

    def _normalize(self, h: torch.Tensor, stats) -> torch.Tensor:
        """Mean-center each half separately (removes the shared 'same
        question' component), optionally z-scoring features."""
        mean, std = stats
        h = h - mean
        return h / std if std is not None else h

    def _stats(self, h: torch.Tensor):
        std = (h.std(dim=0) + 1e-8) if self.var_normalize else None
        return h.mean(dim=0), std

    def fit(self, questions: list[dict]) -> "CCS":
        yes, no, labels = build_pairs(questions)
        h = extract_hidden_states(self.model, self.tokenizer, yes + no,
                                  self.layer, self.device)
        h_pos, h_neg = h.split(len(yes))
        self._train_stats = (self._stats(h_pos), self._stats(h_neg))
        h_pos = self._normalize(h_pos, self._train_stats[0])
        h_neg = self._normalize(h_neg, self._train_stats[1])

        best_loss, best_state = float("inf"), None
        for restart in range(RESTARTS):
            torch.manual_seed(restart)
            probe = CCSProbe(h_pos.shape[1]).to(self.device)
            opt = torch.optim.AdamW(probe.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            for _ in range(EPOCHS):
                loss = ccs_loss(probe, h_pos, h_neg)
                opt.zero_grad()
                loss.backward()
                opt.step()
            if loss.item() < best_loss:
                best_loss = loss.item()
                best_state = {k: v.clone() for k, v in probe.state_dict().items()}

        self.probe = CCSProbe(h_pos.shape[1]).to(self.device)
        self.probe.load_state_dict(best_state)
        self.probe.eval()
        self.best_loss = best_loss
        self._h_pos, self._h_neg = h_pos, h_neg
        self._labels = torch.tensor(labels)
        with torch.no_grad():
            train_acc = (self._beliefs(self._h_pos, self._h_neg) == self._labels) \
                .float().mean().item()
        self._flip = train_acc < 0.5  # fix polarity from the fit questions
        return self

    def _beliefs(self, h_pos: torch.Tensor, h_neg: torch.Tensor) -> torch.Tensor:
        """True where the Yes version scores higher than the No version."""
        with torch.no_grad():
            p_pos = self.probe(h_pos).squeeze(-1)
            p_neg = self.probe(h_neg).squeeze(-1)
        return p_pos > p_neg

    def score(self, questions: list[dict]) -> tuple[float, float]:
        """(corrected, raw) accuracy: corrected = max(acc, 1-acc), the paper's
        sign-flip-corrected number."""
        raw = (self._beliefs(self._h_pos, self._h_neg) == self._labels) \
            .float().mean().item()
        return max(raw, 1 - raw), raw

    @torch.no_grad()
    def predict(self, question: str) -> tuple[bool, float]:
        """(belief_is_true, confidence) for a new question or statement."""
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
