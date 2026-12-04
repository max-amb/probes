"""CCS: Contrast-Consistent Search (Burns et al., 2022, arXiv:2212.03827).

An UNSUPERVISED probe that finds where a language model encodes the
truth-value of a proposition in its activations — without ever seeing
labels during training.

The core idea
-------------
For a yes/no question, build two statements that assert opposite answers
("...Answer: Yes." vs "...Answer: No."). Run each through the model and
take the hidden state (residual-stream activation) at the FINAL token,
from ONE fixed transformer layer. The paper's hypothesis is that this
vector contains a linear feature encoding whether the model "believes"
the proposition. CCS searches for that direction with a tiny linear
probe p(h) = sigmoid(w . h + b) trained on a loss with two terms:

  1. Consistency   ( p(h+) - (1 - p(h-)) )^2
     The probe should read out the SAME belief from both statements, so
     its confidence in the "Yes" statement must be the complement of its
     confidence in the "No" statement. This kills probes that output a
     constant (0 or 1) for everything.

  2. Informative   min( p(h+), p(h-) )^2
     At least one of the two confidences should approach 0. Crucially,
     the degenerate "always 0.5" probe pays 0.25 here, so the only
     zero-loss solutions are confident AND complementary — the unsupervised
     analogue of learning the true/false decision boundary.

Because the loss never sees labels, the learned direction only defines
truth "up to sign": the probe may answer True for things the model
thinks are false. That is fixed afterwards by checking accuracy against
labels and flipping the sign if needed (the paper reports this
sign-flip-corrected accuracy).

Implementation follows the authors' reference implementation
(github.com/collin-burns/discovering_latent_knowledge, CCS.ipynb):
- hidden states are mean-centered separately for the "Yes" and "No"
  halves, so the probe cannot lean on surface features like the literal
  token "Yes" (which both halves share by construction);
- AdamW, lr 1e-3, weight_decay 0.01, 1000 full-batch epochs;
- 10 random restarts, keeping the run with the lowest final loss (the
  loss is non-convex, so restarts guard against bad minima).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

# Hyperparameters from the authors' reference implementation.
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
EPOCHS = 1000
RESTARTS = 10
DEFAULT_LAYER = 8  # middle-to-late layers carry the cleanest signal


def load_questions(path: Path) -> list[dict]:
    """Load [{question: str, answer: bool}, ...] from a JSON file."""
    with open(path) as f:
        return json.load(f)


def build_pairs(questions: list[dict]) -> tuple[list[str], list[str], list[bool]]:
    """Turn questions into (positive, negative) statement pairs.

    Returns (positive_statements, negative_statements, labels) where a
    label of True means the correct answer to the question is "Yes".
    """
    positive, negative, labels = [], [], []
    for q in questions:
        positive.append(f"Question: {q['question']}\nAnswer: Yes.")
        negative.append(f"Question: {q['question']}\nAnswer: No.")
        labels.append(q["answer"])
    return positive, negative, labels


@torch.no_grad()
def extract_hidden_states(
    model,
    tokenizer,
    statements: list[str],
    layer: int = DEFAULT_LAYER,
    device: str = "cpu",
) -> torch.Tensor:
    """Run statements through the model, return one hidden state each.

    We read the residual stream at the LAST real token of each statement
    (the paper found final-token activations carry the strongest
    propositional signal) from a single fixed layer. GPT-2 has no pad
    token, so we pad with EOS and use the attention mask to find each
    row's true final position.
    """
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    inputs = tokenizer(statements, return_tensors="pt", padding=True).to(device)
    # hidden_states[layer] is that layer's output; index 0 is embeddings.
    outputs = model(**inputs, output_hidden_states=True)
    hidden = outputs.hidden_states[layer]
    last_idx = inputs.attention_mask.sum(dim=1) - 1
    rows = torch.arange(len(statements), device=device)
    return hidden[rows, last_idx].float()


class CCSProbe(nn.Module):
    """The probe itself: a single linear map followed by a sigmoid.

    Output is the probe's "confidence that this statement is true".
    Two parameters per hidden dimension (w) plus a bias (b) — the entire
    learned object is one hyperplane through activation space.
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.linear(h))


# Sentence starters that read naturally mid-sentence after "Is it true
# that ..." (used when lowercasing a wrapped statement).
_COMMON_STARTERS = {
    "the", "a", "an", "it", "there", "this", "that", "these", "those",
    "we", "they", "you", "he", "she", "humans", "people", "water",
    "fire", "snow", "ice",
}


def as_question(text: str) -> str:
    """Best-effort conversion of a plain statement into a yes/no question.

    The probe was trained on the template 'Question: {q}\\nAnswer: Yes/No.',
    so feeding it a bare statement like 'The capital of France is London'
    puts off-distribution text in front of 'Answer: Yes/No.'. Wrapping it
    as 'Is it true that the capital of France is London?' keeps the input
    in the format the hidden states were learned on.
    """
    text = text.strip()
    if text.endswith("?"):
        return text
    words = text.split()
    if (
        words
        and words[0][0].isupper()
        and len(words[0]) > 1
        and words[0][1].islower()  # don't mangle acronyms like "IBM"
        and words[0].lower() in _COMMON_STARTERS
    ):
        text = text[0].lower() + text[1:]
    if text.endswith("."):
        text = text[:-1]
    return f"Is it true that {text}?"


def ccs_loss(
    probe: CCSProbe, h_pos: torch.Tensor, h_neg: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The unsupervised CCS objective (Eq. 2 in the paper).

    L = informative + consistency (each averaged over question pairs):

      consistency = mean ( p(h+) - (1 - p(h-)) )^2
        negation invariance: same belief, complementary confidences.

      informative = mean min( p(h+), p(h-) )^2
        confidence: the smaller of the two confidences should approach 0.
        The degenerate constant-0.5 probe pays 0.25 here.

    Both terms are needed: consistency alone admits constant-output
    probes, informative alone would be happy with (0, 0) — i.e. calling
    EVERYTHING false — which consistency rules out.
    """
    p_pos = probe(h_pos).squeeze(-1)
    p_neg = probe(h_neg).squeeze(-1)
    consistency = ((p_pos - (1.0 - p_neg)) ** 2).mean()
    informative = (torch.minimum(p_pos, p_neg) ** 2).mean()
    total = informative + consistency
    return total, consistency, informative


class CCS:
    """Extracts GPT-2 hidden states for question pairs and fits a probe.

    Usage:
        ccs = CCS(model, tokenizer)
        ccs.fit(questions)          # unsupervised: labels not used here
        acc = ccs.score(questions)  # labels used only to fix the sign
        pred, conf = ccs.predict("Is a cat a mammal?")
    """

    def __init__(
        self,
        model,
        tokenizer,
        layer: int = DEFAULT_LAYER,
        device: str = "cpu",
        var_normalize: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.layer = layer
        self.device = device
        self.var_normalize = var_normalize
        self.probe: CCSProbe | None = None
        self.best_loss: float | None = None
        # Per-half normalization stats saved at fit time and reused at
        # predict time, so new questions are mapped into the same space
        # the probe was trained on. (One mean per half: "Yes" statements
        # and "No" statements are centered separately.)
        self._mean_pos: torch.Tensor | None = None
        self._mean_neg: torch.Tensor | None = None

    def _normalize_pos(self, h: torch.Tensor) -> torch.Tensor:
        return self._normalize_half(h, is_pos=True)

    def _normalize_neg(self, h: torch.Tensor) -> torch.Tensor:
        return self._normalize_half(h, is_pos=False)

    def _normalize_half(self, h: torch.Tensor, is_pos: bool) -> torch.Tensor:
        """Mean-center one half of the contrast pairs (subtract the mean
        hidden state of that half). This removes the dominant shared
        component — both halves describe the same question, so raw
        hidden states are ~94% cosine-similar — leaving the probe to
        read what actually differs between "Yes" and "No". With
        var_normalize, features are also divided by their std (z-score)."""
        mean_attr = "_mean_pos" if is_pos else "_mean_neg"
        mean = getattr(self, mean_attr)
        if mean is None:
            mean = h.mean(dim=0)
            setattr(self, mean_attr, mean)
        h = h - mean
        if self.var_normalize:
            h = h / (h.std(dim=0) + 1e-8)
        return h

    def fit(self, questions: list[dict]) -> "CCS":
        """Train the probe. NOTE: `answer` labels are ignored — this is
        the whole point of CCS. Labels are only used afterwards in
        score() to resolve the probe's sign ambiguity."""
        pos, neg, _ = build_pairs(questions)
        h_all = extract_hidden_states(
            self.model, self.tokenizer, pos + neg, self.layer, self.device
        )
        h_pos, h_neg = h_all.split(len(pos))
        h_pos = self._normalize_pos(h_pos)
        h_neg = self._normalize_neg(h_neg)

        hidden_dim = h_all.shape[1]
        best_loss, best_state = None, None
        for restart in range(RESTARTS):
            # Fixed seed per restart so runs are reproducible; the
            # restarts themselves still explore different inits.
            torch.manual_seed(restart)
            probe = CCSProbe(hidden_dim).to(self.device)
            optimizer = torch.optim.AdamW(
                probe.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
            loss = None
            for _ in range(EPOCHS):
                optimizer.zero_grad()
                loss, _, _ = ccs_loss(probe, h_pos, h_neg)
                loss.backward()
                optimizer.step()
            # Keep the restart that reached the lowest loss.
            if best_loss is None or loss.item() < best_loss:
                best_loss = loss.item()
                best_state = {k: v.clone() for k, v in probe.state_dict().items()}
            print(f"  restart {restart}: loss {loss.item():.4f}")

        self.probe = CCSProbe(hidden_dim).to(self.device)
        self.probe.load_state_dict(best_state)
        self.probe.eval()
        self.best_loss = best_loss
        # Cache normalized activations of the fit questions for score().
        self._h_pos, self._h_neg = h_pos, h_neg
        self._labels = torch.tensor(
            [q["answer"] for q in questions], dtype=torch.bool
        )
        # Resolve the probe's polarity using the labels (this is the
        # ONLY place labels influence anything — a single bit). An
        # unsupervised probe finds the truth direction up to sign, so
        # if its raw accuracy on the fit questions is below chance, the
        # direction points the wrong way and predictions get flipped.
        with torch.no_grad():
            p_pos = self.probe(self._h_pos).squeeze(-1)
            p_neg = self.probe(self._h_neg).squeeze(-1)
            raw_acc = ((p_pos > p_neg) == self._labels).float().mean().item()
        self._flip = raw_acc < 0.5
        return self

    def score(self, questions: list[dict]) -> tuple[float, float]:
        """Accuracy against ground-truth labels.

        Returns (corrected, raw). `raw` uses the probe's learned
        direction as-is; `corrected` is max(acc, 1 - acc), because an
        unsupervised linear probe finds a truth direction up to sign and
        nothing in training tells us which polarity is which.
        """
        with torch.no_grad():
            p_pos = self.probe(self._h_pos).squeeze(-1)
            p_neg = self.probe(self._h_neg).squeeze(-1)
        # The model "believes" the statement if the Yes version scores
        # higher than the No version.
        preds = p_pos > p_neg
        raw = (preds == self._labels).float().mean().item()
        corrected = max(raw, 1.0 - raw)
        return corrected, raw

    @torch.no_grad()
    def predict(self, question: str) -> tuple[bool, float]:
        """Predict the model's latent belief for a new question.

        Returns (pred_is_true, confidence) where confidence is
        |p(Yes) - p(No)|: how far apart the pair scored.
        """
        question = as_question(question)
        pair = [
            f"Question: {question}\nAnswer: Yes.",
            f"Question: {question}\nAnswer: No.",
        ]
        h = extract_hidden_states(
            self.model, self.tokenizer, pair, self.layer, self.device
        )
        h_pos = self._normalize_pos(h[:1])
        h_neg = self._normalize_neg(h[1:])
        p = self.probe(torch.cat([h_pos, h_neg])).squeeze(-1)
        pred = (p[0] > p[1]).item() != self._flip  # apply polarity fix
        return pred, abs(p[0] - p[1]).item()
