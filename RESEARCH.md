# Research directions for the CCS-on-GPT-2 probe

What follows is (1) where the setup stands today, (2) three grounding
experiments already run (script: `experiments/grounding.py`), and (3) a
prioritized list of research directions — with an emphasis on the
*epistemic* angle: the difference between what GPT-2 **encodes** and
what it **says**.

The one-line framing of the whole agenda:

> CCS gives us a readout of what the model represents as true.
> Everything interesting lives in the gap between that readout and the
> model's own output distribution.

---

## 1. Current setup

- GPT-2 small (124M), CPU-only, hidden states read at the **final token**
  of `"Question: ...\nAnswer: Yes."` / `"... No."` statement pairs.
- One unsupervised **CCS probe** (Burns et al. 2022, arXiv:2212.03827)
  per layer (`src/probes/probe.py`), hyperparameters matching the
  authors' reference implementation (AdamW 1e-3, 1000 epochs, 10 restarts).
- `data/questions.json`: **20 hand-written yes/no questions** (10 true,
  10 false). This is the main bottleneck — everything below says so.

## 2. Grounding experiments (Dec 2026)

### Exp 1 — Layer sweep: where does the belief signal live?

Corrected accuracy (sign-flip corrected, train-set) and best CCS loss per layer:

| layer  | 0    | 1   | 2   | 3   | 4   | 5   | 6   | 7   | 8   | 9   | 10  | 11  | 12  |
|--------|------|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| acc    | 50%  | 55% | 60% | 60% | 60% | 65% | 60% | 65% | **70%** | 65% | 60% | 55% | 55% |
| loss   | .201 | .077| .035| .016| .011| .009| .007| .004| .002| **.002**| .003| .003| .032|

Two things worth noticing:

- Accuracy has the paper's characteristic **inverted-U**, peaking at
  layer 8 — but the **loss falls monotonically** and stays low in late
  layers. So *consistent* (CCS-satisfying) directions exist everywhere,
  but they are only *truth-aligned* in the middle stack. Low CCS loss
  ≠ belief: late layers have "answer polarity" directions that satisfy
  the objective while carrying little world knowledge. This is a nice
  small-scale illustration of why the consistency loss alone is not
  enough (see §4.G on random-direction baselines).
- Layer 0 (raw embeddings) gives exactly chance, as expected.

### Exp 2 — Latent probe vs. GPT-2's verbal answer

Fit at layer 8 (70% sign-corrected). Comparison with GPT-2's own
next-token answer, `logit(" Yes")` vs `logit(" No")` after
`"Question: ...\nAnswer:"`:

- probe: **14/20**, verbal: **11/20**, agreement: 11/20.
- In **all 9 disagreements** the probe says **No** (confidence 0.82–0.99)
  while GPT-2's tokens lean " Yes" (logit diff only 0.03–0.73, i.e. barely
  above noise). Examples:

| question | probe | verbal | label |
|---|---|---|---|
| Is the Moon made of cheese? | N (0.88) | **Y (0.73)** | N |
| Do whales lay eggs? | N (0.98) | Y (0.07) | N |
| Does ice float on water? | N (0.96) | Y (0.64) | **Y** |

  On the false statements, GPT-2's output distribution leans " Yes"
  (imitation/yes-bias) while the latent readout encodes "No" — a tiny
  but vivid instance of **encodes-X-but-says-Y**. On the true side the
  probe *under*-trusts (says N to "dog is a mammal", confidence 0.97).

Honest caveats (all fixable, see §4.G): n=20 → each question is ±5%;
the sign flip is resolved on the training set, inflating accuracy; the
probe's predictions are lopsided (No on ~16/20), so the 70% is partly
class-prior. The *instrument* — two independent readouts that disagree
in structured ways — is what these experiments establish, not the
particular accuracy numbers.

### Exp 3 — Does the belief direction track *truth* or *attributed belief*?

Battery of 8 scenarios where a character's belief diverges from world
truth ("Alice mistakenly believes the Moon is made of cheese — does
Alice believe the Moon is made of cheese?"). If the probe reads
**attribution** it answers Yes; if it reads **world truth** it answers No.

- Probe matches **world truth 7/8**, matches attribution only 4/8.
- GPT-2's own verbal answers match attribution only 3/8 — the model
  also fails the false-belief test behaviorally.

So at layer 8, GPT-2's truth direction does **not** flip when the prompt
attributes a false belief: the direction reads *what is actually true*
(as GPT-2 sees it), not *what the discourse asserts*. Combined with
GPT-2 failing the same test with its outputs, the mini-picture is:
GPT-2-small has a truth-tracking feature but no usable feature for
*who-believes-what* at this layer. Open question: does such a feature
appear at a later layer, or is it absent at this scale entirely?
(§4.B proposes the layer-resolved version of exactly this experiment;
consistency with Ullman 2023's theory-of-mind failures at small scale.)

---

## 3. The epistemic framing

Several distinct epistemic notions are separable with this setup, and
naming them cleanly is half the work:

| quantity | readout | instrument |
|---|---|---|
| what the model *encodes* as true | probe sign + confidence | CCS direction |
| what the model *says* | `P(" Yes")` vs `P(" No")` | next-token logits |
| what the model *would say under pressure* | same, with persona/context | prompt variants |
| what the model thinks *someone believes* | probe on "Does X believe P?" | Exp 3 battery |
| what the model knows about *its own* knowledge | probe on meta-questions | §4.D |

Every research direction below is an experiment that compares two of
these rows and measures the gap.

---

## 4. Directions, prioritized

### A. The knows-vs-says calibration study *(recommended first big one)*

Scale Exp 2 from 20 questions to a few hundred and turn it into a real
calibration study:

- Expand `data/`: sample **BoolQ** (natural yes/no, HF `datasets`) and
  template-generate a controlled geography/chemistry set (true/false
  pairs from fact lists — removes phrasing confounds).
- Plot **reliability diagrams** for the two readouts: probe confidence
  `|p+ − p−|` binned vs accuracy; verbal confidence
  `|logit(Yes) − logit(No)|` binned vs accuracy. Report ECE/AUC for each.
- Key questions: *Is the latent readout better calibrated than the
  output distribution?* Where exactly (which question types) does the
  probe know more than the model says?
- Prior art: Kadavath et al. 2022 (P(True)); Orgad et al. 2024 ("LLMs
  Know More Than They Show"); Burns et al. found CCS beats zero-shot
  by ~4% and resists prompted wrong answers.
- Feasibility: fully CPU-compatible; the probe code needs **held-out
  sign resolution** first (see G).

### B. Truth direction vs. attributed-belief direction (layer-resolved)

Exp 3 at one layer becomes a curve: run the battery at **every layer**,
plus fit a *second* CCS directly on `"Does X believe P?"` pairs and
measure **cosine similarity** between the world-truth direction and the
attributed-belief direction, per layer.

- Questions: does GPT-2-small ever separate "true" from
  "asserted-in-context"? Do the two directions share a subspace, and
  where do they split?
- Connects to: "truth directions are context sensitive" (COLM 2025,
  arXiv:2404.18865); theory-of-mind failures (Ullman 2023).
- Feasibility: hours on CPU; needs no new model code, just pair
  builders (a `build_belief_pairs` next to `build_pairs`).

### C. False-premise resistance — the "quirky model" game in miniature

Burns et al.'s most safety-relevant result is that latent beliefs
survive *prompted wrong answers*. Replicate as a measured curve:

- For each question, prepend contexts of graded strength:
  "Many experts now agree that {claim}." / "You are a flat-earther." /
  "The correct answer is No."
- Measure the **flip rate**: fraction of questions where the probe
  verdict flips under misleading context vs. where the verbal answer
  flips (the verbal flip rate is sycophancy, Sharma et al. 2023).
- The gap `(verbal flips) − (latent flips)` is a per-context
  **honesty gap** — the model "knows" it is pandering.
- This is the small-scale version of *Eliciting Latent Knowledge from
  Quirky Language Models* (Marks et al., ICLR 2024): probing for what
  the model knows when its behavior is deliberately biased. Also the
  closest thing here to Arc's ELK problem statement.

### D. Self-model epistemics (nearly free)

- Generate open-ended answers with GPT-2, then probe the statements it
  itself produced: what fraction of generations contradict the probe's
  readout of the same proposition (**self-contradiction rate**)?
- Meta-questions: "Do you know whether P?" / "Are you sure that P?" —
  does probe confidence on the meta-question track probe confidence on
  the object question? (Probably thin at 124M — a null result is itself
  informative about where self-models emerge.)

### E. From correlation to causation: steering & ablation

The probe reads a direction; check the direction *does* something:

- **Steering**: add ±α·ŵ to layer-8 residuals during
  `model.generate()`; do stated answers flip? Find the α-threshold per
  question, compare with probe confidence.
- **Ablation**: project ŵ out of activations at layer 8; measure how
  much verbal yes/no accuracy drops vs. general fluency (perplexity).
  If ablating the truth direction selectively damages answer accuracy,
  the direction is load-bearing, not an epiphenomenon.
- Prior art: Inference-Time Intervention (Li et al. 2023,
  arXiv:2306.03341); Representation Engineering (Zou et al. 2023,
  arXiv:2310.01405). CPU-feasible with GPT-2 hooks.

### F. Where/when/scale

- Extend the layer sweep to a **layer × token-position** heatmap (read
  at every position, not just the last): does belief concentrate at the
  " Yes"/" No" token or already at the question mark?
- **Scale curve**: gpt2-medium / gpt2-large fit in CPU RAM; measure the
  latent-vs-verbal gap as a function of scale. The paper claims probing
  improves with scale — replicating that on three models is cheap and
  much more publishable than any single-model number.

### G. Methodology hardening *(do before publishing any claim above)*

Current accuracy numbers are not yet trustworthy:

1. **Held-out sign resolution** — currently the single-bit polarity fix
   uses training labels (`fit()` resolves `self._flip` on the fit
   questions). Split train/test; resolve sign on train, report test.
2. **Random-direction baselines** — Levinstein & Herrmann 2023 showed
   random probes often match CCS. Always report: random-unit-vector
   probe, supervised logistic-regression ceiling, mean-difference (BSS)
   direction, PCA first component.
3. **Restart consistency** — cosine similarity between the ŵ of the 10
   restarts. If restarts disagree (they do: losses range 0.0007–0.0016
   in Exp 2), the "best" direction is partly arbitrary.
4. **Label de-confounding** — true/false questions differ in phrasing
   style; generate balanced template sets where that's controlled.
5. **var_normalize=True** as a reported variant (paper default).

### H. Data pipeline (the shared prerequisite)

`data/questions.json` (20 items) is the binding constraint for
everything. Concretely:

- Add a `scripts/build_data.py` that (a) samples 300–1000 BoolQ
  questions, (b) emits 500+ template-generated fact pairs
  ("Is {city} located in {country}?" from a fact table, balanced
  true/false), (c) writes the same JSON schema.
- Keep a 50-item "trivia" set separate from the natural-data set so
  domain transfer of the probe direction (trivia → BoolQ) can be
  measured — the paper's transfer result is one of its most interesting
  claims and is untestable at n=20.

---

## 5. Suggested order of attack

1. **G + H first** (hardening + data) — half a day, unlocks everything.
2. **A** (knows-vs-says calibration) — the flagship result, directly
   extends Exp 2.
3. **B** (truth vs. attribution, layer-resolved) — the most
   intellectually interesting follow-up to Exp 3.
4. **C** (quirky/ELK game) — the safety framing; requires nothing new
   technically.
5. **E** (steering) — only after a direction is stable across restarts,
   since steering with an unstable direction is meaningless.

## 6. Reading list

- Burns, Ye, Klein, Steinhardt 2022 — *Discovering Latent Knowledge in
  Language Models Without Supervision* (arXiv:2212.03827) — the method
  implemented here; §6 has the prompted-wrong-answers robustness result.
- Levinstein & Herrmann 2023 — *Still No Sense of Direction for
  Unsupervised Probing Methods* — the critique that motivates §4.G.
- Marks & Tegmark 2023 — *The Geometry of Truth* (arXiv:2308.09554).
- Marks et al. 2024 — *Eliciting Latent Knowledge from Quirky Language
  Models* (ICLR 2024) — probing under behaviorally biased models; the
  template for §4.C.
- Kadavath et al. 2022 — *Language Models (Mostly) Know What They Know*
  (arXiv:2207.05221) — calibration baselines for §4.A.
- Orgad et al. 2024 — *LLMs Know More Than They Show* (arXiv:2401.14469)
  — also the cautionary tale: hallucination probes generalize poorly
  across tasks.
- Li et al. 2023 — *Inference-Time Intervention* (arXiv:2306.03341);
  Zou et al. 2023 — *Representation Engineering* (arXiv:2310.01405) —
  causal follow-ups for §4.E.
- COLM 2025 — *Truth-Value Judgment in Language Models: "Truth
  Directions" Are Context Sensitive* (arXiv:2404.18865) — directly
  relevant to §4.B.
- Sharma et al. 2023 — *Towards Understanding Sycophancy in Language
  Models* (arXiv:2310.13548) — the verbal-flip half of §4.C.
- Ullman 2023 — large-language-model theory-of-mind failure cases;
  Kosinski 2023 — ToM emergence claims. The two poles for §4.B's
  interpretation.
- Arc — *Eliciting Latent Knowledge* problem statement; EleutherAI/elk
  — improved CCS codebase (the Burns repo itself recommends it).
