# Unsupervised truth probes (CCS) on GPT-2

Code, data, and results for an evaluation of **Contrast-Consistent Search (CCS)** ([Burns et al., 2022](https://arxiv.org/abs/2212.03827)) on GPT-2 small, medium, and large. The question: does CCS find a linear truth direction that generalizes to unseen entities, or does apparent signal come from small samples, test-set sign flips, entity leakage, or answer-polarity features?

*Solo, independent project by [Max Ambaum](https://max-amb.com), started December 2026 — not a fork. All code, data, experiments, and results in this repository are my own, apart from the reference CCS loss and recipes quoted in [`paper_check.py`](src/probes/paper_check.py), which follow Burns et al. (2022).*

> `src/probes/main.py` (`probes` CLI) is an early interactive demo that fits and scores on the same questions with `max(acc, 1−acc)`. It is **not** the evaluation below.

## Where data, code, and results live

All stimuli and summary CSVs are committed to git. On first run, model weights download from Hugging Face (`gpt2`, `gpt2-medium`, `gpt2-large`); hidden states are then cached locally.

| Path | Contents |
|---|---|
| `data/templates.json` | Primary dataset: **1,821** yes/no items (917 true / 904 false), **742 entity groups**, **8 categories** (geography, animals, chemistry, astronomy, arithmetic, language, people, events). Fields: `id`, `question`, `answer`, `category`, `template`, `group`. Generated deterministically from fact tables in `src/probes/data.py`; regenerate with `uv run python -m probes.data`. |
| `data/questions.json` | **110** hand-written `{question, answer}` items for small-sample/leakage comparisons. Loading (`handwritten_items` in `data.py`) infers **32 groups** from connected components of shared content words. |
| `src/probes/` | Code: `data.py` (stimuli/groups), `probe.py` (CCS loss/training), `extract.py` (forward passes/cache), `eval.py` (CV, methods, sign resolution, bootstrap), `run.py` (layer sweeps), `transfer.py` (transfer/size splits), `paper_check.py` (recipe checks), `diagnose.py` and `loss_on_dir.py` (direction diagnostics), `verbal.py` (prompt controls). |
| `results/{main,varnorm,answer_token,templates-random,handwritten-group,handwritten-random}/<model>/` | `run.py` outputs: `summary.csv` (layer × position × method × category, including `category=all`) and `config.json` (CLI args, git commit, counts). Reruns also write `per_question.pt` (in `<model>/`) and `items.json` (in `<run>/`). |
| `results/{diagnostics,loss_on_dir}/<model>/` and `results/{transfer-category,transfer-category-large,transfer-template,transfer-template-large,size,paper_check,verbal-prompts}/` | Outputs of the other modules: `summary.csv` (and `config.json` for `diagnose`), plus `loss_check.json` in `paper_check/` and per-model CSVs in `verbal-prompts/`. |
| `results/csv/` | Precomputed consolidated CSV tables exported from the runs (e.g. `sweep_gpt2*.csv`, `main_all_methods_long.csv`, `protocol_comparisons.csv`, `scale_summary.csv`, `geometry_long.csv`, `loss_on_direction_long.csv`). Re-running scripts writes per-run CSVs above, **not** `results/csv/`. |
| `.cache/` (gitignored) | Created on demand: `float16` hidden states for both contrast statements plus verbal logit gaps, keyed by model and question hashes (~139 MB for GPT-2 small on templates). |

In `run.py` `summary.csv`, key columns are `acc` (mean held-out accuracy over CCS sets, or over 100 directions for `random`), `acc_sd` (SD across CCS sets), `ci_lo`/`ci_hi` (95% group-bootstrap CI), `p5`/`p95`/`max` (random-direction summary), `best_loss`, `majority_acc` (10-restart majority vote), `restart_acc` (all restarts), and `restart_cos` (mean pairwise `|cos|` between restarts).

## How to run the experiment

Requires Python ≥3.12 and [uv](https://docs.astral.sh/uv/); everything runs on **CPU** (CPU PyTorch wheel pinned in `pyproject.toml`). Run from the repo root. On Nix, `nix develop` supplies `uv` and runtime libraries.

```sh
uv sync   # creates .venv with locked dependencies
```

**Single-layer check (full default protocol, GPT-2 small layer 8):**

```sh
uv run python -m probes.run --models gpt2 --layers 8 --out results/repro/smoke
```

Expect layer 8 CCS near 49% at `last` (checked-in value: 49.1%). Fitting takes ~2 minutes on 8 CPU cores, plus one-time model download and hidden-state extraction.

**Full main experiment (all layers of small / medium / large, matching `results/main`):**

```sh
uv run python -m probes.run --models gpt2 gpt2-medium gpt2-large --out results/repro/main
```

Defaults: `--data templates --split group --folds 5 --layers all --positions last --sets 5 --restarts 10 --n-dirs 100 --workers 8`. Layer indices follow Hugging Face `hidden_states`: **0 is embeddings**, and 1–12 / 1–24 / 1–36 are transformer blocks. Adjust `--workers` to available cores. Fitting takes roughly 6 / 17 / 32 minutes for small / medium / large on 8 CPU cores, plus first-time forward passes.

To overwrite the checked-in paths instead, use `--out results/main` (etc.); `results/repro/` above keeps the checkout clean. Operational notes:

- `run.py` checkpoints each `(layer, position)` to `<out>/<model>/parts/l{L}_{pos}.pt` and skips existing parts on resume. **Use a fresh `--out` when changing settings** (or remove stale `parts/`). Uncomputed layers are zero-filled in stacked `per_question.pt` (`[layers, sets, items]`); check `summary.csv` for computed layers.
- `paper_check.py` reads per-category best-LR layers from `results/main/<model>/summary.csv` and uses the repo-root `.cache/`. `verbal.py` skips per-model CSVs already present in its `--out`.

<details>
<summary>Commands for the remaining tracked experiments (write under <code>results/repro/</code>)</summary>

```sh
R=results/repro
# Variance-normalized CCS and protocol ablations
uv run python -m probes.run --models gpt2 --varnorm only --out $R/varnorm
uv run python -m probes.run --models gpt2-medium gpt2-large --layers every:2 --varnorm only --out $R/varnorm
uv run python -m probes.run --models gpt2 --positions answer --out $R/answer_token
uv run python -m probes.run --split random --models gpt2 --out $R/templates-random
uv run python -m probes.run --data handwritten --split group  --models gpt2 gpt2-medium gpt2-large --out $R/handwritten-group
uv run python -m probes.run --data handwritten --split random --models gpt2 gpt2-medium gpt2-large --out $R/handwritten-random

# Transfer and training-size curves (group-disjoint throughout)
uv run python -m probes.transfer --kind category --models gpt2 --out $R/transfer-category
uv run python -m probes.transfer --kind category --models gpt2-large --layers every:2 --out $R/transfer-category-large
uv run python -m probes.transfer --kind template --models gpt2 --out $R/transfer-template
uv run python -m probes.transfer --kind template --models gpt2-large --layers every:3 --out $R/transfer-template-large
uv run python -m probes.transfer --kind size --models gpt2 --layers 2,4,8,12 --sizes 32,64,128,256,512,1000 --out $R/size

# Recipe-faithfulness check and verbal prompt controls
uv run python -m probes.paper_check --models gpt2 gpt2-medium gpt2-large --out $R/paper_check
uv run python -m probes.verbal --models gpt2 gpt2-medium gpt2-large --out $R/verbal-prompts

# Direction-geometry and 1-D projection-loss diagnostics
for m in gpt2 gpt2-medium gpt2-large; do
  sets=5; [ "$m" = gpt2-large ] && sets=3
  uv run python -m probes.diagnose --models "$m" --sets "$sets" --out "$R/diagnostics/$m"
  uv run python -m probes.loss_on_dir --models "$m" --out "$R/loss_on_dir/$m"
done
```

Flags omitted above use defaults matching the committed runs. For `size`, `--sizes 512,1000` both use all training groups per fold (~590 available). Every CLI accepts `--help`.

</details>

## Methodology

1. **Controlled data and groups.** In `data/templates.json`, true and false items in a group use the same surface template (e.g. `Is {city} the capital of {country}?` with the right vs. a swapped country), so lexical priors ("mammal → Yes") cannot beat chance. Paraphrase templates enable transfer tests; all questions touching an entity share a `group`. The data are intentionally synthetic and template-controlled; the 110-item hand-written set is a secondary comparison.
2. **Contrast pairs and positions.** Each question becomes `Question: {q}\nAnswer: Yes.` and `... Answer: No.`. Hidden states are read at the **final `.` token** (`--positions last`, main protocol) or the **` Yes`/` No` token** (`answer`); earlier positions are identical across the pair by causal attention. The `verbal` readout is `logit(" Yes") − logit(" No")` at the `:` token (equivalent to next-token logits after `Answer:`), predicting Yes when positive.
3. **CCS training (`probe.py`, `eval.py`).** A linear probe `p(h) = sigmoid(w·h + b)` minimizes `(p(h⁺) − (1 − p(h⁻)))² + min(p(h⁺), p(h⁻))²` averaged over training pairs, without labels. Each half is mean-centered with **training-fold** means (`ccs_varnorm` also divides by training SD). Optimization: AdamW, `lr=1e-3`, `weight_decay=0.01`, 1000 epochs. Each fold uses 5 sets × 10 restarts (50 total); each set keeps its lowest-loss restart and scores held-out items by `w·(h_yes − h_no)` on the centered activations.
4. **Validation, sign, and uncertainty (`eval.py`).** Default splits are **5-fold CV by group** (greedy size-balanced; entities never cross folds). Unsupervised directions (CCS, PCA, random) have unknown polarity, so sign is resolved on **training labels only** (flip if training error > 50%) and **raw held-out accuracy** is reported. Evaluation-set `max(acc, 1−acc)` is never used here: for chance predictors it averages 58.8% at n=20 (95th percentile 70%) and 53.8% at n=110 (`results/csv/sign_corrected_null_reference.csv`). `--split random` leaks entities across folds and is used only as an ablation. CIs are **2,000-resample cluster bootstraps over whole groups** (2.5th–97.5th percentiles).
5. **Methods and controls (`eval.py`).**
   - `ccs`: above protocol; `ccs_varnorm` adds per-feature variance normalization (separate `--varnorm` runs).
   - `random`: 100 random unit directions with the same centering and train-only sign rule.
   - `pca`: PC1 of training `h_yes − h_no`, sign from train labels.
   - `lr` (supervised ceiling): L2 logistic regression (LBFGS, C=1) on standardized training `h_yes − h_no`.
   - `lr_stmt`: same regularization on single statements labeled by statement truth, scored on the Yes statement.
   - `verbal`: zero-shot Yes/No logits; `verbal.py` tests 5 prompt formats (accuracy, Yes rate, ECE) to separate yes-bias from knowledge.
6. **Generalization, faithfulness, and mechanism checks.**
   - `transfer.py`: leave-one-category-out, train-template → paraphrase transfer (plus a cross-domain control), and learning curves subsampling whole training groups inside each CV fold.
   - `paper_check.py`: verifies our loss equals the paper equation and reference `get_loss` (`loss_check.json`), then compares four recipes on group-disjoint 60/40 category splits at each category's best-LR layer: ours (`lr=1e-3`), paper text (`lr=0.01`, unit-norm init, paper norm scaling), reference-code linear (`lr=1e-3`, test self-centering), and reference-code MLP (hidden 100, ReLU). Reports both paper-style test-set `max(acc, 1−acc)` and train-resolved held-out accuracy.
   - `diagnose.py`: cosine similarity of CCS vs. supervised LR directions, Yes/No polarity AUC (surface answer polarity), and CCS loss along the supervised LR direction. `loss_on_dir.py`: minimum 1-D sigmoid CCS loss along CCS/LR directions via exact 4-level grid search (no optimizer plateau), plus contrast/common variance and pairwise accuracy.

Scope: linear readouts on GPT-2 (small/medium/large) with controlled English yes/no data; nonlinear probes, larger model families, and natural benchmarks are not tested here.
